"""Aligning a Benchmark spec to a fit's predicted areas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from svy.errors import UsageError
from svy_sae.specs import Benchmark


@dataclass(frozen=True)
class ResolvedBenchmark:
    """A benchmark aligned to a fit's areas, in prediction order."""

    method: str
    group_index: np.ndarray  # group of each predicted area
    weights: np.ndarray  # size share within its group
    targets: np.ndarray  # one per group
    labels: list  # group label per group index
    # Share of each area's direct estimate in its group's target; 0 out of sample.
    direct_weights: np.ndarray | None = None


def resolve_benchmark(
    bm: Benchmark,
    areas: list,
    area_dtype,
    *,
    n_sampled: int | None = None,
    area_col: str | None = None,
    data_lf: pl.LazyFrame | None = None,
    pop_data: pl.DataFrame | pl.LazyFrame | None = None,
) -> ResolvedBenchmark:
    """Map each predicted area to its group, weight and target; every group must be complete.

    The first `n_sampled` areas (all, by default) have direct estimates.
    """
    n_in = len(areas) if n_sampled is None else n_sampled
    if bm.data is not None:
        area_key = bm.area or area_col
        if area_key is None or area_key not in bm.data.columns:
            raise UsageError(
                title="Missing columns in data",
                detail=f"data has no column {[area_key]}.",
                param="area" if bm.area is not None else "data",
                got=bm.data.columns,
                expected=[area_key],
            )
        aligned = _from_external(bm, bm.data, area_key, areas, area_dtype)
    else:
        if area_col is None:
            raise UsageError(
                title="Benchmark needs data=",
                detail="Pass data= and area= when resolving outside a model fit.",
                param="data",
            )
        aligned = _from_fit(bm, areas, area_dtype, n_in, area_col, data_lf, pop_data)
        area_key = area_col

    if bm.by is None:
        aligned = aligned.with_columns(pl.lit("all").alias("_svy_sae_group"))
        group = "_svy_sae_group"
    else:
        group = bm.by

    bad = aligned.filter(
        pl.any_horizontal(pl.col([area_key, bm.pop_size, group]).is_null())
        | ~(pl.col(bm.pop_size) > 0)
        | ~pl.col(bm.pop_size).cast(pl.Float64).is_finite()
    )
    if bad.height:
        raise UsageError(
            title="Invalid pop_size",
            detail=(
                f"Areas {_head(bad[area_key])} have a null area, group or pop_size, or a "
                "pop_size that is not positive and finite."
            ),
            param="pop_size",
        )

    targets, val_col = _targets_frame(bm, group, aligned.schema[group])
    dup_t = targets.filter(pl.col(group).is_duplicated())
    if dup_t.height:
        raise UsageError(
            title="Duplicate groups in targets",
            detail=f"targets must have one row per group; repeated: {_head(dup_t[group])}.",
            param="targets",
        )
    groups = aligned[group].unique(maintain_order=True)
    no_target = groups.filter(~groups.is_in(targets[group].implode()))
    if no_target.len():
        raise UsageError(
            title="Groups without a target",
            detail=f"Groups {_head(no_target)} have areas but no target.",
            param="targets",
        )

    needed_t = targets.filter(pl.col(group).is_in(groups.implode()))
    bad_t = needed_t.filter(
        pl.col(val_col).is_null() | ~pl.col(val_col).cast(pl.Float64).is_finite()
    )
    if bad_t.height:
        raise UsageError(
            title="Invalid targets",
            detail=f"Groups {_head(bad_t[group])} have a null or non-finite target.",
            param="targets",
        )

    labels = needed_t[group].to_list()
    index = {g: i for i, g in enumerate(labels)}
    gidx = np.array([index[g] for g in aligned[group].to_list()])
    size = aligned[bm.pop_size].to_numpy().astype(float)
    weights = size / np.bincount(gidx, weights=size)[gidx]
    values = dict(zip(needed_t[group].to_list(), needed_t[val_col].to_list()))
    direct = None
    if bm.est_size is not None:
        direct = _est_sizes(bm, aligned, gidx, len(labels), n_in, labels)
    return ResolvedBenchmark(
        method=bm.method,
        group_index=gidx,
        weights=weights,
        targets=np.array([float(values[g]) for g in labels]),
        labels=labels,
        direct_weights=direct,
    )


def _from_external(
    bm: Benchmark, frame: pl.DataFrame, area_key: str, areas: list, area_dtype
) -> pl.DataFrame:
    frame = _align_key_type(frame, area_key, area_dtype, param="data", kind="Area")
    if frame[area_key].null_count():
        raise UsageError(
            title="Invalid data",
            detail=f"Column {area_key!r} in data has null area keys.",
            param="data",
        )
    dup = frame.filter(pl.col(area_key).is_duplicated())
    if dup.height:
        raise UsageError(
            title="Duplicate areas in data",
            detail=f"data must have one row per area; repeated: {_head(dup[area_key])}.",
            param="data",
        )
    predicted = pl.DataFrame({area_key: areas}, schema={area_key: area_dtype})
    missing = predicted.join(frame, on=area_key, how="anti")
    if missing.height:
        raise UsageError(
            title="Predicted areas missing from data",
            detail=f"Areas {_head(missing[area_key])} have estimates but no row in data.",
            param="data",
        )
    # A target holds for a whole group, so a group must be predicted in full.
    extra = frame.join(predicted, on=area_key, how="anti")
    if extra.height:
        raise UsageError(
            title="Areas in data without an estimate",
            detail=(
                f"Areas {_head(extra[area_key])} are in data but were not predicted, so "
                "their groups' targets cannot be met. Add them to pop_data, or drop them "
                "from data and adjust the targets."
            ),
            param="data",
        )
    return predicted.join(frame, on=area_key, how="left", maintain_order="left")


def _from_fit(
    bm: Benchmark,
    areas: list,
    area_dtype,
    n_sampled: int,
    area_col: str,
    data_lf: pl.LazyFrame | None,
    pop_data: pl.DataFrame | pl.LazyFrame | None,
) -> pl.DataFrame:
    predicted = pl.DataFrame({area_col: areas}, schema={area_col: area_dtype})
    sampled = predicted.head(n_sampled)
    oos = predicted.slice(n_sampled)
    data_schema = data_lf.collect_schema() if data_lf is not None else {}
    pop_lf = pop_data.lazy() if pop_data is not None else None
    pop_schema = pop_lf.collect_schema() if pop_lf is not None else {}

    def lookup(col: str, param: str, *, sampled_only: bool = False) -> pl.Series:
        in_data = col in data_schema
        in_pop = col in pop_schema
        if not (in_data or in_pop):
            raise UsageError(
                title=f"Missing column {col!r}",
                detail=f"Column {col!r} is in neither data nor pop_data.",
                param=param,
                hint="Add it to pop_data or data, or pass data= to Benchmark(...).",
            )

        if sampled_only:
            src_lf = data_lf if in_data else pop_lf
            assert src_lf is not None
            src_name = "data" if in_data else "pop_data"
            src = _collect_unique(src_lf, area_col, col, area_dtype, sampled, src_name, param)
            missing = sampled.join(src, on=area_col, how="anti")
            if missing.height:
                raise UsageError(
                    title=f"Sampled areas missing {col!r}",
                    detail=f"Areas {_head(missing[area_col])} have no {col!r} in {src_name}.",
                    param=param,
                )
            vals = sampled.join(src, on=area_col, how="left", maintain_order="left")[col].cast(
                pl.Float64
            )
            if oos.height:
                vals = pl.concat([vals, pl.Series(col, [0.0] * oos.height, dtype=pl.Float64)])
            return vals

        if in_data and in_pop:
            assert data_lf is not None and pop_lf is not None
            src_in = _collect_unique(data_lf, area_col, col, area_dtype, sampled, "data", param)
            if oos.height:
                src_out = _collect_unique(
                    pop_lf, area_col, col, area_dtype, oos, "pop_data", param
                )
                src = _concat_col(src_in, src_out, col, param)
            else:
                src = src_in
            src_name = "data/pop_data"
        elif in_pop:
            assert pop_lf is not None
            src = _collect_unique(pop_lf, area_col, col, area_dtype, predicted, "pop_data", param)
            src_name = "pop_data"
        else:
            assert data_lf is not None
            if oos.height:
                raise UsageError(
                    title=f"Out-of-sample areas missing {col!r}",
                    detail=(
                        f"Column {col!r} is in data but not pop_data, so out-of-sample areas "
                        f"{_head(oos[area_col])} have no value."
                    ),
                    param=param,
                    hint="Add the column to pop_data, or pass data= to Benchmark(...).",
                )
            src = _collect_unique(data_lf, area_col, col, area_dtype, predicted, "data", param)
            src_name = "data"

        missing = predicted.join(src, on=area_col, how="anti")
        if missing.height:
            raise UsageError(
                title=f"Predicted areas missing from {src_name}",
                detail=f"Areas {_head(missing[area_col])} have estimates but no {col!r} in {src_name}.",
                param=param,
            )
        return predicted.join(src, on=area_col, how="left", maintain_order="left")[col]

    cols: dict[str, pl.Series] = {
        area_col: predicted[area_col],
        bm.pop_size: lookup(bm.pop_size, "pop_size"),
    }
    if bm.by is not None:
        cols[bm.by] = lookup(bm.by, "by")
    if bm.est_size is not None and bm.est_size not in cols:
        cols[bm.est_size] = lookup(bm.est_size, "est_size", sampled_only=True)
    return pl.DataFrame(cols)


def _collect_unique(
    lf: pl.LazyFrame,
    area_col: str,
    col: str,
    area_dtype,
    keys: pl.DataFrame,
    src_name: str,
    param: str,
) -> pl.DataFrame:
    df = lf.select(area_col, col).filter(pl.col(area_col).is_not_null()).collect()
    df = _align_key_type(df, area_col, area_dtype, param=param, kind="Area")
    df = df.join(keys, on=area_col, how="semi")
    dup = df.filter(pl.col(area_col).is_duplicated())
    if dup.height:
        raise UsageError(
            title=f"Duplicate areas in {src_name}",
            detail=f"{src_name} must have one row per area; repeated: {_head(dup[area_col])}.",
            param=param,
        )
    return df


def _concat_col(a: pl.DataFrame, b: pl.DataFrame, col: str, param: str) -> pl.DataFrame:
    da, db = a.schema[col], b.schema[col]
    if da == db:
        return pl.concat([a, b])
    if da.is_numeric() and db.is_numeric():
        return pl.concat(
            [
                a.with_columns(pl.col(col).cast(pl.Float64)),
                b.with_columns(pl.col(col).cast(pl.Float64)),
            ]
        )
    raise UsageError(
        title=f"Column types differ for {col!r}",
        detail=f"{col!r} is {da} in data but {db} in pop_data.",
        param=param,
    )


def _targets_frame(bm: Benchmark, group: str, group_dtype) -> tuple[pl.DataFrame, str]:
    if bm.by is None:
        return pl.DataFrame(
            {group: ["all"], "_svy_sae_target": [float(bm.targets)]}
        ), "_svy_sae_target"
    if isinstance(bm.targets, Mapping):
        df = pl.DataFrame(
            {
                group: list(bm.targets.keys()),
                "_svy_sae_target": [float(v) for v in bm.targets.values()],
            }
        )
        df = _align_key_type(df, group, group_dtype, param="targets", kind="Group")
        return df, "_svy_sae_target"
    assert isinstance(bm.targets, pl.DataFrame) and bm.value is not None
    df = _align_key_type(bm.targets, group, group_dtype, param="targets", kind="Group")
    return df, bm.value


def _est_sizes(
    bm: Benchmark, aligned: pl.DataFrame, gidx, n_groups, n_sampled, labels
) -> np.ndarray:
    assert bm.est_size is not None
    sampled = aligned[bm.est_size].head(n_sampled)
    if sampled.null_count():
        raise UsageError(
            title="Invalid est_size",
            detail=f"{bm.est_size!r} cannot be null for sampled areas.",
            param="est_size",
        )
    a_in = sampled.cast(pl.Float64).to_numpy()
    if not (np.isfinite(a_in).all() and (a_in >= 0).all()):
        raise UsageError(
            title="Invalid est_size",
            detail=f"{bm.est_size!r} must be finite and non-negative for every sampled area.",
            param="est_size",
        )
    # Areas without a direct estimate cannot enter a direct target.
    a = np.zeros(aligned.height, dtype=float)
    a[:n_sampled] = a_in
    total = np.bincount(gidx, weights=a, minlength=n_groups)
    empty = [labels[g] for g in np.flatnonzero(total <= 0)]
    if empty:
        raise UsageError(
            title="Groups without positive est_size",
            detail=(
                f"Groups {_head(pl.Series(empty))} have no sampled area with a positive "
                f"{bm.est_size!r}, so their direct targets cannot be re-estimated."
            ),
            param="est_size",
        )
    return a / total[gidx]


def _align_key_type(df: pl.DataFrame, col: str, dtype, *, param: str, kind: str) -> pl.DataFrame:
    got = df.schema[col]
    if got == dtype:
        return df
    if got.is_integer() and dtype.is_integer():
        return df.with_columns(pl.col(col).cast(dtype))
    raise UsageError(
        title=f"{kind} key types differ",
        detail=f"{kind} key {col!r} is {dtype} in the fit but {got} in {param}, so nothing can match.",
        param=param,
        got=str(got),
        expected=str(dtype),
    )


def _head(values, limit: int = 5) -> str:
    vals = list(values)
    more = f" and {len(vals) - limit} more" if len(vals) > limit else ""
    return f"{vals[:limit]}{more}"
