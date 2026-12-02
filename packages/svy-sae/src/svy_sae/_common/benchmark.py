"""Aligning a Benchmark spec to a fit's predicted areas."""

from __future__ import annotations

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
    bm: Benchmark, areas: list, area_dtype, n_sampled: int | None = None
) -> ResolvedBenchmark:
    """Map each predicted area to its group, weight and target; every group must be complete.

    The first `n_sampled` areas (all, by default) have direct estimates.
    """
    sizes = bm.sizes
    if bm.group is None:
        sizes = sizes.with_columns(pl.lit("all").alias("_svy_sae_group"))
        group = "_svy_sae_group"
    else:
        group = bm.group
    sizes = _align_area_type(sizes, bm.area, area_dtype)

    bad = sizes.filter(
        pl.any_horizontal(pl.col([bm.area, bm.size, group]).is_null()) | ~(pl.col(bm.size) > 0)
    )
    if bad.height:
        raise UsageError(
            title="Invalid sizes",
            detail=(
                f"Areas {_head(bad[bm.area])} have a null area, group or size, or a size "
                "that is not positive."
            ),
            param="sizes",
        )
    dup = sizes.filter(pl.col(bm.area).is_duplicated())
    if dup.height:
        raise UsageError(
            title="Duplicate areas in sizes",
            detail=f"sizes must have one row per area; repeated: {_head(dup[bm.area])}.",
            param="sizes",
        )

    predicted = pl.DataFrame({bm.area: areas}, schema={bm.area: area_dtype})
    no_size = predicted.join(sizes, on=bm.area, how="anti")
    if no_size.height:
        raise UsageError(
            title="Predicted areas missing from sizes",
            detail=f"Areas {_head(no_size[bm.area])} have estimates but no size or group.",
            param="sizes",
        )
    # A target holds for a whole group, so a group must be predicted in full.
    no_pred = sizes.join(predicted, on=bm.area, how="anti")
    if no_pred.height:
        raise UsageError(
            title="Areas in sizes without an estimate",
            detail=(
                f"Areas {_head(no_pred[bm.area])} are in sizes but were not predicted, so "
                "their groups' targets cannot be met. Add them to pop_data, or drop them "
                "from sizes and adjust the targets."
            ),
            param="sizes",
        )

    if bm.group is None:
        targets = pl.DataFrame({group: ["all"], bm.target: [float(bm.targets)]})
    else:
        targets = bm.targets
    dup_t = targets.filter(pl.col(group).is_duplicated())
    if dup_t.height:
        raise UsageError(
            title="Duplicate groups in targets",
            detail=f"targets must have one row per group; repeated: {_head(dup_t[group])}.",
            param="targets",
        )
    groups = sizes[group].unique(maintain_order=True)
    no_target = groups.filter(~groups.is_in(targets[group].implode()))
    if no_target.len():
        raise UsageError(
            title="Groups without a target",
            detail=f"Groups {_head(no_target)} have areas but no target.",
            param="targets",
        )

    labels = targets[group].filter(targets[group].is_in(groups.implode())).to_list()
    index = {g: i for i, g in enumerate(labels)}
    aligned = predicted.join(sizes, on=bm.area, how="left", maintain_order="left")
    gidx = np.array([index[g] for g in aligned[group].to_list()])
    size = aligned[bm.size].to_numpy().astype(float)
    weights = size / np.bincount(gidx, weights=size)[gidx]
    values = dict(zip(targets[group].to_list(), targets[bm.target].to_list()))
    direct = None
    if bm.direct_weight is not None:
        direct = _direct_weights(bm, aligned, gidx, len(labels), n_sampled, labels)
    return ResolvedBenchmark(
        method=bm.method,
        group_index=gidx,
        weights=weights,
        targets=np.array([float(values[g]) for g in labels]),
        labels=labels,
        direct_weights=direct,
    )


def _direct_weights(bm, aligned, gidx, n_groups, n_sampled, labels) -> np.ndarray:
    a = np.array(aligned[bm.direct_weight].cast(pl.Float64).to_numpy())  # writable copy
    if not (np.isfinite(a).all() and (a >= 0).all()):
        raise UsageError(
            title="Invalid direct weights",
            detail=f"{bm.direct_weight!r} must be finite and non-negative for every area.",
            param="direct_weight",
        )
    # Areas without a direct estimate cannot enter a direct target.
    a[(n_sampled if n_sampled is not None else len(a)) :] = 0.0
    total = np.bincount(gidx, weights=a, minlength=n_groups)
    empty = [labels[g] for g in np.flatnonzero(total <= 0)]
    if empty:
        raise UsageError(
            title="Groups without direct weight",
            detail=(
                f"Groups {_head(pl.Series(empty))} have no sampled area with a positive "
                f"{bm.direct_weight!r}, so their direct targets cannot be re-estimated."
            ),
            param="direct_weight",
        )
    return a / total[gidx]


def _align_area_type(sizes: pl.DataFrame, area: str, dtype) -> pl.DataFrame:
    got = sizes.schema[area]
    if got == dtype:
        return sizes
    if got.is_integer() and dtype.is_integer():
        return sizes.with_columns(pl.col(area).cast(dtype))
    raise UsageError(
        title="Area key types differ",
        detail=f"Area key {area!r} is {dtype} in the fit but {got} in sizes, so no area can match.",
        param="sizes",
        got=str(got),
        expected=str(dtype),
    )


def _head(values, limit: int = 5) -> str:
    vals = list(values)
    more = f" and {len(vals) - limit} more" if len(vals) > limit else ""
    return f"{vals[:limit]}{more}"
