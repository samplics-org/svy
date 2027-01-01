# src/svy/categorical/_linearized.py
"""Taylor variance of tables and tests that use a variable svy imputed once."""

from __future__ import annotations

import math

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import polars as pl
import svy_rs as rs

from svy.categorical._imputed import _findings, _t_numbers, _table_stats, _table_with
from svy.categorical.ranktest import RankTest, RankTestRow
from svy.categorical.table import Table
from svy.categorical.ttest import TTest
from svy.core.constants import key_col
from svy.core.data_prep import (
    calib_kwargs,
    decimals_to_float,
    extract_where_cols,
    prepare_data,
    record_columns,
)
from svy.core.imputed import Imputed
from svy.core.singleton import singleton_config, taylor_singleton_method
from svy.core.types import WhereArg
from svy.errors import DataError
from svy.imputation._impute import Imputer
from svy.imputation._linearize import AT_ONCE, Members
from svy.imputation._reimpute import Reimputation, needs_replication, weights
from svy.imputation._runs import Held, names_in, views
from svy.utils.where import _compile_where


if TYPE_CHECKING:
    from svy.core.sample import Sample

_READY, _KIND = "__svy_ready__", "__svy_kind__"


def linearized(
    sample: Sample,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    where: str,
) -> Any:
    """The ordinary Taylor result, its scores adding what each respondent moves in imputed values."""
    from svy.categorical.base import Categorical

    name = fn.__name__
    knn = [r for r in used if r.method == "knn"]
    if knn:
        raise needs_replication(
            knn, where=where, error=DataError, reason=" by k-nearest-neighbour matching"
        )
    imputed = {r.y for r in sample._imputation}
    chained = [r for r in used if imputed.intersection(r._inputs)]
    if chained:
        raise needs_replication(
            chained, where=where, error=DataError, reason=" from another imputed variable"
        )

    where_arg: WhereArg = given.get("where")
    where_cols = extract_where_cols(where_arg)
    by_arg = given.get("by")
    by_cols = [by_arg] if isinstance(by_arg, str) else list(by_arg or ())

    held = Held()
    (view,) = views(sample, used, held)
    again = Reimputation(sample, used, where=where)
    imputers: dict[str, Imputer] = {i.record.y: i for i in again.imputers}

    # Check domain / categorical / rank-score eligibility before running the full analysis.
    if name == "tabulate":
        row_col, col_col = given["row"], given.get("col")
        domain_vars = set(where_cols)
        table_vars = {row_col} | ({col_col} if col_col else set())
        for v in domain_vars & imputers.keys():
            if not imputers[v]._from_donors:
                raise needs_replication(
                    [imputers[v].record],
                    where=where,
                    error=DataError,
                    reason=" from a model and defines a domain",
                )
            _refuse_relative(view, where_arg, imputers[v].record, where=where)
        for v in (table_vars - domain_vars) & imputers.keys():
            if not imputers[v]._from_donors:
                raise needs_replication(
                    [imputers[v].record],
                    where=where,
                    error=DataError,
                    reason=" from a model, and this is a table",
                )
    else:
        group_col = given.get("group")
        domain_vars = names_in(by_cols) | set(where_cols) | ({group_col} if group_col else set())
        for v in domain_vars & imputers.keys():
            if not imputers[v]._from_donors:
                raise needs_replication(
                    [imputers[v].record],
                    where=where,
                    error=DataError,
                    reason=" from a model and defines a domain",
                )
            if v in where_cols:
                _refuse_relative(view, where_arg, imputers[v].record, where=where)
        if name == "ranktest":
            y_col = given["y"]
            if y_col in imputers and not imputers[y_col]._from_donors:
                raise needs_replication(
                    [imputers[y_col].record],
                    where=where,
                    error=DataError,
                    reason=" from a model, and this is a rank test",
                )

    cat = Categorical(view)
    cat._kept = []
    full = fn(cat, **given)

    if name == "tabulate":
        changes = _tabulate_linearized(view, full, cat._kept[0], given, imputers, where=where)
    elif name == "ttest":
        changes = _ttest_linearized(view, full, given, imputers, where=where)
    else:
        changes = _ranktest_linearized(view, full, given, imputers, where=where)

    changes |= {
        "variance": f"{full.variance} + imputation",
        "findings": _findings(sample, held, [(full, None)]),
    }
    replaced = _table_with if isinstance(full, Table) else msgspec.structs.replace
    return replaced(full, **changes)


# ── Helpers ────────────────────────────────────────────────────────────────


def _chosen(
    view: Sample, data: pl.DataFrame, where_arg: WhereArg, *, alone: bool = False
) -> np.ndarray:
    expr = view.estimation._compile_where_expr(where_arg).fill_null(False)
    if alone:
        expr = expr.over(pl.int_range(pl.len()))
    return data.with_columns(expr.alias(_READY)).get_column(_READY).to_numpy()


def _refuse_relative(view: Sample, where_arg: WhereArg, record: Imputed, *, where: str) -> None:
    data = cast(pl.DataFrame, view._data)
    together, alone = (_chosen(view, data, where_arg, alone=a) for a in (False, True))
    if (together != alone).any():
        raise needs_replication(
            [record],
            where=where,
            error=DataError,
            reason=", and where= compares it with other rows",
        )


def _present(data: pl.DataFrame, columns: Iterable[str]) -> np.ndarray:
    out = np.ones(data.height, bool)
    for c in data.select(list(dict.fromkeys(columns))).iter_columns():
        out &= c.is_not_null().to_numpy()
        if c.dtype.is_float():
            out &= c.is_finite().fill_null(False).to_numpy()
    return out


def _finite(coef: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(coef).all(axis=1, keepdims=True), coef, 0.0)


def _fraction(
    df: pl.DataFrame, fpc_col: str | None, fpc_ssu_col: str | None, ssu_col: str | None
) -> np.ndarray | None:
    if fpc_col is None or (ssu_col and fpc_ssu_col is None):
        return None
    out = 1.0 - df.get_column(fpc_col).to_numpy()
    if fpc_ssu_col is not None:
        out = out * (1.0 - df.get_column(fpc_ssu_col).to_numpy())
    return out if out.any() else None


def _codes_str(values: pl.Series, known: Sequence[str | None]) -> np.ndarray:
    place = {v: i for i, v in enumerate(known) if v is not None}
    return (
        values.cast(pl.String)
        .replace_strict(place, default=-1, return_dtype=pl.Int64)
        .fill_null(-1)
        .to_numpy()
    )


def _add_members(
    acc: Any,
    imputer: Imputer,
    weight: np.ndarray,
    rows_i: np.ndarray,
    y_f64: np.ndarray | None,
    x_f64: np.ndarray | None,
    coef: np.ndarray,
    stat_group: np.ndarray,
    role_y: bool,
    role_x: bool,
    origin: tuple[float, float],
    member_fn: Members,
) -> None:
    scope = np.ascontiguousarray(imputer._scope, dtype=np.int64)
    cell_pairs = acc.begin_members(imputer._kernel, scope, rows_i, weight)
    for cell_idx, (takers_rows, first_donor_rows) in enumerate(cell_pairs):
        for some, number, groups in member_fn(takers_rows, first_donor_rows):
            acc.add_members_block(
                cell_idx,
                y_f64,
                None,
                x_f64,
                coef,
                stat_group,
                role_y,
                role_x,
                np.ascontiguousarray(some, dtype=np.int64),
                np.ascontiguousarray(number, dtype=np.int64),
                np.ascontiguousarray(groups, dtype=np.int64),
                0,
                origin,
            )
        acc.finish_members_cell(cell_idx)


# ── Tables ─────────────────────────────────────────────────────────────────


def _tabulate_design(view: Sample, given: dict[str, Any]):
    """Build the design columns, FPC, and calibration frame matching ``Categorical.tabulate``."""
    data = cast(pl.DataFrame, view._data)
    design = view._design
    row, col = given["row"], given.get("col")
    key_cols = [row] + ([col] if col else [])
    cols = view._dedup_preserve_order(key_cols + design._specified_fields())
    rec_cols = [c for c in record_columns(design, data) if c not in cols]
    sconfig = singleton_config(view)
    var_cols = (
        [sconfig.var_stratum_col, sconfig.var_psu_col]
        if sconfig is not None
        and sconfig.var_stratum_col in data.columns
        and sconfig.var_psu_col in data.columns
        else []
    )
    rec_cols += [c for c in var_cols if c not in cols]
    rec_cols += [
        k
        for k in view._internal_design.values()
        if k and k in data.columns and k not in cols + rec_cols
    ]
    df = data.select(cols + rec_cols)
    cc, _ = view._create_concatenated_cols_from_lists(
        data=df,
        design=design,
        by=None,
        null_token="__Null__",
        categorical=True,
        drop_original=False,
    )
    df = cast(pl.DataFrame, cc)
    weight_col = design.wgt if design.wgt else "__svy_ones__"
    if not design.wgt:
        df = df.with_columns(pl.lit(1.0).alias(weight_col))
    if var_cols:
        strata_col, psu_col = var_cols
    else:
        strata_col = key_col("stratum") if design.stratum is not None else None
        psu_col = key_col("psu") if design.variance_psu is not None else None
    ssu_col = key_col("ssu") if design.ssu is not None else None
    cast_cols = [c for c in (strata_col, psu_col, ssu_col) if c and c in df.columns]
    if cast_cols:
        df = df.with_columns([pl.col(c).cast(pl.String) for c in cast_cols])
    df = decimals_to_float(df)
    fpc_col = fpc_ssu_col = None
    if design.pop_size is not None:
        from svy.estimation._fpc import compute_fpc_columns

        df, fpc_col, fpc_ssu_col = compute_fpc_columns(
            df, design.pop_size, strata_col, psu_col, ssu_col
        )
    return df, weight_col, strata_col, psu_col, ssu_col, fpc_col, fpc_ssu_col


def _tabulate_linearized(
    view: Sample,
    full: Table,
    frames: tuple[Any, ...],
    given: dict[str, Any],
    imputers: dict[str, Imputer],
    *,
    where: str,
) -> dict[str, Any]:
    from scipy import stats

    from svy.categorical.base import _cell_limits, _norm_label

    cells, stats_df, totals, scale = frames
    rows_lv = cells["rowvar"].unique(maintain_order=True).to_list()
    cols_lv = cells["colvar"].unique(maintain_order=True).to_list()
    grid = [(r, c) for r in rows_lv for c in cols_lv]
    k = len(grid)
    if k == 0:
        return {}

    row_col, col_col = given["row"], given.get("col")
    where_arg = given.get("where")
    where_cols = extract_where_cols(where_arg)
    data = cast(pl.DataFrame, view._data)
    n = data.height
    w = np.ascontiguousarray(weights(data, view._design.wgt), dtype=np.float64)

    where_expr = _compile_where(where_arg)
    in_dom = (
        np.ones(n, dtype=bool)
        if where_expr is None
        else data.select(where_expr.fill_null(False).cast(pl.Boolean)).to_series().to_numpy()
    )
    key_cols = [row_col] + ([col_col] if col_col else [])
    if given.get("drop_nulls"):
        in_dom = in_dom & _present(data, key_cols)

    at_pair = {pair: idx for idx, pair in enumerate(grid)}

    def cell_codes(frame: pl.DataFrame, mask: np.ndarray) -> np.ndarray:
        r_vals = frame.get_column(row_col).cast(pl.String).to_list()
        if col_col is None:
            out = [at_pair.get((rv, ""), -1) if ok else -1 for rv, ok in zip(r_vals, mask)]
        else:
            c_vals = frame.get_column(col_col).cast(pl.String).to_list()
            out = [
                at_pair.get((rv, cv), -1) if ok else -1 for rv, cv, ok in zip(r_vals, c_vals, mask)
            ]
        return np.array(out, dtype=np.int64)

    group = cell_codes(data, in_dom)
    df, weight_col, strata_col, psu_col, ssu_col, fpc_col, fpc_ssu_col = _tabulate_design(
        view, given
    )
    fraction = _fraction(df, fpc_col, fpc_ssu_col, ssu_col)
    acc = rs.LinearizedVariance(
        n,
        k,
        w,
        None if fraction is None else np.ascontiguousarray(fraction, dtype=np.float64),
    )

    rows_i = np.arange(k, dtype=np.int64)
    y_ones = np.ones(n, dtype=np.float64)
    coef = np.ascontiguousarray(np.column_stack([np.zeros(k), np.ones(k)]), dtype=np.float64)
    stat_group = rows_i.copy()
    acc.add_base_scores(rows_i, y_ones, None, None, coef, stat_group, group, 0, (0.0, 0.0))

    for v, imputer in imputers.items():
        if v not in set(key_cols) | set(where_cols):
            continue
        filtered = v in where_cols
        others = [c for c in dict.fromkeys([*key_cols, *where_cols]) if c != v]
        ready = (
            _present(data, [c for c in key_cols if c != v])
            if (filtered and given.get("drop_nulls"))
            else (np.ones(n, bool) if filtered else in_dom)
        )
        if not filtered and given.get("drop_nulls"):
            ready = _present(data, [c for c in key_cols if c != v]) & (
                np.ones(n, bool)
                if where_expr is None
                else data.select(where_expr.fill_null(False).cast(pl.Boolean))
                .to_series()
                .to_numpy()
            )
        col_v = data.get_column(v)

        def _make_members(
            v_name: str = v,
            others_: list[str] = others,
            ready_: np.ndarray = ready,
            filtered_: bool = filtered,
            col_v_: pl.Series = col_v,
        ) -> Members:
            def members(
                takers: np.ndarray, donor_rows: np.ndarray
            ) -> Iterator[tuple[np.ndarray, ...]]:
                kinds = data[takers].select(*others_, pl.Series(_READY, ready_[takers]))
                kinds = kinds.with_columns((pl.struct(pl.all()).rank("dense") - 1).alias(_KIND))
                number = kinds.get_column(_KIND).to_numpy().astype(np.int64)
                kinds = kinds.unique(_KIND).sort(_KIND)
                values = col_v_.gather(donor_rows).to_frame()
                step = max(1, AT_ONCE // len(donor_rows))
                for a in range(0, kinds.height, step):
                    some = np.flatnonzero((number >= a) & (number < a + step))
                    pairs = kinds[a : a + step].join(
                        values, how="cross", maintain_order="left_right"
                    )
                    keep = pairs.get_column(_READY).to_numpy()
                    if filtered_:
                        keep = keep & _chosen(view, pairs, where_arg)
                    if given.get("drop_nulls"):
                        keep = keep & _present(pairs, [v_name])
                    yield (
                        some,
                        number[some] - a,
                        cell_codes(pairs, keep).reshape(-1, len(donor_rows)),
                    )

            return members

        _add_members(
            acc,
            imputer,
            w,
            rows_i,
            y_ones,
            None,
            coef,
            stat_group,
            False,
            False,
            (0.0, 0.0),
            _make_members(),
        )

    _, cov_list = acc.finalize(
        df,
        weight_col,
        group,
        strata_col=strata_col,
        psu_col=psu_col,
        ssu_col=ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=taylor_singleton_method(view),
        scale_singletons=False,
        est_groups=None,
        **calib_kwargs(view, df),
    )
    cov_total = np.array(cov_list, dtype=np.float64).reshape(k, k)

    theta = np.zeros(k)
    share = np.zeros(k)
    for rv, cv, ev, pv in cells.select("rowvar", "colvar", "est", "prop").rows():
        if (rv, cv) in at_pair:
            idx = at_pair[(rv, cv)]
            theta[idx] = ev
            share[idx] = pv

    total_w = float(w[group >= 0].sum())
    if total_w > 0.0:
        jac = (np.eye(k) - share[:, None]) / total_w
        cov_prop = jac @ cov_total @ jac.T
    else:
        cov_prop = np.full((k, k), np.nan)

    cov_use = cov_total if totals else cov_prop
    se = np.sqrt(np.maximum(np.diag(cov_use), 0.0))
    t_crit = float(stats.t.ppf(1 - full.alpha / 2, cells["df"][0]))
    lci, uci = _cell_limits(theta, se, t_crit, totals=totals)
    row_type, col_type = data.schema[row_col], data.schema[col_col] if col_col else None
    index = {
        (_norm_label(r, row_type), _norm_label(c, col_type)): i for (r, c), i in at_pair.items()
    }
    estimates = []
    for cell in full.estimates or ():
        i = index[cell.row, cell.col]
        estimates.append(
            msgspec.structs.replace(
                cell,
                se=float(se[i] * scale),
                cv=float(se[i] / theta[i]) if theta[i] else math.nan,
                lci=float(lci[i] * scale),
                uci=float(uci[i] * scale),
            )
        )
    if full.stats is None:
        return {"estimates": estimates}
    n_obs, nu = stats_df["n_obs"][0], stats_df["nu"][0]
    return {
        "estimates": estimates,
        "stats": _table_stats(share, cov_prop, len(rows_lv), len(cols_lv), n_obs, nu)[0],
    }


# ── T-test ─────────────────────────────────────────────────────────────────


def _ttest_linearized(
    view: Sample,
    full: TTest,
    given: dict[str, Any],
    imputers: dict[str, Imputer],
    *,
    where: str,
) -> dict[str, Any]:
    from scipy import stats

    from svy.categorical.base import _pop_size_columns, _with_fpc

    y_col = given["y"]
    y_pair = given.get("y_pair")
    group_col = given.get("group")
    by_arg = given.get("by")
    by_cols = [by_arg] if isinstance(by_arg, str) else list(by_arg or ())
    where_arg = given.get("where")
    where_cols = extract_where_cols(where_arg)
    drop_nulls = bool(given.get("drop_nulls"))

    k = len(full.estimates)
    if k == 0:
        return {}

    pop_size = view._design.pop_size
    prep = prepare_data(
        view,
        y=y_col,
        group=group_col,
        y_pair=y_pair,
        by=by_arg,
        where=where_arg,
        extra_cols=_pop_size_columns(pop_size),
        drop_nulls=drop_nulls,
        cast_y_float=True,
        select_columns=True,
        caller=where,
    )
    df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)
    data = cast(pl.DataFrame, view._data)
    n = data.height
    w = np.ascontiguousarray(weights(data, view._design.wgt), dtype=np.float64)

    split_cols = [*by_cols, *([group_col] if group_col else [])]
    keys = [
        (e.by_level or ()) + (() if group_col is None else (e.group_level,))
        for e in full.estimates
    ]

    def _keys_to_str(frame: pl.DataFrame) -> list[tuple[str, ...]]:
        if not split_cols:
            return [()] * frame.height
        cols_s = [frame.get_column(c).cast(pl.String).to_list() for c in split_cols]
        return list(zip(*cols_s))

    key_str_pos = {
        tuple(pl.Series([v]).cast(pl.String)[0] for v in key): idx for idx, key in enumerate(keys)
    }

    inside = np.ones(n, bool)
    if prep.domain_col is not None:
        inside = (df.get_column(prep.domain_col) == prep.domain_val).to_numpy()
    if not split_cols:
        group = np.where(inside, 0, -1).astype(np.int64)
    else:
        row_keys = _keys_to_str(data)
        group = np.array(
            [key_str_pos.get(rk, -1) if ok else -1 for rk, ok in zip(row_keys, inside)],
            dtype=np.int64,
        )

    w_in = np.where(group >= 0, w, 0.0)
    size = np.bincount(np.maximum(group, 0), w_in, k)
    est = np.array([e.est for e in full.estimates], dtype=np.float64)
    y_arr = (
        data.get_column(y_col)
        .cast(pl.Float64)
        .fill_null(float("nan"))
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_w = 1.0 / size
        if y_pair is None:
            x_arr = None
            origin = (float(np.nanmean(est)) if np.isfinite(est).any() else 0.0, 0.0)
            coef = np.column_stack([(origin[0] - est) * inv_w, inv_w])
        else:
            x_arr = (
                data.get_column(y_pair)
                .cast(pl.Float64)
                .fill_null(float("nan"))
                .to_numpy()
                .astype(np.float64, copy=False)
            )
            origin = (0.0, 0.0)
            z = np.zeros(k)
            coef = np.column_stack([-est * inv_w, inv_w, -inv_w, z, z, z])
    coef = np.ascontiguousarray(_finite(coef), dtype=np.float64)

    fraction = _fraction(df, fpc_col, fpc_ssu_col, prep.ssu_col)
    acc = rs.LinearizedVariance(
        n,
        k,
        w,
        None if fraction is None else np.ascontiguousarray(fraction, dtype=np.float64),
    )
    rows_i = np.arange(k, dtype=np.int64)
    stat_group = rows_i.copy()
    acc.add_base_scores(rows_i, y_arr, None, x_arr, coef, stat_group, group, 0, origin)

    domain_set = set(split_cols) | set(where_cols)
    analyzed = {y_col} | ({y_pair} if y_pair else set())
    for v, imputer in imputers.items():
        role_y = v == y_col
        role_x = y_pair is not None and v == y_pair
        in_dom_v = v in domain_set
        if not role_y and not role_x and not in_dom_v:
            continue
        if not in_dom_v:
            scope = np.ascontiguousarray(imputer._scope, dtype=np.int64)
            acc.add_donor_contribution(
                imputer._kernel,
                scope,
                rows_i,
                y_arr,
                None,
                x_arr,
                coef,
                stat_group,
                group,
                role_y,
                role_x,
                0,
                origin,
            )
        else:
            filtered = v in where_cols
            others = [c for c in dict.fromkeys([*split_cols, *where_cols]) if c != v]
            ready = (
                _present(data, [c for c in {*analyzed, *split_cols} if c != v])
                if filtered
                else (
                    _present(data, [c for c in {*analyzed, *split_cols} if c != v])
                    & (np.ones(n, bool) if where_arg is None else _chosen(view, data, where_arg))
                )
            )
            col_v = data.get_column(v)

            def _make_members(
                others_: list[str] = others,
                ready_: np.ndarray = ready,
                filtered_: bool = filtered,
                col_v_: pl.Series = col_v,
            ) -> Members:
                def members(
                    takers: np.ndarray, donor_rows: np.ndarray
                ) -> Iterator[tuple[np.ndarray, ...]]:
                    kinds = data[takers].select(*others_, pl.Series(_READY, ready_[takers]))
                    kinds = kinds.with_columns(
                        (pl.struct(pl.all()).rank("dense") - 1).alias(_KIND)
                    )
                    number = kinds.get_column(_KIND).to_numpy().astype(np.int64)
                    kinds = kinds.unique(_KIND).sort(_KIND)
                    values = col_v_.gather(donor_rows).to_frame()
                    step = max(1, AT_ONCE // len(donor_rows))
                    for a in range(0, kinds.height, step):
                        some = np.flatnonzero((number >= a) & (number < a + step))
                        pairs = kinds[a : a + step].join(
                            values, how="cross", maintain_order="left_right"
                        )
                        keep = pairs.get_column(_READY).to_numpy()
                        if filtered_:
                            keep = keep & _chosen(view, pairs, where_arg)
                        if not split_cols:
                            codes = np.where(keep, 0, -1).astype(np.int64)
                        else:
                            pkeys = _keys_to_str(pairs)
                            codes = np.array(
                                [
                                    key_str_pos.get(rk, -1) if ok else -1
                                    for rk, ok in zip(pkeys, keep)
                                ],
                                dtype=np.int64,
                            )
                        yield some, number[some] - a, codes.reshape(-1, len(donor_rows))

                return members

            _add_members(
                acc,
                imputer,
                w,
                rows_i,
                y_arr,
                x_arr,
                coef,
                stat_group,
                role_y,
                role_x,
                origin,
                _make_members(),
            )

    est_groups = None
    finalize_group = group
    if prep.by_col:
        by_levels = list(dict.fromkeys(e.by_level for e in full.estimates))
        by_pos = {lv: i for i, lv in enumerate(by_levels)}
        est_groups = np.array([by_pos[e.by_level] for e in full.estimates], dtype=np.int64)
        finalize_group = np.where(group >= 0, est_groups[np.maximum(group, 0)], -1).astype(
            np.int64
        )

    _, cov_list = acc.finalize(
        df,
        prep.weight_col,
        finalize_group,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=prep.singleton_method,
        scale_singletons=False,
        est_groups=est_groups,
        **calib_kwargs(view, df),
    )
    cov = np.array(cov_list, dtype=np.float64).reshape(k, k)

    null = 0.0 if full.groups is None else float(full.mean_h0)
    tests, estimates = [], []
    for test in full.tests:
        rows_t = [i for i, e in enumerate(full.estimates) if e.by_level == test.by_level]
        contrast = np.array([1.0] if len(rows_t) == 1 else [-1.0, 1.0])
        var_c = float(contrast @ cov[np.ix_(rows_t, rows_t)] @ contrast)
        se_c = math.sqrt(max(var_c, 0.0)) if np.isfinite(var_c) else math.nan
        numbers = _t_numbers(
            float(test.diff),
            se_c,
            test.df,
            None,
            null=null,
            alpha=full.alpha,
            alternative=full.alternative,
        )
        tests.append(msgspec.structs.replace(test, **numbers))
        t_crit = float(stats.t.ppf(1 - full.alpha / 2, test.df))
        for i in rows_t:
            e = full.estimates[i]
            se_i = math.sqrt(max(float(cov[i, i]), 0.0)) if np.isfinite(cov[i, i]) else math.nan
            cv_i = abs(se_i / e.est) if e.est != 0 else math.nan
            estimates.append(
                msgspec.structs.replace(
                    e,
                    se=se_i,
                    cv=cv_i,
                    lci=e.est - t_crit * se_i,
                    uci=e.est + t_crit * se_i,
                )
            )
    return {"tests": tests, "estimates": estimates}


# ── Rank test ──────────────────────────────────────────────────────────────


def _ranktest_linearized(
    view: Sample,
    full: RankTest,
    given: dict[str, Any],
    imputers: dict[str, Imputer],
    *,
    where: str,
) -> dict[str, Any]:
    from svy.categorical._reimputed import _MidRanks, _rank_row, _score
    from svy.categorical.base import _pop_size_columns, _with_fpc

    y_col = given["y"]
    group_col = given["group"]
    by_arg = given.get("by")
    by_cols = [by_arg] if isinstance(by_arg, str) else list(by_arg or ())
    where_arg = given.get("where")
    where_cols = extract_where_cols(where_arg)
    drop_nulls = bool(given.get("drop_nulls"))

    pop_size = view._design.pop_size
    prep = prepare_data(
        view,
        y=y_col,
        group=group_col,
        by=by_arg,
        where=where_arg,
        extra_cols=_pop_size_columns(pop_size),
        drop_nulls=drop_nulls,
        cast_y_float=True,
        select_columns=True,
        caller=where,
    )
    df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)
    data = cast(pl.DataFrame, view._data)
    n = data.height
    w = np.ascontiguousarray(weights(data, view._design.wgt), dtype=np.float64)
    y_all = (
        data.get_column(y_col)
        .cast(pl.Float64)
        .fill_null(float("nan"))
        .to_numpy()
        .astype(np.float64, copy=False)
    )
    score_fn = _score(full, given)

    split_cols = [*by_cols, group_col]
    inside = np.ones(n, bool)
    if prep.domain_col is not None:
        inside = (df.get_column(prep.domain_col) == prep.domain_val).to_numpy()
    active_all = inside & (w > 0) & np.isfinite(y_all)

    # Enumerate (by_level, group_level) entries across all valid tests.
    slot_keys: list[tuple[Any, ...]] = []
    test_slots: list[tuple[RankTestRow, list[int], np.ndarray, np.ndarray, np.ndarray]] = []
    by_str_series = (
        [data.get_column(c).cast(pl.String).to_list() for c in by_cols] if by_cols else []
    )
    by_tuples = list(zip(*by_str_series)) if by_cols else [()] * n
    g_str = data.get_column(group_col).cast(pl.String).to_list()

    for test in full.tests:
        by_key_str = (
            tuple(pl.Series([v]).cast(pl.String)[0] for v in test.by_level)
            if test.by_level is not None
            else ()
        )
        in_b = np.array([bt == by_key_str for bt in by_tuples], dtype=bool) & active_all
        if not in_b.any():
            continue
        sub_df = pl.DataFrame({"v": y_all[in_b], "w": w[in_b]})
        ranks_b = _MidRanks(sub_df)
        r_scores_b = np.where(
            np.isfinite(y_all),
            np.asarray(
                score_fn(ranks_b(np.where(np.isfinite(y_all), y_all, 0.0)), ranks_b.total),
                dtype=float,
            ),
            np.nan,
        )
        g_levels_str = [pl.Series([lv]).cast(pl.String)[0] for lv in test.levels]
        means = []
        weights_g = []
        idxs = []
        valid_b = True
        for lv_s in g_levels_str:
            mask_bg = in_b & np.array([gs == lv_s for gs in g_str], dtype=bool)
            wg = float(w[mask_bg].sum())
            if wg <= 0.0:
                valid_b = False
                break
            means.append(float((w[mask_bg] * r_scores_b[mask_bg]).sum() / wg))
            weights_g.append(wg)
            idxs.append(len(slot_keys))
            slot_keys.append((*by_key_str, lv_s))
        if valid_b and len(idxs) >= 2:
            test_slots.append(
                (
                    test,
                    idxs,
                    r_scores_b,
                    np.array(means, dtype=np.float64),
                    np.array(weights_g, dtype=np.float64),
                )
            )

    k = len(slot_keys)
    if k == 0:
        return {}

    key_str_pos = {sk: idx for idx, sk in enumerate(slot_keys)}

    def _keys_to_str(frame: pl.DataFrame) -> list[tuple[str, ...]]:
        cols_s = [frame.get_column(c).cast(pl.String).to_list() for c in split_cols]
        return list(zip(*cols_s))

    row_keys = _keys_to_str(data)
    group = np.array(
        [key_str_pos.get(rk, -1) if ok else -1 for rk, ok in zip(row_keys, inside)],
        dtype=np.int64,
    )

    fraction = _fraction(df, fpc_col, fpc_ssu_col, prep.ssu_col)
    acc = rs.LinearizedVariance(
        n,
        k,
        w,
        None if fraction is None else np.ascontiguousarray(fraction, dtype=np.float64),
    )

    domain_set = set(split_cols) | set(where_cols)
    member_fns: dict[str, Members] = {}
    for v in domain_set & imputers.keys():
        filtered = v in where_cols
        others = [c for c in dict.fromkeys([*split_cols, *where_cols]) if c != v]
        ready = (
            _present(data, [c for c in {y_col, *split_cols} if c != v])
            if filtered
            else (
                _present(data, [c for c in {y_col, *split_cols} if c != v])
                & (np.ones(n, bool) if where_arg is None else _chosen(view, data, where_arg))
            )
        )
        col_v = data.get_column(v)

        def _make_members(
            others_: list[str] = others,
            ready_: np.ndarray = ready,
            filtered_: bool = filtered,
            col_v_: pl.Series = col_v,
        ) -> Members:
            def members(
                takers: np.ndarray, donor_rows: np.ndarray
            ) -> Iterator[tuple[np.ndarray, ...]]:
                kinds = data[takers].select(*others_, pl.Series(_READY, ready_[takers]))
                kinds = kinds.with_columns((pl.struct(pl.all()).rank("dense") - 1).alias(_KIND))
                number = kinds.get_column(_KIND).to_numpy().astype(np.int64)
                kinds = kinds.unique(_KIND).sort(_KIND)
                values = col_v_.gather(donor_rows).to_frame()
                step = max(1, AT_ONCE // len(donor_rows))
                for a in range(0, kinds.height, step):
                    some = np.flatnonzero((number >= a) & (number < a + step))
                    pairs = kinds[a : a + step].join(
                        values, how="cross", maintain_order="left_right"
                    )
                    keep = pairs.get_column(_READY).to_numpy()
                    if filtered_:
                        keep = keep & _chosen(view, pairs, where_arg)
                    pkeys = _keys_to_str(pairs)
                    codes = np.array(
                        [key_str_pos.get(rk, -1) if ok else -1 for rk, ok in zip(pkeys, keep)],
                        dtype=np.int64,
                    )
                    yield some, number[some] - a, codes.reshape(-1, len(donor_rows))

            return members

        member_fns[v] = _make_members()

    for _, idxs, r_scores_b, means, weights_g in test_slots:
        rows_i = np.array(idxs, dtype=np.int64)
        inv_w = 1.0 / weights_g
        coef = np.ascontiguousarray(np.column_stack([-means * inv_w, inv_w]), dtype=np.float64)
        stat_group = rows_i.copy()
        y_sc = np.ascontiguousarray(r_scores_b, dtype=np.float64)
        acc.add_base_scores(rows_i, y_sc, None, None, coef, stat_group, group, 0, (0.0, 0.0))
        for v, imputer in imputers.items():
            role_y = v == y_col
            in_dom_v = v in member_fns
            if not role_y and not in_dom_v:
                continue
            if not in_dom_v:
                scope = np.ascontiguousarray(imputer._scope, dtype=np.int64)
                acc.add_donor_contribution(
                    imputer._kernel,
                    scope,
                    rows_i,
                    y_sc,
                    None,
                    None,
                    coef,
                    stat_group,
                    group,
                    role_y,
                    False,
                    0,
                    (0.0, 0.0),
                )
            else:
                _add_members(
                    acc,
                    imputer,
                    w,
                    rows_i,
                    y_sc,
                    None,
                    coef,
                    stat_group,
                    role_y,
                    False,
                    (0.0, 0.0),
                    member_fns[v],
                )

    _, cov_list = acc.finalize(
        df,
        prep.weight_col,
        group,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=prep.singleton_method,
        scale_singletons=False,
        est_groups=None,
        **calib_kwargs(view, df),
    )
    cov = np.array(cov_list, dtype=np.float64).reshape(k, k)

    by_test = {id(t): (idxs, means) for t, idxs, _, means, _ in test_slots}
    out_tests: list[RankTestRow] = []
    for test in full.tests:
        if id(test) not in by_test:
            out_tests.append(test)
            continue
        idxs, means = by_test[id(test)]
        g_cnt = len(idxs)
        contrast = np.hstack([-np.ones((g_cnt - 1, 1)), np.eye(g_cnt - 1)])
        cov_eff = contrast @ cov[np.ix_(idxs, idxs)] @ contrast.T
        out_tests.append(_rank_row(full, test, means[1:] - means[0], cov_eff))
    return {"tests": out_tests}
