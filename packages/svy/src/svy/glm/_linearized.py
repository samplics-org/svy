# src/svy/glm/_linearized.py
"""Taylor variance of GLMs that use a variable svy imputed once."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import polars as pl
import svy_rs as rs

from svy.core.data_prep import extract_where_cols
from svy.core.imputed import Imputed
from svy.core.terms import Cat, Cross, Feature, Ord
from svy.core.types import WhereArg
from svy.errors import DataError
from svy.imputation._impute import Imputer
from svy.imputation._linearize import AT_ONCE
from svy.imputation._reimpute import Reimputation, needs_replication, weights
from svy.imputation._runs import Held, views


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.glm.base import GLM, _ModelFrame

_READY, _KIND = "__svy_ready__", "__svy_kind__"


def linearized(
    glm: GLM,
    fit: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    names: set[str],
) -> Any:
    """The ordinary Taylor GLM fit, its sandwich meat adding each respondent's imputation score."""
    from svy.glm._imputed import _reported
    from svy.glm.base import _normalize_family

    sample, where = glm._sample, given["caller"]
    if fit.__name__ != "_fit":
        raise needs_replication(used, where=where, error=DataError)

    family_name = _normalize_family(given.get("family", "gaussian"), caller=where)
    if family_name == "negative_binomial" and given.get("theta") is None:
        raise needs_replication(
            used,
            where=where,
            error=DataError,
            reason=", and negative binomial dispersion is estimated",
        )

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

    held = Held()
    (view,) = views(sample, used, held)
    again = Reimputation(sample, used, where=where)
    imputers: dict[str, Imputer] = {i.record.y: i for i in again.imputers}

    where_arg: WhereArg = given.get("where")
    where_cols = set(extract_where_cols(where_arg))
    features = list(given.get("x") or ())
    cat_cols = _cat_feature_cols(features)
    nonlinear_x_cols = _nonlinear_feature_cols(features)

    for v in where_cols & imputers.keys():
        if not imputers[v]._from_donors:
            raise needs_replication(
                [imputers[v].record],
                where=where,
                error=DataError,
                reason=" from a model and defines a domain",
            )
        _refuse_relative(view, where_arg, imputers[v].record, where=where)
    for v in (cat_cols - where_cols) & imputers.keys():
        if not imputers[v]._from_donors:
            raise needs_replication(
                [imputers[v].record],
                where=where,
                error=DataError,
                reason=" from a model, and is a categorical predictor",
            )
    for v in (nonlinear_x_cols - where_cols - cat_cols) & imputers.keys():
        if not imputers[v]._from_donors:
            raise needs_replication(
                [imputers[v].record],
                where=where,
                error=DataError,
                reason=" from a model in an interaction with itself",
            )

    run = type(glm)(view)
    run._linearized = LinearizedGLM(
        view,
        imputers,
        x_cols=set(glm._collect_feature_cols(features, caller=where)),
        cat_cols=cat_cols,
        where_cols=where_cols,
        nonlinear_x_cols=nonlinear_x_cols,
        where_arg=where_arg,
    )
    result = fit(run, **given)
    result = msgspec.structs.replace(result, variance=f"{result.variance} + imputation")
    return _reported(result, sample, held, [result])


def _cat_feature_cols(features: Sequence[Feature]) -> set[str]:
    out: set[str] = set()
    for feat in features:
        if isinstance(feat, (Cat, Ord)):
            out.add(feat.name)
        elif isinstance(feat, Cross):
            out |= _cat_feature_cols([feat.left, feat.right])
    return out


def _term_var_counts(feat: Feature) -> dict[str, int]:
    if isinstance(feat, str):
        return {feat: 1}
    if isinstance(feat, (Cat, Ord)):
        return {feat.name: 1}
    if isinstance(feat, Cross):
        left = _term_var_counts(feat.left)
        right = _term_var_counts(feat.right)
        for k, v in right.items():
            left[k] = left.get(k, 0) + v
        return left
    return {}


def _nonlinear_feature_cols(features: Sequence[Feature]) -> set[str]:
    out: set[str] = set()
    for feat in features:
        for col, cnt in _term_var_counts(feat).items():
            if cnt > 1:
                out.add(col)
    return out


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
    cols = [c for c in dict.fromkeys(columns) if c in data.columns]
    if not cols:
        return np.ones(data.height, bool)
    out = np.ones(data.height, bool)
    for c in data.select(cols).iter_columns():
        out &= c.is_not_null().to_numpy()
        if c.dtype.is_float():
            out &= c.is_finite().fill_null(False).to_numpy()
    return out


class LinearizedGLM:
    """Computes sandwich covariance including imputation variance for a Taylor GLM."""

    def __init__(
        self,
        view: Sample,
        imputers: dict[str, Imputer],
        *,
        x_cols: set[str],
        cat_cols: set[str],
        where_cols: set[str],
        nonlinear_x_cols: set[str],
        where_arg: WhereArg,
    ) -> None:
        self._view = view
        self._imputers = imputers
        self._x_cols = x_cols
        self._cat_cols = cat_cols
        self._where_cols = where_cols
        self._nonlinear_x_cols = nonlinear_x_cols
        self._where_arg = where_arg

    def covariance(
        self,
        *,
        mf: _ModelFrame,
        fam_str: str,
        link_str: str,
        theta: float | None,
        beta: np.ndarray,
        bread: np.ndarray,
        in_dom_mask: np.ndarray,
        y: str,
        offset: str | None,
    ) -> np.ndarray:
        """Sandwich covariance `B @ meat_imputed @ B.T` using `LinearizedVariance`."""
        df, eng_df = mf.df, mf.eng_df
        raw = cast(pl.DataFrame, self._view._data)
        n = df.height
        k = len(mf.feature_names)

        # Original sampling weights before missing-value zeroing, aligned to `df`.
        w_raw = weights(raw, self._view._design.wgt)
        if n == raw.height:
            w_orig = np.ascontiguousarray(w_raw, dtype=np.float64)
            row_map = None
        else:
            kept = np.isfinite(w_raw) & (w_raw >= 0)
            w_orig = np.ascontiguousarray(w_raw[kept], dtype=np.float64)
            row_map = np.full(raw.height, -1, dtype=np.int64)
            row_map[kept] = np.arange(n, dtype=np.int64)

        y_arr = np.ascontiguousarray(eng_df.get_column(y).to_numpy(), dtype=np.float64)
        x_arr = np.ascontiguousarray(eng_df.select(mf.feature_names).to_numpy(), dtype=np.float64)
        off_arr = (
            np.ascontiguousarray(eng_df.get_column(mf.off_f).to_numpy(), dtype=np.float64)
            if mf.off_f is not None
            else np.zeros(n, dtype=np.float64)
        )
        active = np.ascontiguousarray(in_dom_mask, dtype=bool)
        beta_arr = np.ascontiguousarray(beta, dtype=np.float64)

        fraction = None
        if mf.fpc_name is not None and mf.fpc_name in eng_df.columns:
            frac = 1.0 - eng_df.get_column(mf.fpc_name).to_numpy().astype(float)
            if frac.any():
                fraction = np.ascontiguousarray(frac, dtype=np.float64)

        acc = rs.LinearizedVariance(n, k, w_orig, fraction)
        acc.add_glm_base_scores(fam_str, link_str, beta_arr, y_arr, x_arr, off_arr, active, theta)

        feature_exprs = mf.eng_steps[0][1 : 1 + k]
        feature_fills = [pl.col(c).fill_null(0.0) for c in mf.feature_names if c != "_intercept_"]
        all_model_cols = {y, *self._x_cols, *([offset] if offset else [])}
        rows_all = np.arange(k, dtype=np.int64)

        for v, imputer in self._imputers.items():
            in_y = v == y
            in_off = offset is not None and v == offset
            in_x = v in self._x_cols
            in_cat = v in self._cat_cols
            in_where = v in self._where_cols
            in_nonlin = v in self._nonlinear_x_cols
            if not (in_y or in_off or in_x or in_where):
                continue

            scope_v = (
                np.ascontiguousarray(imputer._scope, dtype=np.int64)
                if row_map is None
                else np.ascontiguousarray(row_map[imputer._scope], dtype=np.int64)
            )

            # Route 1: imputed outcome only.
            if in_y and not in_off and not in_x and not in_where:
                acc.add_glm_outcome_contribution(
                    imputer._kernel,
                    scope_v,
                    fam_str,
                    link_str,
                    beta_arr,
                    y_arr,
                    x_arr,
                    off_arr,
                    active,
                    theta,
                )
                continue

            # Route 2: imputed continuous predictor, Cross, or offset (linear in X and offset).
            if not in_cat and not in_where and not in_nonlin:
                dx_dv = self._linear_dx_dv(df, v, feature_exprs, feature_fills, mf.feature_names)
                base_v = np.ascontiguousarray(
                    df.get_column(v).cast(pl.Float64).fill_null(0.0).to_numpy(), dtype=np.float64
                )
                acc.add_glm_predictor_contribution(
                    imputer._kernel,
                    scope_v,
                    fam_str,
                    link_str,
                    beta_arr,
                    y_arr,
                    x_arr,
                    off_arr,
                    active,
                    dx_dv,
                    1.0 if in_off else 0.0,
                    1.0 if in_y else 0.0,
                    base_v,
                    theta,
                )
                continue

            # Route 3: hotdeck variable enters only where=.
            if in_where and not in_y and not in_off and not in_x:
                ready = _present(df, all_model_cols - {v}) & (w_orig > 0)
                for c_var, info in mf.term_info.items():
                    if info.get("type") == "categorical" and c_var != v:
                        ready &= (
                            df.select(pl.col(c_var).is_in(info["levels"]).fill_null(False))
                            .to_series()
                            .to_numpy()
                        )
                ready_scores = acc.glm_unit_scores(
                    fam_str,
                    link_str,
                    beta_arr,
                    y_arr,
                    x_arr,
                    off_arr,
                    np.ascontiguousarray(ready, dtype=bool),
                    theta,
                )
                self._add_where_only(
                    acc, imputer, scope_v, rows_all, w_orig, df, v, ready, ready_scores
                )
                continue

            # Route 4: hotdeck Cat/Ord/Cross, self-interaction, or where= combined with model role.
            self._add_members(
                acc,
                imputer,
                scope_v,
                rows_all,
                w_orig,
                df,
                mf,
                v,
                fam_str=fam_str,
                link_str=link_str,
                theta=theta,
                beta_arr=beta_arr,
                feature_exprs=feature_exprs,
                feature_fills=feature_fills,
                all_model_cols=all_model_cols,
                y=y,
                offset=offset,
            )

        dom_mask = (
            eng_df.get_column(mf.dom_col).to_numpy()
            if mf.dom_col is not None and mf.dom_col in eng_df.columns
            else np.ones(n, dtype=bool)
        )
        group = np.where(dom_mask, 0, -1).astype(np.int64)
        _, cov_list = acc.finalize(
            eng_df,
            mf.w_f,
            group,
            strata_col=mf.s_f,
            psu_col=mf.p_f,
            ssu_col=None,
            fpc_col=mf.fpc_name,
            fpc_ssu_col=None,
            singleton_method=mf.prep.singleton_method,
            scale_singletons=False,
            est_groups=None,
            **mf.calib_kw,
        )
        meat = np.array(cov_list, dtype=np.float64).reshape(k, k)
        return bread @ meat @ bread.T

    @staticmethod
    def _linear_dx_dv(
        df: pl.DataFrame,
        v: str,
        feature_exprs: Sequence[pl.Expr],
        feature_fills: Sequence[pl.Expr],
        feature_names: Sequence[str],
    ) -> np.ndarray:
        """Exact `dx/dv` for a continuous column entering features linearly."""
        if v not in df.columns:
            return np.zeros((df.height, len(feature_names)), dtype=np.float64)
        dtype = df.schema[v]
        x1 = (
            df.with_columns(pl.lit(1.0).cast(dtype if dtype.is_float() else pl.Float64).alias(v))
            .select(feature_exprs)
            .with_columns(feature_fills)
            .select(feature_names)
            .to_numpy()
        )
        x0 = (
            df.with_columns(pl.lit(0.0).cast(dtype if dtype.is_float() else pl.Float64).alias(v))
            .select(feature_exprs)
            .with_columns(feature_fills)
            .select(feature_names)
            .to_numpy()
        )
        return np.ascontiguousarray(x1 - x0, dtype=np.float64)

    def _add_where_only(
        self,
        acc: Any,
        imputer: Imputer,
        scope_v: np.ndarray,
        rows_all: np.ndarray,
        w_orig: np.ndarray,
        df: pl.DataFrame,
        v: str,
        ready: np.ndarray,
        ready_scores: np.ndarray,
    ) -> None:
        raw_df = cast(pl.DataFrame, self._view._data)
        src_df = (
            raw_df
            if df.height == raw_df.height
            else raw_df.filter(
                np.isfinite(weights(raw_df, self._view._design.wgt))
                & (weights(raw_df, self._view._design.wgt) >= 0)
            )
        )
        others = [c for c in self._where_cols if c != v]
        col_v = src_df.get_column(v)
        cell_pairs = acc.begin_members(imputer._kernel, scope_v, rows_all, w_orig)
        for cell_idx, (takers_rows, first_donor_rows) in enumerate(cell_pairs):
            kinds = src_df[takers_rows].select(*others, pl.Series(_READY, ready[takers_rows]))
            kinds = kinds.with_columns((pl.struct(pl.all()).rank("dense") - 1).alias(_KIND))
            number = kinds.get_column(_KIND).to_numpy().astype(np.int64)
            kinds = kinds.unique(_KIND).sort(_KIND)
            values = col_v.gather(first_donor_rows).to_frame()
            step = max(1, AT_ONCE // len(first_donor_rows))
            for a in range(0, kinds.height, step):
                some = np.flatnonzero((number >= a) & (number < a + step))
                pairs = kinds[a : a + step].join(values, how="cross", maintain_order="left_right")
                keep = pairs.get_column(_READY).to_numpy() & _chosen(
                    self._view, pairs, self._where_arg
                )
                acc.add_glm_where_only_block(
                    cell_idx,
                    ready_scores,
                    np.ascontiguousarray(some, dtype=np.int64),
                    np.ascontiguousarray(number[some] - a, dtype=np.int64),
                    np.ascontiguousarray(keep.reshape(-1, len(first_donor_rows)), dtype=bool),
                )
            acc.finish_members_cell(cell_idx)

    def _add_members(
        self,
        acc: Any,
        imputer: Imputer,
        scope_v: np.ndarray,
        rows_all: np.ndarray,
        w_orig: np.ndarray,
        df: pl.DataFrame,
        mf: _ModelFrame,
        v: str,
        *,
        fam_str: str,
        link_str: str,
        theta: float | None,
        beta_arr: np.ndarray,
        feature_exprs: Sequence[pl.Expr],
        feature_fills: Sequence[pl.Expr],
        all_model_cols: set[str],
        y: str,
        offset: str | None,
    ) -> None:
        raw_df = cast(pl.DataFrame, self._view._data)
        src_df = (
            raw_df
            if df.height == raw_df.height
            else raw_df.filter(
                np.isfinite(weights(raw_df, self._view._design.wgt))
                & (weights(raw_df, self._view._design.wgt) >= 0)
            )
        )
        need_cols = list(dict.fromkeys([*all_model_cols, *self._where_cols]))
        work_df = src_df.select([c for c in need_cols if c in src_df.columns])
        col_v = work_df.get_column(v)
        k = len(mf.feature_names)

        ready = _present(work_df, all_model_cols - {v}) & (w_orig > 0)
        for c_var, info in mf.term_info.items():
            if info.get("type") == "categorical" and c_var != v:
                ready &= (
                    work_df.select(pl.col(c_var).is_in(info["levels"]).fill_null(False))
                    .to_series()
                    .to_numpy()
                )
        if self._where_arg is not None and v not in self._where_cols:
            ready &= _chosen(self._view, work_df, self._where_arg)

        cat_levels = (
            mf.term_info[v]["levels"]
            if v in mf.term_info and mf.term_info[v].get("type") == "categorical"
            else None
        )

        cell_pairs = acc.begin_members(imputer._kernel, scope_v, rows_all, w_orig)
        for cell_idx, (takers_rows, first_donor_rows) in enumerate(cell_pairs):
            n_t = len(takers_rows)
            n_u = len(first_donor_rows)
            donor_vals = col_v.gather(first_donor_rows).to_frame()
            donor_known = (
                donor_vals.select(pl.col(v).is_in(cat_levels).fill_null(False))
                .to_series()
                .to_numpy()
                if cat_levels is not None
                else np.ones(n_u, dtype=bool)
            )
            step = max(1, 200_000 // max(1, n_u * k))
            for a in range(0, n_t, step):
                b = min(n_t, a + step)
                b_len = b - a
                t_sub = takers_rows[a:b]
                base = work_df[t_sub].drop(v).with_columns(pl.Series(_READY, ready[t_sub]))
                pairs = base.join(donor_vals, how="cross", maintain_order="left_right")
                keep = pairs.get_column(_READY).to_numpy() & np.tile(donor_known, b_len)
                if self._where_arg is not None and v in self._where_cols:
                    keep &= _chosen(self._view, pairs, self._where_arg)
                keep &= _present(pairs, [v])

                x_flat = (
                    pairs.select(feature_exprs)
                    .with_columns(feature_fills)
                    .select(mf.feature_names)
                    .to_numpy()
                )
                y_flat = pairs.get_column(y).cast(pl.Float64).fill_null(0.0).to_numpy()
                off_flat = (
                    pairs.get_column(offset).cast(pl.Float64).fill_null(0.0).to_numpy()
                    if offset is not None
                    else np.zeros(b_len * n_u, dtype=np.float64)
                )
                acc.add_glm_members_block(
                    cell_idx,
                    fam_str,
                    link_str,
                    beta_arr,
                    np.arange(a, b, dtype=np.int64),
                    np.ascontiguousarray(keep.reshape(b_len, n_u), dtype=bool),
                    np.ascontiguousarray(y_flat.reshape(b_len, n_u), dtype=np.float64),
                    np.ascontiguousarray(off_flat.reshape(b_len, n_u), dtype=np.float64),
                    np.ascontiguousarray(x_flat.reshape(b_len, n_u, k), dtype=np.float64),
                    theta,
                )
            acc.finish_members_cell(cell_idx)
