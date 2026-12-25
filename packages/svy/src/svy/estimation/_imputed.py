# src/svy/estimation/_imputed.py
"""Estimates that use an imputed variable.

* Declared with several imputations: run once per imputation, combined with Rubin's rules.
* Imputed by svy: imputed again under each replicate weight, or its effect on the variance
  linearized.
"""

from __future__ import annotations

import copy
import functools
import inspect

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

import msgspec
import numpy as np
import polars as pl
import svy_rs as rs

from svy.core.data_prep import calib_kwargs, extract_where_cols, prepare_data
from svy.core.enumerations import PopParam, QuantileMethod
from svy.core.imputed import Imputed
from svy.core.result_list import ResultList
from svy.core.variance_method import normalize_variance_method
from svy.errors import Code, EstimationError
from svy.errors._findings import merge_findings
from svy.estimation._linearized import Linearized
from svy.estimation.association import _fisher_ci
from svy.estimation.estimate import Estimate, ParamEst, as_df, row_order
from svy.imputation._reimpute import Replicates
from svy.imputation._rubin import pool, pooled_df
from svy.imputation._runs import (
    Held,
    absent_domain,
    check_counts,
    listed,
    names_in,
    under_version,
    views,
)
from svy.ui.printing import format_where_clause
from svy.utils.checks import validate_alpha


if TYPE_CHECKING:
    from svy.estimation.base import Estimation

_F = TypeVar("_F", bound=Callable[..., Any])


def accounts_for_imputation(fn: _F) -> _F:
    """Run the estimator on each imputation when its call names an imputed variable."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self: Estimation, *args: Any, **kwargs: Any) -> Any:
        records = self._sample._imputation
        if not records:
            return fn(self, *args, **kwargs)
        given = signature.bind(self, *args, **kwargs).arguments
        given = {k: listed(v) for k, v in given.items() if k != "self"}
        measured = names_in([given.get(k) for k in ("y", "x", "cols")])
        domains = names_in(given.get("by")) | set(extract_where_cols(given.get("where")))
        used = [r for r in records if r.y in measured | domains]
        if not used:
            return fn(self, **given)
        where = f"Sample.estimation.{fn.__name__}"
        if given.get("deff") is not None:
            raise _no_deff(used, where)
        check_counts(used, where=where)
        if used[0]._repeatable:
            return _reimputed(self, fn, given, used, domains=domains, where=where)
        return _estimate(self, fn, given, used, all_rows=any(r.y in domains for r in used))

    return wrapper  # type: ignore[return-value]


def _no_deff(used: Sequence[Imputed], where: str) -> EstimationError:
    return EstimationError.ValueError(
        title="Design effect undefined for imputed variables",
        detail=f"{', '.join(repr(r.y) for r in used)} is imputed; the variance then includes the "
        "imputation, which no simple random sample reference does.",
        code=Code.IMPUTATION_DEFF_UNDEFINED,
        where=where,
        param="deff",
        hint=f"Leave deff out, or ask for it on a completed column, e.g. {used[0].y_imputed[0]!r}.",
    )


def _estimate_batched(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    held: Held,
) -> list[Any] | None:
    """Run all M imputations in one parallel Rust Taylor or replicate batch call when eligible."""
    name = fn.__name__
    sample = est._sample
    if name not in ("mean", "total", "ratio", "prop", "median", "quantile") or given.get(
        "drop_nulls"
    ):
        return None
    rep_method = est._resolve_method(given.get("method", "taylor"))
    if rep_method is None and est._scale_singletons_active():
        return None

    y_arg = given.get("y")
    if not isinstance(y_arg, str):
        return None
    by_name = {r.y: r for r in used}
    m = len(used[0].y_imputed)
    as_factor = bool(given.get("as_factor"))
    is_levels = name == "prop" or (name == "total" and as_factor)
    if name == "mean" and as_factor:
        return None

    x_arg: str | None = None
    if name == "ratio":
        x_val = given.get("x")
        if not isinstance(x_val, str):
            return None
        x_arg = x_val
        ys = list(by_name[y_arg].y_imputed) if y_arg in by_name else [y_arg] * m
        xs = list(by_name[x_arg].y_imputed) if x_arg in by_name else [x_arg] * m
        all_cols = list(dict.fromkeys([*ys, *xs]))
    else:
        if y_arg not in by_name:
            return None
        ys = list(by_name[y_arg].y_imputed)
        xs = []
        all_cols = ys

    if any(sample._data.get_column(c).null_count() > 0 for c in all_cols):
        return None
    if not is_levels and any(
        not (sample._data.schema[c].is_numeric() or sample._data.schema[c] == pl.Boolean)
        for c in all_cols
    ):
        return None

    where_arg = given.get("where")
    by_arg = given.get("by")
    alpha = validate_alpha(given.get("alpha", 0.05), where=f"Sample.estimation.{name}")
    ci_method = given.get("ci_method", "logit")

    # First view syncs parts, validates records, copies first-imputation metadata, and aliases y/x.
    view = next(views(sample, used, held))
    view_est = view.estimation

    extra_cols = [c for c in all_cols if c not in (y_arg, x_arg)]
    use_domain_mask = (
        rep_method is not None and by_arg is None and name not in ("median", "quantile")
    )
    prep = prepare_data(
        view,
        y=y_arg,
        x=x_arg,
        extra_cols=extra_cols,
        by=by_arg,
        where=where_arg,
        drop_nulls=False,
        cast_y_float=not is_levels,
        factor_y=is_levels,
        select_columns=True,
        domain_mask_for_replication=use_domain_mask,
    )
    wc = format_where_clause(where_arg) if where_arg is not None else None

    if rep_method is not None:
        from svy.estimation.replication import _get_rep_params

        rep_weight_cols, df_val, rep_coefs = _get_rep_params(view_est, prep)
        df = view_est._ensure_float64(prep.df, rep_weight_cols)
        if is_levels:
            if name == "prop":
                for c in ys:
                    df = view_est._coerce_y_for_prop(df, c)
                    if df.schema[c] == pl.Boolean or isinstance(df.schema[c], pl.Enum):
                        df = df.with_columns(pl.col(c).cast(pl.String))
            else:
                df = df.with_columns([pl.col(c).cast(pl.String) for c in ys])
        else:
            df = view_est._ensure_float64(df, all_cols)

        rep_common = dict(
            weight_col=prep.weight_col,
            rep_weight_cols=rep_weight_cols,
            rep_coefs=rep_coefs,
            center=rep_method.variance_center,
            degrees_of_freedom=df_val,
            by_col=prep.by_col,
        )
        if name in ("median", "quantile"):
            q_rule = given.get("quantile_rule", QuantileMethod.HIGHER)
            q_rule_str = q_rule.value if hasattr(q_rule, "value") else str(q_rule).lower()
            if name == "median":
                probs, scalar = [0.5], True
            else:
                probs, scalar = view_est._normalize_probs(given.get("p", (0.25, 0.50, 0.75)))
            raw_rq = rs.replicate_quantile_batch(
                df, ys, probs=probs, quantile_method=q_rule_str, **rep_common
            )
            runs_r: list[Any] = []
            for result_df in raw_rq:
                if name == "median":
                    sub = result_df.drop("prob")
                    est_list = view_est._replicate_median_result_to_param_est(
                        sub, y_arg, alpha, prep.by_col
                    )
                    built = view_est._build_estimate_result_light(
                        est_list,
                        np.diag(sub["var"].to_numpy()),
                        PopParam.MEDIAN,
                        alpha,
                        prep.by_cols,
                        as_factor=False,
                        method=rep_method,
                        quantile_rule=q_rule,
                    )
                    if wc is not None:
                        built.where = wc
                    runs_r.append(built)
                else:
                    per_p_r: list[Estimate] = []
                    for p_val in probs:
                        sub = result_df.filter(pl.col("prob") == p_val)
                        est_list = view_est._replicate_quantile_result_to_param_est(
                            sub, y_arg, alpha, prep.by_col
                        )
                        built = view_est._build_estimate_result_light(
                            est_list,
                            np.diag(sub["var"].to_numpy()),
                            PopParam.QUANTILE,
                            alpha,
                            prep.by_cols,
                            as_factor=False,
                            method=rep_method,
                            quantile_rule=q_rule,
                        )
                        if wc is not None:
                            built.where = wc
                        per_p_r.append(built)
                    runs_r.append(per_p_r[0] if scalar else ResultList(per_p_r))
            return runs_r

        rep_common["domain_mask_col"] = prep.domain_mask_col
        if name == "mean":
            raw_r = rs.replicate_mean_batch(df, ys, **rep_common)
            param = PopParam.MEAN
        elif name == "total" and as_factor:
            raw_r = rs.replicate_factor_total_batch(df, ys, **rep_common)
            param = PopParam.TOTAL
        elif name == "total":
            raw_r = rs.replicate_total_batch(df, ys, **rep_common)
            param = PopParam.TOTAL
        elif name == "ratio":
            raw_r = rs.replicate_ratio_batch(df, ys, xs, **rep_common)
            param = PopParam.RATIO
        else:
            raw_r = rs.replicate_prop_batch(df, ys, **rep_common)
            param = PopParam.PROP

        results_r: list[Estimate] = []
        for result_df, cov_flat in raw_r:
            est_list = view_est._polars_result_to_param_est(
                result_df,
                y_arg,
                param,
                alpha,
                False,
                prep.by_col,
                is_levels,
                x_name=x_arg,
                ci_method=ci_method,
            )
            built = view_est._build_estimate_result_light(
                est_list,
                view_est._cov_from_kernel(result_df, cov_flat),
                param,
                alpha,
                prep.by_cols,
                as_factor=is_levels,
                method=rep_method,
                design_df=df_val,
                cov_filled=cov_flat is not None,
                ci_method=ci_method if name == "prop" else None,
            )
            if wc is not None:
                built.where = wc
            results_r.append(built)
        return results_r

    pop_size = getattr(view._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        view_est._compute_fpc_columns(
            prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col
        )
        if pop_size is not None
        else (prep.df, None, None)
    )
    if is_levels:
        for c in ys:
            df = view_est._coerce_y_for_prop(df, c)
    else:
        df = view_est._ensure_float64(df, all_cols)
    center_arg, findings = view_est._singleton_variance(prep)
    common = dict(
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        **calib_kwargs(view, df),
    )
    design_df_grouped = view_est._design_df_from_prep(prep) if prep.by_col is not None else None

    if name in ("median", "quantile"):
        q_rule = given.get("quantile_rule", QuantileMethod.HIGHER)
        q_rule_str = q_rule.value if hasattr(q_rule, "value") else str(q_rule).lower()
        if name == "median":
            probs, scalar = [0.5], True
        else:
            probs, scalar = view_est._normalize_probs(given.get("p", (0.25, 0.50, 0.75)))
        raw_q = rs.taylor_quantile_batch(df, ys, probs=probs, quantile_method=q_rule_str, **common)
        runs: list[Any] = []
        for result_df, cdf_list in raw_q:
            cdfs = dict(cdf_list)
            if name == "median":
                est_list = view_est._median_result_to_param_est(
                    result_df, y_arg, alpha, prep.by_col, cdfs, q_rule
                )
                built = view_est._build_estimate_result_light(
                    est_list,
                    np.diag(result_df["var"].to_numpy()),
                    PopParam.MEDIAN,
                    alpha,
                    prep.by_cols,
                    as_factor=False,
                    method=None,
                    quantile_rule=q_rule,
                    findings=findings,
                )
                if wc is not None:
                    built.where = wc
                runs.append(built)
            else:
                per_p: list[Estimate] = []
                for p_val in probs:
                    sub = result_df.filter(pl.col("prob") == p_val)
                    est_list = view_est._quantile_result_to_param_est(
                        sub, y_arg, alpha, prep.by_col, cdfs, q_rule
                    )
                    built = view_est._build_estimate_result_light(
                        est_list,
                        np.diag(sub["var"].to_numpy()),
                        PopParam.QUANTILE,
                        alpha,
                        prep.by_cols,
                        as_factor=False,
                        method=None,
                        quantile_rule=q_rule,
                        findings=findings,
                    )
                    if wc is not None:
                        built.where = wc
                    per_p.append(built)
                runs.append(per_p[0] if scalar else ResultList(per_p))
        return runs

    if name == "mean":
        raw = rs.taylor_mean_batch(df, ys, **common)
        param = PopParam.MEAN
    elif name == "total" and as_factor:
        raw = rs.taylor_factor_total_batch(df, ys, **common)
        param = PopParam.TOTAL
    elif name == "total":
        raw = rs.taylor_total_batch(df, ys, **common)
        param = PopParam.TOTAL
    elif name == "ratio":
        raw = rs.taylor_ratio_batch(df, ys, xs, **common)
        param = PopParam.RATIO
    else:
        raw = rs.taylor_prop_batch(df, ys, **common)
        param = PopParam.PROP

    results: list[Estimate] = []
    for result_df, cov_flat in raw:
        est_list = view_est._polars_result_to_param_est(
            result_df,
            y_arg,
            param,
            alpha,
            False,
            prep.by_col,
            is_levels,
            x_name=x_arg,
            ci_method=ci_method,
        )
        est_cov = view_est._cov_from_kernel(result_df, cov_flat)
        design_df = (
            int(result_df["df"][0])
            if prep.by_col is None and result_df.height > 0
            else design_df_grouped
        )
        built = view_est._build_estimate_result_light(
            est_list,
            est_cov,
            param,
            alpha,
            prep.by_cols,
            as_factor=is_levels,
            method=None,
            design_df=design_df,
            cov_filled=cov_flat is not None,
            findings=findings,
            ci_method=ci_method if name == "prop" else None,
        )
        if wc is not None:
            built.where = wc
        results.append(built)
    return results


def _estimate(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    all_rows: bool,
) -> Estimate | ResultList[Estimate]:
    sample = est._sample
    held = Held()
    batched = None if all_rows else _estimate_batched(est, fn, given, used, held)
    runs = (
        batched
        if batched is not None
        else [fn(view.estimation, **given) for view in views(sample, used, held)]
    )
    names = {r.y for r in used}
    for w in held:
        # A proportion at 0 or 1 in one imputation is not one in the combined estimate.
        if w.code != Code.PROP_CI_BOUNDARY or not (all_rows or w.var in names):
            sample.warn(w)

    def combined(members: Sequence[Estimate]) -> Estimate:
        first = members[0]
        under_version((f for m in members for f in m.findings), sample._data_version)
        if all_rows or any(p.y in names or p.x in names for p in first.estimates):
            return _combine(est, members, where=f"Sample.estimation.{fn.__name__}")
        first.metadata = sample._metadata
        return first

    if isinstance(runs[0], ResultList):
        return ResultList(combined(members) for members in zip(*runs, strict=True))
    return combined(runs)


def _row_id(p: ParamEst) -> tuple[Any, ...]:
    return (p.by_level, p.y, p.x, p.p, p.y_level)


def _aligned(
    members: Sequence[Estimate], *, where: str
) -> tuple[list[ParamEst], np.ndarray, np.ndarray, np.ndarray, list[int | None]]:
    """The rows of every imputation, and their estimates, covariances, df and counts."""
    first = members[0]
    rows = {_row_id(p): p for m in members for p in m.estimates}
    ids = list(rows)
    m, k = len(members), len(ids)
    est, cov, df = np.zeros((m, k)), np.zeros((m, k, k)), np.zeros((m, k))
    counts: list[list[int]] = [[] for _ in ids]
    categorical = first.param == PopParam.PROP or first.as_factor
    is_total = first.param == PopParam.TOTAL
    for i, member in enumerate(members):
        at = {_row_id(p): j for j, p in enumerate(member.estimates)}
        domain = {p.by_level: p for p in member.estimates}
        for j, row_id in enumerate(ids):
            level = row_id[0]
            p = member.estimates[at[row_id]] if row_id in at else domain.get(level)
            empty = p is None or (p.n == 0 and any(_n_of(o, level) for o in members))
            # An empty domain has a total, zero, but no mean, share or quantile.
            if (empty and not is_total) or (p and row_id not in at and not categorical):
                raise _absent_domain(first, level, i, where)
            est[i, j] = p.est if p and row_id in at else 0.0
            df[i, j] = 0.0 if p is None else np.nan if p.df is None else p.df
            if p is None:
                counts[j].append(0)
            elif p.n is not None:
                counts[j].append(p.n)
        order = [ids.index(_row_id(p)) for p in member.estimates]
        block = np.array(member.covariance, dtype=float)
        np.fill_diagonal(block, [p.se**2 for p in member.estimates])
        cov[i][np.ix_(order, order)] = block
    n = [min(c) if c else None for c in counts]
    return list(rows.values()), est, cov, df.min(axis=0), n


def _n_of(member: Estimate, level: tuple[Any, ...] | None) -> int:
    return max((p.n or 0 for p in member.estimates if p.by_level == level), default=0)


def _absent_domain(
    first: Estimate, level: tuple[Any, ...] | None, i: int, where: str
) -> EstimationError:
    by = next((p.by for p in first.estimates if p.by), None) or ()
    domain = ", ".join(f"{c}={v}" for c, v in zip(by, level or ())) or "the where= domain"
    return absent_domain(domain, i, where=where)


def _combine(est: Estimation, members: Sequence[Estimate], *, where: str) -> Estimate:
    first = members[0]
    out = copy.copy(first)
    out.variance = f"{first.variance} + MI"
    if first.ci_method == "woodruff":
        out.ci_method = "wald"
    # A finding on an interval of one imputation says nothing of the combined one.
    found = [f for m in members for f in m.findings if f.code != Code.PROP_CI_BOUNDARY]
    out.findings = list(merge_findings((), found))
    if not first.estimates:
        return out

    rows, theta, cov, complete_df, n = _aligned(members, where=where)
    order = row_order(
        rows, param=first.param, as_factor=first.as_factor, orders=first.level_orders
    )
    rows, n = [rows[j] for j in order], [n[j] for j in order]
    complete_df = complete_df[order]
    pooled = pool(theta[:, order], cov[:, order][:, :, order])
    df, fmi = pooled_df(np.diag(pooled.within), np.diag(pooled.between), len(members), complete_df)
    _fill(est, out, rows, pooled.est, pooled.total, df, n)
    out.estimates = [msgspec.structs.replace(p, fmi=float(f)) for p, f in zip(out.estimates, fmi)]
    out._pooled = pooled
    dfs = [m.design_df for m in members if m.design_df is not None]
    out.design_df = min(dfs) if dfs else None
    out.domains = list(
        dict.fromkeys(
            p.by_level[0] if len(p.by_level) == 1 else p.by_level for p in rows if p.by_level
        )
    )
    return out


def _fill(
    est: Estimation,
    out: Estimate,
    rows: Sequence[ParamEst],
    theta: np.ndarray,
    cov: np.ndarray,
    df: np.ndarray,
    n: Sequence[int | None],
) -> None:
    """Give ``out`` these rows, with the variance in ``cov`` and all that follows from it."""
    se = np.sqrt(np.diag(cov))
    lci, uci = _intervals(est, out, theta, se, df, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(theta != 0, se / theta, np.inf)
    out.estimates = [
        msgspec.structs.replace(
            p,
            est=float(theta[j]),
            se=float(se[j]),
            cv=float(cv[j]),
            lci=float(lci[j]),
            uci=float(uci[j]),
            df=None if np.isnan(df[j]) else as_df(df[j]),
            n=n[j],
        )
        for j, p in enumerate(rows)
    ]
    # A quantile's covariance is on the scale of its distribution function, so
    # between rows only the variances combine.
    joint = out._cov_filled and out.param not in (PopParam.QUANTILE, PopParam.MEDIAN)
    out.covariance = cov if joint else np.diag(np.diag(cov))
    if out.param == PopParam.PROP:
        out.findings += est._prop_ci_boundary_findings(out.estimates, cast(str, out.ci_method))


# ── Imputed by svy ─────────────────────────────────────────────────────────


def _reimputed_fused(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    view: Any,
    full: Estimate | ResultList[Estimate],
    replicates: Replicates,
) -> list[np.ndarray] | None:
    """Run all replicate reimputations and point estimates in one parallel Rust call when eligible."""
    name = fn.__name__
    if name not in ("mean", "total", "ratio", "prop", "median", "quantile", "cov", "corr"):
        return None
    if name == "mean" and given.get("as_factor"):
        return None

    reimp = replicates._reimputation
    by_name = {imp.record.y: imp for imp in reimp.imputers}
    imp_names = set(by_name)
    # Chained imputations must run sequentially in dependency order.
    if any(set(imp.record._inputs) & imp_names for imp in reimp.imputers):
        return None

    where_arg = given.get("where")
    if set(extract_where_cols(where_arg)) & imp_names:
        return None

    several = isinstance(full, ResultList)
    members = list(full) if several else [full]
    if not members or any(not m.estimates for m in members):
        return None
    if several and name != "quantile":
        return None

    y_col: str
    x_col: str | None = None
    if name in ("cov", "corr"):
        pairs = list(dict.fromkeys((p.y, p.x) for p in members[0].estimates))
        if len(pairs) != 1 or pairs[0][0] is None or pairs[0][1] is None:
            return None
        y_col, x_col = pairs[0]
    elif name == "ratio":
        yv, xv = given.get("y"), given.get("x")
        if not isinstance(yv, str) or not isinstance(xv, str):
            return None
        y_col, x_col = yv, xv
    else:
        yv = given.get("y")
        if not isinstance(yv, str):
            return None
        y_col = yv

    by_arg = given.get("by")
    by_cols = (
        list(by_arg)
        if isinstance(by_arg, (list, tuple))
        else ([by_arg] if isinstance(by_arg, str) else [])
    )
    redraw = bool(replicates.rep._redraws)
    imp_by_cols = [c for c in by_cols if c in imp_names]
    if len(imp_by_cols) > 1:
        return None
    g_imp = None
    if len(imp_by_cols) == 1:
        if len(by_cols) != 1 or by_cols[0] in (y_col, x_col):
            return None
        cand = by_name[by_cols[0]]
        if not (cand._from_donors and redraw):
            return None
        g_imp = cand

    is_levels = name == "prop" or (name == "total" and bool(given.get("as_factor")))
    y_imp = by_name.get(y_col)
    if is_levels and y_imp is not None and not (y_imp._from_donors and redraw):
        return None

    same_yx = x_col is not None and x_col == y_col
    x_imp = None if same_yx or x_col is None else by_name.get(x_col)

    data = view._data
    n_rows = data.height
    if n_rows == 0:
        return None

    in_domain = (
        np.ones(n_rows, dtype=bool)
        if where_arg is None
        else data.select(est._compile_where_expr(where_arg).fill_null(False).cast(pl.Boolean))
        .to_series()
        .to_numpy()
        .astype(bool, copy=False)
    )

    if not by_cols:
        group_keys: list[tuple[Any, ...] | None] = [None]
        group_base = np.zeros(n_rows, dtype=np.int64)
    else:
        group_keys = list(dict.fromkeys(p.by_level for p in members[0].estimates))
        try:
            key_cols = {
                c: pl.Series(c, [k[i] for k in group_keys], dtype=data.schema[c])  # type: ignore[index]
                for i, c in enumerate(by_cols)
            }
        except Exception:
            return None
        key_df = pl.DataFrame(
            {**key_cols, "__g__": pl.Series("__g__", list(range(len(group_keys))), dtype=pl.Int64)}
        )
        group_base = (
            data.select(by_cols)
            .join(key_df, on=by_cols, how="left")
            .get_column("__g__")
            .fill_null(-1)
            .to_numpy()
            .astype(np.int64, copy=False)
        )
    n_groups = len(group_keys)
    group_pos = {k: i for i, k in enumerate(group_keys)}

    y_f64: np.ndarray | None = None
    y_codes: np.ndarray | None = None
    x_f64: np.ndarray | None = None
    level_vals: list[Any] = []
    probs: list[float] | None = None
    q_method: str | None = None
    full_n: list[float] | None = None

    if is_levels:
        level_vals = list(dict.fromkeys(p.y_level for p in members[0].estimates))
        n_levels = len(level_vals)
        y_ser = data.get_column(y_col)
        try:
            y_key = pl.DataFrame(
                {
                    "__k__": pl.Series("__k__", level_vals, dtype=y_ser.dtype),
                    "__c__": pl.Series("__c__", list(range(n_levels)), dtype=pl.Int64),
                }
            )
        except Exception:
            return None
        y_codes = (
            pl.DataFrame({"__k__": y_ser})
            .join(y_key, on="__k__", how="left")
            .select(
                pl.when(pl.col("__k__").is_null())
                .then(pl.lit(-1, dtype=pl.Int64))
                .otherwise(pl.col("__c__").fill_null(n_levels))
                .alias("__c__")
            )
            .get_column("__c__")
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        kind = "prop" if name == "prop" else "factor_total"
    else:
        if not (data.schema[y_col].is_numeric() or data.schema[y_col] == pl.Boolean):
            return None
        y_f64 = (
            data.get_column(y_col)
            .cast(pl.Float64)
            .fill_null(float("nan"))
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        if x_col is not None and not same_yx:
            if not (data.schema[x_col].is_numeric() or data.schema[x_col] == pl.Boolean):
                return None
            x_f64 = (
                data.get_column(x_col)
                .cast(pl.Float64)
                .fill_null(float("nan"))
                .to_numpy()
                .astype(np.float64, copy=False)
            )
        if name in ("median", "quantile"):
            kind = "quantile"
            q_rule = given.get("quantile_rule", QuantileMethod.HIGHER)
            q_method = q_rule.value if hasattr(q_rule, "value") else str(q_rule).lower()
            probs = [float(m.estimates[0].p) for m in members] if name == "quantile" else [0.5]
        elif name == "cov":
            kind = "cov"
            n_by_g = [0.0] * n_groups
            for p in members[0].estimates:
                n_by_g[group_pos[p.by_level]] = float(p.n or 0)
            full_n = n_by_g
        else:
            kind = name

    rep_w = np.ascontiguousarray(
        reimp._data.select(replicates._columns).cast(pl.Float64).to_numpy().T, dtype=np.float64
    )
    theta_all, lost_y, lost_x, lost_g = rs.reimpute_estimate_rs(
        kind,
        n_groups,
        group_base,
        in_domain,
        rep_w,
        redraw,
        y_f64=y_f64,
        y_codes=y_codes,
        x_f64=x_f64,
        n_levels=len(level_vals),
        probs=probs,
        quantile_method=q_method,
        full_n=full_n,
        y_kernel=y_imp._kernel if y_imp is not None else None,
        y_scope=y_imp._scope.astype(np.int64, copy=False) if y_imp is not None else None,
        x_kernel=x_imp._kernel if x_imp is not None else None,
        x_scope=x_imp._scope.astype(np.int64, copy=False) if x_imp is not None else None,
        g_kernel=g_imp._kernel if g_imp is not None else None,
        g_scope=g_imp._scope.astype(np.int64, copy=False) if g_imp is not None else None,
        same_yx=same_yx,
        same_yg=False,
    )

    replicates._lost = {}
    if y_imp is not None and (c := sum(lost_y)):
        replicates._lost[y_col] = c
    if x_imp is not None and x_col is not None and (c := sum(lost_x)):
        replicates._lost[x_col] = c
    if g_imp is not None and (c := sum(lost_g)):
        replicates._lost[by_cols[0]] = c

    if is_levels:
        level_pos = {lv: i for i, lv in enumerate(level_vals)}
        nl = len(level_vals)
        idx = [group_pos[p.by_level] * nl + level_pos[p.y_level] for p in members[0].estimates]
        return [theta_all[:, idx]]
    if name in ("median", "quantile"):
        np_ = len(probs or [0.5])
        return [
            theta_all[:, [group_pos[p.by_level] * np_ + mi for p in m.estimates]]
            for mi, m in enumerate(members)
        ]
    return [theta_all[:, [group_pos[p.by_level] for p in members[0].estimates]]]


def _reimputed(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    domains: set[str],
    where: str,
) -> Estimate | ResultList[Estimate]:
    """The ordinary replicate estimate, its variance from imputing again in each replicate."""
    sample = est._sample
    if normalize_variance_method(given.get("method", "taylor")) == "taylor":
        return _linearized(est, fn, given, used, domains=domains, where=where)
    held = Held()
    (view,) = views(sample, used, held)
    full = fn(view.estimation, **given)
    names = {r.y for r in used}
    all_rows = bool(names & domains)
    for w in held:
        # The interval it speaks of is replaced below.
        if w.code != Code.PROP_CI_BOUNDARY or not (all_rows or w.var in names):
            sample.warn(w)

    linear = fn.__name__ in ("mean", "total", "ratio") and not given.get("as_factor")
    replicates = Replicates(
        sample,
        view,
        used,
        linear=names - domains if linear else (),
        where=where,
        error=EstimationError,
    )
    several = isinstance(full, ResultList)
    members = list(full) if several else [full]
    fused = _reimputed_fused(est, fn, given, view, full, replicates)
    if fused is not None:
        theta_arrs = fused
    else:
        theta: list[list[np.ndarray]] = [[] for _ in members]
        # A replicate can bring into the domain a row that the full sample leaves out for a missing value.
        given = {**given, "method": "taylor", "drop_nulls": True}
        for run in replicates:
            result = fn(run.estimation, **given)
            for t, m, r in zip(theta, members, result if several else [result], strict=True):
                t.append(_at_rows(m, r))
        theta_arrs = [np.array(t) for t in theta]
    replicates.report(sample)

    def with_imputation(m: Estimate, t: np.ndarray) -> Estimate:
        m.metadata = sample._metadata
        under_version(m.findings, sample._data_version)
        if not (all_rows or any(p.y in names or p.x in names for p in m.estimates)):
            return m
        m.variance = f"{m.variance} + imputation"
        m.findings = [f for f in m.findings if f.code != Code.PROP_CI_BOUNDARY]
        est_ = np.array([p.est for p in m.estimates])
        cov = replicates.covariance(est_, t)
        df = np.array([np.nan if p.df is None else p.df for p in m.estimates])
        _fill(est, m, m.estimates, est_, cov, df, [p.n for p in m.estimates])
        return m

    out = [with_imputation(m, t) for m, t in zip(members, theta_arrs)]
    return ResultList(out) if several else out[0]


def _linearized(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    domains: set[str],
    where: str,
) -> Estimate | ResultList[Estimate]:
    """The ordinary Taylor estimate, its scores with what each row moves in the imputed values."""
    sample = est._sample
    held = Held()
    (view,) = views(sample, used, held)
    run = view.estimation
    run._linearized = Linearized(
        sample, view, used, by=given.get("by"), where=given.get("where"), caller=where
    )
    full = fn(run, **given)
    for w in held:
        sample.warn(w)
    names = {r.y for r in used}
    for m in full if isinstance(full, ResultList) else [full]:
        m.metadata = sample._metadata
        under_version(m.findings, sample._data_version)
        if names & domains or any(p.y in names or p.x in names for p in m.estimates):
            m.variance = f"{m.variance} + imputation"
    return full


def _at_rows(full: Estimate, replicate: Estimate) -> np.ndarray:
    """The replicate's estimates on the rows of ``full``."""
    found = {_row_id(p): p for p in replicate.estimates}
    # A level nobody has in this replicate still has a total and a share, zero.
    levels = {p.by_level for p in replicate.estimates}
    is_total = full.param == PopParam.TOTAL
    is_share = full.param == PopParam.PROP
    out = np.full(len(full.estimates), np.nan)
    for j, p in enumerate(full.estimates):
        r = found.get(_row_id(p))
        if r is None:
            out[j] = 0.0 if is_total or (is_share and p.by_level in levels) else np.nan
        elif full.param == PopParam.COV and p.n and r.n and min(p.n, r.n) > 1:
            # Its n / (n - 1) is the full sample's in every replicate, as in R.
            out[j] = r.est * (1 - 1 / r.n) / (1 - 1 / p.n)
        else:
            out[j] = r.est
    return out


def _intervals(
    est: Estimation,
    result: Estimate,
    theta: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    n: Sequence[int | None],
) -> tuple[np.ndarray, np.ndarray]:
    if result.param == PopParam.PROP:
        method = cast(str, result.ci_method)
        limits = [
            est._compute_prop_ci(p, s, result.alpha, d, k or 0, method)
            for p, s, d, k in zip(theta, se, df, n)
        ]
        lci, uci = np.array(limits).T
        return lci, uci
    t_crit = est._t_crit_arr(result.alpha, df)
    if result.ci_method == "fisher":
        return _fisher_ci(theta, se, t_crit)
    return theta - t_crit * se, theta + t_crit * se
