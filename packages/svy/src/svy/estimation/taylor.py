# src/svy/estimation/taylor.py
"""
Taylor linearization estimation functions.

Each function takes an Estimation instance as its first argument.
Helper methods are called on the Estimation instance (est._*).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, Sequence

import numpy as np
import polars as pl
import svy_rs as rs

from svy.core.data_prep import calib_kwargs
from svy.core.enumerations import PopParam, QuantileMethod
from svy.estimation._linearized import with_imputation
from svy.estimation.estimate import Estimate


if TYPE_CHECKING:
    from svy.core.data_prep import PreparedData
    from svy.estimation.base import Estimation


def _outcome_frames(
    result_df: pl.DataFrame, ys: Sequence[str]
) -> Iterator[tuple[str, pl.DataFrame]]:
    """Partition once, retaining the requested order and any repeated outcomes."""
    groups = result_df.partition_by("y", include_key=False, as_dict=True)
    empty = result_df.clear()
    for y in ys:
        yield y, groups.get((y,), empty)


def taylor_mean(
    est: Estimation,
    prep: PreparedData,
    y: str,
    *,
    param: PopParam = PopParam.MEAN,
    deff_ref: str | None = None,
    as_factor: bool = False,
    alpha: float = 0.05,
) -> Estimate:
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )

    center_arg, findings = est._singleton_variance(prep)
    fn = rs.taylor_prop if as_factor else rs.taylor_mean

    result_df, cov_flat = fn(
        df,
        value_col=y,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
        **calib_kwargs(est._sample, df),
    )

    result_df, cov_flat = est._apply_scale_adjustment(result_df, cov_flat, prep=prep)
    result_df, cov_flat = with_imputation(
        est, result_df, cov_flat, prep, df, fpc_col, fpc_ssu_col, center_arg, param, y
    )

    est_list = est._polars_result_to_param_est(
        result_df, y, param, alpha, deff_ref is not None, prep.by_col, as_factor
    )
    est_cov = est._cov_from_kernel(result_df, cov_flat)
    design_df = int(result_df["df"][0]) if prep.by_col is None else est._design_df_from_prep(prep)
    return est._build_estimate_result_light(
        est_list,
        est_cov,
        param,
        alpha,
        prep.by_cols,
        as_factor,
        method=None,
        deff_ref=deff_ref,
        design_df=design_df,
        cov_filled=cov_flat is not None,
        findings=findings,
    )


def taylor_mean_multi(
    est: Estimation,
    prep: PreparedData,
    ys: list[str],
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
    param: PopParam = PopParam.MEAN,
) -> list[Estimate]:
    """Ungrouped Taylor means for many variables, sharing one design build.

    Calls the batched Rust kernel once (design indexed a single time, variables
    fanned out in parallel), then slices the N-row result into one ``Estimate``
    per variable — each identical to the corresponding single-variable
    ``taylor_mean`` call. Returned in ``ys`` order.
    """
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    # Every response column must be Float64 for the Rust kernel; prepare_data
    # only casts the primary y, so cast the rest here.
    df = est._ensure_float64(df, ys)
    center_arg, findings = est._singleton_variance(prep)

    result_df = rs.taylor_mean_multi(
        df,
        value_cols=ys,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
    )

    results: list[Estimate] = []
    for y, sub in _outcome_frames(result_df, ys):
        est_list = est._polars_result_to_param_est(
            sub, y, param, alpha, deff_ref is not None, None, False
        )
        est_cov = np.diag(sub["var"].to_numpy())
        results.append(
            est._build_estimate_result_light(
                est_list,
                est_cov,
                param,
                alpha,
                [],
                as_factor=False,
                method=None,
                deff_ref=deff_ref,
                findings=findings,
            )
        )
    return results


def taylor_total(
    est: Estimation,
    prep: PreparedData,
    y: str,
    *,
    deff_ref: str | None = None,
    as_factor: bool = False,
    alpha: float = 0.05,
) -> Estimate:
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    center_arg, findings = est._singleton_variance(prep)

    fn = rs.taylor_factor_total if as_factor else rs.taylor_total
    result_df, cov_flat = fn(
        df,
        value_col=y,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
        **calib_kwargs(est._sample, df),
    )

    result_df, cov_flat = est._apply_scale_adjustment(result_df, cov_flat, prep=prep)
    result_df, cov_flat = with_imputation(
        est, result_df, cov_flat, prep, df, fpc_col, fpc_ssu_col, center_arg, PopParam.TOTAL, y
    )

    est_list = est._polars_result_to_param_est(
        result_df, y, PopParam.TOTAL, alpha, deff_ref is not None, prep.by_col, as_factor
    )
    est_cov = est._cov_from_kernel(result_df, cov_flat)
    design_df = int(result_df["df"][0]) if prep.by_col is None else est._design_df_from_prep(prep)
    return est._build_estimate_result_light(
        est_list,
        est_cov,
        PopParam.TOTAL,
        alpha,
        prep.by_cols,
        as_factor=as_factor,
        method=None,
        deff_ref=deff_ref,
        design_df=design_df,
        cov_filled=cov_flat is not None,
        findings=findings,
    )


def taylor_total_multi(
    est: Estimation,
    prep: PreparedData,
    ys: list[str],
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
) -> list[Estimate]:
    """Ungrouped Taylor totals for many variables, sharing one design build.

    See :func:`taylor_mean_multi`. One ``Estimate`` per variable, in ``ys``
    order, each identical to the corresponding single-variable ``taylor_total``.
    """
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    df = est._ensure_float64(df, ys)
    center_arg, findings = est._singleton_variance(prep)

    result_df = rs.taylor_total_multi(
        df,
        value_cols=ys,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
    )

    results: list[Estimate] = []
    for y, sub in _outcome_frames(result_df, ys):
        est_list = est._polars_result_to_param_est(
            sub, y, PopParam.TOTAL, alpha, deff_ref is not None, None, as_factor=False
        )
        est_cov = np.diag(sub["var"].to_numpy())
        results.append(
            est._build_estimate_result_light(
                est_list,
                est_cov,
                PopParam.TOTAL,
                alpha,
                [],
                as_factor=False,
                method=None,
                deff_ref=deff_ref,
                findings=findings,
            )
        )
    return results


def taylor_ratio(
    est: Estimation,
    prep: PreparedData,
    y: str,
    x: str,
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
) -> Estimate:
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    center_arg, findings = est._singleton_variance(prep)

    result_df, cov_flat = rs.taylor_ratio(
        df,
        numerator_col=y,
        denominator_col=x,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
        **calib_kwargs(est._sample, df),
    )

    result_df, cov_flat = est._apply_scale_adjustment(result_df, cov_flat, prep=prep)
    result_df, cov_flat = with_imputation(
        est, result_df, cov_flat, prep, df, fpc_col, fpc_ssu_col, center_arg, PopParam.RATIO, y, x
    )

    est_list = est._polars_result_to_param_est(
        result_df,
        y,
        PopParam.RATIO,
        alpha,
        deff_ref is not None,
        prep.by_col,
        as_factor=False,
        x_name=x,
    )
    est_cov = est._cov_from_kernel(result_df, cov_flat)
    design_df = int(result_df["df"][0]) if prep.by_col is None else est._design_df_from_prep(prep)
    return est._build_estimate_result_light(
        est_list,
        est_cov,
        PopParam.RATIO,
        alpha,
        prep.by_cols,
        as_factor=False,
        method=None,
        deff_ref=deff_ref,
        design_df=design_df,
        cov_filled=cov_flat is not None,
        findings=findings,
    )


def taylor_prop(
    est: Estimation,
    prep: PreparedData,
    y: str,
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
    ci_method: str = "logit",
) -> Estimate:
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    center_arg, findings = est._singleton_variance(prep)

    df = est._coerce_y_for_prop(df, y)
    result_df, cov_flat = rs.taylor_prop(
        df,
        value_col=y,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
        **calib_kwargs(est._sample, df),
    )

    result_df, cov_flat = est._apply_scale_adjustment(result_df, cov_flat, prep=prep)
    result_df, cov_flat = with_imputation(
        est, result_df, cov_flat, prep, df, fpc_col, fpc_ssu_col, center_arg, PopParam.PROP, y
    )

    est_list = est._polars_result_to_param_est(
        result_df,
        y,
        PopParam.PROP,
        alpha,
        deff_ref is not None,
        prep.by_col,
        as_factor=True,
        ci_method=ci_method,
    )
    est_cov = est._cov_from_kernel(result_df, cov_flat)
    design_df = int(result_df["df"][0]) if prep.by_col is None else est._design_df_from_prep(prep)
    return est._build_estimate_result_light(
        est_list,
        est_cov,
        PopParam.PROP,
        alpha,
        prep.by_cols,
        as_factor=True,
        method=None,
        deff_ref=deff_ref,
        design_df=design_df,
        cov_filled=cov_flat is not None,
        findings=findings,
        ci_method=ci_method,
    )


def taylor_median(
    est: Estimation,
    prep: PreparedData,
    y: str,
    *,
    quantile_rule: QuantileMethod = QuantileMethod.HIGHER,
    alpha: float = 0.05,
) -> Estimate:
    if prep.df[y].null_count() > 0:
        raise ValueError(f"Missing values found in '{y}'. Use drop_nulls=True to ignore.")

    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    center_arg, findings = est._singleton_variance(prep)
    quantile_rule_str = (
        quantile_rule.value if hasattr(quantile_rule, "value") else str(quantile_rule).lower()
    )

    result_df, cdf_list = rs.taylor_median(
        df,
        value_col=y,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        quantile_method=quantile_rule_str,
        **calib_kwargs(est._sample, df),
        return_cdf=True,
    )
    result_df, _ = est._apply_scale_adjustment(result_df, prep=prep)
    result_df, _ = with_imputation(
        est, result_df, None, prep, df, fpc_col, fpc_ssu_col, center_arg, PopParam.MEDIAN, y
    )

    est_list = est._median_result_to_param_est(
        result_df, y, alpha, prep.by_col, dict(cdf_list), quantile_rule
    )
    est_cov = np.diag(result_df["var"].to_numpy())
    return est._build_estimate_result_light(
        est_list,
        est_cov,
        PopParam.MEDIAN,
        alpha,
        prep.by_cols,
        as_factor=False,
        method=None,
        quantile_rule=quantile_rule,
        findings=findings,
    )


def taylor_ratio_multi(
    est: Estimation,
    prep: PreparedData,
    ys: list[str],
    xs: list[str],
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
) -> list[Estimate]:
    """Ungrouped Taylor ratios for paired (numerator, denominator) columns,
    sharing one design build. See :func:`taylor_mean_multi`."""
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    df = est._ensure_float64(df, list(dict.fromkeys([*ys, *xs])))
    center_arg, findings = est._singleton_variance(prep)

    result_df = rs.taylor_ratio_multi(
        df,
        numerator_cols=ys,
        denominator_cols=xs,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
    )

    results: list[Estimate] = []
    for i, (y, x) in enumerate(zip(ys, xs)):
        sub = result_df.slice(i, 1)
        est_list = est._polars_result_to_param_est(
            sub, y, PopParam.RATIO, alpha, deff_ref is not None, None, as_factor=False, x_name=x
        )
        est_cov = np.diag(sub["var"].to_numpy())
        results.append(
            est._build_estimate_result_light(
                est_list,
                est_cov,
                PopParam.RATIO,
                alpha,
                [],
                as_factor=False,
                method=None,
                deff_ref=deff_ref,
                findings=findings,
            )
        )
    return results


def taylor_prop_multi(
    est: Estimation,
    prep: PreparedData,
    ys: list[str],
    *,
    deff_ref: str | None = None,
    alpha: float = 0.05,
    ci_method: str = "logit",
) -> list[Estimate]:
    """Ungrouped Taylor proportions for many category columns, sharing one design
    build. Each variable yields a multi-row (per-level) ``Estimate``."""
    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    for y in ys:
        df = est._coerce_y_for_prop(df, y)
    center_arg, findings = est._singleton_variance(prep)

    result_df = rs.taylor_prop_multi(
        df,
        value_cols=ys,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        deff_ref=deff_ref,
    )

    results: list[Estimate] = []
    for y, sub in _outcome_frames(result_df, ys):
        est_list = est._polars_result_to_param_est(
            sub,
            y,
            PopParam.PROP,
            alpha,
            deff_ref is not None,
            None,
            as_factor=True,
            ci_method=ci_method,
        )
        est_cov = np.diag(sub["var"].to_numpy())
        results.append(
            est._build_estimate_result_light(
                est_list,
                est_cov,
                PopParam.PROP,
                alpha,
                [],
                as_factor=True,
                method=None,
                deff_ref=deff_ref,
                findings=findings,
                ci_method=ci_method,
            )
        )
    return results


def taylor_median_multi(
    est: Estimation,
    prep: PreparedData,
    ys: list[str],
    *,
    quantile_rule: QuantileMethod = QuantileMethod.HIGHER,
    alpha: float = 0.05,
) -> list[Estimate]:
    """Ungrouped Taylor medians for many variables, run in parallel. See
    :func:`taylor_median` (median amortises no design; the win is parallelism)."""
    for y in ys:
        if prep.df[y].null_count() > 0:
            raise ValueError(f"Missing values found in '{y}'. Use drop_nulls=True to ignore.")

    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    df = est._ensure_float64(df, ys)
    center_arg, findings = est._singleton_variance(prep)
    quantile_rule_str = (
        quantile_rule.value if hasattr(quantile_rule, "value") else str(quantile_rule).lower()
    )

    result_df, cdf_list = rs.taylor_median_multi(
        df,
        value_cols=ys,
        weight_col=prep.weight_col,
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        quantile_method=quantile_rule_str,
        **calib_kwargs(est._sample, df),
        return_cdf=True,
    )
    result_df, _ = est._apply_scale_adjustment(result_df, prep=prep)

    results: list[Estimate] = []
    for i, y in enumerate(ys):
        sub = result_df.slice(i, 1)
        est_list = est._median_result_to_param_est(
            sub, y, alpha, None, {None: cdf_list[i][1]}, quantile_rule
        )
        est_cov = np.diag(sub["var"].to_numpy())
        results.append(
            est._build_estimate_result_light(
                est_list,
                est_cov,
                PopParam.MEDIAN,
                alpha,
                [],
                as_factor=False,
                method=None,
                quantile_rule=quantile_rule,
                findings=findings,
            )
        )
    return results


def taylor_quantile(
    est: Estimation,
    prep: PreparedData,
    y: str,
    probs: Sequence[float],
    *,
    quantile_rule: QuantileMethod = QuantileMethod.HIGHER,
    alpha: float = 0.05,
) -> list[Estimate]:
    """Woodruff quantiles for one variable, one ``Estimate`` per probability.

    A single Rust call covers every probability — the sort behind the weighted
    CDF and the design indexing are shared — and the result frame is then sliced
    by probability so each one gets its own ``Estimate``.
    """
    if prep.df[y].null_count() > 0:
        raise ValueError(f"Missing values found in '{y}'. Use drop_nulls=True to ignore.")

    pop_size = getattr(est._sample._design, "pop_size", None)
    df, fpc_col, fpc_ssu_col = (
        est._compute_fpc_columns(prep.df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)
        if pop_size is not None
        else (prep.df, None, None)
    )
    center_arg, findings = est._singleton_variance(prep)
    quantile_rule_str = (
        quantile_rule.value if hasattr(quantile_rule, "value") else str(quantile_rule).lower()
    )

    result_df, cdf_list = rs.taylor_quantile(
        df,
        value_col=y,
        weight_col=prep.weight_col,
        probs=list(probs),
        strata_col=prep.strata_col,
        psu_col=prep.psu_col,
        ssu_col=prep.ssu_col,
        fpc_col=fpc_col,
        fpc_ssu_col=fpc_ssu_col,
        by_col=prep.by_col,
        singleton_method=center_arg,
        domain_rows_col=prep.domain_col,
        quantile_method=quantile_rule_str,
        **calib_kwargs(est._sample, df),
        return_cdf=True,
    )
    result_df, _ = est._apply_scale_adjustment(result_df, prep=prep)
    result_df, _ = with_imputation(
        est, result_df, None, prep, df, fpc_col, fpc_ssu_col, center_arg, PopParam.QUANTILE, y
    )
    cdfs = dict(cdf_list)

    results: list[Estimate] = []
    for p in probs:
        sub = result_df.filter(pl.col("prob") == p)
        est_list = est._quantile_result_to_param_est(
            sub, y, alpha, prep.by_col, cdfs, quantile_rule
        )
        results.append(
            est._build_estimate_result_light(
                est_list,
                np.diag(sub["var"].to_numpy()),
                PopParam.QUANTILE,
                alpha,
                prep.by_cols,
                as_factor=False,
                method=None,
                quantile_rule=quantile_rule,
                findings=findings,
            )
        )
    return results
