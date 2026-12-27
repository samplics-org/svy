"""Spatial Fay-Herriot (SAR area effects) on top of the shared area-level assembly."""

import logging

import jax
import numpy as np
import polars as pl

from svy.errors import ModelError, UsageError
from svy_sae._common.benchmark import resolve_benchmark
from svy_sae._common.boundary import (
    RHO_LIMIT,
    USE_ANALYTICAL,
    warn_rho_at_limit,
    warn_sar_near_limits,
    warn_zero_area_variance,
)
from svy_sae._common.options import is_bootstrap
from svy_sae._common.utils import (
    optimization_failed,
    resolve_seed,
    sort_predictions,
    warn_unconverged_refits,
)
from svy_sae.area import _results
from svy_sae.area._scale import (
    _benchmark_points,
    _bootstrap_benchmark,
    _has_second_order_mse,
    _to_original_scale,
)
from svy_sae.kernels.area.spatial import (
    _RHO_GAP,
    fit_sar,
    mse_bootstrap_sar,
    mse_sar,
    mse_sar_at_limits,
    prepare_sar_W,
)
from svy_sae.proximity import PairsProx
from svy_sae.results import BOUNDARY_TOL, SAEResults, SAEStats, VarianceComponent


log = logging.getLogger(__name__)

#: Lower under ML, whose bias correction grows as 1 / (1 - rho).
_RHO_LIMIT = {"REML": RHO_LIMIT, "ML": 0.95}


def check_options(spec, mse_method) -> None:
    if _has_second_order_mse(spec, mse_method):
        raise UsageError(
            title="No analytical MSE for the bias-corrected back-transform with random=SAR(...)",
            detail=(
                "The second-order MSE, Slud-Maiti for the log, is derived for independent "
                "area effects."
            ),
            param="mse",
            got="analytical",
            expected="bootstrap",
            hint=(
                "Pass mse='bootstrap'"
                + (", or LogTransform(backtransform='crude')." if spec.kind == "log" else ".")
            ),
        )


def neighbour_pairs(proximity, data, area) -> pl.DataFrame:
    """area, neighbor, proximity; computed types read their columns from the fitted rows."""
    if isinstance(proximity, PairsProx):
        value = pl.col(proximity.value) if proximity.value else pl.lit(1.0)
        return proximity.neighbors.select(
            pl.col(proximity.area).alias("area"),
            pl.col(proximity.neighbor).alias("neighbor"),
            value.cast(pl.Float64).alias("proximity"),
        )
    return proximity.pairs(data.collect(), area=area)


def neighbour_matrix(pairs, area_ids, area_dtype) -> np.ndarray:
    """Row-standardised W, rows and columns in the order of `area_ids`."""
    cols = ["area", "neighbor"]
    pairs = pairs.with_columns(pl.col(cols).cast(area_dtype, strict=False))
    if pairs.select(pl.col(cols).null_count().sum()).sum_horizontal().item():
        raise UsageError(
            title="Neighbour keys do not match the area column",
            detail=f"Some {cols} values cannot be read as {area_dtype}.",
            param="proximity",
        )
    index = {a: i for i, a in enumerate(area_ids)}
    unknown = sorted({k for c in cols for k in pairs[c].to_list() if k not in index}, key=str)
    if unknown:
        raise UsageError(
            title="Neighbours outside the fitted areas",
            detail=(
                f"{unknown[:10]}{' ...' if len(unknown) > 10 else ''} are not among the areas "
                "with direct estimates. Spatial prediction of out-of-sample areas is not "
                "built yet, so W must cover exactly the fitted areas."
            ),
            param="proximity",
        )
    W = np.zeros((len(area_ids), len(area_ids)))
    i = np.array([index[a] for a in pairs["area"].to_list()], dtype=int)
    j = np.array([index[a] for a in pairs["neighbor"].to_list()], dtype=int)
    W[i, j] = pairs["proximity"].to_numpy()
    isolated = [area_ids[k] for k in np.flatnonzero(W.sum(axis=1) == 0)]
    if isolated:
        raise UsageError(
            title="Areas without neighbours",
            detail=f"{isolated[:10]} have no neighbour in W, so rho says nothing about them.",
            param="proximity",
            hint=(
                "ContiguityProx(islands='nearest') links islands to the closest polygon; "
                "with PairsProx, add a pair for each."
            ),
        )
    return W / W.sum(axis=1, keepdims=True)


def _analytical_mse(X, D, W, sigma_u2, rho, method):
    """The second-order MSE and its name, or a simpler one, with a warning, near the limits."""
    ratio = sigma_u2 / np.median(D)
    if ratio >= BOUNDARY_TOL and abs(rho) <= _RHO_LIMIT[method.upper()]:
        mse, var_rho = mse_sar(X, D, W, sigma_u2, rho, method)
        # rho is within (-1, 1), so no estimate of it can have a variance above 1.
        if 0 < var_rho <= 1 and (mse > 0).all():
            return mse, "Singh-Shukla-Kundu"
    warn_sar_near_limits(ratio, rho)
    return mse_sar_at_limits(X, D, W, sigma_u2, rho), "Kackar-Harville"


def fit(
    sar,
    *,
    data,
    area,
    y,
    area_ids,
    area_dtype,
    n_out_of_sample,
    area_match,
    y_vec,
    D_vec,
    y_orig,
    X_mat,
    names,
    spec,
    benchmark,
    pop_data=None,
    method,
    mse_method,
    B,
    rng,
    tol,
    max_iter,
) -> SAEResults:
    if n_out_of_sample:
        raise UsageError(
            title="No out-of-sample areas with random=SAR(...) yet",
            detail=f"pop_data adds {n_out_of_sample} areas without direct estimates.",
            param="pop_data",
        )
    if (D_vec <= 0).any():
        raise ModelError(
            title="Non-positive sampling variance",
            detail="Spatial Fay-Herriot requires strictly positive sampling variances.",
        )
    pairs = neighbour_pairs(sar.proximity, data, area)
    W = neighbour_matrix(pairs, area_ids, area_dtype)
    prepared_W = prepare_sar_W(W)

    # Scaled for the optimizer as in the independent model; W is scale-free.
    y_scale = float(np.std(y_vec)) or 1.0
    X_scales = np.ones(X_mat.shape[1])
    X_scales[1:] = np.where(X_mat[:, 1:].std(axis=0) > 1e-8, X_mat[:, 1:].std(axis=0), 1.0)
    X_s, y_s, D_s = X_mat / X_scales, y_vec / y_scale, D_vec / y_scale**2

    fit_s = fit_sar(X_s, y_s, D_s, W, method, tol=tol, max_iter=max_iter, prepared_W=prepared_W)
    if not fit_s["converged"]:
        raise optimization_failed()
    sigma_u2, rho = fit_s["sigma_u2"] * y_scale**2, fit_s["rho"]
    T = np.diag(y_scale / X_scales)
    beta = T @ fit_s["beta"]
    beta_cov = T @ fit_s["beta_cov"] @ T
    pred = fit_s["pred"] * y_scale

    none = np.empty(0)
    mse, mse_label = None, mse_method.replace("_", " ").title()
    if not is_bootstrap(mse_method):
        mse, mse_label = _analytical_mse(X_mat, D_vec, W, sigma_u2, rho, method)
        mse_label += ", delta method" if spec is not None else ""
    if spec is not None:
        pred, _, mse, _ = _to_original_scale(
            spec, pred, none, mse, none, fit_s["pred_var"] * y_scale**2, none
        )
    resolved = report = None
    if benchmark is not None:
        resolved = resolve_benchmark(
            benchmark,
            area_ids,
            area_dtype,
            area_col=area,
            data_lf=data,
            pop_data=pop_data,
        )
        pred, _, report = _benchmark_points(resolved, pred, none, area_ids)

    seed = None
    if is_bootstrap(mse_method):
        seed = resolve_seed(rng)
        ratio = sigma_u2 / np.median(D_vec)
        # Refits from a zero variance only move up, so correcting would shrink the MSE further.
        double = mse_method == "double_bootstrap" and ratio >= BOUNDARY_TOL
        mse, n_failed = mse_bootstrap_sar(
            X_s,
            D_s,
            W,
            fit_s,
            B,
            jax.random.PRNGKey(seed),
            method,
            y_scale=y_scale,
            kind=spec.kind if spec is not None else "none",
            bt=spec.backtransform if spec is not None else "naive",
            benchmark=_bootstrap_benchmark(resolved, y_orig),
            tol=tol,
            max_iter=max_iter,
            prepared_W=prepared_W,
            double=double,
        )
        # Transformed or benchmarked, the kernel already reports the original scale.
        if spec is None and resolved is None:
            mse = mse * y_scale**2
        warn_unconverged_refits(n_failed, 2 * B if double else B)
        # Transformed or benchmarked, there is no analytical MSE to point to.
        plain = spec is None and benchmark is None
        at_zero = warn_zero_area_variance(
            ratio,
            "sigma_u^2 over the median sampling variance",
            hint=USE_ANALYTICAL if plain else "Check the covariates and the sampling variances.",
            double=mse_method == "double_bootstrap",
        )
        if not at_zero:  # rho means nothing without area effects
            warn_rho_at_limit(
                rho,
                hint=USE_ANALYTICAL
                if plain
                else "Check the proximity, or compare with random=Independent().",
            )

    # The fit is in (log sigma_u, atanh rho): d sigma_u^2 = 2 sigma_u^2, d rho = 1 - rho^2.
    cov = fit_s["cov_params"]
    components = [
        VarianceComponent(
            name="area",
            kind="variance",
            est=sigma_u2,
            se=float(2 * sigma_u2 * np.sqrt(cov[0, 0])) if cov[0, 0] > 0 else None,
        ),
        VarianceComponent(
            name="rho_spatial",
            kind="correlation",
            est=rho,
            # None at the limit, where the likelihood is not flat in rho.
            se=float((1 - rho**2) * np.sqrt(cov[1, 1]))
            if cov[1, 1] > 0 and abs(rho) < 1 - _RHO_GAP
            else None,
        ),
    ]

    m, k = len(y_vec), len(beta) + 2
    # Rescale the Woodbury ML log-likelihood from y_s = y / y_scale back to y.
    loglik = fit_s["ml_loglik"] - m * np.log(y_scale)

    preds = _results.predictions((a, e, s, True) for a, e, s in zip(area_ids, pred, mse))
    log.info(f"Spatial Fay-Herriot: rho={rho:.3f}, sigma_u^2={sigma_u2:.4g}")
    options = f", {spec.kind} ({spec.backtransform})" if spec is not None else ""
    if benchmark is not None:
        options += f", benchmarked ({benchmark.method})"
    return SAEResults(
        level="Area Level",
        y=y,
        model_type=(
            f"Spatial Fay-Herriot{options}, SAR on {sar.proximity._label()} (MSE: {mse_label})"
        ),
        stats=SAEStats(
            method=method,
            n_obs=m,
            n_areas=m,
            log_likelihood=float(loglik),
            aic=float(-2 * loglik + 2 * k),
            bic=float(-2 * loglik + k * np.log(m)),
            kic=float(-2 * loglik + 3 * k),
        ),
        fixed_effects=_results.fixed_effects(names, beta, np.sqrt(np.diag(beta_cov))),
        variance_components=components,
        prediction=sort_predictions(preds),
        area_match=area_match,
        benchmark=report,
        neighbors=pairs.to_dict(as_series=False),
        _area_dtype=area_dtype,
    )
