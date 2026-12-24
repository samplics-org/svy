"""Fay-Herriot refits without one area at a time, re-estimating sigma_u^2."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import polars as pl

from polars.exceptions import ColumnNotFoundError

from svy.errors import ModelError, UsageError
from svy_sae._common import options
from svy_sae._common.utils import (
    check_control_params,
    check_identified,
    optimization_failed,
    resolve_model_features,
)
from svy_sae.area._data import _assemble_frames, _raw_columns
from svy_sae.area._diagnostics import _cooks_distance
from svy_sae.area._scale import _to_model_scale, _to_original_scale
from svy_sae.kernels.area.fit import fit_fay_herriot_ml, fit_fay_herriot_reml
from svy_sae.kernels.area.mse import estimate_mse_prasad_rao
from svy_sae.specs import resolve_fh_transform


def influence(
    df_lazy,
    *,
    y,
    x,
    area,
    variance,
    pop_data,
    transformation,
    method,
    areas,
    drop_nulls,
    tol,
    max_iter,
) -> pl.DataFrame:
    method = options.normalize(method, options.METHOD, "method")
    check_control_params(tol=tol, max_iter=max_iter)
    area_col = area.name if hasattr(area, "name") else str(area)
    spec = resolve_fh_transform(transformation)
    eff_cols = [spec.eff_size] if getattr(spec, "eff_size", None) else []
    raw_cols = _raw_columns(x)
    try:
        df_in, _, _ = _assemble_frames(
            df_lazy, pop_data, [area_col], [y, variance] + eff_cols, raw_cols, drop_nulls
        )
    except ColumnNotFoundError as e:
        raise ModelError(title="Missing columns", detail=str(e), code="MISSING_COLUMN")
    exprs, names = resolve_model_features(x, df_in.select(raw_cols).lazy())
    frame = df_in.select(area_col, y, variance, *eff_cols, *exprs)
    if drop_nulls:
        frame = frame.drop_nulls()
    elif frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ModelError(
            title="Nulls in the model columns",
            detail="Some areas have a null outcome, variance or covariate.",
            hint="Fill them, or pass drop_nulls=True to leave those areas out.",
        )

    area_ids = frame[area_col].to_list()
    y_t = frame[y].to_numpy().astype(float, copy=False)
    D_t = frame[variance].to_numpy().astype(float, copy=False)
    if not (np.isfinite(y_t).all() and np.isfinite(D_t).all()):
        raise ModelError(
            title="Non-finite outcome or variance",
            detail=f"{y!r} and {variance!r} must be finite for every sampled area.",
        )
    if (D_t < 0).any():
        raise ModelError(
            title="Negative sampling variance",
            detail=f"{variance!r} must be non-negative for every sampled area.",
        )
    if spec is not None:
        eff = frame[eff_cols[0]].to_numpy() if eff_cols else None
        y_t, D_t = _to_model_scale(spec, y_t, D_t, eff, area_ids)
    X = np.column_stack([np.ones(frame.height), *(frame[c].to_numpy() for c in names)])
    if not np.isfinite(X).all():
        raise ModelError(title="Non-finite covariates", detail="Covariates must be finite.")
    terms = ["Intercept"] + names
    check_identified(X, terms)
    m, p = X.shape

    beta, sigma_u2 = _fit(X, y_t, D_t, method, tol, max_iter)
    cov = _beta_cov(X, D_t, sigma_u2)
    se = np.sqrt(np.diag(cov))
    pred = _points(spec, X, y_t, D_t, beta, sigma_u2, cov, method)
    cooks = _cooks_distance(X, y_t, D_t, beta, sigma_u2)
    chosen = _chosen(areas, area_ids, cooks)

    schema = {
        "area": frame.schema[area_col],
        "cooks_d": pl.Float64,
        "cooks_d_refit": pl.Float64,
        "sigma_u2_change": pl.Float64,
        **{f"dfbetas_{t}": pl.Float64 for t in terms},
        "max_pred_change": pl.Float64,
        "max_pred_change_area": frame.schema[area_col],
    }
    rows = []
    for i in chosen:
        row = dict.fromkeys(schema)
        row["area"] = area_ids[i]
        row["cooks_d"] = float(cooks[i]) if np.isfinite(cooks[i]) else None
        keep = np.arange(m) != i
        if _identified(X[keep], terms):
            beta_i, sigma_u2_i = _fit(X[keep], y_t[keep], D_t[keep], method, tol, max_iter)
            cov_i = _beta_cov(X[keep], D_t[keep], sigma_u2_i)
            pred_i = _points(
                spec, X[keep], y_t[keep], D_t[keep], beta_i, sigma_u2_i, cov_i, method
            )
            change = pred_i - pred[keep]
            j = int(np.argmax(np.abs(change)))
            delta = beta_i - beta
            row["cooks_d_refit"] = float(delta @ np.linalg.solve(cov, delta) / p)
            row["sigma_u2_change"] = sigma_u2_i - sigma_u2
            row.update({f"dfbetas_{t}": float(d / s) for t, d, s in zip(terms, delta, se)})
            row["max_pred_change"] = float(change[j])
            row["max_pred_change_area"] = [a for a, k in zip(area_ids, keep) if k][j]
        rows.append(row)
    return pl.DataFrame(rows, schema=schema, orient="row").sort(
        "cooks_d", descending=True, nulls_last=True
    )


def _chosen(areas, area_ids: list, cooks: np.ndarray) -> list[int]:
    m = len(area_ids)
    if areas is None:
        # The areas findings() flags as SAE_INFLUENTIAL_AREAS.
        return [i for i in range(m) if cooks[i] > 4 / m]
    wanted = [areas] if isinstance(areas, (str, int)) else list(areas)
    index = {a: i for i, a in enumerate(area_ids)}
    unknown = [a for a in wanted if a not in index]
    if unknown:
        raise UsageError(
            title="Areas not in the fit",
            detail=f"{unknown} are not among the fitted areas.",
            param="areas",
        )
    return [index[a] for a in dict.fromkeys(wanted)]


def _identified(X: np.ndarray, terms: list[str]) -> bool:
    # Deleting the only area with a category leaves its coefficient without data.
    if X.shape[0] <= X.shape[1]:
        return False
    try:
        check_identified(X, terms)
    except ModelError:
        return False
    return True


def _fit(X, y, D, method, tol, max_iter) -> tuple[np.ndarray, float]:
    """beta and sigma_u^2, scaled for the optimizer as in fh."""
    y_scale = float(np.std(y)) or 1.0
    X_scales = np.ones(X.shape[1])
    X_scales[1:] = np.where(X[:, 1:].std(axis=0) > 1e-8, X[:, 1:].std(axis=0), 1.0)
    fit = fit_fay_herriot_reml if method == "REML" else fit_fay_herriot_ml
    opt = fit(
        jnp.zeros(X.shape[1] + 1),
        jnp.array(X / X_scales),
        jnp.array(y / y_scale),
        jnp.array(D / y_scale**2),
        tol=tol,
        max_iter=max_iter,
    )
    if not opt.success:
        raise optimization_failed()
    beta = np.asarray(opt.params[:-1]) / X_scales * y_scale
    return beta, (float(np.exp(opt.params[-1])) * y_scale) ** 2


def _beta_cov(X, D, sigma_u2) -> np.ndarray:
    return np.linalg.inv((X.T / (sigma_u2 + D)) @ X)


def _points(spec, X, y, D, beta, sigma_u2, cov, method) -> np.ndarray:
    """EBLUPs on the original scale, before any benchmarking."""
    gamma = sigma_u2 / (sigma_u2 + D)
    est = gamma * y + (1 - gamma) * (X @ beta)
    if spec is None:
        return est
    # The crude back-transform adds half the analytical MSE to the estimate.
    mse = None
    if spec.backtransform == "crude":
        mse = estimate_mse_prasad_rao(X, y, D, beta, sigma_u2, cov, method)[1]
    empty = np.empty(0)
    point, *_ = _to_original_scale(spec, est, empty, mse, empty, gamma * D, empty)
    return point
