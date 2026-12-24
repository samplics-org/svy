from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from jax import hessian, lax
from jax.scipy.optimize import minimize

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels._types import OptimizationResult


#: Gradient norm below which the per-observation loss counts as converged.
_GRAD_ATOL = 1e-3

#: How many times to restart a stalled BFGS before giving up. Converging cases use
#: one pass and stubborn ones two; the rest is headroom.
_MAX_RESTARTS = 5

_MIN_AREAS, _MIN_COVARIATES = 16, 4


def _padded_design_stats(X, area_indices, n_areas):
    """Design-only sufficient statistics (independent of `y`), padded to bucket sizes."""
    X = np.asarray(X, dtype=np.float64)
    area_indices = np.asarray(area_indices)
    p = X.shape[1]
    mb, pb = bucket(n_areas, _MIN_AREAS), bucket(p, _MIN_COVARIATES)
    Xi_sum = np.column_stack(
        [np.bincount(area_indices, weights=X[:, j], minlength=n_areas) for j in range(p)]
    )
    design = dict(
        ni=pad(np.bincount(area_indices, minlength=n_areas).astype(np.float64), (mb,)),
        Xi_sum=pad(Xi_sum, (mb, pb)),
        XtX=pad(X.T @ X, (pb, pb)),
        cmask=np.arange(pb) < p,
    )
    return design, p, pb, mb


def _padded_response_stats(X, y, area_indices, n_areas, mb, pb):
    """Response-only sufficient statistics for a given `y`, padded to `(mb, pb)`."""
    y = np.asarray(y, dtype=np.float64)
    return dict(
        yi_sum=pad(np.bincount(area_indices, weights=y, minlength=n_areas), (mb,)),
        Xty=pad(X.T @ y, (pb,)),
        y_sq_sum=float(np.dot(y, y)),
    )


def _padded_stats(X, y, area_indices, n_areas):
    """Sufficient statistics, padded to bucket sizes, and the covariate mask.

    The likelihood needs only these, so a fit compiles per (areas, covariates)
    bucket whatever the sample size. Padded areas have no units, which drops them
    out of every sum; padded covariates are zero and masked in `_xtvinvx`.
    """
    X = np.asarray(X, dtype=np.float64)
    area_indices = np.asarray(area_indices)
    design, p, pb, mb = _padded_design_stats(X, area_indices, n_areas)
    stats = design | _padded_response_stats(X, y, area_indices, n_areas, mb, pb)
    return stats, p, pb


def _xtvinvx(XtX, Xi_sum, sqrt_wi, sigma_e2, cmask):
    scaled_Xi_sum = Xi_sum * sqrt_wi[:, None]
    XtVinvX = (XtX - scaled_Xi_sum.T @ scaled_Xi_sum) / sigma_e2
    # A unit diagonal on padded covariates keeps the Cholesky defined, their beta 0
    # and the log-determinant unchanged; real ones get no ridge (see below).
    return XtVinvX + jnp.diag(jnp.where(cmask, 0.0, 1.0)), scaled_Xi_sum


def _lmm_core_with_chol(params, ni, yi_sum, Xi_sum, XtX, Xty, y_sq_sum, cmask, method="REML"):
    """-2 log-likelihood, GLS beta, and Cholesky factor of X'V^-1X."""
    log_sigma_e = params[0]
    log_sigma_u = params[1]

    sigma_e2 = jnp.exp(2 * log_sigma_e)
    sigma_u2 = jnp.exp(2 * log_sigma_u)

    lam = sigma_u2 / sigma_e2

    denom = 1.0 + ni * lam
    wi = lam / denom

    term_a = y_sq_sum / sigma_e2
    term_b = jnp.sum(wi * (yi_sum**2)) / sigma_e2
    yPy = term_a - term_b

    XtVinvX, scaled_Xi_sum = _xtvinvx(XtX, Xi_sum, jnp.sqrt(wi), sigma_e2, cmask)

    XtVinvy_a = Xty / sigma_e2
    XtVinvy_b = (scaled_Xi_sum.T @ (yi_sum * jnp.sqrt(wi))) / sigma_e2
    XtVinvy = XtVinvy_a - XtVinvy_b

    # No ridge here: X'V^-1X scales like N / sigma_e^2, so on raw data with a large
    # outcome scale any fixed jitter rivals the matrix itself and shrinks beta.
    L = jnp.linalg.cholesky(XtVinvX)

    beta_hat = jsl.cho_solve((L, True), XtVinvy)

    rss = yPy - (beta_hat @ XtVinvy)

    N = jnp.sum(ni)
    log_det_V = N * jnp.log(sigma_e2) + jnp.sum(jnp.log(denom))

    if method == "ML":
        neg_2_ll = log_det_V + rss

    elif method == "REML":
        log_det_XtVinvX = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
        neg_2_ll = log_det_V + log_det_XtVinvX + rss

    else:
        raise ValueError(f"method must be 'ML' or 'REML', got {method!r}.")

    return neg_2_ll, beta_hat, L


def lmm_core_calc(params, ni, yi_sum, Xi_sum, XtX, Xty, y_sq_sum, cmask, method="REML"):
    """-2 log-likelihood and GLS beta of the BHF model, from sufficient statistics."""
    neg_2_ll, beta_hat, _ = _lmm_core_with_chol(
        params, ni, yi_sum, Xi_sum, XtX, Xty, y_sq_sum, cmask, method=method
    )
    return neg_2_ll, beta_hat


def lmm_loss_reml(params, *stats):
    neg_2_ll, _ = lmm_core_calc(params, *stats, method="REML")
    return neg_2_ll


def lmm_loss_ml(params, *stats):
    neg_2_ll, _ = lmm_core_calc(params, *stats, method="ML")
    return neg_2_ll


# Argument order of lmm_core_calc after `params`.
_STATS = ("ni", "yi_sum", "Xi_sum", "XtX", "Xty", "y_sq_sum", "cmask")


def evaluate_lmm_stats(params, X, y, area_indices, n_areas, method="REML"):
    """-2 log-likelihood, beta and its covariance at fixed variance parameters, on raw data."""
    stats, p, _ = _padded_stats(X, y, area_indices, n_areas)
    neg_2_ll, beta_hat, beta_cov = _evaluate_jit(
        jnp.asarray(params), *(stats[k] for k in _STATS), method=method
    )
    return neg_2_ll, np.asarray(beta_hat)[:p], np.asarray(beta_cov)[:p, :p]


@partial(jax.jit, static_argnames=("method",))
def _evaluate_jit(params, ni, yi_sum, Xi_sum, XtX, Xty, y_sq_sum, cmask, method):
    neg_2_ll, beta_hat, L = _lmm_core_with_chol(
        params, ni, yi_sum, Xi_sum, XtX, Xty, y_sq_sum, cmask, method=method
    )
    beta_cov = jsl.cho_solve((L, True), jnp.eye(L.shape[0]))
    return neg_2_ll, beta_hat, beta_cov


def _fit_from_stats(
    init_params,
    stats,
    n_obs,
    p,
    pb,
    loss_fn,
    tol,
    max_iter,
    method_str,
    compute_hessian=True,
):
    res = _fit_jit(
        jnp.asarray(init_params),
        tuple(stats[k] for k in _STATS),
        float(n_obs),
        tol,
        max_iter,
        loss_fn=loss_fn,
        method_str=method_str,
        compute_hessian=compute_hessian,
    )
    keep = np.r_[np.arange(p), pb, pb + 1]
    return OptimizationResult(
        params=np.asarray(res.params)[keep],
        hessian_inv=np.asarray(res.hessian_inv)[np.ix_(keep, keep)],
        fun=res.fun,
        success=res.success,
        message=res.message,
    )


def _fit_lmm_base(
    init_params,
    X,
    y,
    area_indices,
    n_areas,
    loss_fn,
    tol,
    max_iter,
    method_str,
    compute_hessian=True,
):
    stats, p, pb = _padded_stats(X, y, area_indices, n_areas)
    return _fit_from_stats(
        init_params,
        stats,
        np.shape(y)[0],
        p,
        pb,
        loss_fn,
        tol,
        max_iter,
        method_str,
        compute_hessian=compute_hessian,
    )


# tol and max_iter are traced, so changing them does not recompile.
@partial(jax.jit, static_argnames=("loss_fn", "method_str", "compute_hessian"))
def _fit_jit(init_params, stats, n_obs, tol, max_iter, loss_fn, method_str, compute_hessian):
    # Loss / n keeps BFGS's first (raw-gradient) step O(1), else the line search fails and
    # drives sigma_u to 0. The Hessian below uses the unscaled loss to keep the covariance scale.
    def _scaled_loss(params, *loss_args):
        return loss_fn(params, *loss_args) / n_obs

    # Restart BFGS while the gradient is large: a fresh Hessian approximation clears
    # a line search stalled by poor conditioning between the two variances.
    _grad_fn = jax.grad(_scaled_loss)

    def _grad_norm(x):
        return jnp.linalg.norm(_grad_fn(x, *stats))

    def _run(x):
        r = minimize(
            fun=_scaled_loss,
            x0=x,
            method="BFGS",
            # minimize ignores `tol` for BFGS; gtol is the stopping gradient (max norm).
            options={"maxiter": max_iter, "gtol": tol},
            args=stats,
        )
        return r.x, r.fun, r.success, r.status

    def _stalled(state):
        x, k = state[0], state[1]
        return jnp.logical_and(_grad_norm(x) >= _GRAD_ATOL, k < _MAX_RESTARTS)

    def _restart(state):
        x, fun, success, status = _run(state[0])
        return x, state[1] + 1, fun, success, status

    x0, fun0, success0, status0 = _run(init_params)
    final_logs, _, fun, success, status = lax.while_loop(
        _stalled, _restart, (x0, 1, fun0, success0, status0)
    )

    _, beta_hat = lmm_core_calc(final_logs, *stats, method=method_str)

    # See the note in kernels/area/fit.py: a BFGS line-search failure is not
    # by itself evidence of a bad fit, so the gradient at the solution is the test.
    _converged = _grad_norm(final_logs) < _GRAD_ATOL

    # Skippable: the Box-Cox lambda search needs only the likelihood value.
    if compute_hessian:
        hess_func = hessian(loss_fn)
        hess_val = hess_func(final_logs, *stats)
        # loss_fn is -2logL, so the covariance is 2 * inv(H); inv returns NaN rather
        # than raising when H is singular.
        cov_variance = 2.0 * jnp.linalg.inv(hess_val)
        cov_variance = jnp.where(
            jnp.all(jnp.isfinite(cov_variance)),
            cov_variance,
            # A singular Hessian means the variance components are not identified
            # here; fall back to a near-zero covariance rather than failing the
            # whole fit.
            jnp.eye(2) * 1e-6,
        )
    else:
        cov_variance = jnp.eye(2) * 1e-6

    final_params = jnp.concatenate([beta_hat, final_logs])

    p = len(beta_hat)
    full_hessian_inv = jnp.zeros((p + 2, p + 2))
    full_hessian_inv = full_hessian_inv.at[p:, p:].set(cov_variance)

    return OptimizationResult(
        params=final_params,
        hessian_inv=full_hessian_inv,
        fun=fun * n_obs,  # report on the unscaled -2logL scale
        success=jnp.logical_or(success, _converged),
        message=status,
    )


def fit_lmm_reml(
    init_params, X, y, area_indices, n_areas, tol=1e-5, max_iter=100, compute_hessian=True
):
    return _fit_lmm_base(
        init_params,
        X,
        y,
        area_indices,
        n_areas,
        lmm_loss_reml,
        tol,
        max_iter,
        "REML",
        compute_hessian=compute_hessian,
    )


def fit_lmm_ml(
    init_params, X, y, area_indices, n_areas, tol=1e-5, max_iter=100, compute_hessian=True
):
    return _fit_lmm_base(
        init_params,
        X,
        y,
        area_indices,
        n_areas,
        lmm_loss_ml,
        tol,
        max_iter,
        "ML",
        compute_hessian=compute_hessian,
    )
