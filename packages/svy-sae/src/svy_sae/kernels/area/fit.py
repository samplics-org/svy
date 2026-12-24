"""ML and REML Fay-Herriot fits on padded shapes, compiled once per bucket."""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from jax import grad, hessian, lax
from jax.scipy.optimize import minimize

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels._types import OptimizationResult


#: Per-area gradient norm below which a fit counts as converged; optima sit near 1e-6.
_GRAD_ATOL = 1e-3

_MAX_RESTARTS = 5

_MIN_AREAS, _MIN_COVARIATES = 16, 4


def _reml_loss(log_sigma_vec, X, y, D, w, cmask):
    """Negative REML log-likelihood; padded rows carry weight 0."""
    log_sigma = log_sigma_vec[0]
    sigma_u_sq = jnp.exp(2 * jnp.clip(log_sigma, -10, 10))

    N, p = jnp.sum(w), jnp.sum(cmask)
    V_diag = sigma_u_sq + D
    V_inv_diag = w / jnp.maximum(V_diag, 1e-10)

    X_weighted = X.T * V_inv_diag
    Xt_Vinv_X = X_weighted @ X
    Xt_Vinv_y = X_weighted @ y

    Xt_Vinv_X_stable = _stabilise(Xt_Vinv_X, cmask)
    L = jnp.linalg.cholesky(Xt_Vinv_X_stable)
    beta_hat = jsl.cho_solve((L, True), Xt_Vinv_y)

    residuals = y - X @ beta_hat

    log_det_V = jnp.sum(w * jnp.log(jnp.maximum(V_diag, 1e-10)))
    log_det_XtVinvX = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    rss_weighted = jnp.sum(residuals**2 * V_inv_diag)
    constant_term = (N - p) * jnp.log(2 * jnp.pi)

    deviance = constant_term + log_det_V + log_det_XtVinvX + rss_weighted
    return 0.5 * deviance


def _ml_loss(log_sigma_vec, X, y, D, w, cmask):
    """Negative ML log-likelihood; padded rows carry weight 0."""
    log_sigma = log_sigma_vec[0]
    sigma_u_sq = jnp.exp(2 * jnp.clip(log_sigma, -10, 10))

    N = jnp.sum(w)
    V_diag = sigma_u_sq + D
    V_inv_diag = w / jnp.maximum(V_diag, 1e-10)

    X_weighted = X.T * V_inv_diag
    Xt_Vinv_X = X_weighted @ X
    Xt_Vinv_y = X_weighted @ y

    Xt_Vinv_X_stable = _stabilise(Xt_Vinv_X, cmask)
    beta_hat = jnp.linalg.solve(Xt_Vinv_X_stable, Xt_Vinv_y)

    residuals = y - X @ beta_hat

    log_det_V = jnp.sum(w * jnp.log(jnp.maximum(V_diag, 1e-10)))
    rss_weighted = jnp.sum(residuals**2 * V_inv_diag)
    constant_term = N * jnp.log(2 * jnp.pi)

    deviance = constant_term + log_det_V + rss_weighted
    return 0.5 * deviance


def _stabilise(Xt_Vinv_X, cmask):
    # Jitter on real columns; padded ones get a unit diagonal, so beta is 0 there and log det unchanged.
    return Xt_Vinv_X + jnp.diag(jnp.where(cmask, 1e-8, 1.0))


def fit_fay_herriot_reml(init_params, X, y, D, tol=1e-5, max_iter=100):
    """Fit the Fay-Herriot model by REML."""
    return _fit_padded(
        init_params,
        X,
        y,
        D,
        loss_fn=_reml_loss,
        tol=tol,
        max_iter=max_iter,
    )


def fit_fay_herriot_ml(init_params, X, y, D, tol=1e-5, max_iter=100):
    """Fit the Fay-Herriot model by ML."""
    return _fit_padded(
        init_params,
        X,
        y,
        D,
        loss_fn=_ml_loss,
        tol=tol,
        max_iter=max_iter,
    )


def _fit_padded(init_params, X, y, D, loss_fn, tol, max_iter):
    m, p = np.shape(X)
    mb, pb = bucket(m, _MIN_AREAS), bucket(p, _MIN_COVARIATES)
    res = _fit_jit(
        np.asarray(init_params)[-1],
        pad(X, (mb, pb)),
        pad(y, (mb,)),
        pad(D, (mb,), fill=1.0),
        pad(np.ones(m), (mb,)),
        np.arange(pb) < p,
        loss_fn,
        tol,
        max_iter,
    )
    keep = np.r_[np.arange(p), pb]
    return OptimizationResult(
        params=np.asarray(res.params)[keep],
        hessian_inv=np.asarray(res.hessian_inv)[np.ix_(keep, keep)],
        fun=res.fun,
        success=res.success,
        message=res.message,
    )


def _fit_fay_herriot_base(init_log_sigma, X, y, D, w, cmask, loss_fn, tol, max_iter):
    # The per-area loss keeps BFGS's first step bounded; the Hessian below uses the unscaled loss.
    n_areas = jnp.sum(w)

    def _scaled_loss(log_sigma_vec, *loss_args):
        return loss_fn(log_sigma_vec, *loss_args) / n_areas

    # Restarts run in lax.while_loop so the fit stays traceable under jit and vmap.
    _grad_fn = grad(_scaled_loss)

    def _grad_norm(x):
        return jnp.linalg.norm(_grad_fn(x, X, y, D, w, cmask))

    def _run(x):
        return minimize(
            fun=_scaled_loss,
            x0=x,
            method="BFGS",
            # minimize ignores `tol` for BFGS; gtol is the stopping gradient (max norm).
            options={"maxiter": max_iter, "gtol": tol},
            args=(X, y, D, w, cmask),
        )

    result = _run(jnp.array([init_log_sigma]))

    def _stalled(state):
        x, k, _ = state
        return jnp.logical_and(_grad_norm(x) >= _GRAD_ATOL, k < _MAX_RESTARTS)

    def _restart(state):
        x, k, _ = state
        r = _run(x)
        return r.x, k + 1, r.status

    final_x, _, final_status = lax.while_loop(_stalled, _restart, (result.x, 0, result.status))

    best_log_sigma = final_x[0]

    best_log_sigma = jnp.clip(best_log_sigma, -10, 10)
    sigma_u_sq = jnp.exp(2 * best_log_sigma)

    V_diag = sigma_u_sq + D
    V_inv = w / jnp.maximum(V_diag, 1e-10)

    Xt_Vinv = X.T * V_inv
    Xt_Vinv_X = Xt_Vinv @ X
    Xt_Vinv_y = Xt_Vinv @ y

    p = X.shape[1]
    Xt_Vinv_X_stable = _stabilise(Xt_Vinv_X, cmask)

    beta_hat = jnp.linalg.solve(Xt_Vinv_X_stable, Xt_Vinv_y)

    cov_beta = jnp.linalg.inv(Xt_Vinv_X_stable)

    hess_sigma_func = hessian(loss_fn)
    hess_sigma_val = hess_sigma_func(jnp.array([best_log_sigma]), X, y, D, w, cmask)

    hess_sigma_val_safe = hess_sigma_val + 1e-8 * jnp.eye(1)
    cov_sigma = jnp.linalg.inv(hess_sigma_val_safe)

    # Block diagonal: beta and log sigma_u are asymptotically independent.
    full_hessian_inv = jnp.zeros((p + 1, p + 1))
    full_hessian_inv = full_hessian_inv.at[:p, :p].set(cov_beta)
    full_hessian_inv = full_hessian_inv.at[p:, p:].set(cov_sigma)

    final_params = jnp.concatenate([beta_hat, jnp.array([best_log_sigma])])

    # Status 3 also flags an optimum BFGS cannot improve on, so a small gradient passes too.
    _converged = _grad_norm(final_x) < _GRAD_ATOL

    # Judged on the final state, not the first run.
    return OptimizationResult(
        params=final_params,
        hessian_inv=full_hessian_inv,
        fun=_scaled_loss(final_x, X, y, D, w, cmask) * n_areas,  # unscaled -logL
        success=jnp.logical_or(final_status == 0, _converged),
        message=final_status,
    )


# tol and max_iter are traced, so changing them does not recompile.
_fit_jit = jax.jit(_fit_fay_herriot_base, static_argnames=("loss_fn",))
