"""Fay-Herriot with an area effect and an AR(1) area-by-time effect, per area a T x T block.

- Rao-Yu: V_d = sigma_u^2 Gamma(rho) + sigma_v^2 J + diag(D_d), Gamma_st = rho^|s-t| / (1 - rho^2),
  so sigma_u^2 is the AR(1) innovation variance, not the marginal one.
- Dynamic: the area effect is carried as rho^t from t = 0, where the AR(1) effect starts at 0,
  so any rho is allowed and rho = 1 is a random walk.
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.area._bfgs import minimize_restarted


def _lags(T):
    t = jnp.arange(T)
    return jnp.abs(t[:, None] - t[None, :])


def dynamic_factors(rho, T, xp=np):
    """a and L of the dynamic model: area by period effects a v + L e, e the innovations."""
    t = np.arange(T)
    lag = t[:, None] - t[None, :]
    L = xp.where((lag >= 0) & (t > 0), rho ** np.maximum(lag, 0), 0.0)
    return rho**t, L


def _G(params, T, dynamic, rho):
    s2u, s2v = jnp.exp(2 * params[0]), jnp.exp(2 * params[1])
    if dynamic:
        a, L = dynamic_factors(params[2] if rho is None else rho, T, jnp)
        return s2u * L @ L.T + s2v * jnp.outer(a, a)
    rho = jnp.tanh(params[2])
    return s2u * rho ** _lags(T) / (1 - rho**2) + s2v * jnp.ones((T, T))


def _blocks(params, D, w, dynamic, rho):
    T = D.shape[1]
    G = _G(params, T, dynamic, rho)
    # Padded areas get an identity block, which adds nothing to the likelihood.
    V = jnp.where(w[:, None, None] > 0, G + jax.vmap(jnp.diag)(D), jnp.eye(T))
    return G, jnp.linalg.cholesky(V)


def _gls(params, X, y, D, w, cmask, dynamic, rho):
    G, L = _blocks(params, D, w, dynamic, rho)
    solve = jax.vmap(lambda Ld, b: jsl.cho_solve((Ld, True), b))
    Vi_X, Vi_y = solve(L, X), solve(L, y)
    A = jnp.einsum("dtp,dtq->pq", X, Vi_X) + jnp.diag(jnp.where(cmask, 0.0, 1.0))
    beta = jnp.linalg.solve(A, jnp.einsum("dtp,dt->p", X, Vi_y))
    r = y - X @ beta
    return G, L, A, beta, r, solve(L, r)


def _loss(params, X, y, D, w, cmask, reml, dynamic, rho):
    _, L, A, _, r, Vi_r = _gls(params, X, y, D, w, cmask, dynamic, rho)
    log_det_V = 2 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
    quad = jnp.sum(r * Vi_r)
    n, p = jnp.sum(w) * D.shape[1], jnp.sum(cmask)
    if reml:
        return 0.5 * ((n - p) * jnp.log(2 * jnp.pi) + log_det_V + jnp.linalg.slogdet(A)[1] + quad)
    return 0.5 * (n * jnp.log(2 * jnp.pi) + log_det_V + quad)


@partial(jax.jit, static_argnames=("reml", "dynamic"))
def _fit_jit(init, X, y, D, w, cmask, tol, max_iter, reml, dynamic=False, rho=None):
    args = (X, y, D, w, cmask, reml, dynamic, rho)
    x, converged = minimize_restarted(_loss, init, args, jnp.sum(w) * D.shape[1], tol, max_iter)
    G, _, A, beta, r, Vi_r = _gls(x, X, y, D, w, cmask, dynamic, rho)
    pred = X @ beta + jnp.einsum("st,dt->ds", G, Vi_r)
    return x, converged, beta, pred


def fit_temporal(X, y, D, method="REML", tol=1e-5, max_iter=100, dynamic=False, rho=None):
    """X (m, T, p), y and D (m, T); returns NumPy results on the inputs' scale.

    `rho` fixes it in the dynamic model; None estimates it.
    """
    m, T, p = X.shape
    mb, pb = bucket(m, 16), bucket(p, 4)
    init = [0.0, 0.0, 1.0] if dynamic else [0.0, 0.0, 0.0]
    x, converged, beta, pred = _fit_jit(
        jnp.array(init if rho is None else init[:2]),
        pad(X, (mb, T, pb)),
        pad(y, (mb, T)),
        pad(D, (mb, T), fill=1.0),
        pad(np.ones(m), (mb,)),
        np.arange(pb) < p,
        tol,
        max_iter,
        reml=method.upper() == "REML",
        dynamic=dynamic,
        rho=rho,
    )
    x = np.asarray(x)
    if rho is None:
        rho = x[2] if dynamic else np.tanh(x[2])
    return dict(
        converged=bool(converged),
        sigma_u2=float(np.exp(2 * x[0])),
        sigma_v2=float(np.exp(2 * x[1])),
        rho=float(rho),
        beta=np.asarray(beta)[:p],
        pred=np.asarray(pred)[:m],
    )


def _rao_yu_derivatives(T, sigma_u2, rho):
    k = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Gam = rho**k / (1 - rho**2)
    rho_km1 = np.where(k > 0, rho ** np.maximum(k - 1, 0), 0.0)
    dGam = k * rho_km1 / (1 - rho**2) + 2 * rho * rho**k / (1 - rho**2) ** 2
    return [Gam, np.ones((T, T)), sigma_u2 * dGam]


def _dynamic_derivatives(T, sigma_u2, sigma_v2, rho):
    a, L = dynamic_factors(rho, T)
    t = np.arange(T)
    da = t * rho ** np.maximum(t - 1, 0)
    lag = np.maximum(t[:, None] - t[None, :], 0)
    dL = np.where(t > 0, lag * rho ** np.maximum(lag - 1, 0), 0.0)
    d_rho = sigma_u2 * (dL @ L.T + L @ dL.T) + sigma_v2 * (np.outer(da, a) + np.outer(a, da))
    return [L @ L.T, np.outer(a, a), d_rho]


def area_covariance(T, sigma_u2, sigma_v2, rho, dynamic=False):
    """Covariance of one area's effects over the T periods."""
    if dynamic:
        d_u, d_v, _ = _dynamic_derivatives(T, sigma_u2, sigma_v2, rho)
    else:
        d_u, d_v, _ = _rao_yu_derivatives(T, sigma_u2, rho)
    return sigma_u2 * d_u + sigma_v2 * d_v


def mse_temporal(X, D, sigma_u2, sigma_v2, rho, method="REML", dynamic=False, rho_fixed=False):
    """Prasad-Rao MSE g1 + g2 + 2 g3 with the expected information.

    Returns the MSE (m, T), the covariance of beta, and the inverse information for
    (sigma_u^2, sigma_v^2, rho), without rho when it is fixed.
    """
    m, T, p = X.shape
    if dynamic:
        dV = _dynamic_derivatives(T, sigma_u2, sigma_v2, rho)
    else:
        dV = _rao_yu_derivatives(T, sigma_u2, rho)
    G = area_covariance(T, sigma_u2, sigma_v2, rho, dynamic)
    dV = dV[:2] if rho_fixed else dV
    q = len(dV)

    V = G + D[:, :, None] * np.eye(T)
    Vi = np.linalg.inv(V)
    W = Vi @ X
    Q = np.linalg.inv(np.einsum("dtp,dtq->pq", X, W))

    # Contracted pairwise: one einsum over all five operands loops over m T^4 p^2 terms.
    ViA = [Vi @ A for A in dV]
    AW = [A @ W for A in dV]
    S = [np.einsum("dtp,dtq->pq", W, AWi) for AWi in AW]
    info = np.zeros((q, q))
    for i in range(q):
        for j, B in enumerate(dV):
            t1 = np.einsum("dab,dba->", ViA[i], ViA[j])
            if method.upper() == "REML":
                cross = np.einsum("dsp,dsq->pq", B.T @ W, Vi @ AW[i])
                t1 = t1 - 2 * np.trace(Q @ cross) + np.trace(Q @ S[i] @ Q @ S[j])
            info[i, j] = 0.5 * t1
    info_inv = np.linalg.inv(info)

    GVi = G @ Vi
    g1 = np.diagonal(G - GVi @ G, axis1=1, axis2=2)
    resid_X = X - GVi @ X
    g2 = np.einsum("dtp,pq,dtq->dt", resid_X, Q, resid_X)
    Bs = [A @ Vi - GVi @ A @ Vi for A in dV]
    g3 = sum(
        info_inv[i, j] * np.einsum("dta,dab,dtb->dt", Bs[i], V, Bs[j])
        for i in range(q)
        for j in range(q)
    )
    return g1 + g2 + 2 * g3, Q, info_inv
