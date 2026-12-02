"""Rao-Yu Fay-Herriot: area effect plus AR(1) area-by-time effect, per area a T x T block.

V_d = sigma_u^2 Gamma(rho) + sigma_v^2 J + diag(D_d), Gamma_st = rho^|s-t| / (1 - rho^2),
so sigma_u^2 is the AR(1) innovation variance, not the marginal one.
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


def _G(params, T):
    s2u, s2v, rho = jnp.exp(2 * params[0]), jnp.exp(2 * params[1]), jnp.tanh(params[2])
    return s2u * rho ** _lags(T) / (1 - rho**2) + s2v * jnp.ones((T, T))


def _blocks(params, D, w):
    T = D.shape[1]
    G = _G(params, T)
    # Padded areas get an identity block, which adds nothing to the likelihood.
    V = jnp.where(w[:, None, None] > 0, G + jax.vmap(jnp.diag)(D), jnp.eye(T))
    return G, jnp.linalg.cholesky(V)


def _gls(params, X, y, D, w, cmask):
    G, L = _blocks(params, D, w)
    solve = jax.vmap(lambda Ld, b: jsl.cho_solve((Ld, True), b))
    Vi_X, Vi_y = solve(L, X), solve(L, y)
    A = jnp.einsum("dtp,dtq->pq", X, Vi_X) + jnp.diag(jnp.where(cmask, 0.0, 1.0))
    beta = jnp.linalg.solve(A, jnp.einsum("dtp,dt->p", X, Vi_y))
    r = y - X @ beta
    return G, L, A, beta, r, solve(L, r)


def _loss(params, X, y, D, w, cmask, reml):
    _, L, A, _, r, Vi_r = _gls(params, X, y, D, w, cmask)
    log_det_V = 2 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
    quad = jnp.sum(r * Vi_r)
    n, p = jnp.sum(w) * D.shape[1], jnp.sum(cmask)
    if reml:
        return 0.5 * ((n - p) * jnp.log(2 * jnp.pi) + log_det_V + jnp.linalg.slogdet(A)[1] + quad)
    return 0.5 * (n * jnp.log(2 * jnp.pi) + log_det_V + quad)


@partial(jax.jit, static_argnames=("reml",))
def _fit_jit(init, X, y, D, w, cmask, tol, max_iter, reml):
    args = (X, y, D, w, cmask, reml)
    x, converged = minimize_restarted(_loss, init, args, jnp.sum(w) * D.shape[1], tol, max_iter)
    G, _, A, beta, r, Vi_r = _gls(x, X, y, D, w, cmask)
    pred = X @ beta + jnp.einsum("st,dt->ds", G, Vi_r)
    return x, converged, beta, pred


def fit_rao_yu(X, y, D, method="REML", tol=1e-5, max_iter=100):
    """X (m, T, p), y and D (m, T); returns NumPy results on the inputs' scale."""
    m, T, p = X.shape
    mb, pb = bucket(m, 16), bucket(p, 4)
    x, converged, beta, pred = _fit_jit(
        jnp.zeros(3),
        pad(X, (mb, T, pb)),
        pad(y, (mb, T)),
        pad(D, (mb, T), fill=1.0),
        pad(np.ones(m), (mb,)),
        np.arange(pb) < p,
        tol,
        max_iter,
        reml=method.upper() == "REML",
    )
    x = np.asarray(x)
    return dict(
        converged=bool(converged),
        sigma_u2=float(np.exp(2 * x[0])),
        sigma_v2=float(np.exp(2 * x[1])),
        rho=float(np.tanh(x[2])),
        beta=np.asarray(beta)[:p],
        pred=np.asarray(pred)[:m],
    )


def mse_rao_yu(X, D, sigma_u2, sigma_v2, rho, method="REML"):
    """Prasad-Rao MSE g1 + g2 + 2 g3 with the expected information.

    Returns the MSE (m, T), the covariance of beta, and the inverse information for
    (sigma_u^2, sigma_v^2, rho).
    """
    m, T, p = X.shape
    k = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Gam = rho**k / (1 - rho**2)
    rho_km1 = np.where(k > 0, rho ** np.maximum(k - 1, 0), 0.0)
    dGam = k * rho_km1 / (1 - rho**2) + 2 * rho * rho**k / (1 - rho**2) ** 2
    G = sigma_u2 * Gam + sigma_v2
    dV = [Gam, np.ones((T, T)), sigma_u2 * dGam]

    V = G + D[:, :, None] * np.eye(T)
    Vi = np.linalg.inv(V)
    W = Vi @ X
    Q = np.linalg.inv(np.einsum("dtp,dtq->pq", X, W))

    # Contracted pairwise: one einsum over all five operands loops over m T^4 p^2 terms.
    ViA = [Vi @ A for A in dV]
    AW = [A @ W for A in dV]
    S = [np.einsum("dtp,dtq->pq", W, AWi) for AWi in AW]
    info = np.zeros((3, 3))
    for i in range(3):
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
        for i in range(3)
        for j in range(3)
    )
    return g1 + g2 + 2 * g3, Q, info_inv
