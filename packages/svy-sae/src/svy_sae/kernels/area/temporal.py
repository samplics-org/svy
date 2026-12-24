"""Fay-Herriot with an area effect and an AR(1) area-by-time effect, per area a T x T block.

- Rao-Yu: V_d = sigma_u^2 Gamma(rho) + sigma_v^2 J + diag(D_d), Gamma_st = rho^|s-t| / (1 - rho^2),
  so sigma_u^2 is the AR(1) innovation variance, not the marginal one.
- Dynamic: the area effect is carried as rho^t from t = 0, where the AR(1) effect starts at 0,
  so any rho is allowed and rho = 1 is a random walk. Worked out on theta_t - rho theta_{t-1}:
  the covariance of theta itself grows as rho^(2T) and is soon singular in floating point.
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.area._bfgs import minimize_restarted


def effects(T, sigma_u2, sigma_v2, rho, dynamic=False, xp=np):
    """C, of determinant 1, and S = C Cov(theta_d) C' for one area's effects theta_d."""
    t = np.arange(T)
    if dynamic:
        first = t == 0
        S = xp.diag(xp.where(first, sigma_v2, sigma_u2))
        return xp.eye(T) - rho * np.eye(T, k=-1), S
    lags = np.abs(t[:, None] - t[None, :])
    return xp.eye(T), sigma_u2 * rho**lags / (1 - rho**2) + sigma_v2 * xp.ones((T, T))


def _gls(params, X, y, D, w, cmask, dynamic, rho):
    T = D.shape[1]
    if dynamic:
        start, step = rho
        rho = start + step * params[2] if len(params) == 3 else start
    else:
        rho = jnp.tanh(params[2])
    C, S = effects(T, jnp.exp(2 * params[0]), jnp.exp(2 * params[1]), rho, dynamic, jnp)
    V = S + jnp.einsum("st,dt,rt->dsr", C, D, C)
    # Padded areas get an identity block, which adds nothing to the likelihood.
    L = jnp.linalg.cholesky(jnp.where(w[:, None, None] > 0, V, jnp.eye(T)))
    solve = jax.vmap(lambda Ld, b: jsl.cho_solve((Ld, True), b))
    CX, Cy = jnp.einsum("st,dtp->dsp", C, X), y @ C.T
    Vi_X, Vi_y = solve(L, CX), solve(L, Cy)
    A = jnp.einsum("dtp,dtq->pq", CX, Vi_X) + jnp.diag(jnp.where(cmask, 0.0, 1.0))
    L_a = jnp.linalg.cholesky(A)
    beta = jsl.cho_solve((L_a, True), jnp.einsum("dtp,dt->p", CX, Vi_y))
    r = Cy - CX @ beta
    return rho, C, S, L, L_a, beta, r, solve(L, r)


def _loss(params, X, y, D, w, cmask, reml, dynamic, rho):
    *_, L, L_a, _, r, Vi_r = _gls(params, X, y, D, w, cmask, dynamic, rho)
    log_det_V = 2 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
    quad = jnp.sum(r * Vi_r)
    n, p = jnp.sum(w) * D.shape[1], jnp.sum(cmask)
    if reml:
        log_det_A = 2.0 * jnp.sum(jnp.log(jnp.diag(L_a)))
        return 0.5 * ((n - p) * jnp.log(2 * jnp.pi) + log_det_V + log_det_A + quad)
    return 0.5 * (n * jnp.log(2 * jnp.pi) + log_det_V + quad)


@partial(jax.jit, static_argnames=("reml", "dynamic"))
def _fit_jit(init, X, y, D, w, cmask, tol, max_iter, reml, dynamic=False, rho=None):
    args = (X, y, D, w, cmask, reml, dynamic, rho)
    x, converged = minimize_restarted(_loss, init, args, jnp.sum(w) * D.shape[1], tol, max_iter)
    rho, C, S, _, _, beta, _, Vi_r = _gls(x, X, y, D, w, cmask, dynamic, rho)
    pred = X @ beta + jsl.solve_triangular(C, S @ Vi_r.T, lower=True).T
    return x, rho, converged, beta, pred


def _dynamic_start(X, y, D, rho):
    """Starting log scales, and the start and step of rho, from regressions on the last period."""

    def residuals(columns, targets):
        columns = columns.reshape(-1, columns.shape[-1])
        return targets - columns @ np.linalg.lstsq(columns, targets, rcond=None)[0]

    pairs = np.stack([y[:, 1:].ravel(), y[:, :-1].ravel()], axis=1)
    now, last = residuals(np.concatenate([X[:, 1:], X[:, :-1]], axis=2), pairs).T
    noise = np.sqrt(D.mean())
    size = max(np.sqrt(np.mean(last**2)), noise)
    start = np.mean(now * last) / size**2 if rho is None else rho
    change = max(np.sqrt(np.mean((now - start * last) ** 2)), noise)
    first = max(residuals(X[:, 0], y[:, 0]).std(), noise)
    scales = [np.log(change), np.log(first)]
    return scales if rho is not None else [*scales, 0.0], (start, change / size)


def fit_temporal(X, y, D, method="REML", tol=1e-5, max_iter=100, dynamic=False, rho=None):
    """X (m, T, p), y and D (m, T); returns NumPy results on the inputs' scale.

    `rho` fixes it in the dynamic model; None estimates it.
    """
    m, T, p = X.shape
    mb, pb = bucket(m, 16), bucket(p, 4)
    init = [0.0, 0.0, 0.0]
    if dynamic:
        init, rho = _dynamic_start(X, y, D, rho)
    x, rho, converged, beta, pred = _fit_jit(
        jnp.array(init),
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
    return dict(
        converged=bool(converged),
        sigma_u2=float(np.exp(2 * x[0])),
        sigma_v2=float(np.exp(2 * x[1])),
        rho=float(rho),
        beta=np.asarray(beta)[:p],
        pred=np.asarray(pred)[:m],
    )


def _derivatives(T, sigma_u2, sigma_v2, rho, dynamic):
    """C dG C' for sigma_u^2, sigma_v^2 and rho, G the covariance of one area's effects."""
    if dynamic:
        C, S = effects(T, sigma_u2, sigma_v2, rho, dynamic)
        first = np.eye(T)[0]
        half = np.eye(T, k=-1) @ np.linalg.solve(C, S)
        return [np.diag(1 - first), np.diag(first), half + half.T]
    k = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    Gam = rho**k / (1 - rho**2)
    rho_km1 = np.where(k > 0, rho ** np.maximum(k - 1, 0), 0.0)
    dGam = k * rho_km1 / (1 - rho**2) + 2 * rho * rho**k / (1 - rho**2) ** 2
    return [Gam, np.ones((T, T)), sigma_u2 * dGam]


def mse_temporal(X, D, sigma_u2, sigma_v2, rho, method="REML", dynamic=False, rho_fixed=False):
    """Prasad-Rao MSE g1 + g2 + 2 g3 with the expected information, less the bias of g1 under ML.

    Returns the MSE (m, T), the covariance of beta, and the inverse information for
    (sigma_u^2, sigma_v^2, rho), without rho when it is fixed.
    """
    T = X.shape[1]
    C, S = effects(T, sigma_u2, sigma_v2, rho, dynamic)
    dV = _derivatives(T, sigma_u2, sigma_v2, rho, dynamic)
    dV = dV[:2] if rho_fixed else dV
    q = len(dV)

    CD = C * D[:, None, :]
    X = C @ X
    Vi = np.linalg.inv(S + CD @ C.T)
    W = Vi @ X
    Q = np.linalg.inv(np.einsum("dtp,dtq->pq", X, W))

    # Contracted pairwise: one einsum over all five operands loops over m T^4 p^2 terms.
    ViA = [Vi @ A for A in dV]
    AW = [A @ W for A in dV]
    XAX = [np.einsum("dtp,dtq->pq", W, AWi) for AWi in AW]
    is_reml = method.upper() == "REML"
    info = np.zeros((q, q))
    for i in range(q):
        Vi_AWi = Vi @ AW[i] if is_reml else None
        for j in range(i, q):
            t1 = np.einsum("dab,dba->", ViA[i], ViA[j])
            if is_reml:
                cross = np.einsum("dsp,dsq->pq", dV[j].T @ W, Vi_AWi)
                t1 = t1 - 2 * np.trace(Q @ cross) + np.trace(Q @ XAX[i] @ Q @ XAX[j])
            info[i, j] = info[j, i] = 0.5 * t1
    info_inv = np.linalg.inv(info)

    # D V^-1, and G V^-1 D for G - G V^-1 G: differences of large terms would lose the MSE.
    DVi = np.swapaxes(CD, 1, 2) @ Vi
    g1 = np.diagonal(np.linalg.solve(C, S @ np.swapaxes(DVi, 1, 2)), axis1=1, axis2=2)
    resid_X = DVi @ X
    g2 = np.einsum("dtp,pq,dtq->dt", resid_X, Q, resid_X)
    Bs = [DVi @ A for A in dV]
    g3 = sum(
        (1.0 if i == j else 2.0) * info_inv[i, j] * np.einsum("dta,dab,dtb->dt", Bs[i], Vi, Bs[j])
        for i in range(q)
        for j in range(i, q)
    )
    mse = g1 + g2 + 2 * g3
    if method.upper() == "ML":
        # Second-order bias of the ML estimates, times the gradient of g1; REML has none.
        bias = -0.5 * info_inv @ [np.trace(Q @ M) for M in XAX]
        mse = mse - sum(b * np.einsum("dta,ab,dtb->dt", DVi, A, DVi) for b, A in zip(bias, dV))
    return mse, Q, info_inv
