"""Fay-Herriot with SAR area effects: V = sigma_u^2 [(I - rho W)'(I - rho W)]^-1 + diag(D).

- V is never formed: V^-1 by Woodbury through M = (I - rho W)'(I - rho W) / sigma_u^2 + D^-1.
- log|I - rho W| from the eigenvalues of W (Ord 1975), which are complex when W is not.
"""

import os

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from jax import hessian

from svy_sae.kernels._shapes import pad
from svy_sae.kernels.area._bfgs import minimize_restarted
from svy_sae.kernels.area.scale import backtransform as _backtransform
from svy_sae.kernels.area.scale import inverse as _inverse
from svy_sae.kernels.area.scale import naive as _naive
from svy_sae.kernels.benchmark import apply_benchmark


#: Dense O(m^3) algebra makes power-of-two padding cost up to 8x; multiples of 32 cap it near 1.3x.
_AREA_STEP = 32


def _bucket(m: int) -> int:
    return -(-m // _AREA_STEP) * _AREA_STEP


def _factor(params, D, WW, S):
    """Cholesky of M; (I - rho W)'(I - rho W) = I - rho (W + W') + rho^2 W'W."""
    sigma_u2, rho = jnp.exp(2 * params[0]), jnp.tanh(params[1])
    BtB = jnp.eye(D.shape[0]) - rho * S + rho**2 * WW
    return jnp.linalg.cholesky(BtB / sigma_u2 + jnp.diag(1 / D))


def _vi(L, D, Z):
    DZ = Z / D[:, None]
    return DZ - jsl.cho_solve((L, True), DZ) / D[:, None]


def _log_det_V(params, L, D, lam_re, lam_im, w):
    sigma_u2, rho = jnp.exp(2 * params[0]), jnp.tanh(params[1])
    log_det_B = 0.5 * jnp.sum(jnp.log((1 - rho * lam_re) ** 2 + (rho * lam_im) ** 2))
    log_det = (
        jnp.sum(jnp.log(D))
        + 2 * jnp.sum(jnp.log(jnp.diag(L)))
        + D.shape[0] * jnp.log(sigma_u2)
        - 2 * log_det_B
    )
    # Padded areas have no neighbours, so each is a separate V = sigma_u^2 + D.
    return log_det - jnp.sum((1 - w) * jnp.log(sigma_u2 + D))


def _solve(params, X, y, D, WW, S, cmask):
    """GLS pieces; padded areas carry X = 0 and y = 0, so they add nothing."""
    L = _factor(params, D, WW, S)
    Vi_Xy = _vi(L, D, jnp.column_stack([X, y]))
    Vi_X, Vi_y = Vi_Xy[:, :-1], Vi_Xy[:, -1]
    XtViX = X.T @ Vi_X + jnp.diag(jnp.where(cmask, 0.0, 1.0))
    beta = jnp.linalg.solve(XtViX, X.T @ Vi_y)
    return L, XtViX, beta, Vi_y - Vi_X @ beta


def _loss(params, X, y, D, WW, S, lam_re, lam_im, w, cmask, reml):
    L, XtViX, beta, Vi_r = _solve(params, X, y, D, WW, S, cmask)
    quad = (y - X @ beta) @ Vi_r
    log_det_V = _log_det_V(params, L, D, lam_re, lam_im, w)
    n, p = jnp.sum(w), jnp.sum(cmask)
    if reml:
        _, log_det_A = jnp.linalg.slogdet(XtViX)
        return 0.5 * ((n - p) * jnp.log(2 * jnp.pi) + log_det_V + log_det_A + quad)
    return 0.5 * (n * jnp.log(2 * jnp.pi) + log_det_V + quad)


def _posterior_var(params, D, WW, S):
    """Var(theta | y) per area: M is the precision of the area effects given y."""
    L = _factor(params, D, WW, S)
    return jnp.diag(jsl.cho_solve((L, True), jnp.eye(D.shape[0])))


def _gls(params, X, y, D, WW, S, cmask):
    _, XtViX, beta, Vi_r = _solve(params, X, y, D, WW, S, cmask)
    # G V^-1 = I - D V^-1, so the area effects need no G.
    pred = y - D * Vi_r
    return beta, jnp.linalg.inv(XtViX), pred


#: log sigma_u = 0 with rho spread over (-0.999, 0.999). From one start BFGS can stop on the
#: sigma_u -> 0 plateau, where rho has no effect, or in a worse local optimum in rho.
_STARTS = np.column_stack([np.zeros(5), np.linspace(-1, 1, 5) * np.arctanh(0.999)])


def _fit_core(X, y, D, WW, S, lam_re, lam_im, w, cmask, tol, max_iter, reml):
    """The best of the restarted BFGS runs from `_STARTS`, and whether it converged."""
    args = (X, y, D, WW, S, lam_re, lam_im, w, cmask, reml)

    def run(start):
        return minimize_restarted(_loss, start, args, jnp.sum(w), tol, max_iter)

    # Sequential, not vmapped: a vmapped BFGS runs every start to the slowest one.
    xs, converged = jax.lax.map(run, jnp.asarray(_STARTS))
    best = jnp.nanargmin(jax.vmap(lambda x: _loss(x, *args))(xs))
    return xs[best], converged[best]


@partial(jax.jit, static_argnames=("reml",))
def _fit_jit(X, y, D, WW, S, lam_re, lam_im, w, cmask, tol, max_iter, reml):
    structure = (D, WW, S, lam_re, lam_im, w, cmask)
    x, converged = _fit_core(X, y, *structure, tol, max_iter, reml)
    beta, beta_cov, pred = _gls(x, X, y, D, WW, S, cmask)
    # Covariance of (log sigma_u, atanh rho) from the observed information.
    cov_params = jnp.linalg.inv(hessian(_loss)(x, X, y, *structure, reml))
    pred_var = _posterior_var(x, D, WW, S)
    return x, converged, beta, beta_cov, pred, pred_var, cov_params


def _padded(X, y, D, W):
    m, p = np.shape(X)
    mb, pb = _bucket(m), max(4, 1 << (p - 1).bit_length())
    lam = np.linalg.eigvals(W)
    return (
        dict(
            X=pad(X, (mb, pb)),
            y=pad(y, (mb,)),
            D=pad(D, (mb,), fill=1.0),
            WW=pad(W.T @ W, (mb, mb)),
            S=pad(W + W.T, (mb, mb)),
            lam_re=pad(lam.real, (mb,)),
            lam_im=pad(lam.imag, (mb,)),
            w=pad(np.ones(m), (mb,)),
            cmask=np.arange(pb) < p,
        ),
        m,
        p,
    )


def fit_sar(X, y, D, W, method="REML", tol=1e-5, max_iter=100):
    """REML/ML fit; returns a dict of NumPy results on the inputs' scale."""
    arrs, m, p = _padded(X, y, D, W)
    x, converged, beta, beta_cov, pred, pred_var, cov_params = _fit_jit(
        **arrs, tol=tol, max_iter=max_iter, reml=method.upper() == "REML"
    )
    return dict(
        converged=bool(converged),
        sigma_u2=float(np.exp(2 * x[0])),
        rho=float(np.tanh(x[1])),
        params=np.asarray(x),
        cov_params=np.asarray(cov_params),
        beta=np.asarray(beta)[:p],
        beta_cov=np.asarray(beta_cov)[:p, :p],
        pred=np.asarray(pred)[:m],
        pred_var=np.asarray(pred_var)[:m],
    )


def mse_sar(X, D, W, sigma_u2, rho, method="REML"):
    """Second-order MSE of the spatial EBLUP (Singh, Shukla and Kundu 2005)."""
    m = len(D)
    B = np.eye(m) - rho * W
    A_inv = np.linalg.inv(B.T @ B)
    WtW = W.T @ W
    dA = 2 * rho * WtW - (W + W.T)
    C = A_inv @ dA @ A_inv
    # Derivatives of V in psi = (sigma_u^2, rho); V is linear in sigma_u^2.
    dV = [A_inv, -sigma_u2 * C]
    d2V = [
        [np.zeros((m, m)), -C],
        [-C, sigma_u2 * (2 * C @ dA @ A_inv - 2 * A_inv @ WtW @ A_inv)],
    ]

    V = sigma_u2 * A_inv + np.diag(D)
    Vi = np.linalg.inv(V)
    Vi_X = Vi @ X
    Q = np.linalg.inv(X.T @ Vi_X)
    P = Vi - Vi_X @ Q @ Vi_X.T
    PdV = [P @ Vd for Vd in dV]
    info = 0.5 * np.array([[np.sum(Pi * Pj.T) for Pj in PdV] for Pi in PdV])
    info_inv = np.linalg.inv(info)

    ViAVi = [Vi @ Vd @ Vi for Vd in dV]
    D2 = D**2
    g1 = D - D2 * np.diag(Vi)
    g2 = D2 * np.sum((Vi_X @ Q) * Vi_X, axis=1)
    g3 = D2 * sum(
        info_inv[d, e] * np.sum((ViAVi[d] @ dV[e]) * Vi, axis=1)
        for d in range(2)
        for e in range(2)
    )
    # Second derivative of V in E[g1(psi_hat)]; zero when V is linear in psi.
    g4 = D2 * sum(
        0.5 * info_inv[d, e] * np.sum((Vi @ d2V[d][e]) * Vi, axis=1)
        for d in range(2)
        for e in range(2)
    )
    mse = g1 + g2 + 2 * g3 - g4
    if method.upper() == "ML":
        # First-order ML bias of psi: the inverse information times the expected ML score.
        bias = -0.5 * info_inv @ np.array([np.trace(Q @ X.T @ M @ X) for M in ViAVi])
        mse = mse - D2 * sum(bias[d] * np.diag(ViAVi[d]) for d in range(2))
    return mse


@partial(jax.jit, static_argnames=("reml", "kind", "bt", "bench", "direct"))
def _bootstrap_batch(
    keys,
    valid,
    X,
    D,
    WW,
    S,
    lam_re,
    lam_im,
    w,
    cmask,
    B_inv,
    beta,
    sigma_u2,
    tol,
    max_iter,
    reml,
    y_scale,
    kind,
    bt,
    bench,
    group_index,
    weights,
    targets,
    direct,
    direct_weights,
):
    mu = X @ beta
    rows = w > 0

    def replicate(key):
        k1, k2 = jax.random.split(key)
        theta = mu + B_inv @ (jax.random.normal(k1, w.shape) * jnp.sqrt(sigma_u2))
        # Padded areas must carry y = 0, or they would add to the quadratic form.
        y = (theta + jax.random.normal(k2, w.shape) * jnp.sqrt(D)) * w
        x, converged = _fit_core(X, y, D, WW, S, lam_re, lam_im, w, cmask, tol, max_iter, reml)
        _, _, pred = _gls(x, X, y, D, WW, S, cmask)
        if kind == "none" and bench == "none":
            return jnp.where(rows, (pred - theta) ** 2, 0.0), converged

        # Truth and estimate both on the original scale, as in the independent bootstrap.
        if kind == "none":
            est, truth = pred * y_scale, theta * y_scale
        else:
            s2 = _posterior_var(x, D, WW, S) * y_scale**2
            est = _backtransform(kind, bt, pred * y_scale, s2)
            truth = _inverse(kind, theta * y_scale)
        est, truth = jnp.where(rows, est, 0.0), jnp.where(rows, truth, 0.0)
        if bench != "none":
            t = targets
            if direct:
                y_direct = y * y_scale if kind == "none" else _naive(kind, y * y_scale)
                t = targets + jax.ops.segment_sum(
                    direct_weights * jnp.where(rows, y_direct, 0.0),
                    group_index,
                    num_segments=targets.shape[0],
                )
            est = apply_benchmark(est, group_index, weights, t, bench)
        return jnp.where(rows, (est - truth) ** 2, 0.0), converged

    def replicate_or_skip(key_valid):
        key, real = key_valid
        # Padding slots skip the refit: under lax.map only the taken branch runs.
        return jax.lax.cond(real, replicate, lambda _: (jnp.zeros_like(w), jnp.array(True)), key)

    # Sequential, not vmapped: a vmapped BFGS runs every replicate to the slowest one.
    errors, converged = jax.lax.map(replicate_or_skip, (keys, valid))
    return jnp.sum(errors, axis=0), jnp.sum(~converged)


def mse_bootstrap_sar(
    X,
    D,
    W,
    fit,
    n_reps,
    rng_key,
    method="REML",
    batch_size=50,
    y_scale=1.0,
    kind="none",
    bt="naive",
    benchmark=None,
    tol=1e-5,
    max_iter=100,
):
    """Parametric bootstrap MSE (Molina, Salvati and Pratesi 2009).

    With a transformation (`kind`) or a `benchmark`, the MSE is on the original scale;
    otherwise on the model scale divided by `y_scale`. Also returns the number of refits
    that did not converge.
    """
    arrs, m, p = _padded(X, np.zeros(len(D)), D, W)
    arrs.pop("y")
    mb = arrs["w"].shape[0]
    direct = benchmark is not None and benchmark.direct_weights is not None
    if benchmark is None:
        bench = "none"
        group_index, weights, targets = np.zeros(mb, dtype=int), np.zeros(mb), np.zeros(1)
    else:
        bench = benchmark.method
        group_index = pad(np.asarray(benchmark.group_index), (mb,))
        weights = pad(np.asarray(benchmark.weights), (mb,))
        targets = np.asarray(benchmark.targets)
    direct_weights = pad(np.asarray(benchmark.direct_weights), (mb,)) if direct else np.zeros(mb)
    B_inv = pad(np.linalg.inv(np.eye(m) - fit["rho"] * W), (mb, mb))
    beta = pad(fit["beta"], (arrs["X"].shape[1],))
    keys = jax.random.split(rng_key, n_reps)
    n_batches = -(-n_reps // batch_size)
    keys = jnp.concatenate([keys, jnp.zeros((n_batches * batch_size - n_reps, 2), keys.dtype)])
    valid = np.arange(n_batches * batch_size) < n_reps

    def run(batch):
        batch_sum, batch_failed = _bootstrap_batch(
            *batch,
            B_inv=B_inv,
            beta=beta,
            sigma_u2=fit["sigma_u2"],
            tol=tol,
            max_iter=max_iter,
            reml=method.upper() == "REML",
            y_scale=y_scale,
            kind=kind,
            bt=bt,
            bench=bench,
            group_index=group_index,
            weights=weights,
            targets=targets,
            direct=direct,
            direct_weights=direct_weights,
            **arrs,
        )
        return np.asarray(batch_sum), int(batch_failed)

    slices = [slice(b * batch_size, (b + 1) * batch_size) for b in range(n_batches)]
    # process_cpu_count honours CPU affinity, but only exists from Python 3.13.
    n_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    # A refit is a serial optimizer run, so replicates scale across threads, not within one.
    with ThreadPoolExecutor(max(1, min(n_cpus, n_batches))) as pool:
        results = list(pool.map(run, [(keys[s], valid[s]) for s in slices]))
    # Summed in batch order, so the result does not depend on which thread finishes first.
    total, n_failed = np.zeros(mb), 0
    for batch_sum, batch_failed in results:
        total += batch_sum
        n_failed += batch_failed
    return total[:m] / n_reps, n_failed
