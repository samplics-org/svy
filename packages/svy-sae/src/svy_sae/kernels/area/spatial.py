"""Fay-Herriot with SAR area effects: V = G + diag(D), G^-1 = (I - rho W)'(I - rho W) / sigma_u^2.

- V is never formed: V^-1 = D^-1 M^-1 G^-1 with M = G^-1 + D^-1.
- log|I - rho W| from the eigenvalues of W (Ord 1975), which are complex when W is not.
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from jax import hessian

from svy_sae.kernels._shapes import pad
from svy_sae.kernels.area._bfgs import minimize_restarted
from svy_sae.kernels.area._reporting import (
    AreaOptions,
    benchmark_arrays,
    reported_estimate,
    reported_truth,
)
from svy_sae.kernels.bootstrap import BootstrapModel, bootstrap_mse


#: Dense O(m^3) algebra makes power-of-two padding cost up to 8x; multiples of 32 cap it near 1.3x.
_AREA_STEP = 32


def _bucket(m: int) -> int:
    return -(-m // _AREA_STEP) * _AREA_STEP


#: |rho| stays this far below 1, where a row-standardized W makes I - rho W singular. Closer,
#: it has too few correct digits left; the MSE is off by about this much.
_RHO_GAP = 1e-5


def _components(params):
    """sigma_u^2 and rho."""
    return jnp.exp(2 * params[0]), (1 - _RHO_GAP) * jnp.tanh(params[1])


def _factor(params, D, WW, S):
    """G^-1 and the Cholesky of M; (I - rho W)'(I - rho W) = I - rho (W + W') + rho^2 W'W."""
    sigma_u2, rho = _components(params)
    idx = jnp.arange(D.shape[0])
    G_inv = (rho**2 * WW - rho * S).at[idx, idx].add(1.0) / sigma_u2
    return G_inv, jnp.linalg.cholesky(G_inv.at[idx, idx].add(1.0 / D))


def _log_det_V(params, L, D, lam_re, lam_im, w):
    sigma_u2, rho = _components(params)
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
    G_inv, L = _factor(params, D, WW, S)
    # Not D^-1 - D^-1 M^-1 D^-1, which cancels along the intercept as rho -> 1.
    Vi_Xy = jsl.cho_solve((L, True), G_inv @ jnp.column_stack([X, y])) / D[:, None]
    Vi_X, Vi_y = Vi_Xy[:, :-1], Vi_Xy[:, -1]
    XtViX = X.T @ Vi_X + jnp.diag(jnp.where(cmask, 0.0, 1.0))
    L_x = jnp.linalg.cholesky(XtViX)
    beta = jsl.cho_solve((L_x, True), X.T @ Vi_y)
    return L, L_x, beta, Vi_y - Vi_X @ beta


def _loss(params, X, y, D, WW, S, lam_re, lam_im, w, cmask, reml):
    L, L_x, beta, Vi_r = _solve(params, X, y, D, WW, S, cmask)
    quad = (y - X @ beta) @ Vi_r
    log_det_V = _log_det_V(params, L, D, lam_re, lam_im, w)
    n, p = jnp.sum(w), jnp.sum(cmask)
    if reml:
        log_det_A = 2.0 * jnp.sum(jnp.log(jnp.diag(L_x)))
        return 0.5 * ((n - p) * jnp.log(2 * jnp.pi) + log_det_V + log_det_A + quad)
    return 0.5 * (n * jnp.log(2 * jnp.pi) + log_det_V + quad)


def _posterior_var(params, D, WW, S):
    """Var(theta | y) per area: M is the precision of the area effects given y."""
    _, L = _factor(params, D, WW, S)
    return jnp.diag(jsl.cho_solve((L, True), jnp.eye(D.shape[0])))


def _gls(params, X, y, D, WW, S, cmask):
    _, L_x, beta, Vi_r = _solve(params, X, y, D, WW, S, cmask)
    # G V^-1 = I - D V^-1, so the area effects need no G.
    pred = y - D * Vi_r
    beta_cov = jsl.cho_solve((L_x, True), jnp.eye(L_x.shape[0]))
    return beta, beta_cov, pred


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
    # Covariance of (log sigma_u, atanh(rho / (1 - gap))) from the observed information.
    cov_params = jnp.linalg.inv(hessian(_loss)(x, X, y, *structure, reml))
    pred_var = _posterior_var(x, D, WW, S)
    ml_loglik = -_loss(x, X, y, *structure, False)
    return x, converged, beta, beta_cov, pred, pred_var, cov_params, ml_loglik


def prepare_sar_W(W) -> dict:
    """Precompute W'W, W + W' and eigenvalues of W once so fits/bootstraps reuse them."""
    m = W.shape[0]
    mb = _bucket(m)
    lam = np.linalg.eigvals(W)
    return dict(
        WW=pad(W.T @ W, (mb, mb)),
        S=pad(W + W.T, (mb, mb)),
        lam_re=pad(lam.real, (mb,)),
        lam_im=pad(lam.imag, (mb,)),
        mb=mb,
    )


def _padded(X, y, D, W, prepared_W=None):
    m, p = np.shape(X)
    w_info = prepare_sar_W(W) if prepared_W is None else prepared_W
    mb, pb = w_info["mb"], max(4, 1 << (p - 1).bit_length())
    return (
        dict(
            X=pad(X, (mb, pb)),
            y=pad(y, (mb,)),
            D=pad(D, (mb,), fill=1.0),
            WW=w_info["WW"],
            S=w_info["S"],
            lam_re=w_info["lam_re"],
            lam_im=w_info["lam_im"],
            w=pad(np.ones(m), (mb,)),
            cmask=np.arange(pb) < p,
        ),
        m,
        p,
    )


def fit_sar(X, y, D, W, method="REML", tol=1e-5, max_iter=100, prepared_W=None):
    """REML/ML fit; returns a dict of NumPy results on the inputs' scale."""
    arrs, m, p = _padded(X, y, D, W, prepared_W=prepared_W)
    x, converged, beta, beta_cov, pred, pred_var, cov_params, ml_loglik = _fit_jit(
        **arrs, tol=tol, max_iter=max_iter, reml=method.upper() == "REML"
    )
    sigma_u2, rho = _components(x)
    to_rho = np.array([1.0, (1 - _RHO_GAP) * (1 - np.tanh(x[1]) ** 2)])
    return dict(
        converged=bool(converged),
        sigma_u2=float(sigma_u2),
        rho=float(rho),
        params=np.asarray(x),
        cov_params=np.asarray(cov_params) * np.outer(to_rho, to_rho),  # of (log sigma_u, rho)
        beta=np.asarray(beta)[:p],
        beta_cov=np.asarray(beta_cov)[:p, :p],
        pred=np.asarray(pred)[:m],
        pred_var=np.asarray(pred_var)[:m],
        ml_loglik=float(ml_loglik),
    )


def mse_sar(X, D, W, sigma_u2, rho, method="REML"):
    """Second-order MSE of the spatial EBLUP (Singh, Shukla and Kundu 2005), and Var(rho).

    It diverges as sigma_u^2 -> 0, |rho| -> 1 or Var(rho) grows; `mse_sar_at_limits` does not.
    """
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
    g3 = D2 * (
        info_inv[0, 0] * np.sum((ViAVi[0] @ dV[0]) * Vi, axis=1)
        + info_inv[1, 1] * np.sum((ViAVi[1] @ dV[1]) * Vi, axis=1)
        + 2 * info_inv[0, 1] * np.sum((ViAVi[0] @ dV[1]) * Vi, axis=1)
    )
    # Second derivative of V in E[g1(psi_hat)]; zero when V is linear in psi (d2V[0][0] == 0).
    g4 = D2 * (
        info_inv[0, 1] * np.sum((Vi @ d2V[0][1]) * Vi, axis=1)
        + 0.5 * info_inv[1, 1] * np.sum((Vi @ d2V[1][1]) * Vi, axis=1)
    )
    mse = g1 + g2 + 2 * g3 - g4
    if method.upper() == "ML":
        # First-order ML bias of psi: the inverse information times the expected ML score.
        bias = -0.5 * info_inv @ np.array([np.trace(Q @ X.T @ M @ X) for M in ViAVi])
        mse = mse - D2 * sum(bias[d] * np.diag(ViAVi[d]) for d in range(2))
    return mse, info_inv[1, 1]


def mse_sar_at_limits(X, D, W, sigma_u2, rho):
    """MSE of the spatial EBLUP that stays finite as sigma_u^2 -> 0 and |rho| -> 1.

    - g1 + g2 + 2 g3 with beta estimated in g3 (Kackar and Harville 1984).
    - No curvature or ML bias term: both expand around estimates inside their range.
    """
    m, p = X.shape
    rho = np.clip(rho, -1 + _RHO_GAP, 1 - _RHO_GAP)
    B = np.eye(m) - rho * W
    # P = U Pc U' on contrasts U'X = 0, which drop the intercept: V diverges along it at rho = 1.
    U = np.linalg.qr(X, mode="complete")[0][:, p:]
    Z = np.linalg.solve(B.T, U)
    dA = Z.T @ W @ np.linalg.solve(B, Z)
    # U'(dV)U in sigma_u^2 and rho, the latter over sigma_u^2: g3 does not depend on the scale.
    # One residual degree of freedom identifies sigma_u^2 alone.
    dV = [Z.T @ Z, dA + dA.T][: m - p]
    DU = D[:, None] * U
    Pc = np.linalg.inv(U.T @ DU + sigma_u2 * dV[0])
    PdV = [Pc @ Vd for Vd in dV]
    info_inv = np.linalg.inv(0.5 * np.array([[np.sum(Pi * Pj.T) for Pj in PdV] for Pi in PdV]))

    g12 = D - np.sum((DU @ Pc) * DU, axis=1)
    DPdV = [DU @ Pc @ Vd for Vd in dV]
    g3 = sum(
        info_inv[d, e] * np.sum((DPdV[d] @ Pc) * DPdV[e], axis=1)
        for d in range(len(dV))
        for e in range(len(dV))
    )
    return g12 + 2 * g3


def _simulate(params, key, data, options):
    beta, sigma_u2, B_inv = params
    w = data["w"]
    k1, k2 = jax.random.split(key)
    theta = data["X"] @ beta + B_inv @ (jax.random.normal(k1, w.shape) * jnp.sqrt(sigma_u2))
    # Padded areas must carry y = 0, or they would add to the quadratic form.
    y = (theta + jax.random.normal(k2, w.shape) * jnp.sqrt(data["D"])) * w
    return reported_truth(theta, data, options), y


def _refit(y, data, options):
    X, D, WW, S, cmask = (data[k] for k in ("X", "D", "WW", "S", "cmask"))
    structure = (D, WW, S, data["lam_re"], data["lam_im"], data["w"], cmask)
    x, converged = _fit_core(X, y, *structure, data["tol"], data["max_iter"], options.reml)
    beta, _, pred = _gls(x, X, y, D, WW, S, cmask)
    s2 = None if options.kind == "none" else _posterior_var(x, D, WW, S)
    # Dropped by the compiler unless a second level uses it.
    sigma_u2, rho = _components(x)
    refitted = beta, sigma_u2, jnp.linalg.inv(jnp.eye(D.shape[0]) - rho * data["W"])
    return reported_estimate(pred, s2, y, data, options), converged, refitted


_MODEL = BootstrapModel(_simulate, _refit, vectorize=False)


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
    prepared_W=None,
    double=False,
):
    """Parametric bootstrap MSE (Molina, Salvati and Pratesi 2009).

    With a transformation (`kind`) or a `benchmark`, the MSE is on the original scale;
    otherwise on the model scale divided by `y_scale`. Also returns the number of refits
    that did not converge.
    """
    data, m, _ = _padded(X, np.zeros(len(D)), D, W, prepared_W=prepared_W)
    data.pop("y")
    mb = data["w"].shape[0]
    bench, direct, arrays = benchmark_arrays(benchmark, mb, lambda a: pad(np.asarray(a), (mb,)))
    data |= dict(rows=data["w"] > 0, y_scale=y_scale, tol=tol, max_iter=max_iter, **arrays)
    data["W"] = pad(W, (mb, mb))
    beta = pad(fit["beta"], (data["X"].shape[1],))
    B_inv = pad(np.linalg.inv(np.eye(m) - fit["rho"] * W), (mb, mb))
    mse, n_failed, *_ = bootstrap_mse(
        _MODEL,
        (beta, fit["sigma_u2"], B_inv),
        data,
        AreaOptions(method.upper() == "REML", kind, bt, bench, direct),
        jax.random.split(rng_key, n_reps),
        batch_size=batch_size,
        double=double,
    )
    return mse[:m], n_failed
