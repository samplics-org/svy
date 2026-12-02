import jax
import numpy as np

from scipy.optimize import minimize_scalar

from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh


M, B = 16, 200  # 16 areas fill the kernel's smallest bucket, so its draws are unpadded


def _reml_neg_loglik(log_sigma, X, y, D):
    v = np.exp(2 * log_sigma) + D
    XtVX = X.T @ (X / v[:, None])
    beta = np.linalg.solve(XtVX, X.T @ (y / v))
    r = y - X @ beta
    return 0.5 * (np.sum(np.log(v)) + np.linalg.slogdet(XtVX)[1] + np.sum(r**2 / v))


def _reference_mse(X, D, beta, sigma_u, key):
    sq = np.zeros(M)
    for k in jax.random.split(key, B):
        k1, k2 = jax.random.split(k)
        theta = X @ beta + np.asarray(jax.random.normal(k1, (M,))) * sigma_u
        y = theta + np.asarray(jax.random.normal(k2, (M,))) * np.sqrt(D)
        fit = minimize_scalar(_reml_neg_loglik, bounds=(-10, 10), args=(X, y, D), method="bounded")
        v_u = np.exp(2 * fit.x)
        v = v_u + D
        b = np.linalg.solve(X.T @ (X / v[:, None]), X.T @ (y / v))
        gamma = v_u / v
        sq += (gamma * y + (1 - gamma) * (X @ b) - theta) ** 2
    return sq / B


def test_refits_reach_the_reml_optimum_when_sigma_u_is_near_zero():
    rng = np.random.default_rng(15)
    X = np.column_stack([np.ones(M), rng.normal(size=(M, 2))])
    D = rng.uniform(0.5, 2.0, M)
    beta, sigma_u, key = np.array([1.0, 1.0, -1.0]), 0.005, jax.random.PRNGKey(3)
    mse, n_failed = mse_bootstrap_area_fh(
        X=X,
        D=D,
        beta_hat=beta,
        sigma_u=sigma_u,
        method="REML",
        B=B,
        rng_key=key,
        progress_bar=False,
    )
    assert n_failed == 0
    # Boundary refits stop at sigma_u^2 below 1e-4 against the reference's 1e-9; gamma
    # then differs by under 1e-4, far inside this tolerance.
    np.testing.assert_allclose(mse, _reference_mse(X, D, beta, sigma_u, key), rtol=1e-3)
