"""SAR fits whose correlation is estimated at its limit of 1, where V diverges along the intercept."""

import jax
import numpy as np
import pytest

from scipy.optimize import minimize

from svy_sae.kernels.area.spatial import fit_sar, mse_bootstrap_sar


def _ring(m):
    W = np.zeros((m, m))
    i = np.arange(m)
    W[i, i - 1] = W[i - 1, i] = 0.5
    return W


def _nearest(m, k=4):
    points = np.random.default_rng(99).uniform(size=(m, 2))
    distance = ((points[:, None] - points) ** 2).sum(axis=-1)
    np.fill_diagonal(distance, np.inf)
    W = np.zeros((m, m))
    W[np.arange(m)[:, None], np.argsort(distance, axis=1)[:, :k]] = 1 / k
    return W


def _simulate(W, sigma_u2, seed, rho=0.98):
    """X, y and D with y scaled to unit variance, as `fh` passes them."""
    m, rng = len(W), np.random.default_rng(seed)
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.5, 2.0, m)
    effects = np.linalg.solve(np.eye(m) - rho * W, rng.normal(size=m)) * np.sqrt(sigma_u2)
    y = X @ [10.0, 1.0] + effects + np.sqrt(D) * rng.normal(size=m)
    return X, y / y.std(), D / y.var()


def _reml_loglik(sigma_u2, rho, X, y, D, W):
    """From contrasts orthogonal to X, whose covariance stays finite at rho = 1."""
    m, p = X.shape
    U = np.linalg.qr(X, mode="complete")[0][:, p:]
    Z = np.linalg.solve((np.eye(m) - rho * W).T, U)
    V = sigma_u2 * Z.T @ Z + U.T @ (D[:, None] * U)
    r = U.T @ y
    log_det = np.linalg.slogdet(V)[1] + np.linalg.slogdet(X.T @ X)[1]
    return -0.5 * ((m - p) * np.log(2 * np.pi) + log_det + r @ np.linalg.solve(V, r))


def test_changes_the_size_of_rounding_errors_do_not_change_the_fit():
    W, m = _ring(20), 20
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.5, 2.0, m)
    trend = 6 * np.sin(2 * np.pi * np.arange(m) / m)
    y = X @ [10.0, 1.0] + trend + 0.1 * np.sqrt(D) * rng.normal(size=m)
    y, D = y / y.std(), D / y.var()
    ulps = np.random.default_rng(1).integers(-4, 5, (60, m)) * np.finfo(float).eps
    fits = [fit_sar(X, y * (1 + e), D, W) for e in ulps]
    assert all(fit["converged"] for fit in fits)
    assert all(0.99998 < fit["rho"] <= 1 - 1e-5 for fit in fits)
    sigma_u2 = np.array([fit["sigma_u2"] for fit in fits])
    # The optimizer stops at a gradient of 1e-5, not at the exact maximum.
    np.testing.assert_allclose(sigma_u2, sigma_u2[0], rtol=2e-3)
    for fit in fits:
        np.testing.assert_allclose(fit["pred"], fits[0]["pred"], atol=1e-4)


@pytest.mark.parametrize("sigma_u2", [0.3, 50.0, 1e6])
@pytest.mark.parametrize("W", [_ring(12), _nearest(25)], ids=["ring", "nearest"])
def test_fits_at_the_limit_reach_the_reml_maximum(W, sigma_u2):
    at_limit = 0
    for seed in range(100, 115):
        X, y, D = data = _simulate(W, sigma_u2, seed)
        fit = fit_sar(*data, W)
        assert fit["converged"]
        if fit["rho"] < 0.999:
            continue
        at_limit += 1

        def nll(params):
            return -_reml_loglik(np.exp(2 * params[0]), (1 - 1e-7) * np.tanh(params[1]), *data, W)

        start = [np.log(fit["sigma_u2"]) / 2, 5.0]
        best = -minimize(nll, start, method="Nelder-Mead", options=dict(maxiter=1000)).fun
        # Stopping rho 1e-5 short of 1 costs up to 6e-4 in the log-likelihood.
        assert _reml_loglik(fit["sigma_u2"], fit["rho"], *data, W) > best - 2e-3
    assert at_limit > 0


def test_bootstrap_refits_at_the_limit_converge():
    W = _nearest(25)
    X, _, D = _simulate(W, 50.0, seed=7)
    fit = dict(beta=np.array([0.1, 0.2]), sigma_u2=50 * np.median(D), rho=0.95)
    mse, n_failed = mse_bootstrap_sar(X, D, W, fit, 1000, jax.random.PRNGKey(1))
    assert n_failed == 0
    assert (mse > 0).all()
