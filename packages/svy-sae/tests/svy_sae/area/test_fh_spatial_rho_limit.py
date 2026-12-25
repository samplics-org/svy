"""SAR fits with rho estimated at 1, where V diverges but the REML likelihood does not."""

import math

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize

from svy.errors import ModelError
from svy_sae import SAR, AreaLevel, PairsProx
from svy_sae.kernels.area.spatial import (
    _RHO_MAX,
    _fixed,
    _loss,
    _padded,
    fit_sar,
    mse_bootstrap_sar,
)
from svy_sae.results import BOUNDARY_TOL


M = 20
EPS = np.finfo(float).eps


def _ring(m):
    W = np.zeros((m, m))
    i = np.arange(m)
    W[i, i - 1] = W[i - 1, i] = 0.5
    return W


def _nearest(m, k=4):
    """Each area's k nearest neighbours, a W that is not symmetric."""
    points = np.random.default_rng(99).uniform(size=(m, 2))
    distance = ((points[:, None] - points) ** 2).sum(axis=-1)
    np.fill_diagonal(distance, np.inf)
    W = np.zeros((m, m))
    W[np.arange(m)[:, None], np.argsort(distance, axis=1)[:, :k]] = 1 / k
    return W


def _smooth_sample():
    """Effects that vary smoothly around the ring, which rho -> 1 fits best."""
    rng = np.random.default_rng(0)
    x, D = rng.normal(size=M), rng.uniform(0.5, 2.0, M)
    effects = 6 * np.sin(2 * np.pi * np.arange(M) / M)
    y = 10 + x + effects + 0.1 * np.sqrt(D) * rng.normal(size=M)
    return np.column_stack([np.ones(M), x]), y / y.std(), D / y.var()


def _eliminate(A, B):
    """det(A) and A^-1 B in exact arithmetic."""
    n, det = len(A), Fraction(1)
    rows = [list(a) + list(b) for a, b in zip(A, B)]
    for i in range(n):
        pivot = next(r for r in range(i, n) if rows[r][i])
        if pivot != i:
            rows[i], rows[pivot], det = rows[pivot], rows[i], -det
        det *= rows[i][i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for r in range(n):
            if r != i and rows[r][i]:
                rows[r] = [a - rows[r][i] * b for a, b in zip(rows[r], rows[i])]
    return det, [row[n:] for row in rows]


def _product(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def _transpose(A):
    return [list(col) for col in zip(*A)]


def _exact_reml(X, y, D, W, sigma_u2, rho):
    """The negative REML log-likelihood from its definition, V inverted without rounding."""
    X, W = ([[Fraction(float(v)) for v in row] for row in A] for A in (X, W))
    y = [[Fraction(float(v))] for v in y]
    m, p, identity = len(X), len(X[0]), np.eye(len(X), dtype=int).tolist()
    B = [[i - Fraction(rho) * w for i, w in zip(*rows)] for rows in zip(identity, W)]
    _, cov = _eliminate(_product(_transpose(B), B), identity)
    V = [[Fraction(sigma_u2) * c for c in row] for row in cov]
    for i in range(m):
        V[i][i] += Fraction(float(D[i]))
    det_V, Vi_X = _eliminate(V, X)
    _, Vi_y = _eliminate(V, y)
    det_A, beta = _eliminate(_product(_transpose(X), Vi_X), _product(_transpose(X), Vi_y))
    fitted = _product(X, beta)
    quad = sum((a[0] - b[0]) * c[0] for a, b, c in zip(y, fitted, Vi_y))
    # Logs of numerator and denominator apart, as the ratio can overflow a float.
    log_det = sum(math.log(d.numerator) - math.log(d.denominator) for d in (det_V, det_A))
    return 0.5 * ((m - p) * math.log(2 * math.pi) + log_det + float(quad))


@pytest.mark.parametrize("sigma_u2", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("gap", [0.5, 1e-3, 1e-5, 1e-7])
def test_reml_likelihood_keeps_its_digits_near_the_limit(gap, sigma_u2):
    X = np.column_stack([np.ones(6), [0.0, 2, 1, 5, 3, 4]])
    y, D, W = np.array([1.0, 3, 2, 6, 5, 3]), np.array([0.5, 1, 2, 1, 0.25, 1]), _ring(6)
    arrays, _, _ = _padded(X, y, D, W)
    params = jnp.array([np.log(sigma_u2) / 2, np.arctanh((1 - gap) / _RHO_MAX)])
    got = _loss(params, *_fixed(**arrays), True)
    # I - rho W keeps a relative precision of eps / (1 - rho).
    expected = _exact_reml(X, y, D, W, sigma_u2, 1 - gap)
    assert float(got) == pytest.approx(expected, rel=1e-13, abs=50 * EPS / gap)


def test_rounding_errors_in_y_do_not_change_the_fit():
    X, y, D = _smooth_sample()
    ulps = np.random.default_rng(1).integers(-4, 5, (60, M)) * EPS
    fits = [fit_sar(X, y * (1 + e), D, _ring(M)) for e in ulps]
    assert all(fit["converged"] for fit in fits)
    assert min(fit["rho"] for fit in fits) > 1 - 1e-5
    arrays, _, _ = _padded(X, y, D, _ring(M))
    loss = [float(_loss(fit["params"], *_fixed(**arrays), True)) for fit in fits]
    # The optimizer stops at a gradient of 1e-5 per area, 2e-4 in all. The log-likelihood is then
    # that close to its maximum, and log sigma_u, of curvature 13 here, within 2e-5.
    np.testing.assert_allclose(loss, min(loss), rtol=0, atol=2e-4)
    sigma_u2 = np.array([fit["sigma_u2"] for fit in fits])
    np.testing.assert_allclose(sigma_u2, sigma_u2[0], rtol=1e-4)


def _reml_loglik(sigma_u2, rho, X, y, D, W):
    """From contrasts orthogonal to X, whose covariance stays finite as rho -> 1."""
    m, p = X.shape
    U = np.linalg.qr(X, mode="complete")[0][:, p:]
    Z = np.linalg.solve((np.eye(m) - rho * W).T, U)
    V = sigma_u2 * Z.T @ Z + U.T @ (D[:, None] * U)
    r = U.T @ y
    log_det = np.linalg.slogdet(V)[1] + np.linalg.slogdet(X.T @ X)[1]
    return -0.5 * ((m - p) * np.log(2 * np.pi) + log_det + r @ np.linalg.solve(V, r))


@pytest.mark.parametrize("sigma_u2", [0.3, 50.0, 1e6])
@pytest.mark.parametrize("W", [_ring(12), _nearest(25)], ids=["ring", "nearest"])
def test_fits_at_the_limit_reach_the_reml_maximum(W, sigma_u2):
    m, at_limit = len(W), 0
    for seed in range(100, 115):
        rng = np.random.default_rng(seed)
        X = np.column_stack([np.ones(m), rng.normal(size=m)])
        D = rng.uniform(0.5, 2.0, m)
        effects = np.linalg.solve(np.eye(m) - 0.98 * W, rng.normal(size=m)) * np.sqrt(sigma_u2)
        y = X @ [10.0, 1.0] + effects + np.sqrt(D) * rng.normal(size=m)
        data = X, y / y.std(), D / y.var(), W
        fit = fit_sar(*data)
        assert fit["converged"]
        if fit["rho"] < 0.999:
            continue
        at_limit += 1

        def loss(params):
            return -_reml_loglik(np.exp(2 * params[0]), (1 - 1e-7) * np.tanh(params[1]), *data)

        start = [np.log(fit["sigma_u2"]) / 2, 5.0]
        best = -minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=1000)).fun
        # The optimizer stops at a gradient of 1e-5 per area.
        got = _reml_loglik(fit["sigma_u2"], min(fit["rho"], 1 - 1e-7), *data)
        assert got > best - 1e-5 * m
    assert at_limit > 0


def test_bootstrap_refits_at_the_limit_converge():
    X, y, D = _smooth_sample()
    W = _ring(M)
    mse, n_failed = mse_bootstrap_sar(X, D, W, fit_sar(X, y, D, W), 200, jax.random.PRNGKey(1))
    assert n_failed == 0
    assert (mse > 0).all()


def test_variance_at_zero_with_rho_at_its_limit_converges():
    # Rounding decides the likelihood where sigma_u^2 and 1 - rho both vanish, as they do here.
    m, rng = 7, np.random.default_rng(53)
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.3, 1.5, m)
    y = X @ [10, 1] + np.linalg.solve(np.eye(m) - 0.995 * _ring(m), 0.1 * rng.normal(size=m))
    y = y + np.sqrt(D) * rng.normal(size=m)
    y, D = y / y.std(), D / y.var()
    for e in rng.integers(-4, 5, (30, m)) * EPS:
        fit = fit_sar(X, y * (1 + e), D, _ring(m), "ML")
        assert fit["converged"]
        assert fit["sigma_u2"] < BOUNDARY_TOL * np.median(D)


def _fh(**kw):
    X, y, D = _smooth_sample()
    i = np.arange(M)
    pairs = pl.DataFrame({"a": np.r_[i, i], "b": np.r_[(i + 1) % M, (i - 1) % M]})
    return AreaLevel(pl.DataFrame({"a": i, "x": X[:, 1], "y": y, "D": D})).fh(
        y="y",
        x="x",
        area="a",
        variance="D",
        random=SAR(PairsProx(neighbors=pairs, area="a", neighbor="b")),
        **kw,
    )


@pytest.mark.filterwarnings("ignore::svy.errors.ModelWarning")
def test_only_the_variance_has_a_standard_error_at_the_limit():
    res = _fh()
    assert res.component("area").se > 0
    assert res.component("rho_spatial").se is None


def test_a_fit_stopped_short_of_the_limit_still_raises():
    with pytest.raises(ModelError, match="Optimization failed"):
        _fh(max_iter=0)
