"""The Box-Cox lambda, re-estimated in each replicate of the EBP bootstrap."""

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize_scalar

from svy_sae import Poverty, UnitLevel
from svy_sae.kernels.unit import bootstrap
from svy_sae.kernels.unit.ebp import calc_poverty_gap


SIZES = np.array([2, 3, 5, 1, 4, 3, 2, 6, 5, 4])
AREA = np.repeat(np.arange(len(SIZES)), SIZES)
POSITION = np.concatenate([np.arange(n) for n in SIZES])
SIGMAS = 0.8, 0.5


def _transformed(lmbda, seed):
    """Outcomes on the transformed scale, seven standard deviations from the pole."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(len(AREA)), rng.normal(size=len(AREA))])
    center = 7.0 if lmbda == 0 else np.sign(lmbda) * 7.0 - 1 / lmbda
    u = rng.normal(size=len(SIZES)) * SIGMAS[1]
    return X, X @ [center, 0.3] + u[AREA] + rng.normal(size=len(AREA)) * SIGMAS[0]


def _refit_lambda(X, y, lmbda, bounds=(-2.0, 2.0), method="REML"):
    shape = len(SIZES), SIZES.max()
    y_padded, mask, X_padded = np.zeros(shape), np.zeros(shape), np.zeros((*shape, 2))
    y_padded[AREA, POSITION], mask[AREA, POSITION], X_padded[AREA, POSITION] = y, 1.0, X
    data = bootstrap._sample_arrays(jnp.array(X_padded), jnp.array(mask), None, None)
    data |= {"lmbda": lmbda, "lmbda_bounds": bounds}
    *_, estimate, converged = bootstrap._refit_lambda(jnp.array(y_padded), SIGMAS, data, method)
    return float(estimate), bool(converged)


def _dense_profile_nll(lmbda, X, log_y, method):
    """Likelihood criterion at lambda, from dense matrices, with both variances maximized out."""
    c = log_y - log_y.mean()
    z = c if abs(lmbda) < 1e-9 else np.expm1(lmbda * c) / lmbda

    def at(ratio):
        V = np.eye(len(z)) + ratio * (AREA[:, None] == AREA[None, :])
        Vi = np.linalg.inv(V)
        A = X.T @ Vi @ X
        r = z - X @ np.linalg.solve(A, X.T @ Vi @ z)
        if method == "ML":
            return 0.5 * (np.linalg.slogdet(V)[1] + len(z) * np.log(r @ Vi @ r))
        logdets = np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1]
        return 0.5 * (logdets + (len(z) - X.shape[1]) * np.log(r @ Vi @ r))

    interior = minimize_scalar(lambda t: at(np.exp(t)), bounds=(-12, 6), method="bounded")
    return min(at(0.0), interior.fun)


@pytest.mark.parametrize("method", ["REML", "ML"])
@pytest.mark.parametrize("lmbda", [-0.5, 0.0, 0.3, 1.0])
def test_the_refit_lambda_maximizes_the_dense_likelihood(lmbda, method):
    for seed in range(2):
        X, y = _transformed(lmbda, seed)
        log_y = y if lmbda == 0 else np.log(lmbda * y + 1) / lmbda
        estimate, converged = _refit_lambda(X, y, lmbda, method=method)
        grid = np.linspace(-2, 2, 21)
        center = grid[np.argmin([_dense_profile_nll(v, X, log_y, method) for v in grid])]
        best = minimize_scalar(
            _dense_profile_nll,
            bounds=(max(center - 0.2, -2), min(center + 0.2, 2)),
            args=(X, log_y, method),
            method="bounded",
        ).fun
        # Losing 1e-4 of log-likelihood puts lambda within 0.015 of its standard errors.
        loss = _dense_profile_nll(estimate, X, log_y, method)
        assert loss == pytest.approx(best, abs=1e-4)
        assert converged


def test_the_refit_lambda_stops_at_the_bounds():
    X, y = _transformed(1.0, 0)
    free, _ = _refit_lambda(X, y, 1.0)
    below = (free - 1.0, free - 0.5)
    assert _refit_lambda(X, y, 1.0, below)[0] == pytest.approx(below[1], abs=1e-4)


def test_a_lambda_less_likely_than_the_generating_one_counts_as_failed():
    X, y = _transformed(1.0, 0)
    assert not _refit_lambda(X, y, 1.0, bounds=(-30.0, -29.0))[1]


@pytest.mark.parametrize("lmbda", [-0.5, 0.5])
def test_a_draw_past_the_pole_leaves_the_refit_usable(lmbda):
    X, y = _transformed(lmbda, 0)
    y[3] = -1.01 / lmbda  # lambda y + 1 is just below 0
    estimate, converged = _refit_lambda(X, y, lmbda)
    assert -2 < estimate < 2
    assert converged


def _survey():
    rng = np.random.default_rng(3)
    area, x = np.repeat(np.arange(12), 40), rng.normal(size=480)
    y = np.exp(4 + 0.3 * x + (rng.normal(size=12) * 0.2)[area] + rng.normal(size=480) * 0.4)
    census = pl.DataFrame({"area": area, "x": x})
    return census.with_columns(y=pl.Series(y)).filter(np.arange(480) % 40 < 6), census


def _ebp(sample, census, n_reps=30, **kwargs):
    res = UnitLevel(sample).ebp(
        y="y",
        x="x",
        area="area",
        pop_data=census,
        indicators=Poverty(line=40.0, measures="headcount"),
        n_mc=20,
        n_reps=n_reps,
        rng=1,
        progress_bar=False,
        **kwargs,
    )
    lmbda = (
        res.diagnostics.test("boxcox_lambda").statistic if "transformation" not in kwargs else 0
    )
    return np.array([(p.pred, p.mse) for p in res.prediction]).T, lmbda


def test_only_an_estimated_lambda_is_re_estimated():
    data = _survey()
    (pred, mse), lmbda = _ebp(*data)
    (pred_fixed, mse_fixed), _ = _ebp(*data, boxcox_param=lmbda)
    (_, mse_pinned), _ = _ebp(*data, boxcox_bounds=(lmbda - 1e-6, lmbda + 1e-6))

    np.testing.assert_allclose(pred, pred_fixed, rtol=1e-12)
    # Bounds that leave lambda no room must give the MSE of a known lambda.
    np.testing.assert_allclose(mse_pinned, mse_fixed, rtol=1e-3)
    assert np.max(np.abs(mse / mse_fixed - 1)) > 0.02


def test_a_fixed_lambda_of_zero_gives_the_mse_of_the_log():
    data = _survey()
    fixed, _ = _ebp(*data, boxcox_param=0.0)
    log, _ = _ebp(*data, transformation="log")
    np.testing.assert_allclose(fixed, log, rtol=1e-12)


@pytest.mark.slow
def test_lambda_adds_to_the_mse_what_it_adds_in_simulation():
    n_areas, n, size, lmbda, line = 15, 5, 80, 0.5, 100 * np.exp(-0.54)
    rng = np.random.default_rng(11)
    x = rng.normal(size=(n_areas, size))
    beta, sigma_u, sigma_e = np.array([18.0, 1.5]), 0.9, 2.4
    census = pl.DataFrame({"area": np.repeat(np.arange(n_areas), size), "x": x.ravel()})
    sampled = np.tile(np.arange(size) < n, n_areas)

    def errors(y, **kwargs):
        sample = census.with_columns(y=pl.Series(y.ravel())).filter(sampled)
        res = UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            indicators=Poverty(line=line, measures="gap"),
            n_mc=50,
            n_reps=0,
            rng=1,
            **kwargs,
        )
        return np.array([p.pred for p in res.prediction]) - np.mean(
            np.maximum(1 - y / line, 0), axis=1
        )

    squared = np.zeros((2, 700))
    for r in range(700):
        t = beta[0] + beta[1] * x + rng.normal(size=(n_areas, 1)) * sigma_u
        y = (lmbda * (t + rng.normal(size=t.shape) * sigma_e) + 1) ** (1 / lmbda)
        squared[:, r] = [np.mean(errors(y, **k) ** 2) for k in ({}, {"boxcox_param": lmbda})]
    simulated = squared[0].mean() / squared[1].mean()

    X = jnp.dstack([jnp.ones(x.shape), x])
    known, estimated = (
        bootstrap.mse_bootstrap_ebp(
            jax.random.PRNGKey(5),
            2000,
            50,
            X[:, :n],
            jnp.ones((n_areas, n)),
            X,
            jnp.ones(x.shape),
            jnp.arange(n_areas),
            jnp.array(beta),
            sigma_u,
            sigma_e,
            lmbda,
            0.0,
            [("gap", calc_poverty_gap, line)],
            progress_bar=False,
            lambda_bounds=bounds,
        )[0]["gap"].mean()
        for bounds in (None, (-2.0, 2.0))
    )
    # Three Monte Carlo standard errors, 0.024 and 0.014. A known lambda gives 1, 0.14 away.
    assert estimated / known == pytest.approx(simulated, abs=0.085)
