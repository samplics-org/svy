import warnings

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize

from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.unit import bootstrap


SIZES = np.array([2, 3, 5, 1, 4, 3, 2, 6])


def _sample(icc, seed, slope=0.5):
    rng = np.random.default_rng(seed)
    area = np.repeat(np.arange(len(SIZES)), SIZES)
    X = np.column_stack([np.ones(len(area)), rng.normal(size=len(area))])
    u = rng.normal(size=len(SIZES)) * np.sqrt(icc)
    y = X @ [1.0, slope] + u[area] + rng.normal(size=len(area)) * np.sqrt(1 - icc)
    return area, X, y


def _dense_reml_nll(sigma_e, sigma_u, area, X, y):
    V = sigma_e**2 * np.eye(len(y)) + sigma_u**2 * (area[:, None] == area[None, :])
    Vi = np.linalg.inv(V)
    A = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(A, X.T @ Vi @ y)
    return 0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ Vi @ r)


def _refit(generating, area, X, y):
    position = np.concatenate([np.arange(n) for n in SIZES])
    y_padded, mask = np.zeros((2, len(SIZES), 8))
    X_padded = np.zeros((len(SIZES), 8, 2))
    y_padded[area, position], mask[area, position], X_padded[area, position] = y, 1.0, X
    data = bootstrap._sample_arrays(jnp.array(X_padded), jnp.array(mask), None, None)
    return bootstrap._refit_lmm(jnp.array(y_padded), generating, data)


@pytest.mark.parametrize("icc", [0.2, 0.5, 0.8])
def test_the_refit_reaches_the_dense_reml_maximum(icc):
    sample = _sample(icc, seed=4)
    beta, sigma_u, sigma_e, converged = _refit((np.sqrt(1 - icc), np.sqrt(icc)), *sample)
    best = min(
        minimize(lambda t: _dense_reml_nll(*np.exp(t), *sample), t0, method="Nelder-Mead").fun
        for t0 in ([-0.5, -0.5], [-0.5, -3.0])
    )
    assert _dense_reml_nll(sigma_e, sigma_u, *sample) == pytest.approx(best, abs=1e-3)
    assert converged


# A slope of 10 or 100 makes the residual variance 1% or 0.01% of the outcome's.
@pytest.mark.parametrize("slope", [0.5, 10.0, 100.0])
@pytest.mark.parametrize("icc", [0.0, 0.5, 0.95, 0.999])
def test_the_refit_reaches_the_maximum_however_the_variance_splits(icc, slope):
    generating = np.sqrt(1 - icc), np.sqrt(icc)
    for seed in range(5):
        sample = _sample(icc, seed, slope)
        _, sigma_u, sigma_e, converged = _refit(generating, *sample)
        best = min(
            minimize(lambda t: _dense_reml_nll(*np.exp(t), *sample), t0, method="Nelder-Mead").fun
            for t0 in (np.log([generating[0], s]) for s in (1.0, 0.1, 0.001))
        )
        # Newton creeps towards sigma_u = 0, where the likelihood is nearly flat.
        assert _dense_reml_nll(sigma_e, sigma_u, *sample) == pytest.approx(best, abs=0.03)
        assert converged


def test_eblup_bootstrap_and_analytical_mse_agree_at_a_high_intra_area_correlation():
    rng = np.random.default_rng(5)
    area, x = np.repeat(np.arange(100), 2), rng.normal(size=200)
    y = 1 + 0.5 * x + (rng.normal(size=100) * 0.95**0.5)[area] + rng.normal(size=200) * 0.05**0.5
    means = pl.DataFrame({"area": np.arange(100), "x": rng.normal(size=100) * 0.3})

    def mean_mse(mse):
        res = UnitLevel(pl.DataFrame({"area": area, "x": x, "y": y})).eblup(
            y="y", x="x", area="area", pop_data=means, mse=mse, n_reps=500, rng=1
        )
        return np.mean([p.mse for p in res.prediction])

    # 500 replicates of 100 areas leave under 1% of Monte Carlo error in the mean.
    assert mean_mse("bootstrap") == pytest.approx(mean_mse("analytical"), rel=0.03)


# The refit is forced to sigma_e = sigma_u = sd(y); the truth then ranges from worse to better.
@pytest.mark.parametrize(
    "generating", [(0.1, 0.1), (3.0, 0.1), (0.5, 0.5), (0.4, 0.9), (0.3, 1.0)]
)
def test_a_refit_less_likely_than_its_generating_values_has_failed(generating, monkeypatch):
    monkeypatch.setattr(
        bootstrap, "fit_lmm_reml_newton", lambda init, *stats: (jnp.zeros(2), 1.0, 1.0)
    )
    sample = _sample(0.9, seed=2)
    *_, converged = _refit(generating, *sample)
    sd = np.std(sample[2])
    gap = _dense_reml_nll(sd, sd, *sample) - _dense_reml_nll(*generating, *sample)
    assert abs(gap - 0.1) > 0.05  # clear of the slack
    assert converged == (gap < 0.1)


def _eblup(icc, **kwargs):
    area, X, y = _sample(icc, seed=1)
    smp = pl.DataFrame({"area": area, "x": X[:, 1], "y": y})
    means = smp.group_by("area", maintain_order=True).agg(pl.col("x").mean())
    UnitLevel(smp).eblup(
        y="y", x="x", area="area", pop_data=means, mse="bootstrap", n_reps=7, rng=1, **kwargs
    )


def _ebp(icc, **kwargs):
    area, X, y = _sample(icc, seed=1)
    smp = pl.DataFrame({"area": area, "x": X[:, 1], "y": y})
    UnitLevel(smp).ebp(
        y="y",
        x="x",
        area="area",
        pop_data=smp.select("area", "x"),
        indicators=Indicator.FGT(line=1.0),
        transformation="none",
        n_mc=5,
        n_reps=7,
        rng=1,
        **kwargs,
    )


FITS = pytest.mark.parametrize("fit", [_eblup, _ebp])


def _convergence_warnings(fit, icc):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(icc)
    return [w for w in caught if "did not converge" in str(w.message)]


@FITS
@pytest.mark.parametrize("icc", [0.0, 0.3, 0.6])
def test_sound_refits_do_not_warn(fit, icc):
    assert _convergence_warnings(fit, icc) == []


@FITS
def test_failed_refits_warn_once_with_their_count_at_the_caller(fit, monkeypatch):
    monkeypatch.setattr(bootstrap, "_LOGLIK_SLACK", -np.inf)
    jax.clear_caches()  # the slack is compiled in
    try:
        (warning,) = _convergence_warnings(fit, 0.3)
    finally:
        jax.clear_caches()
    assert "7 of 7 bootstrap refits" in str(warning.message)
    assert ("mse='analytical'" in warning.message.hint) == (fit is _eblup)
    assert warning.filename == __file__
