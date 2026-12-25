import warnings

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from scipy.stats import chi2

from svy.errors import ModelWarning, UsageError
from svy_sae import AR1, SAR, AreaLevel, LogTransform, PairsProx, UnitLevel
from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh
from svy_sae.kernels.area.fit import fit_fay_herriot_reml
from svy_sae.kernels.area.spatial import fit_sar, mse_bootstrap_sar
from svy_sae.kernels.bootstrap import _run_batch


BETA = np.array([0.3, 0.6])
KEY = jax.random.PRNGKey(5)
TIGHT = dict(tol=1e-10, max_iter=500)


def _balanced_mse(sigma_u2, m, p=2, n=4000):
    """Average MSE of the REML EBLUP at D = 1 for each sigma_u2, by chi-square quadrature."""
    k = m - p
    rss = (np.atleast_1d(sigma_u2)[:, None] + 1) * chi2.ppf((np.arange(n) + 0.5) / n, k)
    shrink = 1 / (np.maximum(rss / k - 1, 0) + 1)
    expected = 2 / (np.atleast_1d(sigma_u2)[:, None] + 1) * shrink * rss - shrink**2 * rss
    return 1 - expected.mean(axis=1) / m


def _refitted(sigma_u2, m, p=2, n=4000):
    k = m - p
    return np.maximum((sigma_u2 + 1) * chi2.ppf((np.arange(n) + 0.5) / n, k) / k - 1, 0)


@pytest.mark.parametrize("m, sigma_u2", [(15, 1.0), (30, 0.5), (100, 0.5)])
def test_matches_quadrature_for_equal_variances(m, sigma_u2):
    x = np.random.default_rng(1).normal(size=m)
    X = np.column_stack([np.ones(m), x])
    args = (X, np.ones(m), BETA, np.sqrt(sigma_u2), "REML", 4000, KEY)
    mse = mse_bootstrap_area_fh(*args, progress_bar=False, double=True)[0].mean()
    u = _balanced_mse(sigma_u2, m)[0]
    v = _balanced_mse(_refitted(sigma_u2, m), m).mean()
    # The Monte Carlo standard error is 1% or less here; u alone is 4% to 11% lower.
    assert mse == pytest.approx(u**2 / v, rel=0.03)


M, M_OUT, R = 16, 4, 7
_rng = np.random.default_rng(3)
X_ALL = np.column_stack([np.ones(M + M_OUT), _rng.normal(size=M + M_OUT)])
X, X_OUT = X_ALL[:M], X_ALL[M:]
D = _rng.uniform(0.4, 1.6, M)
# Large enough that no refit puts it at zero, where the optimizer's stopping point is arbitrary.
SIGMA_U = 2.0
RING = np.zeros((M, M))
RING[np.arange(M), np.arange(M) - 1] = RING[np.arange(M) - 1, np.arange(M)] = 0.5


def _normal(key, n):
    return np.asarray(jax.random.normal(key, (n,)))


def _simulate_fh(params, key):
    beta, sigma_u = params
    k1, k2, k3 = jax.random.split(key, 3)
    effects = np.concatenate([_normal(k1, M), _normal(k3, M_OUT)]) * sigma_u
    theta = X_ALL @ beta + effects
    return theta, theta[:M] + _normal(k2, M) * np.sqrt(D)


def _fit_fh(y):
    fit = fit_fay_herriot_reml(jnp.zeros(3), jnp.array(X), jnp.array(y), jnp.array(D), **TIGHT)
    beta, sigma_u = np.asarray(fit.params[:-1]), float(np.exp(fit.params[-1]))
    pred = X_ALL @ beta
    pred[:M] += sigma_u**2 / (sigma_u**2 + D) * (y - pred[:M])
    return pred, (beta, sigma_u)


def _simulate_sar(params, key):
    beta, sigma_u2, rho = params
    k1, k2 = jax.random.split(key)
    effects = np.linalg.solve(np.eye(M) - rho * RING, _normal(k1, M) * np.sqrt(sigma_u2))
    theta = X @ beta + effects
    return theta, theta + _normal(k2, M) * np.sqrt(D)


def _fit_sar(y):
    fit = fit_sar(X, y, D, RING, **TIGHT)
    return fit["pred"], (fit["beta"], fit["sigma_u2"], fit["rho"])


def _by_hand(simulate, fit, params, truth=lambda theta: theta, estimate=lambda pred, y: pred):
    """Both levels in a loop, the inner one on the next replicate's draws."""
    keys = jax.random.split(KEY, R)
    u = v = 0.0
    for b in range(R):
        theta, y = simulate(params, keys[b])
        pred, refitted = fit(y)
        u = u + (estimate(pred, y) - truth(theta)) ** 2 / R
        theta, y = simulate(refitted, keys[(b + 1) % R])
        pred, _ = fit(y)
        v = v + (estimate(pred, y) - truth(theta)) ** 2 / R
    return u**2 / v


# Both sides solve each refit to a gradient of 1e-10 per area.
def _assert_refits_agree(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def _fh_kernel(n_reps=R, **kw):
    kw = dict(progress_bar=False, double=True, **TIGHT) | kw
    return mse_bootstrap_area_fh(X, D, BETA, SIGMA_U, "REML", n_reps, KEY, **kw)


def _sar_kernel(n_reps=R, **kw):
    fit = dict(beta=BETA, sigma_u2=SIGMA_U**2, rho=0.6)
    return mse_bootstrap_sar(X, D, RING, fit, n_reps, KEY, **(dict(double=True) | TIGHT | kw))


def test_fh_matches_both_levels_written_out():
    _assert_refits_agree(
        _fh_kernel(X_out=X_OUT)[0], _by_hand(_simulate_fh, _fit_fh, (BETA, SIGMA_U))
    )


def test_sar_matches_both_levels_written_out():
    expected = _by_hand(_simulate_sar, _fit_sar, (BETA, SIGMA_U**2, 0.6))
    _assert_refits_agree(_sar_kernel()[0], expected)


def test_both_levels_back_transform():
    expected = _by_hand(
        _simulate_fh, _fit_fh, (BETA, SIGMA_U), truth=np.exp, estimate=lambda pred, y: np.exp(pred)
    )
    _assert_refits_agree(_fh_kernel(X_out=X_OUT, kind="log", bt="naive")[0], expected)


def test_both_levels_benchmark_to_their_own_direct_estimates():
    # All areas together, equal sizes; the kernel takes the target less the observed directs.
    benchmark = SimpleNamespace(
        method="raking",
        targets=np.zeros(1),
        group_index=np.zeros(M, dtype=int),
        weights=np.full(M, 1 / M),
        direct_weights=np.full(M, 1 / M),
    )

    def shifted(pred, y):
        return pred[:M] + y.mean() - pred[:M].mean()

    expected = _by_hand(
        _simulate_fh, _fit_fh, (BETA, SIGMA_U), truth=lambda theta: theta[:M], estimate=shifted
    )
    _assert_refits_agree(_fh_kernel(benchmark=benchmark)[0], expected)


@pytest.mark.parametrize("kernel", [_fh_kernel, _sar_kernel])
def test_result_does_not_depend_on_the_batches(kernel):
    whole, _ = kernel(batch_size=R)
    for batch_size in (3, 50):
        np.testing.assert_allclose(kernel(batch_size=batch_size)[0], whole, rtol=1e-12)


@pytest.mark.parametrize("kernel", [_fh_kernel, _sar_kernel])
def test_failed_refits_count_at_both_levels(kernel):
    assert kernel(max_iter=0)[1] == 2 * R


@pytest.mark.parametrize("kernel", [_fh_kernel, _sar_kernel])
def test_number_of_replicates_does_not_recompile(kernel):
    kernel(n_reps=2, batch_size=8)
    compiled = _run_batch._cache_size()
    kernel(n_reps=13, batch_size=8)
    assert _run_batch._cache_size() == compiled


N = 20
AREAS = np.arange(1, N + 1)
PAIRS = pl.DataFrame(
    {"from": np.r_[AREAS, AREAS], "to": np.r_[np.roll(AREAS, 1), np.roll(AREAS, -1)]}
)
SPATIAL = SAR(PairsProx(neighbors=PAIRS, area="from", neighbor="to"))
RANDOM = {"fh": {}, "sar": dict(random=SPATIAL)}
MODELS = pytest.mark.parametrize("model", ["fh", "sar"])


def _fit(model, effects=1.0, mse="double_bootstrap", **kw):
    rng = np.random.default_rng(0)
    x, D = rng.normal(size=N), rng.uniform(0.5, 2.0, N)
    effects = effects * rng.normal(size=N) if np.isscalar(effects) else effects
    y = 10 + x + effects + 0.1 * np.sqrt(D) * rng.normal(size=N)
    data = pl.DataFrame({"area": AREAS, "y": y, "x": x, "D": D})
    kw = dict(n_reps=12, rng=1, progress_bar=False) | RANDOM[model] | kw
    return AreaLevel(data).fh(y="y", x="x", area="area", variance="D", mse=mse, **kw)


def _mse(result):
    return np.array([p.mse for p in result.prediction])


@MODELS
def test_fit_reports_the_double_bootstrap(model):
    result = _fit(model, effects=3.0)
    assert "MSE: Double Bootstrap" in result.model_type
    assert (_mse(result) > 0).all()
    single = _fit(model, effects=3.0, mse="bootstrap")
    assert not np.allclose(_mse(result), _mse(single), rtol=1e-3)
    assert [p.pred for p in result.prediction] == [p.pred for p in single.prediction]


def test_settings_and_refit_keep_the_choice():
    result = _fit("fh", effects=3.0, mse="Double-Bootstrap")
    settings = result.diagnostics.settings
    assert (settings.mse, settings.n_reps, settings.seed) == ("double_bootstrap", 12, 1)
    np.testing.assert_array_equal(_mse(result.refit()), _mse(result))
    from_single = _fit("fh", effects=3.0, mse="bootstrap").refit(mse="double_bootstrap")
    np.testing.assert_array_equal(_mse(from_single), _mse(result))


@MODELS
def test_zero_area_variance_keeps_the_single_bootstrap_and_says_so(model):
    with pytest.warns(ModelWarning, match="zero") as rec:
        double = _fit(model, effects=0.0)
    said = [str(w.message) for w in rec if "area variance estimated at zero" in str(w.message)]
    assert len(said) == 1 and "it was left out" in said[0]
    with pytest.warns(ModelWarning, match="zero") as rec:
        single = _fit(model, effects=0.0, mse="bootstrap")
    assert not [w for w in rec if "left out" in str(w.message)]
    np.testing.assert_array_equal(_mse(double), _mse(single))


def test_correlation_at_its_limit_warns_and_stays_corrected():
    smooth = 6 * np.sin(2 * np.pi * np.arange(N) / N)
    with pytest.warns(ModelWarning, match="spatial correlation estimated at its limit"):
        double = _fit("sar", effects=smooth)
    with pytest.warns(ModelWarning, match="spatial correlation estimated at its limit"):
        single = _fit("sar", effects=smooth, mse="bootstrap")
    assert np.isfinite(_mse(double)).all() and (_mse(double) > 0).all()
    assert not np.allclose(_mse(double), _mse(single), rtol=1e-3)


# A max_iter the point fit meets but some refits, on other draws, do not.
@pytest.mark.parametrize("model, effects, max_iter", [("fh", 1.5, 2), ("sar", 1.0, 4)])
def test_warning_counts_the_refits_of_both_levels(model, effects, max_iter):
    with pytest.warns(ModelWarning, match=r"[1-9]\d* of 24 bootstrap refits did not converge"):
        _fit(model, effects=effects, max_iter=max_iter)


def test_converged_fit_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fit("fh", effects=3.0)


def test_one_replicate_is_refused():
    with pytest.raises(UsageError, match="n_reps must be an integer >= 2, got 1"):
        _fit("fh", n_reps=1)
    assert np.isfinite(_mse(_fit("fh", n_reps=2))).all()


def test_crude_back_transform_with_sar_is_refused():
    with pytest.raises(UsageError, match="No bootstrap MSE for the crude back-transform") as e:
        _fit("sar", transformation=LogTransform(backtransform="crude"))
    assert e.value.got == "double_bootstrap"


def test_temporal_effects_are_refused():
    with pytest.raises(UsageError, match="No bootstrap MSE with random=AR1"):
        _fit("fh", random=AR1(), time="x")


def test_eblup_is_refused():
    data = pl.DataFrame(
        {"area": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 5.0], "y": [1.0, 2.0, 2.0, 4.0]}
    )
    with pytest.raises(UsageError, match="No double bootstrap for eblup yet"):
        UnitLevel(data).eblup(
            y="y", x="x", area="area", pop_data=data.drop("y"), mse="double_bootstrap"
        )
