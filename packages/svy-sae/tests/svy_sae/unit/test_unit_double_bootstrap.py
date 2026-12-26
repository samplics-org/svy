import warnings

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from svy.errors import ModelWarning, UsageError
from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.bootstrap import BootstrapResult, _run_batch
from svy_sae.kernels.unit import bootstrap
from svy_sae.kernels.unit.ebp import calc_poverty_gap


KEY = jax.random.PRNGKey(5)


def _balanced_mse(ratio, m, n, nodes=250):
    """Average MSE of the balanced EBLUP of the area means over sigma_e^2, by quadrature.

    Intercept only, REML; also returns the variance estimates over sigma_e^2 and their ratio.
    """
    p = (np.arange(nodes) + 0.5) / nodes
    between = (1 + n * ratio) * chi2.ppf(p, m - 1)[:, None]  # sums of squares over sigma_e^2
    within = chi2.ppf(p, m * (n - 1))[None, :]
    msb, msw = between / (m - 1), within / (m * (n - 1))
    pooled = (between + within) / (m * n - 1)
    sigma_e2 = np.where(msb > msw, msw, pooled)
    ratio_hat = np.where(msb > msw, (msb / msw - 1) / n, 0.0)
    shrink = 1 / (1 + n * ratio_hat)
    spread = between / n  # of the area means
    expected = 2 / (1 + n * ratio) * shrink * spread - shrink**2 * spread
    return 1 / n - expected.mean() / m, sigma_e2, ratio_hat


@pytest.mark.parametrize("m, n, icc", [(15, 4, 0.2), (15, 4, 0.5), (40, 3, 0.2)])
def test_eblup_matches_quadrature_for_balanced_samples(m, n, icc):
    ratio, one = icc / (1 - icc), jnp.ones((m, 1))
    mse, n_failed = bootstrap.mse_bootstrap_bhf(
        KEY,
        6000,
        jnp.ones((m, n, 1)),
        jnp.ones((m, n)),
        one,
        one[:, 0],
        jnp.arange(m),
        jnp.zeros(1),
        np.sqrt(ratio),
        1.0,
        progress_bar=False,
        double=True,
    )
    u, sigma_e2, ratio_hat = _balanced_mse(ratio, m, n)
    grid = np.concatenate([[0.0], np.geomspace(1e-4, ratio_hat.max(), 400)])
    tabulated = [_balanced_mse(r, m, n)[0] for r in grid]
    v = (sigma_e2 * np.interp(ratio_hat, grid, tabulated)).mean()
    assert n_failed == 0
    # The Monte Carlo standard error is under 1%; u alone is 4% to 11% lower.
    assert mse.mean() == pytest.approx(u**2 / v, rel=0.03)


M, N, N_POP, R = 12, 4, 30, 5
_rng = np.random.default_rng(1)
# The sampled units lead each area of the population.
X_POP = np.stack([np.ones((M, N_POP)), _rng.normal(size=(M, N_POP))], axis=2)
X, W = X_POP[:, :N], _rng.uniform(1, 5, (M, N))
AREA = np.repeat(np.arange(M), N)
OBSERVED = (np.arange(N_POP) < N) * np.ones((M, 1))
BETA, SIGMA_U, SIGMA_E = np.array([2.0, 0.5]), 0.8, 0.7


def _dense(theta, y, method="REML"):
    """Likelihood criterion and beta from full matrices, given log sigma_u and log sigma_e."""
    X_flat = X.reshape(-1, 2)
    same = AREA[:, None] == AREA[None, :]
    V = np.exp(2 * theta[0]) * same + np.exp(2 * theta[1]) * np.eye(M * N)
    ViX, Viy = np.linalg.solve(V, X_flat), np.linalg.solve(V, y)
    A = X_flat.T @ ViX
    beta = np.linalg.solve(A, X_flat.T @ Viy)
    quad = (y - X_flat @ beta) @ Viy
    log_det_A = np.linalg.slogdet(A)[1] if method == "REML" else 0.0
    return 0.5 * (np.linalg.slogdet(V)[1] + log_det_A + quad), beta


def _dense_fit(y, weights=None, method="REML"):
    options = dict(method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=2000))
    start = np.log([SIGMA_U, SIGMA_E])
    fit = minimize(lambda t: _dense(t, y.ravel(), method)[0], start, **options)
    sigma_u, sigma_e = np.exp(fit.x)
    beta = _dense(fit.x, y.ravel())[1]
    if weights is not None:
        # You and Rao (2002): each unit's covariates less gamma times their weighted area mean.
        w = weights / weights.sum(axis=1, keepdims=True)
        gamma = sigma_u**2 / (sigma_u**2 + sigma_e**2 * (w**2).sum(axis=1))
        z = X - (gamma[:, None] * np.einsum("ij,ijk->ik", w, X))[:, None, :]
        lhs, rhs = (
            np.einsum("ij,ijk,ijl->kl", weights, z, X),
            np.einsum("ij,ijk,ij->k", weights, z, y),
        )
        beta = np.linalg.solve(lhs, rhs)
    return beta, sigma_u, sigma_e


def _boxcox(y, lmbda):
    return np.log(y) if abs(lmbda) < 1e-9 else (y**lmbda - 1) / lmbda


def _dense_boxcox_fit(t, lmbda, method="REML"):
    y = (lmbda * t + 1) ** (1 / lmbda)
    scaled = y / np.exp(np.log(y).mean())  # makes the Jacobian 1
    profile = minimize_scalar(
        lambda value: _dense(
            np.log(_dense_fit(_boxcox(scaled, value), method=method)[1:]),
            _boxcox(scaled, value).ravel(),
            method,
        )[0],
        bounds=(-2, 2),
        method="bounded",
        options=dict(xatol=1e-6),
    )
    return *_dense_fit(_boxcox(y, profile.x), method=method), profile.x


def _written_out(kernel, simulate, fit, params, monkeypatch):
    """u^2 / v from one single-level replicate at a time, refitted between levels by `fit`."""
    split = bootstrap._replicate_keys
    keys = split(KEY, R)
    monkeypatch.setattr(
        bootstrap, "_replicate_keys", lambda key, n: key[None] if key.ndim == 2 else split(key, n)
    )
    u = sum(kernel(params, keys[b], 1)[0] for b in range(R)) / R
    refitted = [fit(simulate(params, keys[b])) for b in range(R)]
    v = sum(kernel(refitted[b], keys[(b + 1) % R], 1)[0] for b in range(R)) / R
    assert min(sigma_u for _, sigma_u, *_ in refitted) > 0.2  # clear of zero, where refits stall
    return u**2 / v


def _normal(key, shape):
    return np.asarray(jax.random.normal(key, shape))


@pytest.mark.parametrize("weights", [None, W], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("exact", [False, True], ids=["ceb", "eb"])
@pytest.mark.parametrize("method", ["REML", "ML"])
def test_eblup_matches_both_levels_written_out(method, exact, weights, monkeypatch):
    def kernel(params, key, n_reps, **kwargs):
        beta, sigma_u, sigma_e = params
        mse, n_failed = bootstrap.mse_bootstrap_bhf(
            key,
            n_reps,
            jnp.array(X),
            jnp.ones((M, N)),
            jnp.array(X_POP.mean(axis=1)),
            jnp.full(M, float(N_POP)),
            jnp.arange(M),
            jnp.array(beta),
            sigma_u,
            sigma_e,
            progress_bar=False,
            exact=exact,
            w_smp=None if weights is None else jnp.array(weights),
            method=method,
            **kwargs,
        )
        return mse, n_failed

    def simulate(params, key):
        beta, sigma_u, sigma_e = params
        errors = _normal(jax.random.split(key[1])[0], (M, N)) * sigma_e
        return X @ beta + _normal(key[0], (M,))[:, None] * sigma_u + errors

    params = (BETA, SIGMA_U, SIGMA_E)
    mse, _ = kernel(params, KEY, R, double=True, batch_size=2)
    fit = lambda y: _dense_fit(y, weights, method)  # noqa: E731
    expected = _written_out(kernel, simulate, fit, params, monkeypatch)
    # The kernel's Newton steps stop within about 1e-6 of the maximum.
    np.testing.assert_allclose(mse, expected, rtol=1e-4)


@pytest.mark.parametrize(
    "transformation, lmbda, options",
    [
        ("log", 0.0, {}),
        ("log", 0.0, dict(w_smp=jnp.array(W))),
        ("log", 0.0, dict(obs_pop=jnp.array(OBSERVED))),
        ("boxcox", 0.4, dict(lambda_bounds=(-2.0, 2.0))),
        ("boxcox", 0.4, {}),
        ("log", 0.0, dict(method="ML")),
        ("boxcox", 0.4, dict(lambda_bounds=(-2.0, 2.0), method="ML")),
    ],
    ids=["log", "weighted", "eb", "lambda-estimated", "lambda-known", "log-ml", "lambda-ml"],
)
def test_ebp_matches_both_levels_written_out(transformation, lmbda, options, monkeypatch):
    def kernel(params, key, n_reps, **kwargs):
        beta, sigma_u, sigma_e, lmbda = params
        mse, *rest = bootstrap.mse_bootstrap_ebp(
            key,
            n_reps,
            20,
            jnp.array(X),
            jnp.ones((M, N)),
            jnp.array(X_POP),
            jnp.ones((M, N_POP)),
            jnp.arange(M),
            jnp.array(beta),
            sigma_u,
            sigma_e,
            lmbda,
            0.0,
            [("gap", calc_poverty_gap, 5.0)],
            progress_bar=False,
            transformation=transformation,
            **options,
            **kwargs,
        )
        return np.stack(list(mse.values())), *rest

    def simulate(params, key):
        beta, sigma_u, sigma_e, _ = params
        errors = np.stack([_normal(k, (N,)) for k in jax.random.split(key[1], M)]) * sigma_e
        return X @ beta + _normal(key[0], (M,))[:, None] * sigma_u + errors

    def fit(y):
        method = options.get("method", "REML")
        if "lambda_bounds" in options:
            return _dense_boxcox_fit(y, lmbda, method)
        return *_dense_fit(y, options.get("w_smp"), method), lmbda

    params = (BETA, SIGMA_U, SIGMA_E, lmbda)
    mse, n_failed, _, uncorrected = kernel(params, KEY, R, double=True)
    expected = _written_out(kernel, simulate, fit, params, monkeypatch)
    assert (n_failed, uncorrected) == (0, [])
    np.testing.assert_allclose(mse, expected, rtol=1e-4)


def _data(icc, n_areas=12, n_units=5):
    """Sample and census with an exact-zero between-area variance at icc=0."""
    rng = np.random.default_rng(4)
    area, x = np.repeat(np.arange(n_areas), n_units), rng.normal(size=n_areas * n_units)
    u, e = rng.normal(size=n_areas), rng.normal(size=(n_areas, n_units))
    e -= e.mean(axis=1, keepdims=True)
    y = np.exp(3 + 0.2 * x + 0.5 * (np.sqrt(icc) * u[area] + np.sqrt(1 - icc) * e.ravel()))
    return pl.DataFrame({"area": area, "x": x, "y": y})


def _eblup(icc=0.4, mse="double_bootstrap", **kwargs):
    data = _data(icc).with_columns(pl.col("y").log())
    means = data.group_by("area", maintain_order=True).agg(pl.col("x").mean())
    options = dict(n_reps=12, rng=1, progress_bar=False) | kwargs
    return UnitLevel(data).eblup(y="y", x="x", area="area", pop_data=means, mse=mse, **options)


def _ebp(icc=0.4, mse="double_bootstrap", **kwargs):
    data = _data(icc)
    options = dict(
        indicators=Indicator.FGT(line=15.0, alpha=[0, 1]),
        transformation="log",
        n_mc=10,
        n_reps=12,
        rng=1,
    )
    options |= dict(progress_bar=False) | kwargs
    census = data.drop("y")
    return UnitLevel(data).ebp(y="y", x="x", area="area", pop_data=census, mse=mse, **options)


FITS = pytest.mark.parametrize("fit", [_eblup, _ebp], ids=["eblup", "ebp"])


def _mse(result):
    return np.array([p.mse for p in result.prediction])


@FITS
def test_fit_reports_the_double_bootstrap(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        result = fit(mse="Double-Bootstrap")
    settings = result.diagnostics.settings
    assert (settings.mse, settings.n_reps, settings.seed) == ("double_bootstrap", 12, 1)
    assert "MSE: Double Bootstrap" in result.model_type
    assert (_mse(result) > 0).all()
    np.testing.assert_array_equal(_mse(result.refit()), _mse(result))
    single = fit(mse="bootstrap")
    assert "MSE: Bootstrap" in single.model_type
    assert not np.allclose(_mse(single), _mse(result), rtol=1e-2)
    np.testing.assert_array_equal(_mse(single.refit(mse="double_bootstrap")), _mse(result))


@FITS
def test_zero_area_variance_keeps_the_single_bootstrap_and_says_so(fit):
    with pytest.warns(ModelWarning, match="zero") as rec:
        double = fit(icc=0.0)
    said = [str(w.message) for w in rec if "intra-area correlation" in str(w.message)]
    assert len(said) == 1 and "it was left out" in said[0]
    with pytest.warns(ModelWarning, match="zero") as rec:
        single = fit(icc=0.0, mse="bootstrap")
    assert not [w for w in rec if "left out" in str(w.message)]
    np.testing.assert_array_equal(_mse(double), _mse(single))


@FITS
def test_warning_counts_the_refits_of_both_levels(fit, monkeypatch):
    monkeypatch.setattr(bootstrap, "_LOGLIK_SLACK", -np.inf)
    jax.clear_caches()  # the slack is compiled in
    try:
        with pytest.warns(ModelWarning, match="24 of 24 bootstrap refits"):
            fit()
    finally:
        jax.clear_caches()


@FITS
def test_two_replicates_suffice_and_one_is_refused(fit):
    assert np.isfinite(_mse(fit(n_reps=2))).all()
    with pytest.raises(UsageError, match="n_reps"):
        fit(n_reps=1)


def test_ebp_without_replicates_reports_no_bootstrap():
    result = _ebp(n_reps=0)
    assert result.diagnostics.settings.mse == "none"
    assert result.model_type.endswith("MSE: None")


def test_ebp_has_no_analytical_mse():
    with pytest.raises(UsageError, match="No analytical MSE for ebp"):
        _ebp(mse="analytical")


@FITS
def test_an_unknown_mse_is_refused(fit):
    with pytest.raises(ValueError, match="mse='triple_bootstrap' is not recognised"):
        fit(mse="triple_bootstrap")


def _replace_engine(monkeypatch, first, second):
    result = BootstrapResult(
        mse=np.full((2, 12), 1e-9),
        n_failed=0,
        top_share=np.array(first),
        uncorrected=np.array([[3.0], [5.0]]) * np.ones(12),
        inner_top_share=np.array(second),
    )
    monkeypatch.setattr(bootstrap, "bootstrap_mse", lambda *args, **kwargs: result)


@pytest.mark.parametrize(
    "first, second",
    [([0.98, 0.2], [0.1, 0.1]), ([0.1, 0.1], [0.98, 0.2])],
    ids=["first", "second"],
)
def test_an_indicator_with_a_dominated_level_is_left_uncorrected(monkeypatch, first, second):
    _replace_engine(monkeypatch, first, second)
    with pytest.warns(ModelWarning) as rec:
        result = _ebp(n_reps=200)
    (warning,) = [w for w in rec if "Double bootstrap left out" in str(w.message)]
    assert warning.filename == __file__
    assert "Headcount" in str(warning.message) and "Gap" not in str(warning.message)
    mse = {p.indicator: p.mse for p in result.prediction}
    assert mse == {"Poverty Headcount": 3.0, "Poverty Gap": 1e-9}


def test_indicators_without_a_dominant_replicate_are_corrected(monkeypatch):
    _replace_engine(monkeypatch, [0.25, 0.2], [0.2, 0.25])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        assert set(_mse(_ebp(n_reps=200))) == {1e-9}


class _Measured(Exception):
    pass


@pytest.mark.parametrize(
    "sizes", [[400] * 50, [20] * 40 + [20_000, 9_000, 3_000]], ids=["even", "uneven"]
)
def test_the_second_level_reuses_the_memory_of_the_first(monkeypatch, sizes):
    def measure(model, params, data, options, keys, *, batch_size, double, **kwargs):
        batch, sizes = keys[:batch_size], []
        for inner_keys in (None, batch):
            valid = np.ones(len(batch), bool)
            lowered = _run_batch.lower(batch, valid, params, data, model, options, inner_keys)
            sizes.append(lowered.compile().memory_analysis().temp_size_in_bytes)
        raise _Measured(*sizes)

    monkeypatch.setattr(bootstrap, "bootstrap_mse", measure)
    area = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(0)
    x, e = rng.normal(size=(2, len(area)))
    census = pl.DataFrame({"area": area, "x": x})
    u = rng.normal(size=len(sizes))
    sample = census.with_columns(y=np.exp(3 + 0.3 * x + 0.3 * u[area] + 0.4 * e))
    sample = sample.group_by("area", maintain_order=True).head(5)
    with pytest.raises(_Measured) as measured:
        UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            indicators=Indicator.FGT(line=15.0),
            transformation="log",
            n_mc=200,
            rng=1,
        )
    single, double = measured.value.args
    assert double < 1.1 * single
