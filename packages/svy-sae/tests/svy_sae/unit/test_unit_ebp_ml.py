"""`ebp(method="ml")` against ebp_ml_reference.R, and the refits of the unit-level bootstraps."""

import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy.stats import chi2

from svy.errors import ModelWarning
from svy_sae import Indicator, UnitLevel, compare
from svy_sae.kernels.unit import bootstrap


DATA_DIR = Path(__file__).parents[1] / "data"
REF = pl.read_csv(DATA_DIR / "ebp_ml_reference.csv", null_values="NA")


@pytest.fixture(scope="module")
def sample():
    return pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")


def _ebp(sample, **kw):
    options = dict(x=["age", "education"], method="ml", indicators="mean", n_mc=2, n_reps=0)
    options |= dict(tol=1e-8, rng=1, progress_bar=False) | kw
    return UnitLevel(sample).ebp("income", area="county_id", pop_data=sample, **options)


@pytest.mark.parametrize("ref", REF.to_dicts(), ids=lambda r: f"{r['transformation']}-{r['x']}")
def test_ml_fit_matches_nlme(sample, ref):
    spec = dict(x=ref["x"].split("+"), transformation=ref["transformation"])
    if ref["lambda"] is not None:
        lmbda = _ebp(sample, **spec).diagnostics.test("boxcox_lambda").statistic
        assert lmbda == pytest.approx(ref["lambda"], abs=1e-6)
        # The rest at R's lambda: an error in lambda is ten times larger in the coefficients.
        spec["boxcox_param"] = ref["lambda"]
    fit = _ebp(sample, **spec)
    names = ["intercept", *spec["x"]]
    np.testing.assert_allclose(
        [f.est for f in fit.fixed_effects], [ref[n] for n in names], rtol=1e-6
    )
    assert fit.component("area").est == pytest.approx(ref["sigma_u2"], rel=1e-4)
    assert fit.component("residual").est == pytest.approx(ref["sigma_e2"], rel=1e-5)
    s = fit.stats
    assert (s.log_likelihood, s.aic) == pytest.approx((ref["loglik"], ref["aic"]), rel=1e-7)
    assert s.bic == pytest.approx(ref["bic"], rel=1e-7)
    assert (s.method, fit.diagnostics.settings.method) == ("ML", "ml")


def test_ml_makes_the_criteria_of_other_covariates_comparable(sample):
    fits = [_ebp(sample, transformation="log", x=x) for x in (["age", "education"], ["age"])]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        table = compare(*fits, labels=["both", "age"])
    ref = REF.filter(pl.col("transformation") == "log")["aic"].to_list()
    assert table["aic"].to_list() == pytest.approx(ref, rel=1e-7)

    reml = [f.refit(method="reml") for f in fits]
    with pytest.warns(ModelWarning, match="not comparable") as caught:
        assert compare(*reml, labels=["both", "age"])["aic"].null_count() == 2
    assert "method='ml'" in caught[0].message.hint


def test_reml_is_the_default(sample):
    fit = _ebp(sample, transformation="log")
    default = UnitLevel(sample).ebp(
        "income",
        x=["age", "education"],
        area="county_id",
        pop_data=sample,
        transformation="log",
        indicators="mean",
        n_mc=2,
        n_reps=0,
        rng=1,
    )
    assert default.stats.method == "REML"
    # ML ignores the degrees of freedom that the fixed effects take.
    assert fit.component("area").est < default.component("area").est


def test_method_names(sample):
    fits = [_ebp(sample, transformation="log", method=m) for m in ("ML", "maximum-likelihood")]
    assert [f.stats.method for f in fits] == ["ML", "ML"]
    with pytest.raises(ValueError, match=r"method='ols'.*\['ML', 'REML'\]"):
        _ebp(sample, method="ols")


@pytest.mark.parametrize("method", ["reml", "ml"])
@pytest.mark.parametrize("predictor", ["eblup", "ebp"])
def test_the_bootstrap_refits_with_the_method_of_the_fit(monkeypatch, predictor, method):
    class Seen(Exception):
        pass

    def stop(model, params, data, options, *args, **kwargs):
        raise Seen(options.method)

    monkeypatch.setattr(bootstrap, "bootstrap_mse", stop)
    rng = np.random.default_rng(1)
    df = pl.DataFrame({"area": np.repeat(np.arange(8), 5), "x": rng.normal(size=40)})
    df = df.with_columns(y=pl.col("x") + pl.Series(rng.normal(size=8)[df["area"]]) + 9)
    df = df.with_columns(y=pl.col("y") + pl.Series(rng.normal(size=40)))
    options = dict(mse="bootstrap", method=method, n_reps=2)
    if predictor == "ebp":
        options |= dict(transformation="none", indicators=Indicator.FGT(9.0), n_mc=2)
    with pytest.raises(Seen) as seen:
        getattr(UnitLevel(df), predictor)("y", x="x", area="area", pop_data=df, **options)
    assert seen.value.args == (method.upper(),)


def _balanced_mse(ratio, m, n, ml, nodes=400):
    """Average MSE of the balanced EBLUP of the area means over sigma_e^2, by quadrature."""
    p = (np.arange(nodes) + 0.5) / nodes
    between = (1 + n * ratio) * chi2.ppf(p, m - 1)[:, None]  # sums of squares over sigma_e^2
    within = chi2.ppf(p, m * (n - 1))[None, :]
    msb, msw = between / (m if ml else m - 1), within / (m * (n - 1))
    ratio_hat = np.where(msb > msw, (msb / msw - 1) / n, 0.0)
    shrink = 1 / (1 + n * ratio_hat)
    expected = (2 / (1 + n * ratio) * shrink - shrink**2) * between / n
    return 1 / n - expected.mean() / m


@pytest.mark.parametrize("method", ["ml", "reml"])
def test_eblup_bootstrap_matches_quadrature_with_few_areas(method):
    m, n = 6, 4
    rng = np.random.default_rng(2)
    e = rng.normal(size=(m, n))
    y = np.linspace(-1.2, 1.2, m)[:, None] + e - e.mean(axis=1, keepdims=True)
    df = pl.DataFrame({"area": np.repeat(np.arange(m), n), "y": y.ravel()})
    fit = UnitLevel(df).eblup(
        "y",
        x=[],
        area="area",
        pop_data=pl.DataFrame({"area": np.arange(m)}),
        method=method,
        mse="bootstrap",
        n_reps=40_000,
        rng=1,
        progress_bar=False,
    )
    s2e, s2u = fit.component("residual").est, fit.component("area").est
    got = np.mean([p.mse for p in fit.prediction]) / s2e
    ml = method == "ml"
    # Monte Carlo standard error: sqrt(2 / 6 / 40000) = 0.3%. The other method is 3% away.
    assert got == pytest.approx(_balanced_mse(s2u / s2e, m, n, ml), rel=0.01)
    assert got != pytest.approx(_balanced_mse(s2u / s2e, m, n, not ml), rel=0.02)
