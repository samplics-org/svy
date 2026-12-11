"""Variance smoothing. Reference: tests/svy_sae/data/smoothing_reference.R (R glm and lm)."""

import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import smooth_variance


DATA_DIR = Path(__file__).parent / "data"
X = ["MTMED", "n", "n2", "pn", "sp", "sn", "spn"]


@pytest.fixture(scope="module")
def direct():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv").with_columns(
        n2=pl.col("n") ** 2,
        pn=pl.col("MTMED") * pl.col("n"),
        sp=pl.col("MTMED").sqrt(),
        sn=pl.col("n").sqrt(),
        spn=(pl.col("MTMED") * pl.col("n")).sqrt(),
        dfw=pl.col("n") - 1,
        se=pl.col("Var_MTMED").sqrt(),
    )


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "eusilcA_smoothing_reference.csv")


def _smoothed(df):
    return df["variance_smoothed"].to_numpy()


def test_gamma_matches_r_glm(direct, reference):
    got = smooth_variance(direct, x=X, variance="Var_MTMED", df="dfw")
    assert got["Domain"].to_list() == reference["Domain"].to_list()
    # R fits to 1e-14; ours to svy's tol 1e-12, which leaves ~1e-7 on the predictions.
    np.testing.assert_allclose(_smoothed(got), reference["gamma"], rtol=1e-6)


@pytest.mark.parametrize("method", ["loglinear", "loglinear_ratio"])
def test_loglinear_matches_r(direct, reference, method):
    got = smooth_variance(direct, x=X, variance="Var_MTMED", method=method)
    np.testing.assert_allclose(_smoothed(got), reference[method], rtol=1e-10)


@pytest.mark.parametrize("method", ["gamma", "loglinear", "loglinear_ratio"])
def test_raises_no_deprecation_warning(direct, method):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        smooth_variance(direct, x=X, variance="Var_MTMED", method=method)


def test_ratio_preserves_the_total_of_fitted_variances(direct):
    got = smooth_variance(direct, x=X, variance="Var_MTMED", method="loglinear_ratio")
    fitted = got.filter(pl.col("Var_MTMED") > 0)
    np.testing.assert_allclose(fitted["variance_smoothed"].sum(), fitted["Var_MTMED"].sum())


def test_se_gives_the_same_as_its_variance(direct):
    by_var = smooth_variance(direct, x=X, variance="Var_MTMED", df="dfw")
    by_se = smooth_variance(direct, x=X, se="se", df="dfw")
    np.testing.assert_allclose(_smoothed(by_se), _smoothed(by_var), rtol=1e-10)


@pytest.mark.parametrize("method", ["gamma", "loglinear", "loglinear_ratio"])
def test_scaling_the_variances_scales_the_result(direct, method):
    base = smooth_variance(direct, x=X, variance="Var_MTMED", method=method)
    scaled = smooth_variance(
        direct.with_columns(pl.col("Var_MTMED") * 1e6), x=X, variance="Var_MTMED", method=method
    )
    np.testing.assert_allclose(_smoothed(scaled), _smoothed(base) * 1e6, rtol=1e-6)


@pytest.mark.parametrize("missing", ["zero", "null"])
def test_domains_without_a_variance_are_predicted_not_fitted(direct, missing):
    fill = pl.lit(0.0) if missing == "zero" else pl.lit(None, dtype=pl.Float64)
    hole = direct.with_columns(
        Var_MTMED=pl.when(pl.col("Domain") == "Baden").then(fill).otherwise(pl.col("Var_MTMED"))
    )
    got = smooth_variance(hole, x=X, variance="Var_MTMED", df="dfw")
    without = smooth_variance(
        hole.filter(pl.col("Domain") != "Baden"), x=X, variance="Var_MTMED", df="dfw"
    )
    kept = got.filter(pl.col("Domain") != "Baden")
    np.testing.assert_allclose(_smoothed(kept), _smoothed(without), rtol=1e-10)
    assert got.filter(pl.col("Domain") == "Baden")["variance_smoothed"][0] > 0


def test_weights_change_the_fit(direct):
    weighted = smooth_variance(direct, x=X, variance="Var_MTMED", df="dfw")
    equal = smooth_variance(direct, x=X, variance="Var_MTMED")
    assert not np.allclose(_smoothed(weighted), _smoothed(equal), rtol=1e-3)


def test_keeps_the_input_columns_and_names_the_output(direct):
    got = smooth_variance(direct, x="n", variance="Var_MTMED", name="v_gvf")
    assert got.columns == direct.columns + ["v_gvf"]
    assert got.height == direct.height


@pytest.mark.parametrize("alias", ["log-linear", "LOGLINEAR", " log_linear "])
def test_method_aliases(direct, alias):
    got = smooth_variance(direct, x=X, variance="Var_MTMED", method=alias)
    ref = smooth_variance(direct, x=X, variance="Var_MTMED", method="loglinear")
    np.testing.assert_array_equal(_smoothed(got), _smoothed(ref))


def test_unknown_method_raises(direct):
    with pytest.raises(ValueError, match="'gamma', 'loglinear', 'loglinear_ratio'"):
        smooth_variance(direct, x=X, variance="Var_MTMED", method="spline")


@pytest.mark.parametrize("kw", [{}, {"variance": "Var_MTMED", "se": "se"}])
def test_exactly_one_of_variance_and_se(direct, kw):
    with pytest.raises(UsageError, match="Exactly one of variance= and se=") as e:
        smooth_variance(direct, x=X, **kw)
    assert e.value.hint


def test_null_covariates_raise(direct):
    holed = direct.with_columns(n2=pl.when(pl.col("n") > 30).then(None).otherwise(pl.col("n2")))
    with pytest.raises(ModelError, match="have nulls"):
        smooth_variance(holed, x=X, variance="Var_MTMED")


def test_too_few_domains_raise(direct):
    with pytest.raises(ModelError, match="3 domains have a positive variance"):
        smooth_variance(direct.head(3), x=X, variance="Var_MTMED")


def test_plain_loglinear_sits_below_the_ratio_version(direct):
    # exp(z'a) is the conditional median of v; the mean (what the ratio targets) is larger.
    plain = smooth_variance(direct, x=X, variance="Var_MTMED", method="loglinear")
    ratio = smooth_variance(direct, x=X, variance="Var_MTMED", method="loglinear_ratio")
    factor = _smoothed(ratio) / _smoothed(plain)
    np.testing.assert_allclose(factor, factor[0], rtol=1e-12)
    assert factor[0] > 1


# --- Diagnostics -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def diag_reference():
    return pl.read_csv(DATA_DIR / "eusilcA_smoothing_diagnostics_reference.csv")


def _fitted(got, reference):
    return reference.join(got, on="Domain", how="left", maintain_order="left")


@pytest.mark.parametrize(
    "method, df, rtol",
    # R's glm stops at 1e-14 and svy's at 1e-12: ~1e-7 on the gamma predictions.
    [("gamma", "dfw", 1e-6), ("loglinear", None, 1e-10), ("loglinear_ratio", None, 1e-10)],
)
def test_leave_one_out_matches_r_refits(direct, diag_reference, method, df, rtol):
    got = smooth_variance(
        direct, x=X, variance="Var_MTMED", df=df, method=method, diagnostics=True
    )
    joined = _fitted(got, diag_reference)
    loo, ref = joined["variance_smoothed_loo"], joined[f"loo_{method}"]
    # Wien (leverage 0.9999) alone sets the n^2 term: refitted without it, the model
    # extrapolates to n = 200, where R's and svy's stopping points no longer agree.
    wien = joined["leverage_ols"] > 0.99
    np.testing.assert_allclose(loo.filter(~wien), ref.filter(~wien), rtol=rtol)
    direct_var = joined.filter(wien)["Var_MTMED"]
    assert (loo.filter(wien) / direct_var < 1e-5).all()
    assert (ref.filter(wien) / direct_var < 1e-5).all()


@pytest.mark.parametrize(
    "method, df, column", [("gamma", "dfw", "gamma"), ("loglinear", None, "ols")]
)
def test_leverage_matches_r_hatvalues(direct, diag_reference, method, df, column):
    got = smooth_variance(
        direct, x=X, variance="Var_MTMED", df=df, method=method, diagnostics=True
    )
    joined = _fitted(got, diag_reference)
    np.testing.assert_allclose(
        joined["variance_smoothed_leverage"], joined[f"leverage_{column}"], rtol=1e-10
    )
    # A hat matrix's trace is its number of columns: the intercept and each of x.
    assert got["variance_smoothed_leverage"].sum() == pytest.approx(len(X) + 1, rel=1e-10)


def test_unfitted_domains_have_no_leverage_and_their_own_prediction(direct):
    got = smooth_variance(direct, x=X, variance="Var_MTMED", df="dfw", diagnostics=True)
    unfitted = got.filter(pl.col("Var_MTMED") <= 0)
    assert unfitted.height == 2
    assert unfitted["variance_smoothed_leverage"].null_count() == 2
    np.testing.assert_allclose(
        unfitted["variance_smoothed_loo"], unfitted["variance_smoothed"], rtol=1e-12
    )


def test_diagnostics_columns_follow_the_name(direct):
    got = smooth_variance(direct, x="n", variance="Var_MTMED", name="v", diagnostics=True)
    assert got.columns == direct.columns + ["v", "v_leverage", "v_loo"]


def test_intercept_only_diagnostics_are_means(direct):
    fitted = direct.filter(pl.col("Var_MTMED") > 0)
    got = smooth_variance(
        fitted, x=[], variance="Var_MTMED", method="loglinear_ratio", diagnostics=True
    )
    v, m = fitted["Var_MTMED"].to_numpy(), fitted.height
    # The geometric mean, rescaled by the ratio correction to the arithmetic mean.
    np.testing.assert_allclose(got["variance_smoothed"], v.mean(), rtol=1e-10)
    np.testing.assert_allclose(got["variance_smoothed_leverage"], 1 / m, rtol=1e-10)
    np.testing.assert_allclose(got["variance_smoothed_loo"], (v.sum() - v) / (m - 1), rtol=1e-10)
