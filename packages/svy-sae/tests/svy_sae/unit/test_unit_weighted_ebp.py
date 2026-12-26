import re

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import Poverty, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
X = ["age", "education"]
N_MC = 400


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "sae_census_20251230.csv")


@pytest.fixture(scope="module")
def ref():
    names = ("params", "areas", "point", "mse")
    return {n: pl.read_csv(DATA_DIR / f"weighted_ebp_{n}.csv", null_values="NA") for n in names}


def _ebp(smp, pop, **kw):
    args = dict(
        y="income",
        x=X,
        area="county_id",
        pop_data=pop,
        indicators=["mean"],
        n_mc=N_MC,
        n_reps=0,
        rng=1,
        weights="survey_weight",
        transformation="none",
    )
    return UnitLevel(smp).ebp(**(args | kw))


@pytest.mark.parametrize("transformation, emdi", [("none", "no"), ("log", "log")])
def test_weighted_coefficients_match_emdi(smp, pop, ref, transformation, emdi):
    res = _ebp(smp, pop, transformation=transformation)
    expected = ref["params"].filter(pl.col("transformation") == emdi)["beta"]
    # Both sides use the REML variance components, equal to ~1e-6.
    np.testing.assert_allclose([f.est for f in res.fixed_effects], expected, rtol=1e-6)
    assert all(f.se is None for f in res.fixed_effects)


@pytest.mark.parametrize("transformation, emdi", [("none", "no"), ("log", "log")])
def test_mean_matches_its_expectation_under_emdis_parameters(smp, pop, ref, transformation, emdi):
    """E[area mean] in closed form from emdi's beta_w, u_w and gamma_w; ours is Monte Carlo."""
    params = ref["params"].filter(pl.col("transformation") == emdi)
    beta = params["beta"].to_numpy()
    s2e, s2u = params["sigma_e2"][0], params["sigma_u2"][0]
    areas = ref["areas"].filter(pl.col("transformation") == emdi).sort("county_id")
    u = dict(zip(areas["county_id"], areas["u_hat"]))
    gamma = dict(zip(areas["county_id"], areas["gamma_w"].fill_null(0.0)))

    got = dict(
        _ebp(smp, pop, transformation=transformation)
        .to_polars("predictions")
        .select("area", "pred")
        .iter_rows()
    )
    for area, rows in pop.group_by("county_id"):
        a = area[0]
        mu = np.column_stack([np.ones(rows.height), rows.select(X).to_numpy()]) @ beta + u[a]
        s2v = s2u * (1 - gamma[a])  # conditional variance of the area effect
        if transformation == "none":
            expected = mu.mean()
            var_draw = s2v + s2e / rows.height
        else:
            m = np.exp(mu + (s2v + s2e) / 2)
            expected = m.mean()
            var_draw = (
                np.expm1(s2v) * m.sum() ** 2 + (np.exp(s2v + s2e) - np.exp(s2v)) * (m**2).sum()
            ) / rows.height**2
        assert abs(got[a] - expected) < 5 * np.sqrt(var_draw / N_MC), a


def test_equal_weights_reproduce_the_unweighted_ebp(smp, pop):
    # With constant weights the pseudo-EBLUP is the BHF predictor, bootstrap included.
    poverty = Poverty(line=30000.0, measures="headcount")
    kw = dict(indicators=["mean", poverty], n_mc=20, n_reps=8)
    plain = _ebp(smp, pop, weights=None, **kw).to_polars("predictions").sort("area", "indicator")
    equal = _ebp(smp.with_columns(survey_weight=pl.lit(3.0)), pop, **kw)
    equal = equal.to_polars("predictions").sort("area", "indicator")
    np.testing.assert_allclose(equal["pred"], plain["pred"], rtol=1e-6)
    np.testing.assert_allclose(equal["mse"], plain["mse"], rtol=1e-5)


@pytest.mark.slow
def test_bootstrap_mse_matches_emdi_out_of_sample(smp, pop, ref):
    # In sampled areas emdi draws the bootstrap sample's errors apart from its census;
    # out of sample the two designs agree in expectation.
    res = _ebp(smp, pop, transformation="none", n_mc=50, n_reps=200, rng=3)
    got = res.to_polars("predictions").filter(~pl.col("in_sample")).sort("area")
    expected = ref["mse"].join(got.select(county_id="area"), on="county_id").sort("county_id")
    ratio = got["mse"].to_numpy() / expected["mean"].to_numpy()
    # Two B=200 estimates differ per area by ~sqrt(2/200 + 2/200) = 14%; 21 areas average it.
    assert ratio.mean() == pytest.approx(1.0, abs=3 * 0.14 / np.sqrt(len(ratio)))


def test_weighted_ebp_refuses_boxcox(smp, pop):
    with pytest.raises(UsageError, match="Box-Cox"):
        _ebp(smp, pop, transformation="boxcox")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_weights_must_be_positive_and_finite(smp, pop, value):
    bad = smp.with_columns(
        survey_weight=pl.when(pl.int_range(pl.len()) == 3)
        .then(value)
        .otherwise(pl.col("survey_weight"))
    )
    with pytest.raises(ModelError, match="positive and finite"):
        _ebp(bad, pop)


def test_missing_weight_column(smp, pop):
    with pytest.raises(ModelError, match="Missing Sample Columns"):
        _ebp(smp, pop, weights="no_such_column")


def test_summary_shows_missing_standard_errors_as_dashes(smp, pop):
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(_ebp(smp, pop)))
    assert "EBP (none, weighted) - MSE: None" in text
    assert "nan" not in text and "—" in text
