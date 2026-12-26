from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import Poverty, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
X = ["age", "education"]
N_MC = 400
KEY = ["county_id", "psu_id", "age", "sex", "education", "income"]
LINKED = dict(predictor="eb", unit_id="uid")
EXCLUDED = dict(predictor="eb")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "sae_census_20251230.csv").with_row_index("uid")


@pytest.fixture(scope="module")
def smp(pop):
    smp = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")
    return smp.join(pop.select(KEY + ["uid"]), on=KEY, how="left")


@pytest.fixture(scope="module")
def nonsample(pop, smp):
    return pop.filter(~pl.col("uid").is_in(smp["uid"].implode()))


@pytest.fixture(scope="module")
def ref():
    names = ("params", "areas", "mse")
    return {n: pl.read_csv(DATA_DIR / f"eb_{n}.csv") for n in names}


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
        transformation="none",
    )
    return UnitLevel(smp).ebp(**(args | kw)).to_polars("predictions").sort("area", "indicator")


def test_sample_links_to_the_census(smp):
    assert smp["uid"].null_count() == 0


@pytest.mark.parametrize("transformation", ["none", "log"])
def test_mean_matches_its_expectation_given_the_sample(smp, pop, ref, transformation):
    """E[area mean | sample] in closed form from lme4's REML fit; ours is Monte Carlo."""
    params = ref["params"].filter(pl.col("transformation") == transformation)
    beta = params["beta"].to_numpy()
    s2e, s2u = params["sigma_e2"][0], params["sigma_u2"][0]
    areas = ref["areas"].filter(pl.col("transformation") == transformation)
    u = dict(zip(areas["county_id"], areas["u_hat"]))

    got = _ebp(smp, pop, **LINKED, transformation=transformation)
    got = dict(got.select("area", "pred").iter_rows())
    sampled = set(smp["uid"])
    for (a,), rows in pop.group_by("county_id"):
        out = rows.filter(~pl.col("uid").is_in(sampled))
        y_seen = rows.filter(pl.col("uid").is_in(sampled))["income"].to_numpy()
        n, N = len(y_seen), rows.height
        gamma = s2u / (s2u + s2e / n) if n else 0.0
        s2v = s2u * (1 - gamma)  # conditional variance of the area effect
        mu = np.column_stack([np.ones(out.height), out.select(X).to_numpy()]) @ beta
        mu += u.get(a, 0.0)
        if transformation == "none":
            m = mu
            var_draw = (out.height**2 * s2v + out.height * s2e) / N**2
        else:
            m = np.exp(mu + (s2v + s2e) / 2)
            var_draw = (
                np.expm1(s2v) * m.sum() ** 2 + (np.exp(s2v + s2e) - np.exp(s2v)) * (m**2).sum()
            ) / N**2
        expected = (y_seen.sum() + m.sum()) / N
        assert abs(got[a] - expected) < 5 * np.sqrt(var_draw / N_MC), a


def test_linked_census_and_out_of_sample_frame_agree(smp, pop, nonsample):
    poverty = Poverty(line=30000.0, measures="headcount")
    kw = dict(indicators=["mean", poverty], n_mc=20, n_reps=4)
    linked = _ebp(smp, pop, **LINKED, **kw)
    excluded = _ebp(smp, nonsample, **EXCLUDED, **kw)
    np.testing.assert_array_equal(linked["pred"], excluded["pred"])
    np.testing.assert_array_equal(linked["mse"], excluded["mse"])


def test_census_eb_differs_only_in_sampled_areas(smp, pop):
    # Out-of-sample units draw the same numbers under both predictors.
    full = _ebp(smp, pop, predictor="ceb", n_mc=50)
    linked = _ebp(smp, pop, **LINKED, n_mc=50)
    out = ~full["in_sample"]
    np.testing.assert_array_equal(full["pred"].filter(out), linked["pred"].filter(out))
    assert (full["pred"].filter(~out) != linked["pred"].filter(~out)).all()


def _fully_sampled(smp, pop, nonsample, how):
    area = smp["county_id"][0]
    if how == "linked":
        census = pop.filter(
            (pl.col("county_id") != area) | pl.col("uid").is_in(smp["uid"].implode())
        )
        return area, census, LINKED
    census = nonsample.filter(pl.col("county_id") != area)
    return area, census, EXCLUDED


@pytest.mark.parametrize("how", ["linked", "excluded"])
def test_fully_sampled_area_is_its_observed_mean_with_no_error(smp, pop, nonsample, how):
    area, census, kw = _fully_sampled(smp, pop, nonsample, how)
    got = _ebp(smp, census, n_mc=10, n_reps=4, **kw).filter(pl.col("area") == area)
    y_seen = smp.filter(pl.col("county_id") == area)["income"]
    # Observed outcomes enter the simulation in float32: relative error ~6e-8.
    assert got["pred"][0] == pytest.approx(y_seen.mean(), rel=1e-6)
    assert got["mse"][0] < (1e-6 * y_seen.mean()) ** 2


@pytest.mark.slow
def test_bootstrap_mse_matches_sae_in_sampled_areas(smp, pop, ref):
    res = _ebp(smp, pop, **LINKED, n_mc=50, n_reps=200, rng=3)
    got = res.filter(pl.col("in_sample"))
    expected = ref["mse"].join(got.select(county_id="area"), on="county_id").sort("county_id")
    ratio = got["mse"].to_numpy() / expected["mean"].to_numpy()
    # Two B=200 estimates differ per area by ~sqrt(2/200 + 2/200) = 14%; areas average it.
    assert ratio.mean() == pytest.approx(1.0, abs=3 * 0.14 / np.sqrt(len(ratio)))


def test_unit_id_under_census_eb_raises(smp, pop):
    with pytest.raises(UsageError) as err:
        _ebp(smp, pop, predictor="ceb", unit_id="uid")
    assert "predictor='eb'" in err.value.detail


def test_census_eb_is_the_default(smp, pop):
    np.testing.assert_array_equal(
        _ebp(smp, pop, n_mc=10)["pred"], _ebp(smp, pop, predictor="ceb", n_mc=10)["pred"]
    )


@pytest.mark.parametrize(
    "spelling, expected", [("EB", "eb"), ("census_eb", "ceb"), (" CEB ", "ceb")]
)
def test_predictor_spellings(smp, pop, spelling, expected):
    got = _ebp(smp, pop, predictor=spelling, n_mc=10)
    np.testing.assert_array_equal(got["pred"], _ebp(smp, pop, predictor=expected, n_mc=10)["pred"])


def test_unknown_predictor_raises(smp, pop):
    with pytest.raises(ValueError, match=r"predictor='bhf' is not recognised.*\['ceb', 'eb'\]"):
        _ebp(smp, pop, predictor="bhf")


@pytest.mark.parametrize(
    "break_link, message",
    [
        (lambda s, p: (s, pl.concat([p, p.head(1)])), "share a 'uid' value"),
        (lambda s, p: (s.vstack(s.head(1)), p), "share a 'uid' value"),
        (lambda s, p: (s, p.filter(pl.col("uid") != s["uid"][0])), "not in pop_data"),
        (
            lambda s, p: (s, p.with_columns(county_id=pl.col("county_id") + 1000)),
            "different 'county_id'",
        ),
    ],
    ids=["duplicate_in_census", "duplicate_in_sample", "missing", "other_area"],
)
def test_broken_link_raises(smp, pop, break_link, message):
    s, p = break_link(smp, pop)
    with pytest.raises(ModelError) as err:
        _ebp(s, p, **LINKED)
    assert message in err.value.detail
