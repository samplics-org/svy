import warnings

import numpy as np
import polars as pl
import pytest

from svy.errors import SvyWarning, UsageError, UsageWarning
from svy_sae import Indicator, Poverty, UnitLevel


INDICATORS = [
    "Mean",
    "Median",
    "Poverty Headcount",
    "Poverty Gap",
    "Poverty Severity",
    "Gini Coefficient",
    "Quintile Share Ratio",
]


@pytest.fixture(scope="module")
def census():
    rng = np.random.default_rng(5)
    area = np.repeat(np.arange(8), 30)
    x = rng.normal(size=240)
    y = 10 + x + rng.normal(size=8)[area] + rng.normal(size=240)
    return pl.DataFrame({"uid": np.arange(240), "area": area, "x": x, "y": y})


@pytest.fixture(scope="module")
def sample(census):
    return census.filter(pl.col("uid") % 3 == 0)


@pytest.fixture(scope="module")
def means(census):
    return census.group_by("area").agg(pl.col("x").mean()).sort("area")


def _ebp(sample, pop, **kw):
    args = dict(
        x="x",
        area="area",
        pop_data=pop,
        transformation="none",
        indicators=["mean", "gini"],
        n_mc=5,
        n_reps=0,
        rng=1,
    )
    return UnitLevel(sample).ebp("y", **(args | kw)).to_polars("predictions")


@pytest.mark.parametrize("lazy", [False, True])
def test_area_means_as_the_census_raise(sample, means, lazy):
    with pytest.raises(UsageError, match="one row for each of its 8 areas") as err:
        _ebp(sample, means.lazy() if lazy else means)
    assert err.value.param == "pop_data"
    assert "unit-level census records" in err.value.hint
    assert "eblup" in err.value.hint and "pop_size=" in err.value.hint


def test_a_single_area_with_one_row_raises(sample, means):
    with pytest.raises(UsageError, match="one row"):
        _ebp(sample, means.head(1))


def test_a_census_with_some_one_unit_areas_runs(sample, census, means):
    pop = pl.concat([census.filter(pl.col("area") == 0).select("area", "x"), means[1:]])
    assert pop.height == 37
    with warnings.catch_warnings():
        warnings.simplefilter("error", SvyWarning)
        got = _ebp(sample, pop)
    gini = dict(got.filter(pl.col("indicator") == "Gini Coefficient")["area", "pred"].iter_rows())
    assert gini[0] > 0
    assert [gini[a] for a in range(1, 8)] == pytest.approx([0.0] * 7, abs=1e-6)


def test_the_eb_warns_about_one_row_per_area(sample, means):
    with pytest.warns(UsageWarning, match="one row for each of its 8 areas") as seen:
        got = _ebp(sample, means, predictor="eb")
    assert len(seen) == 1
    assert seen[0].filename == __file__
    assert "unit_id=" in seen[0].message.hint
    assert got["area"].n_unique() == 8


def test_the_eb_with_unit_id_and_one_unit_left_per_area_does_not_warn(sample, census):
    left = census.filter(pl.col("uid") % 3 != 0).group_by("area", maintain_order=True).head(1)
    pop = pl.concat([sample, left.select(sample.columns)]).select("uid", "area", "x")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SvyWarning)
        got = _ebp(sample, pop, predictor="eb", unit_id="uid")
    assert got["area"].n_unique() == 8


@pytest.mark.parametrize(
    "indicators, unknown",
    [
        (["mean", "foo"], ["foo"]),
        (["foo", "gini", "medain"], ["foo", "medain"]),
        ("foo", ["foo"]),
        (["mean", None], [None]),
        (["mean", ""], [""]),
        ([Indicator.MEAN, "Gini Index"], ["Gini Index"]),
    ],
)
def test_an_unknown_indicator_raises(sample, census, indicators, unknown):
    with pytest.raises(UsageError, match="Unknown indicator") as err:
        _ebp(sample, census, indicators=indicators)
    assert err.value.param == "indicators"
    assert err.value.got == unknown
    assert err.value.expected == INDICATORS
    assert all(repr(name) in str(err.value) for name in unknown)
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("indicators", [[], ()])
def test_no_indicator_raises(sample, census, indicators):
    with pytest.raises(UsageError, match="No indicator") as err:
        _ebp(sample, census, indicators=indicators)
    assert err.value.expected == INDICATORS
    assert isinstance(err.value, ValueError)


@pytest.mark.parametrize("spelling", INDICATORS + ["fgt0", " QSR ", "poverty-gap"])
def test_listed_names_and_aliases_are_accepted(sample, census, spelling):
    want = {"fgt0": "Poverty Headcount", " QSR ": "Quintile Share Ratio"}
    want |= {"poverty-gap": "Poverty Gap"}
    name = want.get(spelling, spelling)
    got = _ebp(
        sample, census, indicators=Poverty(9.0, spelling) if "Poverty" in name else spelling
    )
    assert got["indicator"].unique().to_list() == [name]
