import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.errors import ModelError
from svy_sae import Indicator, UnitLevel


N_AREAS, N_PER_AREA = 20, 30
CAT = [svy.Cat("zone", ref="rural"), "z"]
CODED = ["zone_town", "zone_urban", "z"]
EBP = dict(
    transformation="none", indicators=Indicator.MEAN, threshold=1.0, n_reps=0, n_mc=20, rng=1
)


@pytest.fixture(scope="module")
def pop():
    """Census with a three-level category, its hand-coded indicators and an area-level region."""
    rng = np.random.default_rng(7)
    n = N_AREAS * N_PER_AREA
    area = np.repeat(np.arange(N_AREAS), N_PER_AREA)
    zone = rng.choice(["rural", "town", "urban"], n, p=[0.5, 0.2, 0.3])
    z = rng.normal(size=n)
    effect = np.select([zone == "town", zone == "urban"], [0.5, 1.5])
    y = 10 + effect + z + rng.normal(size=N_AREAS)[area] + rng.normal(size=n)
    return pl.DataFrame(
        {"uid": np.arange(n), "area": area, "region": area % 3, "zone": zone, "z": z, "y": y}
    ).with_columns(
        zone_town=(pl.col("zone") == "town").cast(pl.Float64),
        zone_urban=(pl.col("zone") == "urban").cast(pl.Float64),
    )


@pytest.fixture(scope="module")
def smp(pop):
    return pop.gather_every(3).filter(pl.col("area") != 0)


def _eblup(smp, pop, x=CAT, **kwargs):
    return UnitLevel(smp).eblup(y="y", x=x, area="area", pop_data=pop, **kwargs)


def _ebp(smp, pop, x=CAT, **kwargs):
    return UnitLevel(smp).ebp(y="y", x=x, area="area", pop_data=pop, **EBP, **kwargs)


FITS = pytest.mark.parametrize("fit", [_eblup, _ebp], ids=["eblup", "ebp"])


def _preds(res):
    return res.to_polars("predictions").sort("area")


@FITS
@pytest.mark.parametrize("eb", [{}, dict(predictor="eb", unit_id="uid")], ids=["ceb", "eb"])
def test_category_matches_hand_coded_indicators(fit, eb, smp, pop):
    coded = _preds(fit(smp, pop, x=CODED, **eb))
    cat = _preds(fit(smp.drop(CODED[:2]), pop.drop(CODED[:2]), **eb))
    assert coded.height == N_AREAS
    assert_frame_equal(cat, coded, rel_tol=1e-10)


def test_integer_category_matches_hand_coded_indicators(smp, pop):
    codes = {"rural": 1, "town": 2, "urban": 3}
    s, p = (d.with_columns(pl.col("zone").replace_strict(codes)) for d in (smp, pop))
    cat = _eblup(s, p, x=[svy.Cat("zone", ref=1), "z"])
    assert_frame_equal(_preds(cat), _preds(_eblup(smp, pop, x=CODED)), rel_tol=1e-10)


def test_out_of_sample_area_uses_its_category_shares(smp, pop):
    res = _eblup(smp, pop.drop(CODED[:2]))
    beta = dict(res.to_polars("fixed").select("term", "est").iter_rows())
    area0 = pop.filter(pl.col("area") == 0)
    share = {k: (area0["zone"] == k).sum() / N_PER_AREA for k in ("town", "urban")}
    expected = (
        beta["Intercept"]
        + share["town"] * beta["zone_town"]
        + share["urban"] * beta["zone_urban"]
        + area0["z"].mean() * beta["z"]
    )
    assert _preds(res)["pred"][0] == pytest.approx(expected, rel=1e-12)


def test_area_means_give_a_category_as_shares(smp, pop):
    means = pop.group_by("area").agg(pl.len().alias("N"), pl.col(CODED).mean())
    by_means = _preds(_eblup(smp, means, pop_size="N"))
    assert_frame_equal(by_means, _preds(_eblup(smp, pop)), rel_tol=1e-10)


@pytest.mark.parametrize("averaged", [True, False], ids=["averaged", "missing"])
def test_area_means_without_the_shares_ask_for_them(averaged, smp, pop):
    codes = {"rural": 1, "town": 2, "urban": 3}
    s, p = (
        d.with_columns(pl.col("zone").replace_strict(codes)).drop(CODED[:2]) for d in (smp, pop)
    )
    means = p.group_by("area").agg(pl.len().alias("N"), pl.col("zone", "z").mean())
    with pytest.raises(ModelError, match="zone_2"):
        _eblup(
            s,
            means if averaged else means.drop("zone"),
            x=[svy.Cat("zone", ref=1), "z"],
            pop_size="N",
        )


def test_shares_win_over_a_column_of_the_same_category_in_area_means(smp, pop):
    means = pop.group_by("area").agg(
        pl.len().alias("N"), pl.col(CODED).mean(), pl.col("zone").mode().first()
    )
    by_means = _preds(_eblup(smp, means, pop_size="N"))
    assert_frame_equal(by_means, _preds(_eblup(smp, pop)), rel_tol=1e-10)


def test_area_means_expand_a_category_constant_within_areas(smp, pop):
    x = [svy.Cat("region", ref=0), "z"]
    means = pop.group_by("area").agg(
        pl.len().alias("N"), pl.col("region").first(), pl.col("z").mean()
    )
    by_means = _preds(_eblup(smp, means, x=x, pop_size="N"))
    assert_frame_equal(by_means, _preds(_eblup(smp, pop, x=x)), rel_tol=1e-10)


def test_census_category_wins_over_an_unrelated_column_named_like_its_indicator(smp, pop):
    decoy = pop.with_columns(zone_town=pl.lit(9.0), zone_urban=pl.lit(9.0))
    assert_frame_equal(_preds(_eblup(smp, decoy)), _preds(_eblup(smp, pop)))


@FITS
def test_category_absent_from_the_sample_raises(fit, smp, pop):
    p = pop.with_columns(
        zone=pl.when(pl.col("uid") < 3).then(pl.lit("camp")).otherwise(pl.col("zone"))
    )
    with pytest.raises(ModelError, match=r"'zone' .*\['camp'\]"):
        fit(smp, p)


@FITS
def test_category_absent_from_a_one_category_sample_raises(fit, smp, pop):
    with pytest.raises(ModelError, match=r"'zone' .*\['town', 'urban'\]"):
        fit(smp.filter(pl.col("zone") == "rural"), pop)


@FITS
def test_category_absent_from_the_census_is_fine(fit, smp, pop):
    p = pop.filter(pl.col("zone") != "town")
    assert_frame_equal(_preds(fit(smp, p)), _preds(fit(smp, p, x=CODED)), rel_tol=1e-10)


@FITS
def test_null_category_in_the_census_raises_or_is_dropped(fit, smp, pop):
    p = pop.with_columns(zone=pl.when(pl.col("uid") >= 3).then(pl.col("zone")))
    with pytest.raises(ModelError, match="nulls"):
        fit(smp, p)
    dropped = _preds(fit(smp, p, drop_nulls=True))
    assert_frame_equal(dropped, _preds(fit(smp, pop.filter(pl.col("uid") >= 3))), rel_tol=1e-10)


@FITS
def test_absent_category_only_in_dropped_rows_is_fine(fit, smp, pop):
    first = pl.col("uid") < 3
    p = pop.with_columns(
        zone=pl.when(first).then(pl.lit("camp")).otherwise(pl.col("zone")),
        z=pl.when(~first).then(pl.col("z")),
    )
    dropped = _preds(fit(smp, p, drop_nulls=True))
    assert_frame_equal(dropped, _preds(fit(smp, pop.filter(~first))), rel_tol=1e-10)


@FITS
def test_category_missing_from_the_census_raises(fit, smp, pop):
    with pytest.raises(ModelError, match="Missing Population Columns") as err:
        fit(smp, pop.drop("zone", *CODED[:2]))
    assert '"zone"' in str(err.value)
