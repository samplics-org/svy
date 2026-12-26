import warnings

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.errors import Code, ExperimentalWarning, ModelError
from svy_sae import AreaLevel, Indicator, UnitLevel


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

LEVELS = ["low", "mid", "high"]
CODED = ["s_mid", "s_high"]

# Built at collection, where the marker's filter does not apply yet.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ExperimentalWarning)
    ORD = svy.Ord("s", levels=LEVELS)
    DUMMIES = [
        (svy.Ord("g"), ["g_2", "g_3"]),
        (ORD, ["s_mid", "s_high"]),
        (svy.Ord("s", levels=["mid", "high", "low"]), ["s_high", "s_low"]),
        (svy.Ord("s", levels=["none", *LEVELS]), ["s_mid", "s_high"]),
        (svy.Ord("s"), ["s_low", "s_mid"]),
        (svy.Ord("e"), ["e_mid", "e_high"]),
        (svy.Cat("e"), ["e_mid", "e_high"]),
        (svy.Cat("e", ref="mid"), ["e_low", "e_high"]),
        (svy.Cat("s"), ["s_low", "s_mid"]),
    ]


def _with_levels(df):
    """`g` in 1..3 as text, as an Enum and as hand-coded indicators."""
    s = pl.col("g").replace_strict(dict(zip((1, 2, 3), LEVELS)))
    return df.with_columns(
        s=s,
        e=s.cast(pl.Enum(LEVELS)),
        s_mid=(pl.col("g") == 2).cast(pl.Float64),
        s_high=(pl.col("g") == 3).cast(pl.Float64),
    )


@pytest.fixture(scope="module")
def units():
    rng = np.random.default_rng(5)
    n = 240
    g = rng.integers(1, 4, n)
    area = np.repeat(np.arange(12), 20)
    # Not linear in g, so a single slope would predict differently.
    y = 10 + np.array([0.0, 2.0, 0.5])[g - 1] + rng.normal(size=12)[area] + rng.normal(size=n)
    return _with_levels(pl.DataFrame({"uid": np.arange(n), "area": area, "g": g, "y": y}))


@pytest.fixture(scope="module")
def areas():
    rng = np.random.default_rng(6)
    g = np.tile([1, 2, 3], 12)
    y = 10 + np.array([0.0, 4.0, 1.0])[g - 1] + rng.normal(size=36)
    return _with_levels(pl.DataFrame({"area": np.arange(36), "g": g, "y": y, "v": 0.5}))


def _eblup(units, areas, x, **kwargs):
    kwargs = {"pop_data": units, **kwargs}
    return UnitLevel(units.filter(pl.col("area") > 0)).eblup(y="y", x=x, area="area", **kwargs)


def _ebp(units, areas, x):
    return UnitLevel(units.filter(pl.col("area") > 0)).ebp(
        y="y",
        x=x,
        area="area",
        pop_data=units,
        transformation="none",
        indicators=Indicator.MEAN,
        threshold=1.0,
        n_reps=0,
        n_mc=5,
        rng=1,
    )


def _fh(units, areas, x):
    sampled = areas.filter(pl.col("area") > 2).select("area", "y", "v")
    return AreaLevel(sampled).fh(
        y="y", x=x, variance="v", area="area", pop_data=areas.drop("y", "v")
    )


def _stepwise(units, areas, x):
    return AreaLevel(areas).stepwise(y="y", x=x, variance="v", area="area")


def _influence(units, areas, x):
    return AreaLevel(areas).influence(y="y", x=x, variance="v", area="area")


FITS = pytest.mark.parametrize("fit", [_eblup, _ebp, _fh])


def _preds(res):
    return res.to_polars("predictions").sort("area")


@FITS
def test_ord_matches_hand_coded_indicators(fit, units, areas):
    coded = fit(units, areas, CODED)
    ordered = fit(units.drop(CODED), areas.drop(CODED), [ORD])
    assert _preds(coded)["in_sample"].not_().any()
    assert_frame_equal(_preds(ordered), _preds(coded), rel_tol=1e-10)
    assert_frame_equal(ordered.to_polars("fixed"), coded.to_polars("fixed"), rel_tol=1e-10)


def test_influence_takes_ord_as_its_indicators(units, areas):
    ordered = _influence(units, areas.drop(CODED), ORD)
    assert_frame_equal(ordered, _influence(units, areas, CODED), rel_tol=1e-10)


def test_stepwise_moves_ord_as_one_term(units, areas):
    selection = _stepwise(units, areas.drop(CODED), [ORD])
    assert selection.terms == [ORD]
    assert [fe.term for fe in _fh(units, areas, selection.terms).fixed_effects][1:] == CODED


@FITS
@pytest.mark.parametrize("term, dummies", DUMMIES, ids=[repr(t) for t, _ in DUMMIES])
def test_lowest_level_is_the_reference(fit, term, dummies, units, areas):
    res = fit(units, areas, [term])
    assert [fe.term for fe in res.fixed_effects] == ["Intercept", *dummies]


@pytest.mark.parametrize("fit", [_eblup, _ebp, _fh, _stepwise, _influence])
def test_value_missing_from_levels_raises(fit, units, areas):
    with pytest.raises(ModelError, match="'high' is observed but not in levels") as err:
        fit(units, areas, [svy.Ord("s", levels=["low", "mid"])])
    assert err.value.code == Code.ORD_LEVEL_MISSING


@FITS
def test_enum_predicts_as_its_text(fit, units, areas):
    by_enum, by_text = (_preds(fit(units, areas, [svy.Cat(c)])) for c in ("e", "s"))
    # The reference level differs, so the solves differ; ebp also simulates in single precision.
    assert_frame_equal(by_enum, by_text, rel_tol=1e-6)


def test_area_means_give_ord_as_shares(units, areas):
    means = units.group_by("area").agg(pl.len().alias("N"), pl.col(CODED).mean())
    by_means = _eblup(units, areas, [ORD], pop_data=means, pop_size="N")
    assert_frame_equal(_preds(by_means), _preds(_eblup(units, areas, [ORD])), rel_tol=1e-10)


@pytest.mark.parametrize("listed", [LEVELS, [*LEVELS, "top"]], ids=["unlisted", "listed"])
def test_level_only_in_the_population_raises(listed, units, areas):
    top = pl.when(pl.col("uid") == 0).then(pl.lit("top")).otherwise(pl.col("s"))
    pop = units.with_columns(s=top)
    with pytest.raises(ModelError, match=r"'s' .*\['top'\]"):
        _eblup(units, areas, [svy.Ord("s", levels=listed)], pop_data=pop)


def test_null_level_in_the_population_raises_or_is_dropped(units, areas):
    first = pl.col("uid") < 3
    pop = units.with_columns(s=pl.when(~first).then(pl.col("s")))
    with pytest.raises(ModelError, match="nulls"):
        _eblup(units, areas, [ORD], pop_data=pop)
    dropped = _eblup(units, areas, [ORD], pop_data=pop, drop_nulls=True)
    kept = _eblup(units, areas, [ORD], pop_data=units.filter(~first))
    assert_frame_equal(_preds(dropped), _preds(kept), rel_tol=1e-10)


def test_refit_keeps_ord(units, areas):
    refitted = _eblup(units, areas, [ORD]).refit(method="ml")
    direct = _eblup(units, areas, CODED, method="ml")
    assert_frame_equal(_preds(refitted), _preds(direct), rel_tol=1e-10)
