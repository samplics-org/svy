import msgspec
import numpy as np
import polars as pl
import pytest

from svy_sae import Poverty, SAEResults, UnitLevel, compare
from svy_sae.results import enc_hook


ACCURACY = ["mse", "cv", "lci", "uci"]
MODEL = dict(y="y", x="x", area="area")


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(3)
    area = np.repeat(np.arange(1, 9), 15)
    x = rng.normal(size=120)
    # Area means on both sides of zero.
    y = x + (area - 4.5) + rng.normal(size=120)
    sample = pl.DataFrame({"area": area, "x": x, "y": y})
    pop = pl.DataFrame({"area": np.repeat(np.arange(1, 9), 30), "x": rng.normal(size=240)})
    return sample, pop


@pytest.fixture(scope="module")
def fit(frames):
    sample, pop = frames
    return UnitLevel(sample).ebp(
        **MODEL,
        pop_data=pop,
        transformation="none",
        # Nobody is poor: every headcount is exactly 0.
        indicators=["mean", Poverty(line=-1e6, measures="headcount")],
        n_mc=10,
        n_reps=0,
        rng=1,
        progress_bar=False,
    )


@pytest.fixture(scope="module")
def eblup(frames):
    sample, pop = frames
    return UnitLevel(sample).eblup(**MODEL, pop_data=pop)


def test_every_prediction_lacks_mse_cv_and_interval(fit):
    preds = np.array([p.pred for p in fit.prediction])
    assert np.isfinite(preds).all()
    assert (preds < 0).any() and (preds == 0).any() and (preds > 0).any()
    for p in fit.prediction:
        assert [getattr(p, name) for name in ACCURACY] == [None] * 4, p


def test_to_polars_gives_typed_nulls(fit):
    df = fit.to_polars("predictions")
    assert df.height == 16
    assert df["pred"].null_count() == 0
    for name in ACCURACY:
        assert df.schema[name] == pl.Float64, name
        assert df[name].null_count() == df.height, name


def test_a_prediction_prints_dashes(fit):
    p = next(p for p in fit.prediction if p.indicator == "Poverty Headcount")
    assert str(p) == "SAEPred(area=1, pred=0.0000, mse=—, cv=—)"


def test_json_round_trip_keeps_them_missing(fit):
    decoded = msgspec.json.decode(msgspec.json.encode(fit, enc_hook=enc_hook), type=SAEResults)
    assert decoded.prediction == fit.prediction
    assert {decoded.prediction[0].to_dict()[name] for name in ACCURACY} == {None}


def test_compare_has_no_cv_summary(fit):
    table = compare(fit)
    for name in ("mean_cv", "max_cv", "n_cv_above"):
        assert table[name].null_count() == table.height == 2, name


def test_compare_by_area_sets_nulls_beside_computed_mses(fit, eblup):
    table = compare(fit, eblup, labels=["ebp", "eblup"], by="area")
    means = table.filter(pl.col("indicator") == "Mean")
    assert means.height == 8
    for name in ("mse", "cv"):
        assert table.schema[f"{name}_ebp"] == pl.Float64
        assert table[f"{name}_ebp"].null_count() == table.height
        assert means[f"{name}_eblup"].null_count() == 0


def test_a_bootstrap_still_fills_them(fit):
    done = fit.refit(n_reps=2, indicators=["mean"])
    for p in done.prediction:
        assert p.mse > 0
        assert p.lci == pytest.approx(p.pred - 1.96 * p.mse**0.5)
        assert p.uci == pytest.approx(p.pred + 1.96 * p.mse**0.5)
        if p.pred > 0:
            assert p.cv == pytest.approx(p.mse**0.5 / p.pred)
