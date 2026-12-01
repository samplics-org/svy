"""The __svy_* columns sample.data shows, which the design needs."""

import polars as pl

import svy


def _sample() -> svy.Sample:
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b", "b", "a", "b"],
            "r": ["rr", "nr", "rr", "rr", "rr", "rr"],
            "w": [1.0, 2.0, 3.0, 4.0, 1.5, 2.5],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


def _svy_columns(s: svy.Sample) -> list[str]:
    return [c for c in s.data.columns if c.startswith("__svy_")]


def test_none_on_a_plain_sample():
    s = _sample()
    assert _svy_columns(s) == []


def test_adjustment_snapshots_are_listed_and_in_data():
    s = _sample().weighting.poststratify(controls={"a": 10, "b": 20}, cells="g")
    assert _svy_columns(s) == ["__svy_cells_ps_wgt"]


def test_raking_and_calibration_snapshots():
    s = _sample().weighting.rake(controls={"g": {"a": 10, "b": 20}})
    assert _svy_columns(s) and all(c.startswith("__svy_cells_") for c in _svy_columns(s))
    c = _sample().weighting.calibrate(controls={svy.Cat("g"): {"a": 10, "b": 20}})
    assert any(col.startswith("__svy_aux_") for col in _svy_columns(c))


def test_the_design_needs_them():
    s = _sample().weighting.poststratify(controls={"a": 10, "b": 20}, cells="g")
    assert set(_svy_columns(s)) <= set(s.design.columns())


def test_describe_leaves_them_out():
    s = _sample().weighting.poststratify(controls={"a": 10, "b": 20}, cells="g")
    names = {it.name for it in s.describe().items}
    assert not names & set(_svy_columns(s))
    assert "ps_wgt" in names
