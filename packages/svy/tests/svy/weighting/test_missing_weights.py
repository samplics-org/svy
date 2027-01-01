# tests/svy/weighting/test_missing_weights.py
"""A null, NaN or infinite weight raises in every weighting method."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from numpy.testing import assert_allclose, assert_array_equal

from svy import BootstrapWgts, Design, Sample, TrimConfig, col
from svy.errors import Code, DataError


NAN, INF = float("nan"), float("inf")
# Sample stores a NaN weight as null.
BAD = [(None, "NULL"), (NAN, "NULL"), (INF, "±∞"), (-INF, "±∞")]
BAD_IDS = ["null", "nan", "inf", "-inf"]

ADJUST = {
    "adjust": ("adjust", {"resp_status": "r"}),
    "normalize": ("normalize", {}),
    "normalize_factor": ("normalize", {"factor": 2}),
    "normalize_shares": ("normalize", {"shares": {1: 1, 2: 1}, "cells": "g"}),
    "poststratify": ("poststratify", {"controls": {1: 10, 2: 20}, "cells": "g"}),
    "poststratify_shares": ("poststratify", {"shares": {1: 1, 2: 1}, "cells": "g"}),
    "standardize": ("standardize", {"shares": {1: 0.5, 2: 0.5}, "cells": "g"}),
    "standardize_by": ("standardize", {"shares": {1: 0.5, 2: 0.5}, "cells": "g", "by": "d"}),
    "rake": ("rake", {"controls": {"g": {1: 15, 2: 15}, "d": {1: 15, 2: 15}}}),
    "calibrate": ("calibrate", {"controls": {"x": 100.0}}),
    "calibrate_matrix": ("calibrate_matrix", {"aux_vars": np.ones((8, 1)), "controls": [30.0]}),
    "trim": ("trim", {"upper": 6.0, "min_cell_size": 1}),
}
NO_WHERE = {"calibrate_matrix", "normalize_factor"}

CREATE = {
    "brr": ("create_brr_wgts", {"rng": 3}),
    "jk1": ("create_jk_wgts", {}),
    "jk2": ("create_jk_wgts", {"paired": True, "rng": 3}),
    "rao-wu": ("create_bs_wgts", {"n_reps": 4, "rng": 3}),
    "poisson": ("create_bs_wgts", {"n_reps": 4, "kind": "poisson", "rng": 3}),
    "sdr": ("create_sdr_wgts", {"n_reps": 4}),
}


def _frame(col_name: str | None = None, value: float | None = None, row: int = 3) -> pl.DataFrame:
    data: dict[str, list] = {
        "id": list(range(8)),
        "stratum": ["a"] * 4 + ["b"] * 4,
        "psu": list(range(8)),
        "g": [1, 1, 2, 2] * 2,
        "d": [1, 2] * 4,
        "r": ["rr", "nr", "rr", "rr"] * 2,
        "x": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        "w": [1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0],
        "rw1": [2.0, 2.0, 3.0, 4.0, 5.0, 2.0, 3.0, 3.0],
        "rw2": [1.0, 3.0, 3.0, 4.0, 5.0, 2.0, 2.0, 4.0],
    }
    if col_name is not None:
        data[col_name][row] = value
    return pl.DataFrame(data)


def _sample(df: pl.DataFrame, *, reps: bool = False) -> Sample:
    rep_wgts = BootstrapWgts(prefix="rw", n_reps=2) if reps else None
    return Sample(df, Design(stratum="stratum", psu="psu", wgt="w", rep_wgts=rep_wgts))


def _call(s: Sample, spec: tuple[str, dict], **kwargs) -> Sample:
    method, args = spec
    return getattr(s.weighting, method)(**args, **kwargs)


@pytest.mark.parametrize("name", ADJUST)
def test_complete_weights_give_finite_weights(name):
    before = _sample(_frame(), reps=True)
    new = _call(before, ADJUST[name]).data.select(pl.exclude(before.data.columns))
    weights = new.select(pl.selectors.contains("_wgt") - pl.selectors.starts_with("__"))
    assert weights.width == 3
    assert np.isfinite(weights.to_numpy()).all()


@pytest.mark.parametrize(("value", "shown"), BAD, ids=BAD_IDS)
@pytest.mark.parametrize("name", ADJUST)
def test_missing_weight_raises_naming_the_column(name, value, shown):
    with pytest.raises(DataError.ValueError) as exc:
        _call(_sample(_frame("w", value)), ADJUST[name])
    assert exc.value.code == Code.MISSING_VALUES
    assert exc.value.got == [f"w ({shown})"]
    assert exc.value.where == f"Sample.weighting.{ADJUST[name][0]}"
    assert "filter_records" in exc.value.hint


@pytest.mark.parametrize("name", [n for n in ADJUST if n not in NO_WHERE])
def test_missing_weight_outside_where_raises(name):
    with pytest.raises(DataError.ValueError) as exc:
        _call(_sample(_frame("w", None)), ADJUST[name], where=col("id") != 3)
    assert exc.value.got == ["w (NULL)"]


@pytest.mark.parametrize(("value", "shown"), BAD, ids=BAD_IDS)
@pytest.mark.parametrize("name", ADJUST)
def test_missing_replicate_weight_raises_naming_the_column(name, value, shown):
    with pytest.raises(DataError.ValueError) as exc:
        _call(_sample(_frame("rw2", value), reps=True), ADJUST[name])
    assert exc.value.code == Code.MISSING_VALUES
    assert exc.value.got == ["rw2"]
    assert exc.value.where == f"Sample.weighting.{ADJUST[name][0]}"
    assert "ignore_reps=True" in exc.value.hint
    assert "taylor" not in exc.value.hint


def test_missing_main_weight_is_reported_before_its_replicates():
    df = _frame("w", None).with_columns(
        pl.when(pl.col("id") != 3).then(pl.col("rw1")).alias("rw1")
    )
    with pytest.raises(DataError.ValueError) as exc:
        _sample(df, reps=True).weighting.normalize()
    assert exc.value.got == ["w (NULL)"]


def test_ignore_reps_does_not_read_the_replicate_weights():
    s = _sample(_frame("rw2", None), reps=True)
    out = s.weighting.normalize(factor=2, ignore_reps=True)
    assert out.data["norm_wgt"].to_list() == [2.0, 4.0, 6.0, 8.0, 10.0, 4.0, 6.0, 8.0]


def test_standardize_after_removing_the_row_with_the_missing_weight():
    df = pl.DataFrame({"g": [1, 1, 2, 2], "w": [1.0, 2.0, 3.0, None]})
    s = Sample(df, Design(wgt="w"))
    with pytest.raises(DataError.ValueError, match=r"w \(NULL\)"):
        s.weighting.standardize(shares={1: 0.75, 2: 0.25}, cells="g")

    s = s.wrangling.filter_records(col("w").is_not_null())
    out = s.weighting.standardize(shares={1: 0.75, 2: 0.25}, cells="g")
    # The weights sum to 6, so the cells get 4.5 and 1.5.
    assert_allclose(out.data["std_wgt"].to_numpy(), [1.5, 3.0, 1.5], rtol=1e-12)


def test_zero_weights_are_not_missing():
    df = pl.DataFrame({"g": [1, 1, 2, 2], "w": [0.0, 2.0, 3.0, 5.0]})
    out = Sample(df, Design(wgt="w")).weighting.standardize(shares={1: 0.5, 2: 0.5}, cells="g")
    # The weights sum to 10, so each cell gets 5.
    assert_allclose(out.data["std_wgt"].to_numpy(), [0.0, 5.0, 15 / 8, 25 / 8], rtol=1e-12)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float32])
@pytest.mark.parametrize("weights", [[None], [None, None], [1, None]], ids=str)
def test_dtypes_and_columns_with_few_or_no_weights(weights, dtype):
    df = pl.DataFrame({"w": weights}, schema={"w": dtype})
    with pytest.raises(DataError.ValueError) as exc:
        Sample(df, Design(wgt="w")).weighting.normalize(factor=2)
    assert exc.value.got == ["w (NULL)"]


@pytest.mark.parametrize("name", ["normalize_factor", "standardize", "adjust"])
def test_inplace_leaves_the_sample_as_it_was(name):
    s = _sample(_frame("w", None))
    before, design = s.data, s.design
    with pytest.raises(DataError.ValueError):
        _call(s, ADJUST[name], inplace=True)
    assert s.data.equals(before)
    assert s.design == design


def test_trimming_step_does_not_hide_the_missing_weight():
    with pytest.raises(DataError.ValueError) as exc:
        _sample(_frame("w", None)).weighting.adjust("r", trimming=TrimConfig(upper=6.0))
    assert exc.value.got == ["w (NULL)"]


@pytest.mark.parametrize(("value", "shown"), BAD, ids=BAD_IDS)
@pytest.mark.parametrize("name", CREATE)
def test_replicates_from_a_missing_weight_raise(name, value, shown):
    with pytest.raises(DataError.ValueError) as exc:
        _call(_sample(_frame("w", value)), CREATE[name])
    assert exc.value.code == Code.MISSING_VALUES
    assert exc.value.got == [f"w ({shown})"]
    assert "drop_nulls=True" in exc.value.hint


def test_replicates_name_the_missing_unit_and_the_missing_weight():
    df = _frame("w", None).with_columns(
        pl.when(pl.col("id") != 5).then("stratum").alias("stratum")
    )
    with pytest.raises(DataError.ValueError) as exc:
        _sample(df).weighting.create_jk_wgts()
    assert exc.value.got == ["stratum (NULL)", "w (NULL)"]


@pytest.mark.parametrize("name", ["poisson", "sdr"])
def test_drop_nulls_equals_building_on_the_filtered_frame(name):
    df = _frame("w", None)
    out = _call(_sample(df), CREATE[name], drop_nulls=True)
    ref = _call(_sample(df.filter(pl.col("w").is_not_null())), CREATE[name])
    assert out.data["id"].to_list() == [0, 1, 2, 4, 5, 6, 7]
    assert_array_equal(
        out.data.select(out.rep_columns).to_numpy(), ref.data.select(ref.rep_columns).to_numpy()
    )
