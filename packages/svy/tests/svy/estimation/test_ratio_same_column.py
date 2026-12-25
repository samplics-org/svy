"""The ratio of a variable to itself is 1 in every sample, so its standard error is 0."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import svy


CSV = Path(__file__).resolve().parents[2] / "test_data" / "imputation_24122026.csv"


@pytest.mark.parametrize("where", [None, svy.col("st") > 1], ids=["all", "where"])
@pytest.mark.parametrize("by", [None, "g"])
@pytest.mark.parametrize("method", ["taylor", "replication"])
@pytest.mark.parametrize("missing", [False, True], ids=["complete", "missing"])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
def test_ratio_of_a_variable_to_itself(dtype, missing, method, by, where):
    value = pl.col("x").ceil().cast(dtype)
    if missing:
        value = pl.when(pl.int_range(pl.len()) % 5 != 0).then(value)
    data = pl.read_csv(CSV).with_columns(value.alias("v"))
    reps = svy.BootstrapWgts(prefix="b", n_reps=20)
    sample = svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w", rep_wgts=reps))

    got = sample.estimation.ratio(
        "v", "v", by=by, where=where, method=method, drop_nulls=missing
    ).to_polars()

    assert got.height == (1 if by is None else 3)
    assert got["est"].to_list() == pytest.approx([1.0] * got.height, abs=1e-12)
    assert got["se"].to_list() == pytest.approx([0.0] * got.height, abs=1e-12)
