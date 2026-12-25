"""A weight column can also be the variable: results equal those of a copy under another name."""

from __future__ import annotations

import math

from pathlib import Path

import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy


CSV = Path(__file__).resolve().parents[2] / "test_data" / "imputation_24122026.csv"
N_REPS = 20

IN_STRATUM_1 = pl.col("st") == 1
ONE_ROW = pl.int_range(pl.len()) == 7


def _data(missing: pl.Expr = IN_STRATUM_1) -> pl.DataFrame:
    return (
        pl.read_csv(CSV)
        .rename({"w": "weight"})
        .with_columns(
            pl.when(~missing).then(pl.col("x")).alias("y2"),
            pl.when(~missing).then(pl.col("g")).alias("g2"),
            pl.when(~missing).then(pl.col("g") == 1).cast(pl.Int64).alias("d2"),
            pl.col("weight").ceil().cast(pl.Int64).alias("int_weight"),
        )
    )


def _sample(data: pl.DataFrame, wgt: str = "weight") -> svy.Sample:
    reps = svy.BootstrapWgts(prefix="b", n_reps=N_REPS)
    return svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt=wgt, rep_wgts=reps))


CALLS = {
    "mean by": lambda s, v, **kw: s.estimation.mean(v, by="g2", **kw),
    "total by": lambda s, v, **kw: s.estimation.total(v, by="g2", **kw),
    "median by": lambda s, v, **kw: s.estimation.median(v, by="g2", **kw),
    "ratio y": lambda s, v, **kw: s.estimation.ratio(v, "y2", **kw),
    "ratio x": lambda s, v, **kw: s.estimation.ratio("y2", v, **kw),
    "corr": lambda s, v, **kw: s.estimation.corr(["y2", v], **kw),
    "cov": lambda s, v, **kw: s.estimation.cov([v, "y2"], **kw),
    "ttest": lambda s, v, **kw: s.categorical.ttest(v, group="d2", **kw),
    "ranktest": lambda s, v, **kw: s.categorical.ranktest(v, group="g2", **kw),
    "glm x": lambda s, v, **kw: s.glm.continuous("y2", x=[v], **kw),
    "glm y": lambda s, v, **kw: s.glm.continuous(v, x=["y2"], **kw),
}


def _assert_same(sample: svy.Sample, call, name: str, **kw) -> None:
    copied = _sample(
        sample.data.with_columns(pl.col(name).alias("copied")), wgt=str(sample.design.wgt)
    )
    want = call(copied, "copied", **kw).to_polars()
    want = want.rename(lambda c: c.replace("copied", name)).with_columns(
        pl.col(pl.String).str.replace_all("copied", name)
    )
    # Same numbers in, same arithmetic: only the last bits may differ.
    assert_frame_equal(call(sample, name, **kw).to_polars(), want, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("missing", [IN_STRATUM_1, ONE_ROW], ids=["stratum", "one row"])
@pytest.mark.parametrize("where", [None, svy.col("x") > 8], ids=["all", "where"])
@pytest.mark.parametrize("method", ["taylor", "replication"])
@pytest.mark.parametrize("wgt", ["weight", "int_weight"])
@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_weight_with_rows_left_out(call, wgt, method, where, missing):
    sample = _sample(_data(missing), wgt=wgt)
    _assert_same(sample, call, wgt, where=where, method=method, drop_nulls=True)


@pytest.mark.parametrize("method", ["taylor", "replication"])
@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_replicate_weight_with_rows_left_out(call, method):
    _assert_same(_sample(_data()), call, "b3", method=method, drop_nulls=True)


# R survey 4.5: svyratio(~y2, ~v, subset(design, st > 1)). For the replicates, R's bootstrap
# scale is 1/(R - 1) and svy's 1/R.
@pytest.mark.parametrize(
    ("name", "method", "est", "se"),
    [
        ("weight", "taylor", 2.791132377827, 0.111688115607),
        ("weight", "replication", 2.791132377827, 0.098110282062 * math.sqrt(19 / 20)),
        ("b3", "replication", 2.817611623041, 2.106495520492 * math.sqrt(19 / 20)),
    ],
)
def test_ratio_matches_r(name, method, est, se):
    got = _sample(_data()).estimation.ratio("y2", name, method=method, drop_nulls=True)
    row = got.to_polars().row(0, named=True)
    assert row["est"] == pytest.approx(est, rel=1e-10)
    assert row["se"] == pytest.approx(se, rel=1e-10)


# R survey 4.5: svymean(~factor(int_weight), design)
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
def test_prop_of_a_whole_number_weight_matches_r(dtype):
    data = _data().with_columns(pl.col("int_weight").cast(dtype))
    got = _sample(data, wgt="int_weight").estimation.prop("int_weight").to_polars()
    assert got["int_weight"].to_list() == [2, 3, 4]
    assert got["est"].to_list() == pytest.approx(
        [0.257990867580, 0.335616438356, 0.406392694064], rel=1e-10
    )
    assert got["se"].to_list() == pytest.approx(
        [0.0205758064620, 0.0299229557436, 0.0287430173966], rel=1e-10
    )


@pytest.mark.parametrize("drop_nulls", [False, True])
def test_integer_weight_levels_keep_their_names(drop_nulls):
    y = "y2" if drop_nulls else "x"
    fit = _sample(_data(), wgt="int_weight").glm.continuous(
        y, x=[svy.Cat("int_weight")], drop_nulls=drop_nulls
    )
    assert fit.to_polars()["term"].to_list() == ["_intercept_", "int_weight_3", "int_weight_4"]


def test_domain_with_every_value_missing():
    sample = _sample(_data())
    in_stratum_1 = svy.col("st") == 1
    _assert_same(
        sample, CALLS["ratio x"], "weight", where=in_stratum_1, method="taylor", drop_nulls=True
    )


def test_dropped_rows_warning_names_the_weight():
    data = _data().with_columns(
        pl.when(ONE_ROW).then(-1.0).otherwise(pl.col("weight")).alias("weight")
    )
    with pytest.warns(svy.SvyWarning, match=r"GLM_ROWS_DROPPED.*1 row.*column 'weight'"):
        _sample(data).glm.continuous("x", x=["weight"])


EVERY_17TH = pl.int_range(pl.len()) % 17 == 0

MORE_CALLS = {
    "mean": lambda s, v, **kw: s.estimation.mean(v, **kw),
    "total": lambda s, v, **kw: s.estimation.total(v, **kw),
    "median": lambda s, v, **kw: s.estimation.median(v, **kw),
    **CALLS,
}


def _with_gaps(data: pl.DataFrame, value: float | None = None) -> pl.DataFrame:
    gap = pl.lit(value, pl.Float64)
    return data.with_columns(pl.when(EVERY_17TH).then(gap).otherwise("b3").alias("b3"))


@pytest.mark.parametrize("where", [None, svy.col("x") > 8], ids=["all", "where"])
@pytest.mark.parametrize("value", [None, math.nan], ids=["null", "nan"])
@pytest.mark.parametrize("method", ["taylor", "replication"])
@pytest.mark.parametrize("call", MORE_CALLS.values(), ids=MORE_CALLS.keys())
def test_missing_values_of_a_replicate_weight(call, method, value, where):
    sample = _sample(_with_gaps(_data(), value))
    _assert_same(sample, call, "b3", where=where, method=method, drop_nulls=True)


@pytest.mark.parametrize("method", ["taylor", "replication"])
@pytest.mark.parametrize("call", MORE_CALLS.values(), ids=MORE_CALLS.keys())
def test_missing_values_of_a_replicate_weight_raise(call, method):
    sample = _sample(_with_gaps(_data(missing=pl.lit(False))))
    with pytest.raises(svy.SvyError, match=r"(?s)MISSING_VALUES.*b3") as err:
        call(sample, "b3", method=method)
    assert err.value.code == "MISSING_VALUES"


def test_missing_values_of_a_replicate_weight_outside_the_domain():
    sample = _sample(_with_gaps(_data()).with_columns(EVERY_17TH.alias("gap")))
    _assert_same(sample, MORE_CALLS["mean"], "b3", where=~svy.col("gap"), method="replication")
    with pytest.raises(svy.SvyError, match="inside the `where` domain"):
        sample.estimation.mean("b3", where=svy.col("gap"), method="replication")


# R survey 4.5 on subset(design, !is.na(b3)), the missing replicate weights set to 0.
@pytest.mark.parametrize(
    ("call", "method", "est", "se"),
    [
        ("mean", "taylor", 2.688783216732, 0.7644956937534),
        ("mean", "replication", 2.688783216732, 1.092483433883),
        ("total", "taylor", 1839.391221, 525.4134240784),
        ("total", "replication", 1839.391221, 745.7571036731),
    ],
)
def test_missing_values_of_a_replicate_weight_match_r(call, method, est, se):
    got = MORE_CALLS[call](_sample(_with_gaps(_data())), "b3", method=method, drop_nulls=True)
    row = got.to_polars().row(0, named=True)
    assert row["est"] == pytest.approx(est, rel=1e-10)
    assert row["se"] == pytest.approx(se, rel=1e-10)


def _whole_number_replicates(dtype: type[pl.DataType]) -> pl.DataFrame:
    # Never 0, so a level 0 in a result was not in the data.
    reps = pl.col([f"b{i}" for i in range(1, N_REPS + 1)])
    return _data().with_columns((reps.ceil().clip(upper_bound=4) + 1).cast(dtype))


# R survey 4.5: svymean(~factor(b3), subset(design, x > 8))
@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
@pytest.mark.parametrize(
    ("method", "se"),
    [
        ("taylor", [0.13536082603202, 0.01519084046900, 0.02532926558596, 0.11925528822257]),
        ("replication", [0.10992394144498, 0.01150204287058, 0.01874767661831, 0.09237876648549]),
    ],
)
def test_prop_of_a_whole_number_replicate_weight_matches_r(method, se, dtype):
    sample = _sample(_whole_number_replicates(dtype))
    got = sample.estimation.prop("b3", where=svy.col("x") > 8, method=method).to_polars()
    assert got["b3"].to_list() == [1, 3, 4, 5]
    assert got["est"].to_list() == pytest.approx(
        [0.51875726994483, 0.02482990765952, 0.04545543158291, 0.41095739081274], rel=1e-10
    )
    assert got["se"].to_list() == pytest.approx(se, rel=1e-10)


@pytest.mark.parametrize("gaps", [False, True], ids=["complete", "gaps"])
@pytest.mark.parametrize("where", [None, svy.col("x") > 8], ids=["all", "where"])
@pytest.mark.parametrize("by", [None, "g2"])
@pytest.mark.parametrize("method", ["taylor", "replication"])
def test_prop_of_a_replicate_weight(method, by, where, gaps):
    data = _whole_number_replicates(pl.Float64)
    sample = _sample(_with_gaps(data) if gaps else data)
    _assert_same(
        sample,
        lambda s, v, **kw: s.estimation.prop(v, by=by, **kw),
        "b3",
        where=where,
        method=method,
        drop_nulls=True,
    )


# R survey 4.5: svymean(~x, design), the missing replicate weights set to 0.
@pytest.mark.parametrize("value", [None, math.nan], ids=["null", "nan"])
def test_missing_replicate_weights_do_not_affect_another_variable(value):
    got = _sample(_with_gaps(_data(), value)).estimation.mean("x", method="replication")
    row = got.to_polars().row(0, named=True)
    assert row["est"] == pytest.approx(7.5466442482468, rel=1e-10)
    assert row["se"] == pytest.approx(0.2124042568254 * math.sqrt(19 / 20), rel=1e-10)
