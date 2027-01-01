# tests/svy/core/test_decimal_columns.py
"""
Decimal columns give the results of the same column held as Float64.

The extension cannot import a frame that holds a Decimal, whatever the column's role.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest

from polars.testing import assert_frame_equal

import svy

from svy import Cat, Design, Sample
from svy.categorical import Table
from svy.errors import Code


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")


@pytest.fixture(scope="module")
def base() -> pl.DataFrame:
    rng = np.random.default_rng(20261231)
    n = 240
    row = pl.int_range(n)
    return pl.DataFrame(
        {
            "stratum": np.repeat([1.0, 2.0, 3.0], 80),
            "psu": np.tile(np.repeat(np.arange(8.0), 10), 3),
            "w": rng.uniform(1, 5, n),
            "y": np.round(rng.normal(20, 5, n), 2),
            "z": np.round(rng.uniform(1, 9, n), 2),
            "x": rng.choice([1.0, 2.0, 3.0], n),
            "g": rng.choice([1.0, 2.0], n),
            "cut": rng.choice([-2.5, 0.25, 10.0], n),
        }
    ).with_columns(
        x_na=pl.when(row % 11 != 0).then("x"),
        y_na=pl.when(row % 7 != 0).then("y"),
    )


def _sample(data: pl.DataFrame, decimals: list[str] | None = None) -> Sample:
    data = data.with_columns(pl.col(decimals or []).cast(pl.Decimal(12, 2)))
    return Sample(data, Design(stratum="stratum", psu="psu", wgt="w"))


def _frame(result) -> pl.DataFrame:
    if isinstance(result, Table):
        return pl.DataFrame(
            [(c.row, c.col, c.est, c.se, c.lci, c.uci, c.n) for c in result.estimates],
            orient="row",
        ).sort("column_0", "column_1")
    return result.to_polars().with_columns(cs.decimal().cast(pl.Float64))


WHERE = svy.col("x") == 2

CALLS = {
    "mean": (["y"], lambda s: s.estimation.mean("y")),
    "mean_where": (["x"], lambda s: s.estimation.mean("y", where=WHERE)),
    "mean_by": (["x"], lambda s: s.estimation.mean("y", by="x")),
    "mean_by_fraction": (["cut"], lambda s: s.estimation.mean("y", by="cut")),
    "mean_by_two": (["x", "cut"], lambda s: s.estimation.mean("y", by=["x", "cut"])),
    "mean_by_nulls": (["x_na"], lambda s: s.estimation.mean("y_na", by="x_na", drop_nulls=True)),
    "ratio_by": (["y", "z", "x"], lambda s: s.estimation.ratio("y", "z", by="x")),
    "median_by": (["y", "x"], lambda s: s.estimation.median("y", by="x")),
    "corr": (["y", "z"], lambda s: s.estimation.corr(["y", "z"])),
    "prop": (["x"], lambda s: s.estimation.prop("x")),
    "prop_by": (["x", "g"], lambda s: s.estimation.prop("x", by="g")),
    "prop_where": (["x"], lambda s: s.estimation.prop("g", where=WHERE)),
    "prop_nulls": (["x_na"], lambda s: s.estimation.prop("x_na", drop_nulls=True)),
    "factor_total": (["x"], lambda s: s.estimation.total("x", as_factor=True)),
    "tabulate": (["x", "g"], lambda s: s.categorical.tabulate("x", "g")),
    "tabulate_col": (["x", "g"], lambda s: s.categorical.tabulate("x", "g", share_of="col")),
    "ttest_group": (["y", "g"], lambda s: s.categorical.ttest("y", group="g")),
    "ttest_paired": (["y", "z"], lambda s: s.categorical.ttest("y", y_pair="z")),
    "ttest_by": (["x"], lambda s: s.categorical.ttest("y", group="g", by="x")),
    "ranktest": (["y", "x"], lambda s: s.categorical.ranktest("y", group="x")),
    "ranktest_by": (["g", "x"], lambda s: s.categorical.ranktest("y", group="g", by="x")),
}

JACKKNIFE = {
    "mean_by": (["x"], lambda s: s.estimation.mean("y", by="x", method="replication")),
    "prop": (["x"], lambda s: s.estimation.prop("x", method="replication")),
    "tabulate": (["x"], lambda s: s.categorical.tabulate("x", "g", method="replication")),
    "ttest": (["g"], lambda s: s.categorical.ttest("y", group="g", method="replication")),
    "ranktest": (["g"], lambda s: s.categorical.ranktest("y", group="g", method="replication")),
}


def _hotdeck(sample: Sample, y: str, n_imputations: int) -> Sample:
    return sample.imputation.impute(
        y, method="hotdeck", cells="g", n_imputations=n_imputations, rng=1
    )


IMPUTED = {
    "prop": lambda s, m: _hotdeck(s, "x_na", m).estimation.prop("x_na"),
    "mean_by": lambda s, m: _hotdeck(s, "y_na", m).estimation.mean("y_na", by="g"),
    "tabulate": lambda s, m: _hotdeck(s, "x_na", m).categorical.tabulate("g", "x_na"),
    "ttest": lambda s, m: _hotdeck(s, "y_na", m).categorical.ttest("y_na", group="g"),
}


@pytest.mark.parametrize("role", ["variables", "design"])
@pytest.mark.parametrize("call", CALLS)
def test_matches_float(base, call, role):
    variables, run = CALLS[call]
    decimals = variables if role == "variables" else ["stratum", "psu"]
    assert_frame_equal(
        _frame(run(_sample(base, decimals))), _frame(run(_sample(base))), rel_tol=1e-12
    )


@pytest.mark.parametrize("role", ["variables", "design"])
@pytest.mark.parametrize("call", JACKKNIFE)
def test_matches_float_with_replicate_weights(base, call, role):
    variables, run = JACKKNIFE[call]
    decimals = variables if role == "variables" else ["stratum", "psu"]
    got, want = (
        _frame(run(_sample(base, cols).weighting.create_jk_wgts())) for cols in (decimals, None)
    )
    assert_frame_equal(got, want, rel_tol=1e-12)


@pytest.mark.parametrize("decimals", [["g"], ["stratum", "psu"]], ids=["cells", "design"])
@pytest.mark.parametrize("n_imputations", [1, 3])
@pytest.mark.parametrize("call", IMPUTED)
def test_matches_float_with_an_imputed_variable(base, call, n_imputations, decimals):
    got, want = (
        _frame(IMPUTED[call](_sample(base, cols), n_imputations)) for cols in (decimals, None)
    )
    assert_frame_equal(got, want, rel_tol=1e-12)


def _small(x: list[str]) -> Sample:
    return Sample(
        pl.DataFrame(
            {
                "x": pl.Series([Decimal(v) for v in x], dtype=pl.Decimal(10, 2)),
                "g": ["a", "a", "b", "b"],
                "y": [1.0, 2.0, 3.0, 6.0],
                "w": [1.0] * 4,
            }
        ),
        Design(wgt="w"),
    )


def _text(levels) -> list[str]:
    # repr, not ==: Decimal("1.00") == 1.0, so a float level would pass.
    return [repr(v) for v in levels]


def test_prop_by_hand():
    est = _small(["10.00", "-1.00", "10.00", "-1.00"]).estimation.prop("x").estimates
    assert _text(e.y_level for e in est) == ["Decimal('-1.00')", "Decimal('10.00')"]
    assert [e.est for e in est] == pytest.approx([0.5, 0.5])
    # p(1 - p) / (n - 1) = 0.25 / 3
    assert [e.se for e in est] == pytest.approx([(0.25 / 3) ** 0.5] * 2)


def test_prop_of_a_single_level():
    (est,) = _small(["0.00"] * 4).estimation.prop("x").estimates
    assert _text([est.y_level]) == ["Decimal('0.00')"]
    assert (est.est, est.se) == (1.0, 0.0)


def test_mean_by_hand():
    est = _small(["1.00", "2.50"] * 2).estimation.mean("y", by="x").estimates
    assert _text(e.by_level[0] for e in est) == ["Decimal('1.00')", "Decimal('2.50')"]
    assert [e.est for e in est] == pytest.approx([2.0, 4.0])


def test_column_shares_by_hand():
    cells = _small(["1.00", "2.00"] * 2).categorical.tabulate("x", "g", share_of="col").estimates
    assert [c.est for c in cells] == pytest.approx([0.5] * 4)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.estimation.prop("x"),
        lambda s: s.categorical.tabulate("x", "g", share_of="col"),
    ],
    ids=["prop", "column_shares"],
)
def test_prop_refuses_fractions_as_it_does_for_floats(call):
    with pytest.raises(svy.errors.EstimationError, match="'x' with non-integer values") as exc:
        call(_small(["1.00", "2.50"] * 2))
    assert exc.value.code == Code.PROP_NOT_CATEGORICAL


def test_domains_and_psus_that_differ_beyond_float_precision_stay_apart():
    ids = pl.Series([Decimal(2**53), Decimal(2**53 + 1), Decimal(7)] * 2, dtype=pl.Decimal(38, 0))
    data = pl.DataFrame({"id": ids, "y": [1.0, 2.0, 3.0, 5.0, 4.0, 3.0]})
    by_id = Sample(data, Design()).estimation.mean("y", by="id").estimates
    assert [e.by_level[0] for e in by_id] == [7, 2**53, 2**53 + 1]
    assert [e.est for e in by_id] == pytest.approx([3.0, 3.0, 3.0])
    assert Sample(data, Design(psu="id")).estimation.mean("y").estimates[0].df == 2


def test_glm_terms_and_reference_stay_as_the_column_holds_them(base):
    data = base.with_columns(cut=pl.col("cut").replace(0.25, 0.1).cast(pl.Decimal(12, 2)))
    fit = _sample(data).glm.continuous("y", x=[Cat("cut", ref=Decimal("0.10"))])
    assert fit.to_polars()["term"].to_list() == ["_intercept_", "cut_-2.50", "cut_10.00"]


def test_data_keeps_its_decimals(base):
    sample = _sample(base, ["x", "psu"])
    sample.estimation.prop("x")
    assert sample.data.schema["x"] == sample.data.schema["psu"] == pl.Decimal(12, 2)
