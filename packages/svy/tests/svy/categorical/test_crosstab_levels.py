# tests/svy/categorical/test_crosstab_levels.py
"""crosstab gives each level its own estimates, whatever its label or type."""

from __future__ import annotations

from decimal import Decimal

import polars as pl
import pytest

import svy

from svy.categorical.table import CellEst, Table
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

BOTH = ["01", "1", "1", "10"]
SAME = {"01": "One", "1": "One"}


def _sample(x, *, dtype=None, labels=None) -> svy.Sample:
    df = pl.DataFrame({"x": pl.Series(x, dtype=dtype), "g": ["a", "a", "b", "b"], "w": [1.0] * 4})
    s = svy.Sample(df, svy.Design(wgt="w"))
    if labels is not None:
        s.meta.set_value_labels({"x": labels})
    return s


def _printed_levels(table: Table) -> list[str]:
    return [line.split()[0] for line in table.__plain_str__().splitlines() if "0." in line]


# ── Levels that share a label ──────────────────────────────────────────────


def test_levels_with_one_label_keep_their_estimates():
    t = _sample(BOTH, labels=SAME).categorical.tabulate("x")
    assert t.crosstab().rows() == [("One (01)", 0.25), ("One (1)", 0.5), ("10", 0.25)]
    assert t.crosstab(use_labels=False).rows() == [("01", 0.25), ("1", 0.5), ("10", 0.25)]
    # Four equal weights: SE = sqrt(p(1 - p) / 3).
    assert t.crosstab(("est", "se")).rows() == [
        ("One (01)", "0.250 ± 0.250"),
        ("One (1)", "0.500 ± 0.289"),
        ("10", "0.250 ± 0.250"),
    ]


def test_rows_with_one_label_keep_their_estimates():
    t = _sample(BOTH, labels=SAME).categorical.tabulate("x", "g")
    wide = t.crosstab()
    assert wide.columns == ["x", "a", "b"]
    assert wide.rows() == [("One (01)", 0.25, None), ("One (1)", 0.25, 0.25), ("10", None, 0.25)]
    assert t.crosstab(fill_missing=0.0).rows()[0] == ("One (01)", 0.25, 0.0)
    cell = "0.250 ± 0.250"
    assert t.crosstab(("est", "se"), fill_missing="-").rows() == [
        ("One (01)", cell, "-"),
        ("One (1)", cell, cell),
        ("10", "-", cell),
    ]


def test_columns_with_one_label_keep_their_estimates():
    t = _sample(BOTH, labels=SAME).categorical.tabulate("g", "x")
    wide = t.crosstab()
    assert wide.columns == ["g", "One (01)", "One (1)", "10"]
    assert wide.rows() == [("a", 0.25, 0.25, None), ("b", None, 0.25, 0.25)]
    cell = "0.250 ± 0.250"
    wide = t.crosstab(("est", "se"))
    assert wide.columns == ["g", "One (01)", "One (1)", "10"]
    assert wide.rows() == [("a", cell, cell, None), ("b", None, cell, cell)]


@pytest.mark.parametrize(
    "x, labels, expected",
    [
        ([1, 2, 2, 3], {1: "Yes", 2: "Yes", 3: "No"}, ["Yes (1)", "Yes (2)", "No"]),
        (BOTH, {"01": "1"}, ["1 (01)", "1", "10"]),
        (BOTH, {"01": "One", "1": "One", "10": "One"}, ["One (01)", "One (1)", "One (10)"]),
    ],
    ids=["integer codes", "label is another code", "all levels"],
)
def test_the_code_is_added_to_shared_labels_only(x, labels, expected):
    s = _sample(x, labels=labels)
    on_row = s.categorical.tabulate("x").crosstab()
    assert on_row.rows() == list(zip(expected, [0.25, 0.5, 0.25]))
    assert s.categorical.tabulate("g", "x").crosstab().columns == ["g", *expected]


def test_shared_labels_without_declared_levels():
    meta = _sample(BOTH, labels=SAME).meta
    cells = [
        CellEst(row=r, col="", est=e, se=0.1, cv=0.1, lci=0.0, uci=1.0)
        for r, e in [("1", 0.5), ("10", 0.3), ("01", 0.2)]
    ]
    t = Table(row="x", estimates=cells, metadata=meta)
    assert sorted(t.crosstab().rows()) == [("10", 0.3), ("One (01)", 0.2), ("One (1)", 0.5)]


@pytest.mark.parametrize("code", ["row", "g"])
def test_a_labelled_code_may_be_any_word(code):
    s = _sample([code, "b", "b", "c"], labels={code: "Word"})
    wide = s.categorical.tabulate("g", "x").crosstab(fill_missing=0.0)
    assert sorted(wide.columns) == ["Word", "b", "c", "g"]
    assert wide.select("g", "Word", "b", "c").rows() == [
        ("a", 0.25, 0.25, 0.0),
        ("b", 0.0, 0.25, 0.25),
    ]


@pytest.mark.parametrize("labels", [None, {"10": "Ten"}], ids=["no labels", "one label"])
def test_codes_without_a_label_are_shown_as_held(labels):
    t = _sample(["01", "02", "01", "10"], labels=labels).categorical.tabulate("x")
    shown = ["01", "02", "Ten" if labels else "10"]
    assert t.crosstab().rows() == list(zip(shown, [0.5, 0.25, 0.25]))
    assert _printed_levels(t) == shown


# ── Numeric levels ─────────────────────────────────────────────────────────

# `low` twice, then two other levels. Listed in order.
NUMERIC = {
    "decimal": ([Decimal("1.00"), Decimal("2.50"), Decimal("10.00")], pl.Decimal(10, 2)),
    "float32": ([0.1, 0.5, 2.0], pl.Float32),
    "small float": ([1e-5, 0.5, 2.0], pl.Float64),
    "large float": ([0.5, 1e16, 1e22], pl.Float64),
}


@pytest.fixture(params=list(NUMERIC))
def numeric(request):
    """A column where the first level has two of the four rows, and its levels."""
    (low, mid, high), dtype = NUMERIC[request.param]
    return pl.Series([low, low, mid, high], dtype=dtype), pl.Series([low, mid, high], dtype=dtype)


def test_numeric_levels_keep_their_estimates(numeric):
    x, levels = numeric
    s = _sample(x)
    t = s.categorical.tabulate("x")
    shown = [c.row for c in t.estimates]
    assert t.crosstab().rows() == list(zip(shown, [0.5, 0.25, 0.25]))
    assert t.to_polars()["x"].to_list() == levels.to_list()
    assert to_polars(from_json(to_json(t)))["est"].to_list() == [0.5, 0.25, 0.25]
    assert _printed_levels(t) == shown

    assert s.categorical.tabulate("x", "g").crosstab().rows() == [
        (shown[0], 0.5, None),
        (shown[1], None, 0.25),
        (shown[2], None, 0.25),
    ]
    wide = s.categorical.tabulate("g", "x").crosstab()
    assert wide.columns == ["g", *shown]
    assert wide.rows() == [("a", 0.5, None, None), ("b", None, 0.25, 0.25)]


def test_numeric_levels_find_their_labels(numeric):
    x, levels = numeric
    names = ["Low", "Mid", "High"]
    t = _sample(x, labels=dict(zip(levels.to_list(), names))).categorical.tabulate("x")
    assert t.crosstab().rows() == list(zip(names, [0.5, 0.25, 0.25]))
    assert t.to_polars(use_labels=True)["x_label"].to_list() == names
    assert _printed_levels(t) == names


def test_float32_levels_find_labels_written_as_decimals():
    s = _sample([0.1, 0.1, 0.5, 2.0], dtype=pl.Float32, labels={0.1: "Low"})
    t = s.categorical.tabulate("x")
    assert t.crosstab().rows() == [("Low", 0.5), ("0.5", 0.25), ("2", 0.25)]
    assert t.to_polars(use_labels=True)["x_label"].to_list() == ["Low", "0.5", "2.0"]


def test_close_floats_stay_apart():
    near = 0.10000000149011612  # Float32's 0.1, here a Float64 value beside 0.1
    t = _sample([0.1, near, near, 2.0]).categorical.tabulate("x")
    assert t.crosstab().rows() == [("0.1", 0.25), (str(near), 0.5), ("2", 0.25)]
    assert t.to_polars()["x"].to_list() == [0.1, near, 2.0]


def test_a_level_without_a_cell_stays_empty():
    cells = [CellEst(row="0.5", col="", est=1.0, se=0.1, cv=0.1, lci=0.0, uci=1.0)]
    t = Table(row="x", estimates=cells, row_levels=[0.1, 0.5])
    assert t.crosstab().rows() == [("0.1", None), ("0.5", 1.0)]


def test_several_imputations_list_numeric_levels_in_order():
    s = _sample([0.5, 1e-5, 1e-5, 2.0]).wrangling.mutate({"y": pl.Series([0.5, 0.5, 1e-5, 2.0])})
    t = s.imputation.declare("z", y_imputed=["x", "y"]).categorical.tabulate("z")
    assert [c.est for c in t.estimates] == pytest.approx([0.375, 0.375, 0.25])
    assert t.to_polars()["z"].to_list() == [1e-5, 0.5, 2.0]


# ── use_labels= ────────────────────────────────────────────────────────────


def test_use_labels_overrides_the_style():
    t = _sample([1, 1, 2, 3], labels={1: "One", 2: "Two"}).categorical.tabulate("x")
    labels = [("One", 0.5), ("Two", 0.25), ("3", 0.25)]
    codes = [("1", 0.5), ("2", 0.25), ("3", 0.25)]
    t.style(use_labels=False)
    assert t.crosstab().rows() == codes
    assert t.crosstab(use_labels=True).rows() == labels
    t.style(use_labels=True)
    assert t.crosstab().rows() == labels
    assert t.crosstab(use_labels=False).rows() == codes
