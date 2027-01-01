# tests/svy/categorical/test_tabulate_text_codes.py
"""tabulate shows text codes as the column holds them: "01" is not "1"."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import polars as pl
import pytest

import svy


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

METHODS = ["taylor", "replication"]

CODES = ["01", "02", "01", "10"]
BOTH = ["01", "1", "1", "10"]  # two codes that are the same number

# column type -> its levels, in order
TEXT_TYPES = {
    "string": (pl.String(), ["01", "02", "10"]),
    "categorical": (pl.Categorical(), ["01", "02", "10"]),
    "enum": (pl.Enum(["10", "02", "01"]), ["10", "02", "01"]),
}

# Four equal weights and no clusters: SE = sqrt(p(1 - p) / 3), which JK1 equals.
SE_HALF = 0.5 / 3**0.5
SE_QUARTER = 0.25


def _sample(x, *, dtype=None, labels=None) -> svy.Sample:
    df = pl.DataFrame(
        {"x": pl.Series(x, dtype=dtype), "g": ["a", "a", "b", "b"], "w": [1.0] * 4, "u": range(4)}
    )
    s = svy.Sample(df, svy.Design(wgt="w", psu="u")).weighting.create_jk_wgts()
    if labels is not None:
        s.meta.set_value_labels({"x": labels})
    return s


def _est(table) -> dict:
    return {(c.row, c.col) if table.col else c.row: c.est for c in table.estimates}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", list(TEXT_TYPES))
def test_one_way_keeps_the_codes(kind, method):
    dtype, levels = TEXT_TYPES[kind]
    t = _sample(CODES, dtype=dtype).categorical.tabulate("x", method=method)
    est = {"01": 0.5, "02": 0.25, "10": 0.25}
    se = {"01": SE_HALF, "02": SE_QUARTER, "10": SE_QUARTER}
    assert [c.row for c in t.estimates] == t.row_levels == levels
    assert t.to_polars()["x"].to_list() == levels
    assert _est(t) == pytest.approx(est)
    assert {c.row: c.se for c in t.estimates} == pytest.approx(se)
    assert t.crosstab().rows() == [(v, pytest.approx(est[v])) for v in levels]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", list(TEXT_TYPES))
def test_two_way_keeps_the_codes(kind, method):
    dtype, levels = TEXT_TYPES[kind]
    s = _sample(CODES, dtype=dtype)
    on_row = s.categorical.tabulate("x", "g", method=method)
    on_col = s.categorical.tabulate("g", "x", method=method)
    shares = {("01", "a"): 0.25, ("02", "a"): 0.25, ("01", "b"): 0.25, ("10", "b"): 0.25}
    assert {k: v for k, v in _est(on_row).items() if v} == pytest.approx(shares)
    assert {k[::-1]: v for k, v in _est(on_col).items() if v} == pytest.approx(shares)
    assert list(dict.fromkeys(c.row for c in on_row.estimates)) == levels
    assert on_row.crosstab()["x"].to_list() == levels
    assert on_col.crosstab().columns == ["g", *levels]


@pytest.mark.parametrize("method", METHODS)
def test_shares_of_a_row_or_column_keep_the_codes(method):
    s = _sample(BOTH)
    rows = s.categorical.tabulate("x", "g", share_of="row", method=method)
    cols = s.categorical.tabulate("x", "g", share_of="col", method=method)
    assert {k: v for k, v in _est(rows).items() if v} == pytest.approx(
        {("01", "a"): 1.0, ("1", "a"): 0.5, ("1", "b"): 0.5, ("10", "b"): 1.0}
    )
    assert {k: v for k, v in _est(cols).items() if v} == pytest.approx(
        {("01", "a"): 0.5, ("1", "a"): 0.5, ("1", "b"): 0.5, ("10", "b"): 0.5}
    )


@pytest.mark.parametrize("method", METHODS)
def test_codes_that_are_the_same_number_stay_apart(method):
    s = _sample(BOTH, labels={"01": "Alabama", "1": "One", "10": "Ten"})
    t = s.categorical.tabulate("x", method=method)
    assert t.to_polars().select("x", "x_label", "est").rows() == [
        ("01", "Alabama", pytest.approx(0.25)),
        ("1", "One", pytest.approx(0.5)),
        ("10", "Ten", pytest.approx(0.25)),
    ]
    two_way = s.categorical.tabulate("x", "g", method=method).crosstab(fill_missing=0.0)
    assert two_way.rows() == [("Alabama", 0.25, 0.0), ("One", 0.25, 0.25), ("Ten", 0.0, 0.25)]


@pytest.mark.parametrize(
    "labels",
    [
        {"01": "Alabama", "02": "Alaska"},
        {"1": "Alabama", "2": "Alaska"},
        {1: "Alabama", 2: "Alaska"},
    ],
    ids=["as held", "no zero", "integer"],
)
def test_labels_are_found(labels):
    s = _sample(CODES, labels=labels)
    t = s.categorical.tabulate("x")
    assert t.to_polars()["x_label"].to_list() == ["Alabama", "Alaska", "10"]
    assert t.crosstab().rows() == [("Alabama", 0.5), ("Alaska", 0.25), ("10", 0.25)]
    assert s.categorical.tabulate("g", "x").crosstab().columns == ["g", "Alabama", "Alaska", "10"]
    shown = [line.split()[0] for line in t.__plain_str__().splitlines() if "0." in line]
    assert shown == ["Alabama", "Alaska", "10"]


@pytest.mark.parametrize("code", ["1.0", "1.50", "+1", "-0", ".5", "007", " 1", "1 ", ""])
def test_text_is_shown_as_held(code):
    t = _sample([code, "b", code, "b"]).categorical.tabulate("x")
    assert _est(t) == pytest.approx({code: 0.5, "b": 0.5})


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "values, dtype",
    [
        ([1, 2, 1, 10], pl.Int64),
        ([1.0, 2.0, 1.0, 10.0], pl.Float64),
        ([1.0, 2.0, 1.0, 10.0], pl.Float32),
        ([Decimal("1.00"), Decimal("2.00"), Decimal("1.00"), Decimal("10.00")], pl.Decimal(10, 2)),
    ],
    ids=["int", "float", "float32", "decimal"],
)
def test_whole_numbers_are_shown_without_decimals(values, dtype, method):
    t = _sample(values, dtype=dtype).categorical.tabulate("x", method=method)
    assert _est(t) == pytest.approx({"1": 0.5, "2": 0.25, "10": 0.25})


@pytest.mark.parametrize("method", METHODS)
def test_shares_show_whole_numbers_without_decimals(method):
    s = _sample([1.0, 2.0, 1.0, 10.0])
    t = s.categorical.tabulate("x", "g", share_of="col", method=method)
    assert {k: v for k, v in _est(t).items() if v} == pytest.approx(
        {("1", "a"): 0.5, ("2", "a"): 0.5, ("1", "b"): 0.5, ("10", "b"): 0.5}
    )


def test_codes_left_after_a_filter_and_missing_values():
    s = _sample(["01", "1", None, "10"])
    t = s.categorical.tabulate("x", where=pl.col("u") < 3, drop_nulls=True)
    assert _est(t) == pytest.approx({"01": 0.5, "1": 0.5})


# ── Imputed variables ──────────────────────────────────────────────────────


@pytest.mark.parametrize("method", METHODS)
def test_several_imputations_keep_the_codes(method):
    s = _sample(BOTH).wrangling.mutate({"y": pl.Series(["01", "01", "1", "10"])})
    s = s.imputation.declare("z", y_imputed=["x", "y"])
    t = s.categorical.tabulate("z", method=method)
    assert t.row_levels == ["01", "1", "10"]
    assert _est(t) == pytest.approx({"01": 0.375, "1": 0.375, "10": 0.25})
    # Rubin: within (1/16 + 1/12) / 2, between 1/32 times 1 + 1/2.
    se = (7 / 96 + 3 / 64) ** 0.5
    assert [c.se for c in t.estimates] == pytest.approx([se, se, SE_QUARTER])

    shares = s.categorical.tabulate("z", "g", share_of="col", method=method)
    assert {k: v for k, v in _est(shares).items() if v} == pytest.approx(
        {("01", "a"): 0.75, ("1", "a"): 0.25, ("1", "b"): 0.5, ("10", "b"): 0.5}
    )


def _survey(codes: list[str]) -> svy.Sample:
    """`z` has two declared imputations and `h` has missing values, both written with `codes`."""
    rng = np.random.default_rng(20261231)
    n = 120
    text = np.array(codes)
    z1 = rng.choice(3, n, p=[0.2, 0.5, 0.3])
    z2 = np.where(rng.random(n) < 0.15, rng.choice(3, n), z1)
    h = [None if miss else str(v) for miss, v in zip(rng.random(n) < 0.25, text[z1])]
    df = pl.DataFrame(
        {
            "z1": text[z1],
            "z2": text[z2],
            "h": h,
            "g": rng.choice(["a", "b"], n),
            "st": np.arange(n) // 30,
            "psu": np.arange(n) // 5,
            "w": rng.uniform(1, 3, n),
        }
    )
    s = svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w"))
    return s.weighting.create_bs_wgts(n_reps=20, rng=1)


@pytest.mark.parametrize("col", [None, "g"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("var", ["declared", "imputed once"])
def test_writing_the_codes_as_words_changes_no_number(var, method, col):
    words = {"01": "a", "1": "b", "2": "c"}
    tables = []
    for codes in (list(words), list(words.values())):
        s = _survey(codes)
        if var == "declared":
            s = s.imputation.declare("v", y_imputed="z{}")
            tables.append(s.categorical.tabulate("v", col, method=method))
        else:
            s = s.imputation.impute("h", method="hotdeck", rng=3)
            tables.append(s.categorical.tabulate("h", col, method=method))
    numbers, text = tables
    assert numbers.row_levels == list(words)
    assert [(words[c.row], c.col) for c in numbers.estimates] == [
        (c.row, c.col) for c in text.estimates
    ]
    for field in ("est", "se", "lci", "uci"):
        assert [getattr(c, field) for c in numbers.estimates] == pytest.approx(
            [getattr(c, field) for c in text.estimates]
        )
    if col is not None:
        assert numbers.stats.f.value == pytest.approx(text.stats.f.value)
        assert numbers.stats.f.df_num == pytest.approx(text.stats.f.df_num)


# ── Tests of groups ────────────────────────────────────────────────────────


def test_ttest_and_ranktest_keep_the_codes():
    s = _sample(["01", "1", "01", "1"], labels={"01": "Alabama", "1": "One"})
    groups = s.categorical.ttest("u", group="x").groups
    assert (groups.levels, groups.labels) == (("01", "1"), ("Alabama", "One"))
    ranks = s.categorical.ranktest("u", group="x")
    assert (ranks.levels, ranks.level_labels) == (("01", "1"), ("Alabama", "One"))
