"""Sample.compare(): each kind of difference planted alone and read back from the report."""

from __future__ import annotations

import datetime as dt
import sys
import warnings

import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.core.compare import OVERVIEW_SCHEMA
from svy.core.enumerations import MeasurementType, MetadataSource
from svy.errors import Code, ExperimentalWarning
from svy.metadata import LabellingCatalog


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

KEY = svy.Design(case_id="id")
FULL = svy.Design(case_id="id", stratum="reg", psu="psu", wgt="w")


def _frame(**columns) -> pl.DataFrame:
    base = {
        "id": [1, 2, 3, 4],
        "reg": ["N", "N", "S", "S"],
        "psu": [1, 2, 1, 2],
        "w": [1.0, 2.0, 3.0, 4.0],
        "age": [30, 40, 50, 60],
    }
    return pl.DataFrame(base | columns)


def _sample(design: svy.Design | None = FULL, **columns) -> svy.Sample:
    return svy.Sample(_frame(**columns), design)


def _of(values, dtype=None, ids=None, design=KEY) -> svy.Sample:
    x = pl.Series("x", values, dtype=dtype)
    return svy.Sample(pl.DataFrame({"id": ids or list(range(len(x))), "x": x}), design)


def _overview(report) -> list[tuple]:
    return report.to_polars().rows()


def _x(report):
    return next(v for v in report.data.values.variables if v.var == "x")


# ---- equal samples ---------------------------------------------------------------


@pytest.mark.parametrize(
    "values, dtype",
    [
        ([1, 2, None], pl.Int64),
        ([1, 2, None], pl.UInt8),
        ([1.5, float("inf"), None], pl.Float64),
        (["a", "b", None], pl.String),
        ([True, False, None], pl.Boolean),
        (["a", "b", None], pl.Categorical),
        (["a", "b", None], pl.Enum(["a", "b"])),
        ([dt.date(2026, 1, 1), dt.date(2026, 1, 2), None], pl.Date),
        ([[1, 2], [3], None], pl.List(pl.Int64)),
        ([None, None, None], pl.Null),
    ],
    ids=str,
)
def test_same_values_are_equal_for_every_type(values, dtype):
    r = _of(values, dtype).compare(_of(values, dtype))
    assert r.equal and r.design.equal and r.meta.equal and r.data.equal
    assert_frame_equal(r.to_polars(), OVERVIEW_SCHEMA.to_frame())
    assert (_x(r).n_compared, _x(r).n_diff, _x(r).n_null_mismatch) == (3, 0, 0)
    assert r.mismatches("x").height == 0
    assert repr(r) == "Samples are equal"


def test_equal_with_a_full_design_and_other_row_order():
    a = _sample()
    b = svy.Sample(a.data.reverse(), FULL)
    assert a.compare(b).equal


# ---- design ----------------------------------------------------------------------


def test_a_design_setting_that_differs():
    b = svy.Sample(_frame(), svy.Design(case_id="id", stratum=("reg", "psu"), wgt="w"))
    r = _sample(svy.Design(case_id="id", stratum="reg", wgt="w")).compare(b)
    assert _overview(r) == [("design", None, "stratum", "changed", "reg", "reg, psu", None)]
    assert not r.equal and r.meta.equal and r.data.equal


def test_a_design_part_that_differs():
    r = _sample().compare(_sample(FULL.update(singleton=svy.Singleton("center"))))
    assert _overview(r) == [
        ("design", None, "singleton", "changed", None, "Singleton('center')", None)
    ]


def test_replicate_weights_that_differ():
    reps = {"r1": [1.0] * 4, "r2": [2.0] * 4}
    a = _sample(svy.Design(case_id="id", wgt="w"), **reps)
    rep = svy.JackknifeWgts(prefix="r", n_reps=2)
    r = a.compare(_sample(svy.Design(case_id="id", wgt="w", rep_wgts=rep), **reps))
    assert [(d.field, d.base) for d in r.design.differs] == [("rep_wgts", None)]


def test_an_adjusted_weight_shows_in_design_and_data():
    a = _sample()
    b = a.weighting.normalize(controls=20)
    r = a.compare(b)
    assert {d.field for d in r.design.differs} == {"wgt", "wgt_adjustment"}
    assert r.data.columns.only_other == [b.design.wgt]
    assert (r.design.base.wgt_sum, r.design.other.wgt_sum) == (10.0, pytest.approx(20.0))


def test_design_counts_are_side_by_side_and_do_not_enter_equal():
    r = _sample().compare(_sample(psu=[1, 1, 1, 2], w=[1.0, 1.0, 1.0, 1.0]))
    # N keeps one PSU. Kish: 4 * (1 + 4 + 9 + 16) / 10^2 = 1.2, and 1 for equal weights.
    base, other = r.design.base, r.design.other
    assert (base.n_strata, base.n_psus, base.n_singletons, base.wgt_sum) == (2, 4, 0, 10.0)
    assert (other.n_strata, other.n_psus, other.n_singletons, other.wgt_sum) == (2, 3, 1, 4.0)
    assert (base.wgt_deff, other.wgt_deff) == (pytest.approx(1.2), pytest.approx(1.0))
    assert r.design.equal and not r.data.equal
    assert r.to_polars("design").rows()[2] == ("n_singletons", "0", "1")


def test_undeclared_design_parts_have_no_count():
    c = _sample(None).compare(_sample(None)).design.base
    assert (c.n_strata, c.n_psus, c.n_singletons, c.wgt_sum, c.wgt_deff) == (None,) * 5


# ---- metadata --------------------------------------------------------------------


def _labelled(labels: dict, **kwargs) -> svy.Sample:
    s = _of([1, 2, 1], **kwargs)
    s.meta.set_value_labels({"x": labels})
    return s


def test_a_variable_label_that_differs():
    a, b = _of([1, 2]), _of([1, 2])
    a.meta.set_var_labels({"x": "Age"})
    b.meta.set_var_labels({"x": "Age in years"})
    r = a.compare(b)
    assert _overview(r) == [("meta", "x", "label", "changed", "Age", "Age in years", None)]


@pytest.mark.parametrize("field, value", [("unit", "years"), ("notes", "asked in wave 2")])
def test_unit_and_notes_are_compared(field, value):
    a, b = _of([1, 2]), _of([1, 2])
    b.meta.set("x", b.meta.get("x")._clone(**{field: value}))
    assert _overview(a.compare(b)) == [("meta", "x", field, "changed", None, value, None)]


def test_where_metadata_came_from_is_not_a_difference():
    a, b = _of([1, 2]), _of([1, 2])
    for s, source in ((a, MetadataSource.IMPORTED), (b, MetadataSource.USER)):
        s.meta.set("x", s.meta.get("x")._clone(label="Age", source=source))
    assert a.meta.get("x").source != b.meta.get("x").source
    assert a.compare(b).equal


def test_value_labels_are_compared_code_by_code():
    a = _labelled({1: "Married", 2: "Separated", 8: "DK"})
    b = _labelled({1: "Married", 2: "Divorced", 9: "Refused"})
    r = a.compare(b)
    assert [row[2:] for row in _overview(r)] == [
        ("value_labels", "codes_only_base", "8=DK", None, 1),
        ("value_labels", "codes_only_other", None, "9=Refused", 1),
        ("value_labels", "codes_relabelled", "2=Separated", "2=Divorced", 1),
    ]
    assert r.to_polars("meta").select("kind", "code", "base", "other").rows() == [
        ("codes_only_base", "8", "DK", None),
        ("codes_only_other", "9", None, "Refused"),
        ("codes_relabelled", "2", "Separated", "Divorced"),
    ]
    assert r.data.equal


def test_category_order_counts_only_for_an_ordered_variable():
    a, b = _of(["lo", "hi"]), _of(["lo", "hi"])
    for s, order in ((a, ["lo", "hi"]), (b, ["hi", "lo"])):
        s.meta.set_categories("x", order)
    assert a.compare(b).equal
    for s, order in ((a, ["lo", "hi"]), (b, ["hi", "lo"])):
        s.meta.set_categories("x", order, ordered=True)
    assert [d.field for d in a.compare(b).meta.differs] == ["categories"]


def _people(ids: list[str], region: list[str], dtype=pl.String, *, label: bool = False):
    df = pl.DataFrame({"id": ids, "region": pl.Series(region, dtype=pl.String).cast(dtype)})
    s = svy.Sample(df, KEY)
    if label:
        s.meta.set_var_labels({"id": "Person", "region": "Region"})
    return s


@pytest.mark.parametrize("label", [False, True])
@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical])
def test_a_lost_row_or_edited_text_is_not_a_metadata_difference(dtype, label):
    a = _people(["a", "b", "c"], ["N", "S", "E"], dtype, label=label)
    lost = _people(["a", "b"], ["N", "S"], dtype, label=label)
    assert _overview(a.compare(lost)) == [("data", None, "rows", "rows_only_base", None, None, 1)]
    edited = _people(["a", "b", "c"], ["N", "S", "W"], dtype, label=label)
    assert _overview(a.compare(edited)) == [("data", "region", None, "values", None, None, 1)]


@pytest.mark.parametrize("n", [1000, 1001])
def test_the_number_of_text_values_is_not_a_metadata_difference(n):
    ids = [f"p{i}" for i in range(n + 1)]
    a, b = _people(ids, ["N"] * (n + 1)), _people(ids[:n], ["N"] * n)
    assert _overview(a.compare(b)) == [("data", None, "rows", "rows_only_base", None, None, 1)]


def test_declared_text_categories_are_compared():
    a, b = _people(["a", "b"], ["N", "S"]), _people(["a", "b"], ["N", "S"])
    a.meta.set_categories("region", ["N", "S", "E"])
    r = a.compare(b)
    assert _overview(r) == [
        ("meta", "region", "categories", "changed", "N, S, E", "N, S", None),
    ]


@pytest.mark.parametrize("theirs", [None, [1, 2, 9]])
def test_declared_numeric_categories_are_compared_even_when_they_match_the_data(theirs):
    a, b = _of([1, 2]), _of([1, 2])
    a.meta.set_categories("x", [1, 2])
    if theirs:
        b.meta.set_categories("x", theirs)
    assert "categories" in [d.field for d in a.compare(b).meta.differs]


def test_a_declared_type_of_a_text_variable_is_compared():
    a, b = _people(["a", "b"], ["N", "S"]), _people(["a", "b"], ["N", "S"])
    a.meta.set_type("region", MeasurementType.STRING)
    assert "mtype" in [d.field for d in a.compare(b).meta.differs]


def test_print_shortens_long_categories():
    a, b = _of(["v0"]), _of(["v0"])
    a.meta.set_categories("x", [f"v{i}" for i in range(30)])
    r = a.compare(b, limit=3)
    assert "v0, v1, v2, and 27 more" in str(r) and "v3," not in str(r)
    assert "v29" in r.to_polars()["base"][0]


def _with_catalog(mapping: dict | None, *, use: bool = False) -> svy.Sample:
    catalog = LabellingCatalog()
    if mapping:
        catalog.add_scheme(concept="sat", mapping=mapping)
    s = svy.Sample(pl.DataFrame({"id": [1, 2], "x": [1, 2]}), KEY, catalog=catalog)
    if use:
        s.meta.set_scheme({"x": "sat"})
    return s


def test_catalog_schemes_are_compared_even_when_unused():
    a, b = _with_catalog({1: "Good"}), _with_catalog({1: "Bad"})
    [row] = _overview(a.compare(b))
    assert row == ("meta", None, "catalog", "scheme_changed", "sat: 1=Good", "sat: 1=Bad", None)
    none = _with_catalog(None)
    assert [d.kind for d in a.compare(none).meta.differs] == ["scheme_only_base"]
    assert [d.kind for d in none.compare(a).meta.differs] == ["scheme_only_other"]
    assert a.compare(b, cols="x").equal


def test_a_catalog_scheme_that_a_compared_variable_uses():
    r = _with_catalog({1: "Good"}, use=True).compare(_with_catalog({1: "Bad"}, use=True), cols="x")
    assert [(d.var, d.kind) for d in r.meta.differs] == [
        ("x", "codes_relabelled"),
        (None, "scheme_changed"),
    ]


# ---- columns ---------------------------------------------------------------------


def test_variables_only_one_sample_holds():
    r = _sample(p=[1] * 4).compare(_sample(q=[1] * 4))
    assert _overview(r) == [
        ("data", "p", None, "only_base", None, None, None),
        ("data", "q", None, "only_other", None, None, None),
    ]
    held = r.to_polars("data").filter(pl.col("var").is_in(["p", "q"]))
    assert held.select("var", "in_base", "in_other").rows() == [
        ("p", True, False),
        ("q", False, True),
    ]


def test_a_type_that_differs_over_equal_values():
    r = _of([1, 2], pl.Int64).compare(_of([1, 2], pl.Int32))
    assert _overview(r) == [("data", "x", None, "dtype", "Int64", "Int32", None)]
    assert _x(r).n_diff == 0 and not r.equal


def test_types_that_cannot_be_compared_are_reported_not_passed():
    r = _of([1, 2]).compare(_of(["1", "2"]))
    kinds = [row[3] for row in _overview(r) if row[0] == "data"]
    assert kinds == ["dtype", "not_compared"]
    assert r.data.values.skipped == ["x"] and not r.data.values.equal
    with pytest.raises(svy.errors.DataError) as err:
        r.mismatches("x")
    assert err.value.code == "MISSING_COLUMNS" and "Not compared" in err.value.hint


def test_column_order_is_noted_but_equal():
    a = _sample()
    b = svy.Sample(a.data.select("age", "id", "reg", "psu", "w"), FULL)
    r = a.compare(b)
    assert r.data.columns.order_differs and r.equal


# ---- rows ------------------------------------------------------------------------


def test_rows_only_one_sample_holds():
    r = _of([1, 2, 3], ids=[1, 2, 3]).compare(_of([2, 3, 4, 5], ids=[2, 3, 4, 5]))
    rows = r.data.rows
    assert (rows.n_base, rows.n_other, rows.n_matched) == (3, 4, 2)
    assert (rows.examples_only_base, rows.examples_only_other) == ([1], [4, 5])
    assert [row[2:] for row in _overview(r)] == [
        ("rows", "rows_only_base", None, None, 1),
        ("rows", "rows_only_other", None, None, 2),
    ]


def test_without_a_case_id_rows_match_by_position():
    r = _of([1, 2, 3], design=None).compare(_of([1, 9], design=None))
    assert r.data.rows.key is None
    assert (r.data.rows.n_matched, r.data.rows.n_only_base) == (2, 1)
    assert r.data.rows.examples_only_base == [2]
    assert r.mismatches("x").rows() == [(1, 2, 9, 7)]
    assert r.mismatches("x").columns == ["row", "base", "other", "diff"]


def test_a_panel_matches_on_case_and_wave():
    d = svy.Design(case_id="id", wave="t")
    a = pl.DataFrame({"id": [1, 2, 1, 2], "t": [1, 1, 2, 2], "x": [10, 20, 11, 21]})
    b = a.with_columns(x=pl.Series([10, 20, 11, 99])).reverse()
    r = svy.Sample(a, d).compare(svy.Sample(b, d))
    assert r.data.rows.key == ["id", "t"]
    assert r.mismatches("x").rows() == [(2, 2, 21, 99, 78)]


def test_on_overrides_the_designs_and_takes_several_columns():
    a = pl.DataFrame({"h": [1, 1, 2], "p": [1, 2, 1], "x": [5, 6, 7]})
    r = svy.Sample(a).compare(svy.Sample(a[[2, 0]]), on=["h", "p"])
    assert (r.data.rows.key, r.data.rows.n_matched) == (["h", "p"], 2)
    assert r.data.rows.examples_only_base == [(1, 2)]


def test_null_keys_match_nothing():
    s = svy.Sample(pl.DataFrame({"k": [1, None, None], "x": [1, 2, 3]}))
    r = s.compare(s, on="k")
    rows = r.data.rows
    assert (rows.n_matched, rows.n_null_key_base, rows.n_null_key_other) == (1, 2, 2)
    assert (rows.n_only_base, rows.n_only_other) == (0, 0)
    assert [row[3] for row in _overview(r)] == ["null_key_base", "null_key_other"]
    assert not r.equal


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt64, pl.Float64])
def test_integer_keys_match_across_number_types(dtype):
    a = pl.DataFrame({"id": [1, 2, 3], "x": [1, 2, 3]})
    r = svy.Sample(a, KEY).compare(svy.Sample(a.cast({"id": dtype}), KEY))
    assert r.data.rows.n_matched == 3
    assert [v.var for v in r.data.values.variables if v.n_diff] == []


def test_mismatches_keep_the_base_order():
    n = 20_000
    ids = pl.Series("id", range(n)).shuffle(seed=1)
    a = pl.DataFrame({"id": ids, "x": ids})
    b = a.with_columns(x=pl.col("x") + 1).sample(fraction=1, shuffle=True, seed=2)
    r = svy.Sample(a, KEY).compare(svy.Sample(b, KEY))
    assert r.mismatches("x")["id"].to_list() == ids.to_list()
    assert set(r.mismatches("x")["diff"]) == {1}


# ---- values ----------------------------------------------------------------------


def test_one_value_that_differs():
    r = _sample().compare(_sample(age=[30, 40, 53, 60]))
    assert _overview(r) == [("data", "age", None, "values", None, None, 1)]
    assert r.mismatches("age").rows(named=True) == [{"id": 3, "base": 50, "other": 53, "diff": 3}]
    v = next(v for v in r.data.values.variables if v.var == "age")
    assert (v.max_abs_diff, v.max_rel_diff) == (3.0, pytest.approx(3 / 53))
    assert r.data.values.n_rows_any_diff == 1


def test_rows_with_any_difference_are_counted_once():
    r = _sample().compare(_sample(age=[31, 40, 53, 60], w=[1.0, 2.0, 9.0, 4.0]))
    assert r.data.values.n_rows_any_diff == 2


def test_a_null_equals_a_null_only():
    r = _of([None, None, 1, 1]).compare(_of([None, 1, None, 1]))
    assert (_x(r).n_diff, _x(r).n_null_mismatch, _x(r).max_abs_diff) == (2, 2, 0.0)
    assert r.mismatches("x").rows() == [(1, None, 1, None), (2, 1, None, None)]


def test_a_tolerance_never_covers_a_null_or_an_infinity():
    inf = float("inf")
    r = _of([None, inf, inf, -inf]).compare(_of([1.0, 5.0, inf, inf]), abs_tol=1e9, rel_tol=1.0)
    assert r.mismatches("x")["id"].to_list() == [0, 1, 3]
    assert _x(r).max_abs_diff == inf


@pytest.mark.parametrize(
    "a, b, tol, equal",
    [
        (1.0, 1.5, {"abs_tol": 0.5}, True),
        (1.0, 1.75, {"abs_tol": 0.5}, False),
        (100.0, 110.0, {"rel_tol": 0.095}, True),  # 10 <= 0.095 * 110 = 10.45
        (100.0, 112.0, {"rel_tol": 0.095}, False),  # 12 > 0.095 * 112 = 10.64
        (0.0, 1e-9, {"rel_tol": 0.5}, False),
        (0.0, 0.0, {"rel_tol": 0.5}, True),
        (100.0, 110.0, {"abs_tol": 6.0, "rel_tol": 0.055}, False),  # the larger, not the sum
    ],
)
def test_tolerance_is_polars_rule_and_symmetric(a, b, tol, equal):
    for left, right in ((a, b), (b, a)):
        assert _of([left]).compare(_of([right]), **tol).equal is equal
        frames = pl.DataFrame({"x": [left]}), pl.DataFrame({"x": [right]})
        full = {"abs_tol": 0.0, "rel_tol": 0.0} | tol
        if equal:
            assert_frame_equal(*frames, **full)
        else:
            with pytest.raises(AssertionError):
                assert_frame_equal(*frames, **full)


def test_tolerance_applies_to_integers_too():
    assert _of([10, 20]).compare(_of([12, 20]), abs_tol=2).equal
    assert not _of([10, 20]).compare(_of([13, 20]), abs_tol=2).equal


def test_large_integers_are_compared_exactly():
    big = 2**60
    r = _of([big, big]).compare(_of([big + 1, big], pl.UInt64))
    assert (_x(r).n_diff, _x(r).max_abs_diff) == (1, 1.0)
    assert r.mismatches("x")["diff"].to_list() == [1]


def test_unsigned_differences_do_not_wrap():
    r = _of([5], pl.UInt8).compare(_of([3], pl.UInt8))
    assert r.mismatches("x")["diff"].to_list() == [-2]
    assert _x(r).max_abs_diff == 2.0


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["b", "a"])], ids=["cat", "enum"])
def test_categories_compare_by_text(dtype):
    r = _of(["a", "b"]).compare(_of(["a", "a"], dtype))
    assert r.mismatches("x").rows() == [(1, "b", "a")]


def test_an_all_null_column_against_values():
    r = _of([None, None], pl.Null).compare(_of([1, None]))
    assert (_x(r).n_diff, _x(r).max_abs_diff) == (1, None)


# ---- codes against labels --------------------------------------------------------


TEXT = {1: "Married", 2: "Single", 3: "Divorced"}


def _coded(values, labels=TEXT, dtype=None) -> svy.Sample:
    s = _of(values, dtype)
    if labels:
        s.meta.set_value_labels({"x": labels})
    return s


@pytest.mark.parametrize(
    "dtype", [pl.String, pl.Categorical, pl.Enum(list(TEXT.values()))], ids=["str", "cat", "enum"]
)
def test_codes_against_labels_compare_as_labels(dtype):
    a = _coded([1, 2, 3, None])
    b = _coded(["Married", "Single", "Divorced", None], dtype=dtype)
    r = a.compare(b)
    assert _x(r).representation == ("codes", "labels")
    assert _x(r).n_diff == 0 and not r.equal
    assert ("data", "x", None, "codes_vs_labels", "codes", "labels", 4) in _overview(r)
    assert _x(b.compare(a)).representation == ("labels", "codes")


def test_real_changes_between_codes_and_labels():
    a = _coded([1, 2, 3, 1])
    b = _coded(["Married", "Divorced", "Divorced", None])
    r = a.compare(b)
    assert (_x(r).n_diff, _x(r).n_null_mismatch) == (2, 1)
    assert r.mismatches("x").rows(named=True) == [
        {"id": 1, "base": 2, "other": "Divorced", "translated": "Single"},
        {"id": 3, "base": 1, "other": None, "translated": "Married"},
    ]
    assert b.compare(a).mismatches("x")["translated"].to_list() == ["Single", "Married"]


def test_text_codes_against_labels():
    labels = {"m": "Married", "s": "Single"}
    r = _coded(["m", "s"], labels).compare(_coded(["Married", "Married"], labels))
    assert _x(r).representation == ("codes", "labels") and _x(r).n_diff == 1


@pytest.mark.parametrize(
    "codes, texts, base_labels, other_labels",
    [
        ([1, 2], ["Married", "Single"], TEXT, TEXT | {2: "Never married"}),
        ([1, 7], ["Married", "Single"], TEXT, TEXT),
        ([1, 2], ["Married", "Widowed"], TEXT, TEXT),
        ([1, 2], ["1", "2"], {1: "1", 2: "2"}, {1: "1", 2: "2"}),
        ([1, 2], ["Married", "Single"], None, None),
        ([None, None], ["Married", "Single"], TEXT, TEXT),
    ],
    ids=["labels-differ", "unknown-code", "unknown-label", "ambiguous", "no-labels", "all-null"],
)
def test_codes_against_labels_is_not_guessed(codes, texts, base_labels, other_labels):
    a = _coded(codes, base_labels, dtype=pl.Int64)
    r = a.compare(_coded(texts, other_labels))
    assert r.data.values.skipped == ["x"]
    assert "codes_vs_labels" not in r.to_polars()["kind"].to_list()


# ---- cols= -----------------------------------------------------------------------


def test_cols_limits_the_variables_but_keeps_the_design_columns():
    a = _sample(p=[1] * 4)
    b = _sample(p=[2] * 4, age=[0] * 4, w=[1.0, 2.0, 3.0, 9.0])
    a.meta.set_var_labels({"age": "Age"})
    r = a.compare(b, cols="p")
    assert [(row[1], row[3]) for row in _overview(r)] == [("w", "values"), ("p", "values")]
    assert r.cols == ["p"] and repr(r).startswith("Samples differ (compared: p)")


def test_cols_in_one_sample_is_reported_and_in_neither_raises():
    a, b = _sample(p=[1] * 4), _sample()
    assert a.compare(b, cols="p").data.columns.only_base == ["p"]
    with pytest.raises(svy.errors.DataError) as err:
        a.compare(b, cols=["p", "nope"])
    assert err.value.code == "MISSING_COLUMNS" and "'nope'" in err.value.detail


# ---- the report ------------------------------------------------------------------


def test_swapping_the_samples_swaps_the_sides():
    a = _sample(p=[1] * 4, x=[1.0, 2.0, 3.0, 4.0])
    b = svy.Sample(_frame(x=[1.0, 2.5, 3.0, 9.0], q=[1] * 4)[:3], FULL)
    ab, ba = (r.to_polars("data") for r in (a.compare(b), b.compare(a)))
    same = ["n_compared", "n_diff", "n_null_mismatch", "max_abs_diff", "max_rel_diff"]
    assert_frame_equal(
        ab.sort("var").select("var", pl.col("in_base").alias("in_other"), *same),
        ba.sort("var").select("var", "in_other", *same),
    )
    assert a.compare(b).data.rows.n_only_base == b.compare(a).data.rows.n_only_other == 1


@pytest.mark.parametrize("n_base, n_other", [(0, 0), (0, 2), (2, 0), (1, 1)])
def test_empty_and_single_row_samples(n_base, n_other):
    df = pl.DataFrame({"id": [1, 2], "x": [1, 2]})
    r = svy.Sample(df[:n_base], KEY).compare(svy.Sample(df[:n_other], KEY))
    assert r.data.rows.n_matched == min(n_base, n_other)
    assert r.data.equal is (n_base == n_other)
    assert r.to_polars().schema == OVERVIEW_SCHEMA


def test_no_shared_columns():
    r = svy.Sample(pl.DataFrame({"a": [1]})).compare(svy.Sample(pl.DataFrame({"b": [1]})))
    assert (r.data.columns.only_base, r.data.columns.only_other) == (["a"], ["b"])
    assert r.data.values.variables == []


def test_the_samples_are_left_alone_and_later_changes_do_not_reach_the_report():
    a, b = _sample(), _sample(age=[31, 40, 50, 60])
    before = a.data
    r = a.compare(b)
    a.wrangling.mutate({"age": svy.col("age") * 0}, inplace=True)
    assert before["age"].to_list() == [30, 40, 50, 60]
    assert r.mismatches("age").rows() == [(1, 30, 31, 1)]


def test_print_shows_only_what_differs_and_caps_the_examples():
    a = _of(list(range(50)), ids=list(range(50)))
    b = _of(list(range(100, 150)), ids=list(range(100, 150)))
    text = str(a.compare(b, limit=2))
    assert "Rows" in text and "50 (e.g. 0, 1)" in text
    assert "Design" not in text


def test_print_keeps_bracketed_labels():
    r = _labelled({1: "[dk]"}).compare(_labelled({1: "[rf]"}))
    assert "1=[dk]" in str(r) and "1=[rf]" in str(r)


def test_a_key_named_like_a_result_column():
    df = pl.DataFrame({"base": [1, 2], "x": [1, 2]})
    r = svy.Sample(df).compare(svy.Sample(df.with_columns(x=pl.lit(0))), on="base")
    with pytest.raises(svy.errors.EstimationError) as err:
        r.mismatches("x")
    assert err.value.code == "RESULT_COLUMN_CLASH" and "'base'" in err.value.detail


def test_the_first_call_says_it_is_experimental(monkeypatch):
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    a = _sample()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert a.compare(a).equal and a.compare(a).equal
    (only,) = [r for r in rec if isinstance(r.message, ExperimentalWarning)]
    assert only.message.code == Code.EXPERIMENTAL and "Sample.compare()" in only.message.detail
    assert "**Experimental.**" in svy.Sample.compare.__doc__


# ---- errors ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, code",
    [
        ({"abs_tol": -1}, "INVALID_RANGE"),
        ({"rel_tol": float("nan")}, "INVALID_RANGE"),
        ({"abs_tol": "0.1"}, "INVALID_TYPE"),
        ({"rel_tol": True}, "INVALID_TYPE"),
        ({"limit": -1}, "INVALID_RANGE"),
        ({"limit": 1.5}, "INVALID_TYPE"),
        ({"on": "nope"}, "MISSING_COLUMNS"),
        ({"on": []}, "INVALID_TYPE"),
        ({"cols": 3}, "INVALID_TYPE"),
    ],
)
def test_bad_arguments(kwargs, code):
    with pytest.raises(svy.errors.DataError) as err:
        _sample().compare(_sample(), **kwargs)
    assert (err.value.code, err.value.param) == (code, next(iter(kwargs)))


@pytest.mark.parametrize("other", [None, _frame(), [_sample()]], ids=["none", "frame", "list"])
def test_other_must_be_one_sample(other):
    with pytest.raises(svy.errors.DataError) as err:
        _sample().compare(other)
    assert (err.value.code, err.value.param) == ("INVALID_TYPE", "other")


@pytest.mark.parametrize("design", [None, svy.Design(case_id="age")], ids=["none", "another"])
def test_different_case_ids_need_on(design):
    a, b = _sample(), _sample(design)
    with pytest.raises(svy.errors.DataError) as err:
        a.compare(b)
    assert err.value.code == "COMPARE_KEY_MISMATCH" and "['id']" in err.value.detail
    assert a.compare(b, on="id").data.equal


def test_a_key_that_repeats():
    with pytest.raises(svy.errors.DataError) as err:
        _sample().compare(_sample(), on="reg")
    assert err.value.code == "COMPARE_KEY_NOT_UNIQUE"
    assert "['reg']" in err.value.detail and "'N'" in err.value.detail


def test_keys_of_types_that_do_not_join():
    a = pl.DataFrame({"id": [1, 2]})
    with pytest.raises(svy.errors.DataError) as err:
        svy.Sample(a).compare(svy.Sample(a.cast(pl.String)), on="id")
    assert (err.value.code, err.value.where) == ("JOIN_KEY_TYPE_MISMATCH", "Sample.compare")


def test_unknown_component():
    with pytest.raises(svy.errors.DataError) as err:
        _sample().compare(_sample()).to_polars("rows")
    assert err.value.code == "INVALID_CHOICE"
