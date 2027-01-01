"""read_stata(user_missing=True) keeps .a to .z as the codes Stata's value labels use for them."""

from __future__ import annotations

import io
import json
import math
import string
import struct
import warnings

from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import svy_io as sio
import svy_io.svyreadstat_rs as native

from polars.testing import assert_frame_equal
from svy_io import TaggedNA

import svy

from svy.core.enumerations import MeasurementType
from svy.errors import Code, IoError


# Stata's file format documentation: a long holds .a as 0x7fffffe6 and .z as 0x7fffffff.
A, B, D, H, S, Z = 0x7FFFFFE6, 0x7FFFFFE7, 0x7FFFFFE9, 0x7FFFFFED, 0x7FFFFFF8, 0x7FFFFFFF

FIXTURES = Path(__file__).resolve().parents[4] / "svy-io/tests/data"


def _tag(letter):
    return TaggedNA(letter)


def _write(path, data, *, labels=None, schema=None, version=118):
    """Write tags and their labels; svy-io's public writer refuses labels on tag codes."""
    specs = []
    for name, values in data.items():
        tags = [(i, v.tag) for i, v in enumerate(values) if isinstance(v, TaggedNA)]
        if tags:
            specs.append({"col": name, "rows": [i for i, _ in tags], "tags": [t for _, t in tags]})
    plain = {c: [None if isinstance(v, TaggedNA) else v for v in vs] for c, vs in data.items()}
    buf = io.BytesIO()
    pl.DataFrame(plain, schema_overrides=schema).write_ipc(buf)
    sets = {v: {str(k): text for k, text in m.items()} for v, m in (labels or {}).items()}
    native.df_write_dta_file(
        buf.getvalue(), str(path), version, None, None, json.dumps(sets), 2045, json.dumps(specs)
    )
    return path


def _read(path, **opts):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sample = svy.io.read_stata(path, **opts)
    return sample, [w.message for w in caught]


def _written(sample, path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        svy.io.write_stata(sample, path)
    data, meta = sio.read_stata(path)
    return data, meta, [str(w.message) for w in caught]


@pytest.fixture
def mixed(tmp_path):
    return _write(
        tmp_path / "mixed.dta",
        {
            "i": [1, _tag("a"), None, _tag("z"), 5, _tag("b")],
            "d": [1.5, _tag("d"), None, 2.5, _tag("a"), 3.5],
            "t": ["u", "v", "", "w", "x", "y"],
        },
    )


# ---- values ----


def test_every_tag_gets_its_code(tmp_path):
    path = _write(tmp_path / "t.dta", {"x": [1, *map(_tag, string.ascii_lowercase), None]})
    sample, _ = _read(path, user_missing=True)
    assert sample.data["x"].to_list() == [1, *range(A, Z + 1), None]


@pytest.mark.parametrize("opts", [{}, {"user_missing": False}])
def test_by_default_every_missing_is_null(mixed, opts):
    sample, warned = _read(mixed, **opts)
    assert sample.data["i"].to_list() == [1, None, None, None, 5, None]
    assert sample.data["d"].to_list() == [1.5, None, None, 2.5, None, 3.5]
    assert warned == []


@pytest.mark.parametrize(
    "opts, i, d",
    [
        ({}, [1, A, None, Z, 5, B], [1.5, D, None, 2.5, A, 3.5]),
        ({"n_rows": 2}, [1, A], [1.5, D]),
        ({"n_rows": 0}, [], []),
        ({"skip_rows": 1}, [A, None, Z, 5, B], [D, None, 2.5, A, 3.5]),
        ({"skip_rows": 2, "n_rows": 2}, [None, Z], [None, 2.5]),
        ({"skip_rows": 5}, [B], [3.5]),
        ({"skip_rows": 6}, [], []),
    ],
)
def test_rows_match_after_row_options(mixed, opts, i, d):
    sample, _ = _read(mixed, user_missing=True, **opts)
    assert sample.data["i"].to_list() == i
    assert sample.data["d"].to_list() == d


@pytest.mark.parametrize("cols", ["d", ["d"], ["t", "d"]])
def test_cols_keeps_only_those_columns(mixed, cols):
    sample, _ = _read(mixed, user_missing=True, cols=cols)
    assert sample.data.columns == ([cols] if isinstance(cols, str) else cols)
    assert sample.data["d"].to_list() == [1.5, D, None, 2.5, A, 3.5]


def test_an_unknown_column_raises(mixed):
    with pytest.raises(IoError) as ei:
        _read(mixed, user_missing=True, cols=["nope"])
    assert ei.value.code == Code.MISSING_COLUMNS and "nope" in ei.value.detail


def test_a_file_that_is_not_stata_raises(tmp_path):
    (tmp_path / "bad.dta").write_bytes(b"not a Stata file")
    with pytest.raises(IoError) as ei:
        _read(tmp_path / "bad.dta", user_missing=True)
    assert ei.value.code == Code.READSTAT_PARSE_FAILED


def test_without_tags_the_sample_is_the_same(tmp_path):
    path = _write(
        tmp_path / "t.dta",
        {
            "i": [1, None, 3],
            "x": [0.5, None, 2147483640.0],
            "s": ["a", "", "é"],
            "day": [date(2020, 2, 29), None, date(1959, 12, 31)],
            "at": [datetime(2020, 2, 29, 13, 5), None, datetime(1960, 1, 1)],
        },
        labels={"i": {1: "one", 3: "three"}},
    )
    kept, _ = _read(path, user_missing=True)
    default, _ = _read(path)
    assert_frame_equal(kept.data, default.data)
    assert kept.meta.value_labels == default.meta.value_labels == {"i": {"1": "one", "3": "three"}}


@pytest.mark.parametrize("user_missing", [False, True])
def test_a_nan_stored_in_the_file_is_null(tmp_path, user_missing):
    path = _write(tmp_path / "t.dta", {"x": [1.5, 1.2345, _tag("a")]})
    negative_nan = struct.pack("<Q", 0xFFF8000000000000)  # Stata's own missings are positive
    path.write_bytes(path.read_bytes().replace(struct.pack("<d", 1.2345), negative_nan))
    sample, _ = _read(path, user_missing=user_missing)
    assert sample.data["x"].to_list() == [1.5, None, A if user_missing else None]


def test_a_column_of_tags_only(tmp_path):
    path = _write(
        tmp_path / "t.dta", {"x": [_tag("a"), _tag("a"), _tag("s")]}, schema={"x": pl.Int64}
    )
    sample, _ = _read(path, user_missing=True)
    assert sample.data["x"].to_list() == [A, A, S]
    assert sample.meta.value_labels["x"] == {str(A): ".a", str(S): ".s"}


@pytest.mark.parametrize(
    "stored, dtype, read_as",
    [
        ("byte", pl.Int8, pl.Int64),
        ("int", pl.Int16, pl.Int64),
        ("long", pl.Int32, pl.Int64),
        ("float", pl.Float32, pl.Float64),
        ("double", pl.Float64, pl.Float64),
    ],
)
def test_codes_fit_every_storage_type(tmp_path, stored, dtype, read_as):
    values = {"byte": 1, "int": 30000, "long": 2_000_000, "float": 1.5, "double": 1.5}
    data = {"x": [values[stored], _tag("a"), _tag("z")]}
    path = _write(tmp_path / "t.dta", data, schema={"x": dtype})
    sample, _ = _read(path, user_missing=True)
    assert sample.data["x"].dtype == read_as
    assert sample.data["x"].to_list() == [values[stored], A, Z]


@pytest.mark.parametrize("version", [113, 114, 115, 117, 118, 119])
def test_every_file_format_with_tags(tmp_path, version):
    path = _write(
        tmp_path / "t.dta", {"x": [1, _tag("d")]}, labels={"x": {D: "don't know"}}, version=version
    )
    sample, _ = _read(path, user_missing=True)
    assert sample.data["x"].to_list() == [1, D]
    assert sample.meta.value_labels["x"] == {str(D): "don't know"}


@pytest.mark.parametrize("day", [date(2020, 1, 1), datetime(2020, 1, 1, 8)], ids=["%td", "%tc"])
def test_dates_cannot_hold_a_code_and_one_warning_says_so(tmp_path, day):
    path = _write(tmp_path / "t.dta", {"when": [day, _tag("d"), None], "x": [1, _tag("a"), 2]})
    sample, warned = _read(path, user_missing=True)
    assert sample.data["when"].to_list() == [day, None, None]
    assert sample.data["x"].to_list() == [1, A, 2]
    assert [w.code for w in warned] == [Code.IO_MISSING_CODES_NOT_KEPT]
    assert "when" in warned[0].detail

    _, warned = _read(path, user_missing=True, cols=["x"])
    assert warned == []


# ---- column types, the same with and without user_missing=True ----


@pytest.mark.parametrize("user_missing", [False, True])
@pytest.mark.parametrize(
    "cells",
    [[], [None], [_tag("a")], [_tag("z"), None]],
    ids=["none", "dot", "tag", "tag and dot"],
)
@pytest.mark.parametrize(
    "value, stored, read_as",
    [
        (1, pl.Int8, pl.Int64),
        (30000, pl.Int16, pl.Int64),
        (2147483620, pl.Int32, pl.Int64),
        (1.5, pl.Float64, pl.Float64),
        (2.0, pl.Float64, pl.Float64),
    ],
    ids=["byte", "int", "long", "double", "whole double"],
)
def test_the_stored_type_sets_the_column_type(
    tmp_path, value, stored, read_as, cells, user_missing
):
    path = _write(tmp_path / "t.dta", {"x": [value, *cells]}, schema={"x": stored})
    x = _read(path, user_missing=user_missing)[0].data["x"]
    assert x.dtype == read_as
    if not user_missing:
        assert x.to_list() == [value, *[None] * len(cells)]


@pytest.mark.parametrize("user_missing", [False, True])
@pytest.mark.parametrize("stored, read_as", [(pl.Int8, pl.Int64), (pl.Float64, pl.Float64)])
@pytest.mark.parametrize(
    "cells",
    [[None, None], [_tag("a"), _tag("z")], [_tag("a"), None]],
    ids=["dots", "tags", "tag and dot"],
)
def test_a_column_with_no_answers_keeps_its_type(tmp_path, cells, stored, read_as, user_missing):
    path = _write(tmp_path / "t.dta", {"x": cells}, schema={"x": stored})
    x = _read(path, user_missing=user_missing)[0].data["x"]
    assert x.dtype == read_as
    if not user_missing:
        assert x.to_list() == [None, None]


@pytest.mark.parametrize("user_missing", [False, True])
@pytest.mark.parametrize(
    "opts, rows",
    [
        ({"cols": ["d", "i"]}, slice(None)),
        ({"n_rows": 0}, slice(0)),
        ({"n_rows": 1}, slice(1)),
        ({"n_rows": 4}, slice(4)),
        ({"skip_rows": 1}, slice(1, None)),
        ({"skip_rows": 1, "n_rows": 1}, slice(1, 2)),
        ({"skip_rows": 4, "cols": ["i", "d"]}, slice(4, None)),
    ],
    ids=[
        "cols",
        "no rows",
        "before the tags",
        "n_rows",
        "skip_rows",
        "both",
        "skip_rows and cols",
    ],
)
def test_row_and_column_options_keep_the_types(mixed, opts, rows, user_missing):
    data = _read(mixed, user_missing=user_missing, **opts)[0].data
    assert (data.schema["i"], data.schema["d"]) == (pl.Int64, pl.Float64)
    if not user_missing:
        assert data["i"].to_list() == [1, None, None, None, 5, None][rows]
        assert data["d"].to_list() == [1.5, None, None, 2.5, None, 3.5][rows]


def test_integers_with_tags_are_discrete(mixed):
    meta = _read(mixed)[0].meta
    assert meta.get("i").mtype == MeasurementType.DISCRETE
    assert meta.get("d").mtype == MeasurementType.CONTINUOUS


def test_integers_with_tags_are_written_back_as_integers(mixed, tmp_path):
    data, meta, _ = _written(_read(mixed)[0], tmp_path / "back.dta")
    assert data["i"].to_list() == [1, None, None, None, 5, None]
    assert {v["name"]: v["kind"] for v in meta["vars"]} == {
        "i": "int8",
        "d": "double",
        "t": "string",
    }


# ---- labels and measurement type ----


def test_labels_of_the_file_apply_and_other_tags_show_their_letter(tmp_path):
    path = _write(
        tmp_path / "t.dta",
        {"x": [1, 2, _tag("d"), _tag("h")], "y": [1, 2, 2, _tag("d")]},
        labels={v: {1: "yes", 2: "no", D: "don't know"} for v in "xy"},
    )
    sample, _ = _read(path, user_missing=True)
    answers = {"1": "yes", "2": "no", str(D): "don't know"}
    assert sample.meta.value_labels["x"] == {**answers, str(H): ".h"}
    assert sample.meta.value_labels["y"] == answers
    assert sample.meta.get("x").mtype == MeasurementType.NOMINAL


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
@pytest.mark.parametrize("name", ["tagged-na-int.dta", "tagged-na-double.dta"])
def test_a_file_written_by_stata(name):
    # haven's test file: 1 to 5, then .a labeled "apple", .h without a label, .z labeled ".zebra".
    sample, _ = _read(FIXTURES / "stata" / name, user_missing=True)
    assert sample.data["x"].to_list() == [1, 2, 3, 4, 5, A, H, Z]
    assert sample.meta.value_labels["x"] == {str(A): "apple", str(H): ".h", str(Z): ".zebra"}


def test_a_measured_variable_stays_numeric(tmp_path):
    path = _write(
        tmp_path / "t.dta", {"age": [20.5, 31.0, 47.25, _tag("d")]}, labels={"age": {D: "refused"}}
    )
    sample, _ = _read(path, user_missing=True)
    assert sample.meta.get("age").mtype == MeasurementType.CONTINUOUS


def test_prop_shows_each_reason_with_its_label(tmp_path):
    path = _write(
        tmp_path / "t.dta",
        {"x": [1, 1, 2, _tag("d"), _tag("h"), None], "w": [1.0, 2.0, 1.0, 3.0, 1.0, 5.0]},
        labels={"x": {1: "yes", 2: "no", D: "don't know"}},
    )
    sample, _ = _read(path, user_missing=True, design=svy.Design(wgt="w"))
    prop = sample.estimation.prop("x", drop_nulls=True)
    # Weights 3, 1, 3 and 1 of 8; the plain "." is dropped.
    assert [e.est for e in prop.estimates] == pytest.approx([3 / 8, 1 / 8, 3 / 8, 1 / 8])
    text = str(prop)
    assert [text.index(label) for label in ("yes", "no", "don't know", ".h")] == sorted(
        text.index(label) for label in ("yes", "no", "don't know", ".h")
    )


def test_a_mean_counts_the_codes_until_they_are_set_to_null(tmp_path):
    path = _write(tmp_path / "t.dta", {"age": [20, 40, _tag("d"), _tag("a"), None]})
    sample, _ = _read(path, user_missing=True)
    est = sample.estimation.mean("age", drop_nulls=True).estimates[0].est
    assert est == pytest.approx((20 + 40 + D + A) / 4)

    age = svy.col("age")
    nulled = sample.wrangling.mutate({"age": svy.when(age >= A).then(None).otherwise(age)})
    assert nulled.estimation.mean("age", drop_nulls=True).estimates[0].est == pytest.approx(30)


# ---- writing back ----


@pytest.mark.parametrize("storage", [pl.Int64, pl.Float64])
def test_codes_are_written_back_as_tags(tmp_path, storage):
    values = [1, _tag("d"), None, _tag("h"), 2]
    path = _write(
        tmp_path / "t.dta",
        {"x": values},
        labels={"x": {1: "yes", 2: "no", D: "don't know"}},
        schema={"x": storage},
    )
    sample, _ = _read(path, user_missing=True)
    data, meta, warned = _written(sample, tmp_path / "back.dta")
    assert data["x"].to_list() == values
    assert meta["value_labels"][0]["mapping"] == {"1": "yes", "2": "no"}
    assert len(warned) == 1 and "Missing-value labels not written" in warned[0]

    again, _ = _read(tmp_path / "back.dta", user_missing=True)
    assert again.data["x"].to_list() == sample.data["x"].to_list()


def test_tags_without_a_label_are_written_back_without_a_warning(tmp_path):
    path = _write(tmp_path / "t.dta", {"x": [1, _tag("a")]})
    sample, _ = _read(path, user_missing=True)
    data, _, warned = _written(sample, tmp_path / "back.dta")
    assert data["x"].to_list() == [1, _tag("a")]
    assert warned == []


def test_a_number_without_a_label_is_never_written_as_a_tag(tmp_path):
    ids = pl.DataFrame({"id": [A, D, 7], "x": [1, D, D + 1]})
    sample = svy.Sample(ids)
    sample.meta.set_value_labels({"x": {D: "don't know"}})
    data, _, _ = _written(sample, tmp_path / "t.dta")
    assert data["id"].to_list() == [A, D, 7]
    assert data["x"].to_list() == [1, _tag("d"), D + 1]


def test_tags_are_written_even_when_stata_cannot_hold_the_labels(tmp_path):
    sample = svy.Sample(pl.DataFrame({"x": [1.5, 2.0, float(D)]}))
    sample.meta.set_value_labels({"x": {1.5: "half", D: "don't know"}})
    data, meta, warned = _written(sample, tmp_path / "t.dta")
    assert data["x"].to_list() == [1.5, 2.0, _tag("d")]
    assert meta["value_labels"] == []
    assert len(warned) == 1 and "Value labels not written" in warned[0]


def test_infinity_beside_a_tag_is_still_written_as_missing(tmp_path):
    sample = svy.Sample(pl.DataFrame({"x": [1.5, math.inf, -math.inf, math.nan, float(A)]}))
    sample.meta.set_value_labels({"x": {A: "refused"}})
    data, _, _ = _written(sample, tmp_path / "t.dta")
    assert data["x"].to_list() == [1.5, None, None, None, _tag("a")]
