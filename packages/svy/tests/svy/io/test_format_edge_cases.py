"""
Edge cases through the real svy-io writers and readers, for SPSS, Stata and SAS Transport.

Each test pins what a format keeps, what it cannot hold, and how svy says so.
Known gaps are strict xfails, so fixing one turns its test red until the mark goes.
"""

from __future__ import annotations

import io
import json
import math
import warnings

from datetime import date, datetime, time, timedelta
from pathlib import Path

import polars as pl
import pytest

from svy_io import svyreadstat_rs as native

import svy

from svy.errors._io import IoError


FORMATS = {
    "sav": (svy.io.write_spss, svy.io.read_spss),
    "dta": (svy.io.write_stata, svy.io.read_stata),
    "xpt": (svy.io.write_sas, svy.io.read_sas),
}
LABELLED = ["sav", "dta"]  # XPT carries variable labels only

FIXTURES = Path(__file__).resolve().parents[4] / "svy-io/tests/data"


def _roundtrip(tmp_path, sample, fmt):
    write, read = FORMATS[fmt]
    path = tmp_path / f"t.{fmt}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write(sample, path)
    return read(path), [str(w.message) for w in caught]


def _labelled(df, var, labels):
    sample = svy.Sample(df)
    sample.meta.set_value_labels({var: labels})
    return sample


# ---- values and missing values ----


@pytest.mark.parametrize("fmt", FORMATS)
def test_numeric_nulls_survive(tmp_path, fmt):
    df = pl.DataFrame({"x": [1.0, None, 3.0], "n": [1, None, 3]})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data["x"].to_list() == [1.0, None, 3.0]
    assert back.data["n"].to_list() == [1, None, 3]


@pytest.mark.parametrize("fmt", FORMATS)
def test_all_null_numeric_column_survives(tmp_path, fmt):
    df = pl.DataFrame(
        {"x": [None, None], "k": [1.0, 2.0]}, schema={"x": pl.Float64, "k": pl.Float64}
    )
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data["x"].to_list() == [None, None]


@pytest.mark.parametrize("fmt", FORMATS)
def test_string_null_becomes_empty_string(tmp_path, fmt):
    # None of the three formats has a missing value for text.
    df = pl.DataFrame({"s": ["a", None, ""], "k": [1.0, 2.0, 3.0]})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data["s"].to_list() == ["a", "", ""]


@pytest.mark.parametrize("fmt", ["sav", "dta", "xpt"])
def test_nan_and_infinity_become_missing(tmp_path, fmt):
    df = pl.DataFrame({"x": [math.nan, math.inf, -math.inf, 1.0]})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data["x"].to_list() == [None, None, None, 1.0]


@pytest.mark.parametrize("fmt", FORMATS)
def test_integers_beyond_int32_survive(tmp_path, fmt):
    df = pl.DataFrame({"x": [2**31, 2**53, -(2**40)]})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data["x"].to_list() == [2**31, 2**53, -(2**40)]


@pytest.mark.parametrize("fmt", FORMATS)
def test_zero_rows_roundtrip(tmp_path, fmt):
    df = pl.DataFrame({"x": [], "s": []}, schema={"x": pl.Float64, "s": pl.String})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.n_records == 0
    assert back.data.columns == ["x", "s"]


@pytest.mark.parametrize("width", [1, 100])
def test_xpt_drops_trailing_blank_rows_and_says_so(tmp_path, width):
    df = pl.DataFrame({"s": ["a" * width, "", None, "b", " ", None]})
    back, warned = _roundtrip(tmp_path, svy.Sample(df), "xpt")
    assert back.n_records == 4
    assert any("last 2 row(s)" in w for w in warned)


def test_xpt_keeps_trailing_rows_with_a_number(tmp_path):
    df = pl.DataFrame({"s": ["a", ""], "x": [1.0, None]})
    back, warned = _roundtrip(tmp_path, svy.Sample(df), "xpt")
    assert back.n_records == 2
    assert not any("row(s)" in w for w in warned)


# ---- dates ----


DATED = pl.DataFrame(
    {"d": [date(2024, 1, 31), None], "t": [datetime(2024, 1, 31, 12, 30, 5), None]}
)


@pytest.mark.parametrize("fmt", FORMATS)
def test_dates_roundtrip_as_dates(tmp_path, fmt):
    back, _ = _roundtrip(tmp_path, svy.Sample(DATED), fmt)
    assert back.data["d"].to_list() == [date(2024, 1, 31), None]
    assert back.data["t"].to_list() == [datetime(2024, 1, 31, 12, 30, 5), None]


def test_stata_writes_times_as_milliseconds_and_says_so(tmp_path):
    df = pl.DataFrame({"t": [time(12, 30, 5)], "dur": [timedelta(seconds=90)]})
    back, warned = _roundtrip(tmp_path, svy.Sample(df), "dta")
    assert back.data["t"].to_list() == [45_005_000.0]
    assert back.data["dur"].to_list() == [90_000.0]
    assert any("t, dur" in w for w in warned)


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
@pytest.mark.parametrize(
    "source, read, column, first",
    [
        ("spss/datetime.sav", svy.io.read_spss, "date", date(2014, 9, 22)),
        ("stata/datetime-d.dta", svy.io.read_stata, "date", date(2015, 11, 2)),
        ("sas/datetime.sas7bdat", svy.io.read_sas, "VAR2", date(2015, 2, 2)),
    ],
)
def test_dates_in_files_read_as_dates(source, read, column, first):
    assert read(FIXTURES / source).data[column][0] == first


# ---- names ----


@pytest.mark.parametrize("fmt", FORMATS)
def test_mixed_case_names_survive(tmp_path, fmt):
    df = pl.DataFrame({"HH1": [1.0], "Q1a": [2.0]})
    back, _ = _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert back.data.columns == ["HH1", "Q1a"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_invalid_names_fail_with_a_readable_message(tmp_path, fmt):
    df = pl.DataFrame({"q1.a": [1.0]})
    with pytest.raises(IoError, match=r"(?i)name") as err:
        _roundtrip(tmp_path, svy.Sample(df), fmt)
    assert "rc=" not in str(err.value)


def test_xpt_rejects_names_longer_than_32(tmp_path):
    with pytest.raises(IoError, match="at most 32"):
        _roundtrip(tmp_path, svy.Sample(pl.DataFrame({"v" * 40: [1.0]})), "xpt")


def test_xpt_rejects_non_ascii_names(tmp_path):
    with pytest.raises(IoError, match="ASCII"):
        _roundtrip(tmp_path, svy.Sample(pl.DataFrame({"région": [1.0]})), "xpt")


def test_write_failure_is_reported_as_a_write(tmp_path):
    with pytest.raises(IoError) as err:
        _roundtrip(tmp_path, svy.Sample(pl.DataFrame({"q1.a": [1.0]})), "dta")
    assert err.value.code == "IO_WRITE_FAILED"


# ---- value labels ----


@pytest.mark.parametrize("fmt", LABELLED)
@pytest.mark.parametrize(
    "labels",
    [
        {-1: "inapplicable", 1: "yes", 2: "no"},  # negative reserve codes
        {1: "uncodeable", 2: "uncodeable"},  # shared text
        {1: "yes", 2: "no", 9: "don't know"},  # a code with no data
        {1: "Côte d'Ivoire", 2: "São Tomé"},  # non-ASCII text
    ],
    ids=["negative", "shared-text", "unused-code", "non-ascii"],
)
def test_value_labels_survive(tmp_path, fmt, labels):
    df = pl.DataFrame({"x": [-1.0, 1.0, 2.0]})
    back, _ = _roundtrip(tmp_path, _labelled(df, "x", labels), fmt)
    assert back.meta.value_labels["x"] == {str(k): v for k, v in labels.items()}


@pytest.mark.parametrize("fmt", LABELLED)
@pytest.mark.parametrize("key", [1, 1.0, "1"], ids=["int", "float", "text"])
def test_label_codes_of_any_spelling_are_written(tmp_path, fmt, key):
    df = pl.DataFrame({"x": [1.0, 2.0]})
    back, _ = _roundtrip(tmp_path, _labelled(df, "x", {key: "yes"}), fmt)
    assert back.meta.value_labels["x"] == {"1": "yes"}


def test_spss_keeps_fractional_and_text_codes(tmp_path):
    df = pl.DataFrame({"x": [1.5, 2.0], "s": ["a", "b"]})
    sample = _labelled(df, "x", {1.5: "half", 2: "two"})
    sample.meta.set_value_labels({"s": {"a": "Alpha"}})
    back, _ = _roundtrip(tmp_path, sample, "sav")
    assert back.meta.value_labels["x"] == {"1.5": "half", "2": "two"}
    assert back.meta.value_labels["s"] == {"a": "Alpha"}


def test_stata_skips_label_sets_it_cannot_hold_and_says_so(tmp_path):
    df = pl.DataFrame({"x": [1.5, 2.0], "s": ["a", "b"], "ok": [1.0, 2.0]})
    sample = _labelled(df, "x", {1.5: "half"})
    sample.meta.set_value_labels({"s": {"a": "Alpha"}, "ok": {1: "yes"}})
    back, warned = _roundtrip(tmp_path, sample, "dta")
    assert back.meta.value_labels["ok"] == {"1": "yes"}
    assert not back.meta.value_labels.get("x") and not back.meta.value_labels.get("s")
    assert any("s, x" in w for w in warned)


@pytest.mark.parametrize("code", [2147483622, "2147483625", 2147483647], ids=[".a", ".d", ".z"])
def test_stata_keeps_the_answers_labels_beside_a_missing_value_label(tmp_path, code):
    df = pl.DataFrame({"x": [1.0, 2.0, None]})
    sample = _labelled(df, "x", {1: "yes", 2: "no", code: "don't know"})
    back, warned = _roundtrip(tmp_path, sample, "dta")
    assert back.meta.value_labels["x"] == {"1": "yes", "2": "no"}
    assert len(warned) == 1
    assert "Missing-value labels not written" in warned[0] and "for x;" in warned[0]


def test_stata_writes_no_label_set_when_only_missing_values_have_labels(tmp_path):
    df = pl.DataFrame({"x": [1.0, None]})
    back, warned = _roundtrip(tmp_path, _labelled(df, "x", {2147483630: "iap"}), "dta")
    assert not back.meta.value_labels.get("x")
    assert len(warned) == 1 and "Missing-value labels not written" in warned[0]


@pytest.mark.parametrize(
    "code",
    [2147483621, 2147483648, -2147483648, 1.5],
    ids=["system-missing", "above-int32", "below-int32", "fractional"],
)
def test_stata_still_skips_a_set_with_a_code_it_cannot_hold(tmp_path, code):
    df = pl.DataFrame({"x": [1.0, 2.0]})
    sample = _labelled(df, "x", {1: "yes", code: "other", 2147483625: "don't know"})
    back, warned = _roundtrip(tmp_path, sample, "dta")
    assert not back.meta.value_labels.get("x")
    assert len(warned) == 1 and "Value labels not written" in warned[0]


def test_xpt_says_value_labels_are_not_written(tmp_path):
    sample = _labelled(pl.DataFrame({"x": [1.0]}), "x", {1: "yes"})
    _, warned = _roundtrip(tmp_path, sample, "xpt")
    assert any("not written" in w for w in warned)


@pytest.mark.parametrize("fmt", FORMATS)
def test_variable_labels_survive(tmp_path, fmt):
    sample = svy.Sample(pl.DataFrame({"x": [1.0]}))
    sample.meta.set_var_labels({"x": "Région (déclarée)"})
    back, _ = _roundtrip(tmp_path, sample, fmt)
    assert back.meta.var_labels["x"] == "Région (déclarée)"


# ---- across formats, from files other software wrote ----


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
@pytest.mark.parametrize("target", LABELLED)
@pytest.mark.parametrize(
    "source, reader",
    [
        ("spss/labelled-num.sav", svy.io.read_spss),
        ("spss/labelled-str.sav", svy.io.read_spss),
        ("spss/labelled-num-na.sav", svy.io.read_spss),
        ("stata/types.dta", svy.io.read_stata),
        ("stata/tagged-na-int.dta", svy.io.read_stata),
        ("sas/hadley.xpt", svy.io.read_sas),
    ],
)
def test_read_then_write_keeps_data_and_writable_labels(tmp_path, source, reader, target):
    original = reader(FIXTURES / source)
    back, warned = _roundtrip(tmp_path, original, target)
    assert back.n_records == original.n_records
    assert [c.lower() for c in back.data.columns] == [c.lower() for c in original.data.columns]
    skipped = " ".join(warned)
    for var, labels in original.meta.value_labels.items():
        if labels and var not in skipped:
            kept = back.meta.value_labels.get(var) or back.meta.value_labels.get(var.lower())
            assert kept == labels, var


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
def test_xpt_ibm_denormal_zero_reads_as_zero():
    # Written by SAS: NHANES stores a zero phlebotomy weight as an IBM denormal.
    w = svy.io.read_sas(FIXTURES / "sas/nhanes_ghb_l.xpt").data["WTPH2YR"]
    assert (w == 0).sum() == 449
    assert w.min() == 0


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
@pytest.mark.parametrize(
    "source, read",
    [
        ("stata/tagged-na-double.dta", svy.io.read_stata),
        ("stata/tagged-na-int.dta", svy.io.read_stata),
        ("sas/tagged-na.sas7bdat", svy.io.read_sas),
    ],
)
def test_tagged_missings_read_as_nulls(source, read):
    x = read(FIXTURES / source).data["x"]
    assert x.dtype == pl.Float64
    assert x.null_count() > 0


def _tagged_dta(tmp_path, df, rows):
    """`df` as a .dta file whose null cells at `rows` of every column are .d."""
    buf = io.BytesIO()
    df.write_ipc(buf)
    path = tmp_path / "tagged.dta"
    tags = [{"col": c, "rows": rows, "tags": ["d"] * len(rows)} for c in df.columns]
    native.df_write_dta_file(
        buf.getvalue(), str(path), 118, None, None, None, 2045, json.dumps(tags)
    )
    return path


@pytest.mark.parametrize(
    "skip_rows, n_rows, expected",
    [
        (1, None, [None, None, None, 5.0, None, 7.0]),
        (1, 4, [None, None, None, 5.0]),
        (6, None, [7.0]),
    ],
)
def test_skipping_rows_keeps_valid_answers(tmp_path, skip_rows, n_rows, expected):
    df = pl.DataFrame({"x": [1.0, None, None, None, 5.0, None, 7.0]})
    path = _tagged_dta(tmp_path, df, rows=[1, 3, 5])
    x = svy.io.read_stata(path, skip_rows=skip_rows, n_rows=n_rows).data["x"]
    assert x.dtype == pl.Float64
    assert x.to_list() == expected


TAGGED_DATES = {
    "d": [date(2020, 2, 29), None, None, date(1959, 12, 31)],
    "t": [datetime(2020, 2, 29, 13, 5, 7, 250000), None, None, datetime(1959, 12, 31, 23, 59)],
}


@pytest.mark.parametrize("rows", [[1], [1, 2]])
def test_tagged_dates_read_as_nulls(tmp_path, rows):
    path = _tagged_dta(tmp_path, pl.DataFrame(TAGGED_DATES), rows)
    data = svy.io.read_stata(path).data
    assert dict(data.schema) == {"d": pl.Date, "t": pl.Datetime("us")}
    assert data.to_dict(as_series=False) == TAGGED_DATES


def test_tagged_dates_read_from_one_remaining_value(tmp_path):
    path = _tagged_dta(tmp_path, pl.DataFrame(TAGGED_DATES), [1, 2])
    data = svy.io.read_stata(path, n_rows=2).data
    assert dict(data.schema) == {"d": pl.Date, "t": pl.Datetime("us")}
    assert data.rows() == [
        (date(2020, 2, 29), datetime(2020, 2, 29, 13, 5, 7, 250000)),
        (None,) * 2,
    ]


@pytest.mark.parametrize(
    "write, read",
    [
        (svy.io.write_stata, svy.io.read_stata),
        (svy.io.write_parquet, svy.io.read_parquet),
    ],
)
def test_tagged_dates_can_be_written_back(tmp_path, write, read):
    sample = svy.io.read_stata(_tagged_dta(tmp_path, pl.DataFrame(TAGGED_DATES), [1]))
    write(sample, tmp_path / "back")
    assert read(tmp_path / "back").data.to_dict(as_series=False) == TAGGED_DATES


@pytest.mark.xfail(reason="only the column's format says it holds dates", strict=True)
def test_dates_with_every_cell_tagged_stay_dates(tmp_path):
    df = pl.DataFrame({"d": [None, None]}, schema={"d": pl.Date})
    data = svy.io.read_stata(_tagged_dta(tmp_path, df, [0, 1])).data
    assert data.schema["d"] == pl.Date
