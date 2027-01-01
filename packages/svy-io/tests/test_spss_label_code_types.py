"""Codes have the type of the column, even when it starts with a null or holds no values."""

from pathlib import Path

import polars as pl
import pytest

from svy_io.labelled import labelled_spss
from svy_io.spss import read_sav, write_sav


FIXTURES = Path(__file__).parent / "data" / "spss"
NUMERIC = {1: "One", 9: "Refused"}
# "01" and "9" look like numbers: text codes must not become 1 and 9.
TEXT = {"01": "One", "9": "Refused"}


def _read(path, values, dtype, labels, declared, **kwargs):
    write_sav(
        pl.DataFrame({"x": pl.Series(values, dtype=dtype)}),
        path,
        value_labels={"x": labels} if labels else None,
        user_missing=[{"col": "x", **declared}],
    )
    df, meta = read_sav(path, user_na=True, **kwargs)
    assert df.schema["x"] == dtype
    assert df["x"].to_list() == meta["labelled_columns"]["x"].data
    return meta["labelled_columns"]["x"]


@pytest.mark.parametrize(
    "declared, na_values, na_range",
    [
        ({"na_values": [9]}, [9], None),
        ({"na_range": (8, 9)}, None, (8, 9)),
        ({"na_values": [9], "na_range": (20, 30)}, [9], (20, 30)),
    ],
    ids=["code", "range", "both"],
)
@pytest.mark.parametrize(
    "values, missing",
    [
        ([None, 1.0, 9.0], [True, False, True]),
        ([1.0, None, 9.0], [False, True, True]),
        ([None, None], [True, True]),
        ([None], [True]),
        ([], []),
    ],
    ids=["first null", "first not null", "all null", "one null", "no rows"],
)
def test_numeric_column(tmp_path, values, missing, declared, na_values, na_range):
    x = _read(tmp_path / "a.sav", values, pl.Float64, NUMERIC, declared)
    assert x.data == values
    assert x.labels == NUMERIC
    assert x.na_values == na_values
    assert x.na_range == na_range
    assert x.is_na() == missing


@pytest.mark.parametrize("labels", [TEXT, None], ids=["labels", "no labels"])
@pytest.mark.parametrize(
    "values, missing",
    [
        ([None, "01", "9"], [True, False, True]),
        (["01", None, "9"], [False, True, True]),
        ([None, None], [True, True]),
        ([], []),
    ],
    ids=["first null", "first not null", "all null", "no rows"],
)
def test_text_column(tmp_path, values, missing, labels):
    declared = {"na_values": ["9"]}
    # A .sav file stores null text as "", which zap_empty_str reads back as null.
    x = _read(tmp_path / "a.sav", values, pl.String, labels, declared, zap_empty_str=True)
    assert x.data == values
    assert x.labels == (labels or {})
    assert x.na_values == ["9"]
    assert x.is_na() == missing


@pytest.mark.parametrize(
    "name, expected",
    [
        ("labelled-num-na.sav", {"var00002": ({1: "This is one"}, [9], None)}),
        (
            "labelled-str-missing.sav",
            {"s": ({}, ["x", "99", "zz"], None), "n": ({}, [8], (9, 10))},
        ),
    ],
)
def test_reading_no_rows_keeps_the_labels_and_codes(name, expected):
    df, meta = read_sav(FIXTURES / name, user_na=True, n_max=0)
    assert df.height == 0
    columns = meta["labelled_columns"]
    assert {k: (x.labels, x.na_values, x.na_range) for k, x in columns.items()} == expected


def test_rows_skip_to_a_null(tmp_path):
    declared = {"na_values": [9]}
    x = _read(tmp_path / "a.sav", [1.0, None, 9.0], pl.Float64, NUMERIC, declared, rows_skip=1)
    assert x.data == [None, 9]
    assert x.labels == NUMERIC


@pytest.mark.parametrize("data", [[], [None], [None, None]], ids=["empty", "one null", "nulls"])
@pytest.mark.parametrize(
    "labels, na_values, na_range",
    [
        ({1: "One"}, [9], (20, 30)),
        ({"a": "Ay"}, ["zz"], ("x", "z")),
        (None, [9], None),
        (None, ["zz"], None),
        (None, None, ("x", "z")),
        (None, [], None),
    ],
)
def test_data_without_values_take_numeric_or_text_codes(data, labels, na_values, na_range):
    x = labelled_spss(data, labels, na_values=na_values, na_range=na_range)
    assert x.data == data
    assert x.labels == (labels or {})
    assert x.na_values == na_values
    assert x.na_range == na_range
    assert x.is_na() == [True] * len(data)


@pytest.mark.parametrize("data", [[], [None]], ids=["empty", "one null"])
@pytest.mark.parametrize(
    "labels, na_values, na_range, message",
    [
        ({1: "One", "a": "Ay"}, None, None, "labels must be the same type"),
        ({1: "One"}, ["zz"], None, r"na_values must match data type \(numeric\)"),
        ({"a": "Ay"}, [9], None, r"na_values must match data type \(character\)"),
        (None, [9, "zz"], None, "na_values must match data type"),
        ({1: "One"}, None, ("x", "z"), r"na_range must match data type \(numeric\)"),
        ({"a": "Ay"}, None, (8, 9), r"na_range must match data type \(character\)"),
        (None, ["zz"], (8, 9), r"na_range must match data type \(character\)"),
    ],
)
def test_data_without_values_refuse_mixed_codes(data, labels, na_values, na_range, message):
    with pytest.raises(TypeError, match=message):
        labelled_spss(data, labels, na_values=na_values, na_range=na_range)


def test_a_slice_of_text_without_values_keeps_the_codes():
    x = labelled_spss([None, "a", "zz"], {"a": "Ay", "zz": "Refused"}, na_values=["zz"])
    for part, data in ((x[:0], []), (x[:1], [None])):
        assert part == labelled_spss(data, x.labels, na_values=["zz"])
        assert (part.data, part.labels, part.na_values) == (data, x.labels, ["zz"])
