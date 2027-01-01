"""write_sav takes text user-missing codes for string columns, as haven's write_sav does.

haven 2.5.5 reads the written file back with na_values "x", "99", "zz" and NA in those cells.
"""

import polars as pl
import pytest

from svy_io import read_sav, write_sav


DF = pl.DataFrame({"s": ["a", "x", "99", "b", "zz"], "n": [1.0, 8.0, 9.0, 2.0, 3.0]})
MISSING = {"s": {"na_values": ["x", "99", "zz"]}, "n": {"na_values": [8], "na_range": (9, 10)}}


def test_text_codes_round_trip(tmp_path):
    path = tmp_path / "text.sav"
    write_sav(DF, path, user_missing=MISSING)
    df, meta = read_sav(path)
    assert df["s"].to_list() == ["a", None, None, "b", None]
    assert df["n"].to_list() == [1.0, None, None, 2.0, 3.0]
    rules = {r["col"]: r for r in meta["user_missing"]}
    assert rules["s"]["na_values"] == ["x", "99", "zz"]
    assert rules["n"]["na_values"] == [8.0]
    assert rules["n"]["na_range"] == (9.0, 10.0)


def test_text_codes_are_kept_with_user_na(tmp_path):
    path = tmp_path / "text.sav"
    write_sav(DF, path, user_missing=MISSING)
    df, meta = read_sav(path, user_na=True)
    assert df["s"].to_list() == ["a", "x", "99", "b", "zz"]
    assert meta["labelled_columns"]["s"].na_values == ["x", "99", "zz"]


@pytest.mark.parametrize(
    ("user_missing", "message"),
    [
        ({"n": {"na_values": ["x"]}}, r"numeric columns must be numbers; columns: \['n'\]"),
        ({"s": {"na_values": ["x"], "na_range": ("a", "b")}}, r"not na_range; columns: \['s'\]"),
        (
            {"s": {"na_values": ["toolongcode"]}},
            "'toolongcode' for column 's' is longer than the 8 bytes",
        ),
    ],
    ids=["text code on numeric column", "range on string column", "code over 8 bytes"],
)
def test_invalid_codes_are_refused(tmp_path, user_missing, message):
    with pytest.raises(ValueError, match=message):
        write_sav(DF, tmp_path / "bad.sav", user_missing=user_missing)


# haven 2.5.5 reads the same codes and the same nulls from these files.
NUMBER_LIKE = ["01", "1.0", "1e3", " 1", "-0", "1_0", "nan", "INF", "00000099"]
OTHERS = ["1", "1000", "0", "10", "99", "NaN", "inf"]  # what those codes become as numbers


@pytest.mark.parametrize("code", NUMBER_LIKE)
@pytest.mark.parametrize("kind", ["String", "Enum"])
def test_number_like_text_codes_are_written_as_given(tmp_path, kind, code):
    path = tmp_path / "text.sav"
    dtype = pl.Enum([code, *OTHERS]) if kind == "Enum" else pl.String
    df = pl.DataFrame({"s": pl.Series([code, *OTHERS], dtype=dtype)})
    write_sav(df, path, user_missing={"s": {"na_values": [code]}})

    kept, meta = read_sav(path, user_na=True)
    assert meta["user_missing"] == [{"col": "s", "na_values": [code], "na_range": None}]
    assert kept["s"].to_list() == [code, *OTHERS]
    assert read_sav(path)[0]["s"].to_list() == [None, *OTHERS]


def test_codes_that_are_equal_as_numbers_stay_distinct(tmp_path):
    path = tmp_path / "text.sav"
    df = pl.DataFrame({"s": ["1", "01", "001", "1.0"]})
    write_sav(df, path, user_missing=[{"col": "s", "values": ["01", "001"]}])
    got, meta = read_sav(path)
    assert got["s"].to_list() == ["1", None, None, "1.0"]
    assert meta["user_missing"][0]["na_values"] == ["01", "001"]


def test_codes_read_from_a_file_are_written_back_unchanged(tmp_path):
    first, second = tmp_path / "first.sav", tmp_path / "second.sav"
    df = pl.DataFrame({"s": ["1", "01"], "n": [1.0, 9.0]})
    write_sav(df, first, user_missing={"s": {"na_values": ["01"]}, "n": {"na_values": [9]}})
    kept, meta = read_sav(first, user_na=True)
    write_sav(kept, second, user_missing=meta["user_missing"])
    got, again = read_sav(second)
    assert got.to_dict(as_series=False) == {"s": ["1", None], "n": [1.0, None]}
    assert {m["col"]: m["na_values"] for m in again["user_missing"]} == {"s": ["01"], "n": [9.0]}


@pytest.mark.parametrize(
    ("code", "text"), [(99, "99"), (99.0, "99"), (-1, "-1"), (1.5, "1.5"), (True, "1")]
)
def test_numbers_declare_their_text_on_string_columns(tmp_path, code, text):
    path = tmp_path / "text.sav"
    df = pl.DataFrame({"s": [text, "a"]})
    write_sav(df, path, user_missing={"s": {"na_values": [code]}})
    got, meta = read_sav(path)
    assert got["s"].to_list() == [None, "a"]
    assert meta["user_missing"][0]["na_values"] == [text]


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
@pytest.mark.parametrize("code", ["9", "09", "9.0", " 9"])
def test_number_like_text_codes_are_numbers_on_numeric_columns(tmp_path, code, dtype):
    path = tmp_path / "number.sav"
    df = pl.DataFrame({"n": pl.Series([1, 9], dtype=dtype)})
    write_sav(df, path, user_missing={"n": {"na_values": [code]}})
    got, meta = read_sav(path)
    assert got["n"].to_list() == [1.0, None]
    assert meta["user_missing"][0]["na_values"] == [9.0]


def test_text_codes_of_categorical_columns_are_category_numbers(tmp_path):
    path = tmp_path / "category.sav"
    df = pl.DataFrame({"c": pl.Series(["yes", "refused"], dtype=pl.Categorical)})
    write_sav(df, path, user_missing={"c": {"na_values": ["2"]}})
    got, meta = read_sav(path)
    assert got["c"].to_list() == [1.0, None]
    assert meta["user_missing"][0]["na_values"] == [2.0]


def test_number_like_code_over_8_bytes_is_refused(tmp_path):
    path = tmp_path / "bad.sav"
    with pytest.raises(ValueError, match="'000000099' for column 's' is longer than the 8 bytes"):
        write_sav(
            pl.DataFrame({"s": ["99"]}), path, user_missing={"s": {"na_values": ["000000099"]}}
        )
    assert not path.exists()
