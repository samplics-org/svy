"""Missing codes declared on date, datetime and time columns; expected nulls are haven 2.5.5's."""

import math

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from svy_io.spss import read_por, read_sav, write_sav
from svy_io.zap import zap_missing, zap_missing_with_meta


POR = Path(__file__).parent / "data" / "spss" / "date-missing.por"

DAY = 86_400.0
JAN_1 = 115_861 * DAY  # 1900-01-01, in days after 1582-10-14
JAN_5 = JAN_1 + 4 * DAY

COLUMNS = {
    "d": [date(2020, 1, 1), date(1900, 1, 1), None, date(1900, 1, 5)],
    "t": [datetime(2020, 1, 1, 10, 30), datetime(1900, 1, 1), None, datetime(1900, 1, 5, 12)],
    "h": [timedelta(hours=1), timedelta(seconds=99), None, timedelta(seconds=100)],
}
DTYPES = {"d": pl.Date, "t": pl.Datetime("us"), "h": pl.Duration("us")}
SECONDS = {
    "d": [159_690 * DAY, JAN_1, None, JAN_5],
    "t": [159_690 * DAY + 37_800, JAN_1, None, JAN_5 + 43_200],
    "h": [3600.0, 99.0, None, 100.0],
}

declarations = pytest.mark.parametrize(
    "col, codes, limits, is_na",
    [
        ("d", [JAN_1], None, [False, True, True, False]),
        ("d", [], (JAN_1, JAN_5), [False, True, True, True]),
        ("d", [159_690 * DAY], (JAN_1, JAN_1 + DAY), [True, True, True, False]),
        ("t", [JAN_1], None, [False, True, True, False]),
        ("t", [], (JAN_1, JAN_5), [False, True, True, False]),
        ("t", [JAN_5 + 43_200], (JAN_1, JAN_1 + DAY), [False, True, True, True]),
        ("h", [99.0], None, [False, True, True, False]),
        ("h", [], (99.0, 100.0), [False, True, True, True]),
        ("h", [3600.0], (90.0, 99.0), [True, True, True, False]),
        ("d", [], (-math.inf, JAN_1), [False, True, True, False]),
        ("d", [], (JAN_5, math.inf), [True, False, True, True]),
        ("t", [], (-math.inf, JAN_1), [False, True, True, False]),
        ("t", [], (JAN_5, math.inf), [True, False, True, True]),
        ("h", [], (-math.inf, 99.0), [False, True, True, False]),
        ("h", [], (100.0, math.inf), [True, False, True, True]),
    ],
    ids=[f"{col}-{kind}" for col in "dth" for kind in ("code", "range", "both")]
    + [f"{col}-{kind}" for col in "dth" for kind in ("LO THRU", "THRU HI")],
)


def _write(path, col, codes, limits, *, values=None, labels=None):
    values = COLUMNS[col] if values is None else values
    write_sav(
        pl.DataFrame({col: values}, schema={col: DTYPES[col]}),
        path,
        value_labels={col: labels} if labels else None,
        user_missing=[{"col": col, "na_values": codes, "na_range": limits}],
    )
    return path


def _nulled(col, is_na):
    return [None if na else v for v, na in zip(COLUMNS[col], is_na, strict=True)]


@declarations
def test_default_read_nulls_the_declared_dates(tmp_path, col, codes, limits, is_na):
    df, meta = read_sav(_write(tmp_path / "a.sav", col, codes, limits))
    assert df[col].to_list() == _nulled(col, is_na)
    assert df.schema[col] == DTYPES[col]
    assert meta["user_missing"] == [{"col": col, "na_values": codes, "na_range": limits}]


@declarations
def test_user_na_keeps_the_dates_and_lists_the_codes_in_seconds(
    tmp_path, col, codes, limits, is_na
):
    path = _write(tmp_path / "a.sav", col, codes, limits, labels={SECONDS[col][1]: "Refused"})
    df, meta = read_sav(path, user_na=True)
    assert df[col].to_list() == COLUMNS[col]
    assert df.schema[col] == DTYPES[col]
    assert meta["user_missing"] == [{"col": col, "na_values": codes, "na_range": limits}]
    labelled = meta["labelled_columns"][col]
    assert labelled.data == SECONDS[col]
    assert labelled.labels == {SECONDS[col][1]: "Refused"}
    assert labelled.is_na() == is_na


@declarations
def test_zap_missing_nulls_the_kept_dates(tmp_path, col, codes, limits, is_na):
    df, meta = read_sav(_write(tmp_path / "a.sav", col, codes, limits), user_na=True)
    zapped = zap_missing(df, meta)
    assert zapped[col].to_list() == _nulled(col, is_na)
    assert zapped.schema[col] == DTYPES[col]


@declarations
def test_zap_missing_with_meta_drops_only_the_labels_of_nulled_dates(
    tmp_path, col, codes, limits, is_na
):
    labels = {sec: f"row {i}" for i, sec in enumerate(SECONDS[col]) if sec is not None}
    path = _write(tmp_path / "a.sav", col, codes, limits, labels=labels)
    zapped, meta = zap_missing_with_meta(*read_sav(path, user_na=True))
    assert zapped[col].to_list() == _nulled(col, is_na)
    left = meta["value_labels"][0]["mapping"].values()
    assert sorted(left) == [f"row {i}" for i, na in enumerate(is_na) if not na]


@declarations
def test_the_declaration_read_can_be_written_back(tmp_path, col, codes, limits, is_na):
    df, meta = read_sav(_write(tmp_path / "a.sav", col, codes, limits), user_na=True)
    write_sav(df, tmp_path / "b.sav", user_missing=meta["user_missing"])
    back, back_meta = read_sav(tmp_path / "b.sav")
    assert back[col].to_list() == _nulled(col, is_na)
    assert back_meta["user_missing"] == meta["user_missing"]


@pytest.mark.parametrize(
    "values, nulled",
    [
        ([], []),
        ([None, None], [None, None]),
        ([date(1900, 1, 1)], [None]),
        ([date(1900, 1, 1)] * 3, [None] * 3),
    ],
    ids=["no rows", "all null", "one", "all declared"],
)
def test_degenerate_columns_stay_dates(tmp_path, values, nulled):
    path = _write(tmp_path / "a.sav", "d", [JAN_1], None, values=values)
    assert read_sav(path)[0].to_dict(as_series=False) == {"d": nulled}
    assert read_sav(path)[0].schema["d"] == pl.Date
    df, meta = read_sav(path, user_na=True)
    assert df.to_dict(as_series=False) == {"d": values}
    assert zap_missing(df, meta).to_dict(as_series=False) == {"d": nulled}


@pytest.mark.parametrize(
    "codes, limits", [([9.0], None), ([], (8.0, 10.0))], ids=["code", "range"]
)
def test_zap_missing_finds_a_code_that_is_not_at_midnight(codes, limits):
    df = pl.DataFrame({"d": [date(1582, 10, 13), date(1582, 10, 14), date(1582, 10, 15)]})
    meta = {"user_missing": [{"col": "d", "na_values": codes, "na_range": limits}]}
    assert zap_missing(df, meta)["d"].to_list() == [date(1582, 10, 13), None, date(1582, 10, 15)]


def test_zap_missing_takes_codes_given_as_dates():
    df = pl.DataFrame({"d": COLUMNS["d"]})
    meta = {"user_missing": [{"col": "d", "na_values": [date(1900, 1, 1)], "na_range": None}]}
    assert zap_missing(df, meta)["d"].to_list() == [date(2020, 1, 1), None, None, date(1900, 1, 5)]


def test_read_por_handles_declared_dates():
    """The file is written by ReadStat: a code on D, a range on T."""
    df, _ = read_por(POR, coerce_temporals=True)
    assert df.to_dict(as_series=False) == {
        "d": [date(2020, 1, 1), None, date(1900, 1, 5)],
        "t": [datetime(2020, 1, 1, 10, 30), None, datetime(1900, 1, 5, 12)],
    }
    kept, meta = read_por(POR, coerce_temporals=True, user_na=True)
    assert kept.row(1) == (date(1900, 1, 1), datetime(1900, 1, 2))
    assert meta["user_missing"] == [
        {"col": "d", "na_values": [JAN_1], "na_range": None},
        {"col": "t", "na_values": [], "na_range": (JAN_1, JAN_1 + 2 * DAY)},
    ]
