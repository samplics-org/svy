"""LO THRU and THRU HI read as infinity at the open end, as in haven's na_range."""

import math

import polars as pl
import pytest

from svy_io.spss import read_sav, write_sav
from svy_io.zap import zap_missing, zap_missing_with_meta


INF = math.inf
VALUES = [-5.0, 0.0, 1.0, 5.0, 7.0, None]
LABELS = {-5: "Refused", 1: "One", 7: "Seven"}

open_ranges = pytest.mark.parametrize(
    "limits, nulled, labels_left",
    [
        ((-INF, 0.0), [None, None, 1.0, 5.0, 7.0, None], {"1": "One", "7": "Seven"}),
        ((5.0, INF), [-5.0, 0.0, 1.0, None, None, None], {"-5": "Refused", "1": "One"}),
        ((-INF, INF), [None] * 6, {}),
    ],
    ids=["LO THRU 0", "5 THRU HI", "LO THRU HI"],
)


def _write(path, limits, *, values=VALUES, codes=(), labels=LABELS):
    write_sav(
        pl.DataFrame({"x": values}, schema={"x": pl.Float64}),
        path,
        value_labels={"x": labels} if labels else None,
        user_missing=[{"col": "x", "na_values": list(codes), "na_range": limits}],
    )
    return path


@open_ranges
def test_default_read_nulls_the_range(tmp_path, limits, nulled, labels_left):
    df, meta = read_sav(_write(tmp_path / "a.sav", limits))
    assert df["x"].to_list() == nulled
    assert meta["user_missing"] == [{"col": "x", "na_values": [], "na_range": limits}]
    assert meta["vars"][0]["user_missing"]["range"] == list(limits)


@open_ranges
def test_user_na_keeps_the_values_and_the_declaration(tmp_path, limits, nulled, labels_left):
    df, meta = read_sav(_write(tmp_path / "a.sav", limits), user_na=True)
    assert df["x"].to_list() == VALUES
    assert meta["user_missing"] == [{"col": "x", "na_values": [], "na_range": limits}]
    labelled = meta["labelled_columns"]["x"]
    assert labelled.na_range == limits
    assert labelled.is_na() == [v is None for v in nulled]


@open_ranges
def test_zap_missing_nulls_the_range_and_drops_its_labels(tmp_path, limits, nulled, labels_left):
    df, meta = read_sav(_write(tmp_path / "a.sav", limits), user_na=True)
    assert zap_missing(df, meta)["x"].to_list() == nulled
    zapped, meta = zap_missing_with_meta(df, meta)
    assert zapped["x"].to_list() == nulled
    assert meta["value_labels"][0]["mapping"] == labels_left


@open_ranges
def test_the_declaration_read_can_be_written_back(tmp_path, limits, nulled, labels_left):
    df, meta = read_sav(_write(tmp_path / "a.sav", limits), user_na=True)
    write_sav(df, tmp_path / "b.sav", user_missing=meta["user_missing"])
    back, back_meta = read_sav(tmp_path / "b.sav")
    assert back["x"].to_list() == nulled
    assert back_meta["user_missing"] == meta["user_missing"]


def test_a_single_code_beside_an_open_range(tmp_path):
    path = _write(tmp_path / "a.sav", (-INF, 0.0), codes=[7.0])
    assert read_sav(path)[0]["x"].to_list() == [None, None, 1.0, 5.0, None, None]
    df, meta = read_sav(path, user_na=True)
    assert df["x"].to_list() == VALUES
    assert meta["user_missing"] == [{"col": "x", "na_values": [7.0], "na_range": (-INF, 0.0)}]


@pytest.mark.parametrize("values", [[], [None, None], [-5.0]], ids=["no rows", "all null", "one"])
def test_user_na_reads_degenerate_columns(tmp_path, values):
    path = _write(tmp_path / "a.sav", (-INF, 0.0), values=values, labels=None)
    df, meta = read_sav(path, user_na=True)
    assert df["x"].to_list() == values
    assert meta["labelled_columns"]["x"].na_range == (-INF, 0.0)
