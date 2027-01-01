"""sample.meta.user_missing records the codes a file declares as missing; estimates ignore it."""

from __future__ import annotations

import math
import warnings

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import svy_io as sio

from svy_io import TaggedNA

import svy

from svy.errors import Code
from svy.errors._label import LabelsReadOnly
from svy.metadata import MetadataStore, UserMissing, VariableMeta
from svy.serialize import from_json, to_json, to_meta


FIXTURES = Path(__file__).resolve().parents[4] / "svy-io/tests/data"
STATA_TAGS = (2147483622, 2147483647)  # .a to .z


def _spec(values=(), rng=None):
    return {"na_values": list(values), "na_range": rng}


@pytest.fixture
def sav(tmp_path):
    """x declares one code, y a range, z both, s text codes, w nothing."""
    path = tmp_path / "declared.sav"
    sio.write_sav(
        pl.DataFrame(
            {
                "x": [1.0, 2.0, 9.0],
                "y": [10.0, 85.0, 90.0],
                "z": [1.0, 9.0, 85.0],
                "s": ["a", "zz", "b"],
                "w": [1.0, 1.0, 2.0],
            }
        ),
        path,
        value_labels={"x": {1: "yes", 2: "no", 9: "refused"}},
        user_missing=[
            {"col": "x", "na_values": [9]},
            {"col": "y", "na_range": (80, 90)},
            {"col": "z", "na_values": [9], "na_range": (80, 90)},
            {"col": "s", "na_values": ["zz"]},
        ],
    )
    return path


DECLARED = {
    "x": _spec([9]),
    "y": _spec(rng=(80, 90)),
    "z": _spec([9], (80, 90)),
    "s": _spec(["zz"]),
}


def _write_spss(sample, path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        svy.io.write_spss(sample, path)
    return [w.message for w in caught]


# ---- reading ----


@pytest.mark.parametrize("user_missing", [False, True])
def test_read_spss_records_what_the_file_declares(sav, user_missing):
    sample = svy.io.read_spss(sav, user_missing=user_missing)
    assert sample.meta.user_missing == DECLARED
    assert sample.data["x"].to_list() == [1, 2, 9 if user_missing else None]


@pytest.mark.skipif(not FIXTURES.is_dir(), reason="svy-io test data not available")
@pytest.mark.parametrize(
    "name, declared",
    [
        ("labelled-num-na.sav", {"VAR00002": _spec([9])}),
        ("labelled-str-missing.sav", {"s": _spec(["x", "99", "zz"]), "n": _spec([8], (9, 10))}),
        ("labelled-num.sav", {}),
    ],
)
def test_files_with_and_without_a_declaration(name, declared):
    assert svy.io.read_spss(FIXTURES / "spss" / name).meta.user_missing == declared


def test_cols_leaves_out_the_other_variables(sav):
    assert svy.io.read_spss(sav, cols=["x", "w"]).meta.user_missing == {"x": _spec([9])}


@pytest.mark.parametrize("declared", [_spec([9]), _spec(rng=(8, 9))], ids=["code", "range"])
@pytest.mark.parametrize(
    "x, s, options, kept",
    [
        ([None, 1.0, 9.0], ["", "a", "zz"], {}, slice(None)),
        ([None, None], ["", ""], {}, slice(None)),
        ([], [], {}, slice(None)),
        ([1.0, None, 9.0], ["a", "", "zz"], {"skip_rows": 1}, slice(1, None)),
        ([1.0, None, 9.0], ["a", "", "zz"], {"n_rows": 0}, slice(0)),
    ],
    ids=["first null", "all null", "no rows", "skip_rows", "n_rows=0"],
)
def test_labeled_columns_that_start_with_a_null_or_have_no_rows(
    tmp_path, x, s, options, kept, declared
):
    path = tmp_path / "a.sav"
    sio.write_sav(
        pl.DataFrame({"x": x, "s": s}, schema={"x": pl.Float64, "s": pl.String}),
        path,
        value_labels={"x": {1: "One", 9: "Refused"}, "s": {"a": "Ay", "zz": "Refused"}},
        user_missing=[{"col": "x", **declared}, {"col": "s", "na_values": ["zz"]}],
    )
    sample = svy.io.read_spss(path, user_missing=True, **options)
    assert sample.data["x"].to_list() == x[kept]
    assert sample.data["s"].to_list() == s[kept]
    assert sample.meta.user_missing == {"x": declared, "s": _spec(["zz"])}
    assert sample.meta.value_labels["x"] == {"1": "One", "9": "Refused"}
    assert sample.meta.value_labels["s"] == {"a": "Ay", "zz": "Refused"}


def test_a_frame_read_with_svy_io_gets_it_from_import_labels(sav):
    data, meta = sio.read_spss(sav, user_na=True)
    sample = svy.Sample(data)
    assert sample.meta.user_missing == {}
    sample.meta.import_labels(meta)
    assert sample.meta.user_missing == DECLARED


def test_importing_metadata_without_a_declaration_keeps_the_recorded_one(sav):
    sample = svy.io.read_spss(sav)
    sample.meta.import_labels({"vars": [{"name": "x", "label": "New"}], "value_labels": []})
    assert sample.meta.var_labels["x"] == "New"
    assert sample.meta.user_missing["x"] == _spec([9])


@pytest.mark.parametrize(
    "limits, text, nulled",
    [
        ((-math.inf, 0), "x  -inf to 0", [1, None, 7]),
        ((5, math.inf), "x  5 to inf", [1, -5, None]),
    ],
    ids=["LO THRU 0", "5 THRU HI"],
)
def test_an_open_range_is_listed_and_written_back(tmp_path, limits, text, nulled):
    data = pl.DataFrame({"x": [1.0, -5.0, 7.0]})
    sio.write_sav(data, tmp_path / "a.sav", user_missing=[{"col": "x", "na_range": limits}])
    sample = svy.io.read_spss(tmp_path / "a.sav")
    assert sample.data["x"].to_list() == nulled
    assert sample.meta.user_missing == {"x": _spec(rng=limits)}
    assert str(sample.meta.user_missing) == text
    assert _write_spss(sample, tmp_path / "b.sav") == []
    assert svy.io.read_spss(tmp_path / "b.sav").meta.user_missing == {"x": _spec(rng=limits)}


@pytest.mark.parametrize("limits", [(-math.inf, 0), (5, math.inf)], ids=["LO THRU 0", "5 THRU HI"])
def test_user_missing_keeps_the_values_of_an_open_range(tmp_path, limits):
    data = pl.DataFrame({"x": [1.0, -5.0, 7.0]})
    sio.write_sav(data, tmp_path / "a.sav", user_missing=[{"col": "x", "na_range": limits}])
    sample = svy.io.read_spss(tmp_path / "a.sav", user_missing=True)
    assert sample.data["x"].to_list() == [1, -5, 7]
    assert sample.meta.user_missing == {"x": _spec(rng=limits)}


def test_stata_codes_are_listed_only_where_they_are_kept(tmp_path):
    path = tmp_path / "t.dta"
    x = pl.Series([1, TaggedNA("a"), TaggedNA("z")], dtype=pl.Object)
    sio.write_stata(pl.DataFrame({"x": x, "y": [1, None, 2]}), path)
    kept = svy.io.read_stata(path, user_missing=True)
    assert kept.meta.user_missing == {"x": _spec(rng=STATA_TAGS)}
    assert svy.io.read_stata(path).meta.user_missing == {}


# ---- a record, not a model ----


def test_estimates_ignore_it(sav):
    sample = svy.io.read_spss(sav, user_missing=True)
    assert sample.estimation.mean("x").estimates[0].est == pytest.approx((1 + 2 + 9) / 3)


@pytest.mark.parametrize("edit", [lambda m: m.clear(), lambda m: m["x"].update(na_values=[])])
def test_the_list_is_read_only(sav, edit):
    sample = svy.io.read_spss(sav)
    with pytest.raises(LabelsReadOnly) as ei:
        edit(sample.meta.user_missing)
    assert ei.value.code == Code.LABEL_READ_ONLY and "meta.user_missing" in str(ei.value)
    assert sample.meta.user_missing == DECLARED


def test_print_shows_one_variable_per_line(sav):
    assert str(svy.io.read_spss(sav).meta.user_missing) == (
        "x  9\ny  80 to 90\nz  9, 80 to 90\ns  zz"
    )
    assert str(MetadataStore().user_missing) == "No declared missing codes"


# ---- staying with the variable ----


def test_it_survives_a_rename_a_copy_parquet_and_json(sav, tmp_path):
    sample = svy.io.read_spss(sav)
    renamed = sample.wrangling.rename_columns({"x": "happy"})
    assert renamed.meta.user_missing == {
        ("happy" if var == "x" else var): spec for var, spec in DECLARED.items()
    }
    assert sample.clone().meta.user_missing == DECLARED
    svy.io.write_parquet(sample, tmp_path / "t.parquet")
    assert svy.io.read_parquet(tmp_path / "t.parquet").meta.user_missing == DECLARED
    assert to_meta(from_json(to_json(sample.meta))).user_missing == DECLARED


def test_an_open_range_survives_parquet(tmp_path):
    sample = svy.Sample(pl.DataFrame({"x": [1.0, -5.0]}))
    declared = UserMissing(na_range=(-math.inf, 0.0))
    sample.meta.set("x", VariableMeta(name="x", user_missing=declared))
    svy.io.write_parquet(sample, tmp_path / "t.parquet")
    back = svy.io.read_parquet(tmp_path / "t.parquet")
    assert back.meta.user_missing == {"x": _spec(rng=(-math.inf, 0.0))}


def test_removing_the_column_removes_it(sav):
    sample = svy.io.read_spss(sav).wrangling.remove_columns(["x", "y"])
    assert list(sample.meta.user_missing) == ["z", "s"]


def test_update_replaces_values_and_range_together():
    store, other = MetadataStore(), MetadataStore()
    store.set("x", VariableMeta(name="x", user_missing=UserMissing(na_range=(80, 90))))
    other.set("x", VariableMeta(name="x", user_missing=UserMissing(na_values=(9,))))
    store.update(other)
    assert store.user_missing == {"x": _spec(rng=(80, 90))}
    store.update(other, overwrite=True)
    assert store.user_missing == {"x": _spec([9])}


# ---- writing SPSS ----


def test_write_spss_declares_the_codes_again(sav, tmp_path):
    sample = svy.io.read_spss(sav, user_missing=True)
    assert _write_spss(sample, tmp_path / "back.sav") == []
    data, meta = sio.read_spss(tmp_path / "back.sav")
    assert {m["col"]: _spec(m["na_values"], m["na_range"]) for m in meta["user_missing"]} == (
        DECLARED
    )
    assert data["x"].to_list() == [1, 2, None]
    assert data["z"].to_list() == [1, None, None]
    assert data["s"].to_list() == ["a", None, "b"]


def test_stata_codes_become_missing_in_spss(tmp_path):
    x = pl.Series([1, TaggedNA("a"), TaggedNA("z"), None], dtype=pl.Object)
    sio.write_stata(pl.DataFrame({"x": x}), tmp_path / "t.dta")
    sample = svy.io.read_stata(tmp_path / "t.dta", user_missing=True)
    _write_spss(sample, tmp_path / "t.sav")
    assert svy.io.read_spss(tmp_path / "t.sav").data["x"].to_list() == [1, None, None, None]
    kept = svy.io.read_spss(tmp_path / "t.sav", user_missing=True)
    assert kept.data["x"].to_list() == [1, *STATA_TAGS, None]
    assert kept.meta.value_labels["x"] == {"2147483622": ".a", "2147483647": ".z"}


@pytest.mark.parametrize(
    "column, declared",
    [
        (["a", "b"], UserMissing(na_values=(9,))),
        ([1, 2], UserMissing(na_values=("zz",))),
        (["a", "b"], UserMissing(na_range=(1, 2))),
        (["a", "longer than 8 bytes"], UserMissing(na_values=("a",))),
        ([1, 2], UserMissing(na_values=(1, 2, 3, 4))),
        ([1, 2], UserMissing(na_values=(1, 2), na_range=(8, 9))),
    ],
    ids=[
        "number-on-text",
        "text-on-number",
        "text-range",
        "wide-text",
        "four-codes",
        "range-and-2",
    ],
)
def test_a_declaration_spss_cannot_hold_is_left_out_with_a_warning(tmp_path, column, declared):
    sample = svy.Sample(pl.DataFrame({"x": column}))
    sample.meta.set("x", VariableMeta(name="x", user_missing=declared))
    warned = _write_spss(sample, tmp_path / "t.sav")
    assert [w.code for w in warned] == [Code.IO_MISSING_CODES_NOT_KEPT]
    assert "x" in warned[0].detail
    data, meta = sio.read_spss(tmp_path / "t.sav")
    assert meta["user_missing"] == []
    assert data["x"].to_list() == column


# ---- dates ----

REFUSED = 115_861 * 86_400.0  # 1900-01-01, in SPSS seconds from 1582-10-14
DATES = {
    "d": [date(2020, 1, 1), date(1900, 1, 1), date(1900, 1, 5)],
    "t": [datetime(2020, 1, 1, 10, 30), datetime(1900, 1, 1), datetime(1900, 1, 5, 12)],
}

declared_dates = pytest.mark.parametrize(
    "spec, kept_rows",
    [
        (_spec([REFUSED]), {"d": [0, 2], "t": [0, 2]}),
        (_spec(rng=(REFUSED, REFUSED + 4 * 86_400)), {"d": [0], "t": [0, 2]}),
        (_spec(rng=(-math.inf, REFUSED)), {"d": [0, 2], "t": [0, 2]}),
        (_spec(rng=(REFUSED + 86_400, math.inf)), {"d": [1], "t": [1]}),
    ],
    ids=["code", "range", "LO THRU", "THRU HI"],
)


def _write_dates(path, spec):
    sio.write_sav(
        pl.DataFrame(DATES), path, user_missing=[{"col": "d", **spec}, {"col": "t", **spec}]
    )
    return path


def _only(rows):
    return {c: [v if i in rows[c] else None for i, v in enumerate(DATES[c])] for c in DATES}


@declared_dates
def test_read_spss_reads_dates_with_missing_codes(tmp_path, spec, kept_rows):
    path = _write_dates(tmp_path / "a.sav", spec)
    sample = svy.io.read_spss(path)
    assert sample.data.select("d", "t").to_dict(as_series=False) == _only(kept_rows)
    kept = svy.io.read_spss(path, user_missing=True)
    assert kept.data.select("d", "t").to_dict(as_series=False) == DATES
    assert sample.meta.user_missing == kept.meta.user_missing == {"d": spec, "t": spec}


@declared_dates
@pytest.mark.parametrize("user_missing", [False, True])
def test_write_spss_declares_the_codes_of_dates_again(tmp_path, spec, kept_rows, user_missing):
    path = _write_dates(tmp_path / "a.sav", spec)
    sample = svy.io.read_spss(path, user_missing=user_missing)
    assert _write_spss(sample, tmp_path / "b.sav") == []
    back = svy.io.read_spss(tmp_path / "b.sav")
    assert back.data.select("d", "t").to_dict(as_series=False) == _only(kept_rows)
    assert back.meta.user_missing == {"d": spec, "t": spec}


def test_write_spss_declares_the_codes_of_a_duration_again(tmp_path):
    hours = [timedelta(hours=1), timedelta(seconds=99)]
    declared = [{"col": "h", "na_values": [99]}]
    sio.write_sav(pl.DataFrame({"h": hours}), tmp_path / "a.sav", user_missing=declared)
    sample = svy.io.read_spss(tmp_path / "a.sav", user_missing=True)
    assert sample.data["h"].to_list() == hours
    assert _write_spss(sample, tmp_path / "b.sav") == []
    assert svy.io.read_spss(tmp_path / "b.sav").data["h"].to_list() == [hours[0], None]


@pytest.mark.parametrize(
    "values, codes",
    [(DATES["d"], (9.0,)), (DATES["t"], (9.5,)), (DATES["d"], ("zz",))],
    ids=["within-a-day", "within-a-second", "text"],
)
def test_a_code_the_dates_cannot_hold_is_left_out_with_a_warning(tmp_path, values, codes):
    sample = svy.Sample(pl.DataFrame({"x": values}))
    declared = UserMissing(na_values=codes)
    sample.meta.set("x", VariableMeta(name="x", user_missing=declared))
    warned = _write_spss(sample, tmp_path / "t.sav")
    assert [w.code for w in warned] == [Code.IO_MISSING_CODES_NOT_KEPT]
    assert svy.io.read_spss(tmp_path / "t.sav").data["x"].to_list() == values
