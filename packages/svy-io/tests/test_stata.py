# tests/test_stata.py
from __future__ import annotations

import math
import random

from datetime import date as _date
from datetime import datetime as _datetime
from datetime import time as _time
from pathlib import Path

import polars as pl
import pytest


# When you wire these up, import from svy_io.readers (or __init__):
# from svy_io import read_dta, read_stata, write_dta
# For now we xfail/skip where not implemented.
try:
    from svy_io.stata import read_dta as _read_dta

    HAVE_READ_DTA = True
except Exception:
    HAVE_READ_DTA = False

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/stata"


def tpath(rel: str) -> str:
    return str((DATA / rel).resolve())


# ─────────────────────────────────────────────────────────────────────────────
# read_stata / read_dta
# ─────────────────────────────────────────────────────────────────────────────


def test_stata_data_types_read_into_expected_types_45():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, _meta = _read_dta(tpath("types.dta"))
    # vapply(typeof) in R ~ polars dtype mapping here
    got = {k: str(v) for k, v in df.schema.items()}
    # Float storage reads as Float64, integer storage (byte/int/long) as Int64
    assert got == {
        "vfloat": "Float64",
        "vdouble": "Float64",
        "vlong": "Int64",
        "vint": "Int64",
        "vbyte": "Int64",
        "vstr": "String",
        "vdate": "Int64",  # stored as long; raw numeric until coerce_temporals
        "vdatetime": "Float64",  # same
    }


def test_stata_td_tc_read_into_expected_classes():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, _meta = _read_dta(tpath("types.dta"), coerce_temporals=True)
    # In haven: %td -> Date, %tc -> POSIXct
    # Here, assert post-conversion (when implemented). For now, just stub.
    assert df.schema["vdate"] == pl.Date
    assert isinstance(df.schema["vdatetime"], pl.Datetime)


def test_old_d_format_read_into_date_class():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, _ = _read_dta(tpath("datetime-d.dta"), coerce_temporals=True)
    # expect a Date "2015-11-02"
    assert df.select(pl.col("date").dt.strftime("%Y-%m-%d")).to_series()[0] == "2015-11-02"


def test_tagged_double_missings_read_correctly():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, meta = _read_dta(tpath("tagged-na-double.dta"))
    x = df["x"].to_list()
    # Once you emit TaggedNA on ingest, assert tags a/h/z on the last three.
    from svy_io.tagged_na import na_tag

    assert [na_tag(v) for v in x[5:]] == ["a", "h", "z"]
    # And labels’ tags
    # (You’ll need to expose per-column value_labels in meta similar to SAS)


def test_tagged_integer_missings_read_correctly():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, meta = _read_dta(tpath("tagged-na-int.dta"))
    x = df["x"].to_list()
    from svy_io.tagged_na import na_tag

    assert [na_tag(v) for v in x[5:]] == ["a", "h", "z"]


def test_file_label_and_notes_stored_as_attributes():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")
    df, meta = _read_dta(tpath("notes.dta"))
    # haven stores dataset label at top-level; we mirror as meta["file_label"]
    assert meta.get("file_label") == "This is a test dataset."
    # notes: if you choose to expose, maybe meta["notes"] = [...]
    assert isinstance(meta.get("notes"), list) and len(meta["notes"]) == 2


def test_only_selected_columns_are_read():
    # In our Python API we typically support cols_skip, not tidyselect includes.
    # You can implement an include arg to reach parity later.
    pass

    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")

    def rows_after_skipping(n: int) -> int:
        df, _ = _read_dta(tpath("notes.dta"), rows_skip=n)
        return df.height

    n0 = rows_after_skipping(0)
    assert rows_after_skipping(1) == max(n0 - 1, 0)
    assert rows_after_skipping(n0 - 1) == (1 if n0 > 0 else 0)
    assert rows_after_skipping(n0 + 0) == 0
    assert rows_after_skipping(n0 + 1) == 0


def test_can_limit_the_number_of_rows_to_read_stata():
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")

    def rows_with_limit(n_max) -> int:
        df, _ = _read_dta(tpath("notes.dta"), n_max=n_max)
        return df.height

    total = rows_with_limit(None)
    assert rows_with_limit(0) == 0
    assert rows_with_limit(1) == min(1, total)
    assert rows_with_limit(total) == total
    assert rows_with_limit(total + 1) == total
    # Accept None/NA/-1 as unlimited as you prefer; adjust when implemented
    assert rows_with_limit(None) == total


# ─────────────────────────────────────────────────────────────────────────────
# write_dta (roundtrips, metadata)
# ─────────────────────────────────────────────────────────────────────────────

try:
    from svy_io.stata import write_dta as _write_dta

    HAVE_WRITE_DTA = True
except Exception:
    HAVE_WRITE_DTA = False


def _roundtrip(tmp_path, df: pl.DataFrame, **write_kw):
    """
    Helper: write via _write_dta then read back via _read_dta.
    Returns (df_read, meta, df_returned_from_write).
    """
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("read_dta/write_dta not wired yet")
    out = tmp_path / "rt.dta"
    ret = _write_dta(df, out, **write_kw)
    df2, meta = _read_dta(str(out))
    return df2, meta, ret


def _roundtrip_var(tmp_path, values, *, dtype: pl.DataType | None = None, **write_kw):
    """
    Mirror Haven's roundtrip_var(x, 'dta'): we write a single column 'x' and read back.
    Returns the read-back Series (pl.Series).
    """
    s = pl.Series("x", values, dtype=dtype) if dtype is not None else pl.Series("x", values)
    df = pl.DataFrame({"x": s})
    df2, _meta, _ret = _roundtrip(tmp_path, df, **write_kw)
    return df2["x"]


def _is_missing(v) -> bool:
    return (v is None) or (isinstance(v, float) and math.isnan(v))


def _as_float_list(seq):
    out = []
    for v in seq:
        if v is None:
            out.append(None)
        else:
            out.append(float(v))
    return out


def test_can_roundtrip_basic_types(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    # doubles
    x = [0.1, 2.5, None, -3.0]
    got = _roundtrip_var(tmp_path, x, dtype=pl.Float64, version=118, na_policy="nan")
    assert got.dtype == pl.Float64
    assert got.to_list() == x

    # integers are stored as Stata integers and read back as Int64
    xi = list(range(1, 11)) + [None]
    goti = _roundtrip_var(tmp_path, xi, dtype=pl.Int64, version=118, na_policy="nan")
    assert goti.dtype == pl.Int64
    assert goti.to_list() == xi

    # logicals → 1/0 on read
    xb = [True, False, True, None]
    gotb = _roundtrip_var(tmp_path, xb, dtype=pl.Boolean, version=118, na_policy="nan")
    # Boolean column will come back numeric (float) from Stata; check values
    vals = gotb.to_list()
    assert vals[0] == 1.0 and vals[1] == 0.0 and vals[2] == 1.0 and _is_missing(vals[3])

    # strings
    xs = list("abcdef") + [None]
    gots = _roundtrip_var(tmp_path, xs, dtype=pl.Utf8, version=118)
    want = [c for c in "abcdef"] + [""]
    got_list = gots.to_list()
    assert got_list[:-1] == want[:-1]
    assert got_list[-1] in ("", None)


def test_can_roundtrip_missing_values_as_much_as_possible(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    # Scalar NA (we'll put it in a one-element column)
    g1 = _roundtrip_var(tmp_path, [None], dtype=pl.Int64, version=118)
    assert _is_missing(g1.to_list()[0])

    g2 = _roundtrip_var(tmp_path, [None], dtype=pl.Float64, version=118)
    assert _is_missing(g2.to_list()[0])

    # For strings, Stata uses "" as missing; accept "" or None
    g3 = _roundtrip_var(tmp_path, [None], dtype=pl.Utf8, version=118)
    assert g3.to_list()[0] in ("", None)


def test_dates_and_datetimes_roundtrip_with_td_and_tc(tmp_path):
    ts = [_datetime(2024, 1, 31, 12, 30, 5, 250000), _datetime(1955, 6, 1, 23, 59), None]
    df = pl.DataFrame(
        {
            "d": [_date(2024, 1, 31), _date(1955, 6, 1), None],
            "ts_ns": pl.Series(ts, dtype=pl.Datetime("ns")),
            "ts_ms": pl.Series(ts, dtype=pl.Datetime("ms")),
            "x": [1, 2, 3],
        }
    )
    path = tmp_path / "d.dta"
    _write_dta(df, path, version=118)
    back, meta = _read_dta(str(path), coerce_temporals=True)
    assert {v["name"]: v["fmt"] for v in meta["vars"] if v["name"] != "x"} == {
        "d": "%td",
        "ts_ns": "%tc",
        "ts_ms": "%tc",
    }
    assert back.schema["d"] == pl.Date
    assert back["d"].to_list() == df["d"].to_list()
    for name in ("ts_ns", "ts_ms"):
        assert isinstance(back.schema[name], pl.Datetime)
        assert back[name].to_list() == ts


@pytest.mark.parametrize("adjust_tz, hour", [(True, 9), (False, 14)])
def test_zoned_datetimes_keep_wall_clock_or_utc(tmp_path, adjust_tz, hour):
    ts = pl.Series([_datetime(2024, 1, 31, 9)]).dt.replace_time_zone("America/New_York")
    path = tmp_path / "tz.dta"
    _write_dta(pl.DataFrame({"ts": ts}), path, version=118, adjust_tz=adjust_tz)
    back, _ = _read_dta(str(path), coerce_temporals=True)
    assert back["ts"].to_list() == [_datetime(2024, 1, 31, hour)]


def test_write_refuses_times_rather_than_writing_missing(tmp_path):
    df = pl.DataFrame({"t": [_time(9, 30)], "x": [1]})
    with pytest.raises(ValueError, match="date/time"):
        _write_dta(df, tmp_path / "t.dta", version=118)


def test_file_label_roundtrips(tmp_path):
    df = pl.DataFrame({"x": [1, 2, 3]})
    df2, meta, _ = _roundtrip(tmp_path, df, version=118, file_label="abc")
    assert df2.height == df.height
    assert meta.get("file_label") == "abc"


def test_infinity_gets_converted_to_NA_on_write(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    s = [float("inf"), 0.0, -float("inf"), None]
    got = _roundtrip_var(tmp_path, s, dtype=pl.Float64, version=118, na_policy="nan")
    vals = got.to_list()
    assert _is_missing(vals[0])
    assert vals[1] == 0.0
    assert _is_missing(vals[2])
    assert _is_missing(vals[3])


@pytest.mark.xfail(reason="Categorical/factor support not implemented yet")
def test_factors_become_labelleds_on_write(tmp_path):
    """Polars Categorical should become integers with value labels in Stata"""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame(
        {"category": pl.Series(["Low", "Medium", "High", "Low", "High"]).cast(pl.Categorical)}
    )

    df2, meta, _ = _roundtrip(tmp_path, df, version=118)

    # Should come back as numeric with value labels
    assert df2.schema["category"] == pl.Float64  # Stata reads as numeric


def test_stata_has_no_declared_measure(tmp_path):
    """
    dta carries no measurement-level attribute, so `measure` must be absent
    rather than guessed. Consumers fall back to other signals for Stata.
    """
    if not HAVE_READ_DTA:
        pytest.xfail("stub pending")

    _df, meta = _read_dta(tpath("types.dta"))

    assert all(v.get("measure") is None for v in meta["vars"])


def test_labels_are_preserved(tmp_path):
    """Variable labels should survive roundtrip"""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    var_labels = {"x": "X Variable Label", "y": "Y Variable Label"}

    df2, meta, _ = _roundtrip(tmp_path, df, version=118, var_labels=var_labels)

    # Extract variable labels from meta
    actual_labels = {v["name"]: v.get("label") for v in meta.get("vars", [])}

    assert actual_labels == var_labels


def test_labelleds_are_round_tripped(tmp_path):
    """Value labels (integer -> string mappings) should survive roundtrip"""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"status": [1, 2, 3, 1, 2]})
    value_labels = {"status": {1: "Active", 2: "Inactive", 3: "Pending"}}

    df2, meta, _ = _roundtrip(tmp_path, df, version=118, value_labels=value_labels)

    # Check that value labels are in meta
    status_labels = None
    for vl in meta.get("value_labels", []):
        if vl["set_name"] == "status":  # Adjust based on actual structure
            status_labels = vl["mapping"]
            break

    assert status_labels == {"1": "Active", "2": "Inactive", "3": "Pending"}
    # The variable must point at the set, or Stata shows bare codes.
    assert {v["name"]: v["label_set"] for v in meta["vars"]} == {"status": "status"}


@pytest.mark.parametrize("version", [113, 114, 115, 117, 118, 119])
def test_value_labels_round_trip_on_every_supported_format(tmp_path, version):
    """The label-set name field is 33 bytes below format 118 and 129 at/above."""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"v106": [0, 1, 2, 3], "sex": [1, 2, 1, 2]})
    value_labels = {
        "v106": {0: "None", 1: "Primary", 2: "Secondary", 3: "Higher"},
        "sex": {1: "Male", 2: "Female"},
    }
    out = tmp_path / f"vl{version}.dta"
    _write_dta(df, out, version=version, value_labels=value_labels)
    _df2, meta = _read_dta(str(out))

    assert {vl["set_name"]: vl["mapping"] for vl in meta["value_labels"]} == {
        "v106": {"0": "None", "1": "Primary", "2": "Secondary", "3": "Higher"},
        "sex": {"1": "Male", "2": "Female"},
    }


def test_value_labels_survive_alongside_var_labels(tmp_path):
    """Regression for #129: var labels were written, value labels dropped."""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"v106": [0, 1, 2, 3]})
    df2, meta, _ = _roundtrip(
        tmp_path,
        df,
        version=118,
        var_labels={"v106": "Educ"},
        value_labels={"v106": {0: "None", 1: "Primary"}},
    )

    assert meta["vars"][0]["label"] == "Educ"
    assert meta["value_labels"] == [{"set_name": "v106", "mapping": {"0": "None", "1": "Primary"}}]


@pytest.mark.parametrize(
    "codes,expected",
    [
        # bool and whole-float codes canonicalize to plain integers
        ({True: "yes", False: "no"}, {"0": "no", "1": "yes"}),
        ({2.0: "two"}, {"2": "two"}),
        ({-9: "missing", 0: "none"}, {"-9": "missing", "0": "none"}),
        # the widest codes Stata's int32 storage leaves usable
        ({2147483620: "max", -2147483647: "min"}, {"2147483620": "max", "-2147483647": "min"}),
    ],
)
def test_value_label_codes_are_canonicalized(tmp_path, codes, expected):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"v106": [0, 1, 2, 3]})
    _df2, meta, _ = _roundtrip(tmp_path, df, version=118, value_labels={"v106": codes})

    assert meta["value_labels"] == [{"set_name": "v106", "mapping": expected}]


def test_cant_label_a_column_that_is_absent(tmp_path):
    """A typo'd column key would otherwise drop its labels silently."""
    df = pl.DataFrame({"v106": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="not in the DataFrame"):
        _write_dta(df, tmp_path / "x.dta", version=118, value_labels={"nope": {1: "a"}})


def test_cant_label_a_string_column(tmp_path):
    """Stata has no string value labels; SPSS does, so this must not be assumed."""
    df = pl.DataFrame({"name": ["a", "b"]})
    with pytest.raises(ValueError, match="only to numeric variables"):
        _write_dta(df, tmp_path / "x.dta", version=118, value_labels={"name": {1: "a"}})


@pytest.mark.parametrize("code", [2147483621, -2147483648])
def test_cant_write_value_label_codes_outside_int32_span(tmp_path, code):
    """Stata stores the code as int32 and reserves the top for missing values."""
    df = pl.DataFrame({"v106": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="must be within"):
        _write_dta(df, tmp_path / "x.dta", version=118, value_labels={"v106": {code: "a"}})


def test_can_write_labelled_with_null_labels(tmp_path):
    # TBD with labelled support semantics.
    pass


def test_labels_are_converted_to_utf8(tmp_path):
    # When meta exposes label names, assert they are UTF-8 normalized.
    pass


def test_supports_stata_version_15(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")
    df = pl.DataFrame({"x": list("abc"), "y": [0.1, 0.2, 0.3]})
    df2, _meta, _ = _roundtrip(tmp_path, df, version=118)  # 118 ~ Stata 15
    assert df2.height == df.height
    assert df2.schema["x"] == pl.String


def test_can_roundtrip_file_labels(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")
    df = pl.DataFrame({"x": [1]})
    # no label
    df2, meta, _ = _roundtrip(tmp_path, df, version=118)
    assert meta.get("file_label") is None
    # with label
    df2, meta, _ = _roundtrip(tmp_path, df, version=118, file_label="abcd")
    assert meta.get("file_label") == "abcd"


def test_file_label_validation(tmp_path):
    """File labels longer than 80 characters should raise an error"""
    if not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"x": [1]})
    long_label = "a" * 100  # 100 characters, exceeds 80-char limit

    with pytest.raises(ValueError, match="file_label must be 80 characters or fewer"):
        _write_dta(df, tmp_path / "test.dta", version=118, file_label=long_label)


def test_variable_label_roundtrip_with_special_characters(tmp_path):
    """Variable labels with UTF-8 characters should work"""
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"x": [1, 2, 3]})
    var_labels = {"x": "Temperature (°C) — μ±σ"}

    df2, meta, _ = _roundtrip(tmp_path, df, version=118, var_labels=var_labels)

    actual_labels = {v["name"]: v.get("label") for v in meta.get("vars", [])}
    assert actual_labels == var_labels


def test_invalid_files_generate_informative_errors(tmp_path):
    # Too-long file label (>80)
    df = pl.DataFrame({"x": [1]})
    long = "a" * 100
    with pytest.raises(Exception):
        _write_dta(df, tmp_path / "x1.dta", version=118, file_label=long)
    # Invalid variable names / lengths enforcement belongs in write_dta as well.


def test_cant_write_non_integer_labels_401(tmp_path):
    df = pl.DataFrame({"x": [1.0, 2.5, 3.0]})
    # value_labels use non-integer keys -> should raise
    with pytest.raises(Exception):
        _write_dta(df, tmp_path / "x2.dta", version=118, value_labels={"x": {1.5: "b"}})


def _long_string(n, m):
    # produce n strings of length ~m by sampling uppercase letters
    out = []
    for _ in range(n):
        out.append("".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=m)))
    return out


@pytest.mark.xfail(
    reason="strL support blocked by ReadStat v1.1.9 bug - see github.com/WizardMac/ReadStat"
)
def test_can_roundtrip_long_strings_strL(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    # Below and above Stata str# limit (~2045) should both work with v117+ (strL)
    for m in (400, 1000, 3000):
        x = _long_string(10, m)
        got = _roundtrip_var(tmp_path, x, dtype=pl.Utf8, version=118)
        assert got.to_list() == x


def test_write_dta_returns_input_unaltered_invisibly(tmp_path):
    if not HAVE_READ_DTA or not HAVE_WRITE_DTA:
        pytest.xfail("stub pending")

    df = pl.DataFrame({"x": [1, 2, 3, 4, 5], "s": list("abcde")})

    out = tmp_path / "inv.dta"
    df_returned = _write_dta(df, out, version=118)
    assert df_returned is df


def test_stata_nonexistent_format_codes_rejected():
    """116 and 120 are not real Stata file formats."""
    from svy_io.stata import _stata_file_format

    assert _stata_file_format(118) == 118
    assert _stata_file_format(15) == 119
    for bad in (116, 120, 130):
        with pytest.raises(ValueError):
            _stata_file_format(bad)


def _dta_release(path) -> int:
    head = Path(path).read_bytes()[:64]
    return int(head.split(b"<release>")[1].split(b"</release>")[0])


def test_write_dta_default_format_is_118(tmp_path):
    from svy_io.stata import write_dta

    out = tmp_path / "d.dta"
    write_dta(pl.DataFrame({"x": [1, 2]}), out)
    assert _dta_release(out) == 118


def test_write_dta_default_format_is_119_past_32767_variables(tmp_path):
    from svy_io.stata import write_dta

    df = pl.DataFrame({f"v{i}": [1] for i in range(32_768)})
    out = tmp_path / "wide.dta"
    write_dta(df, out)
    assert _dta_release(out) == 119
    with pytest.raises(ValueError, match="at most 32767"):
        write_dta(df, tmp_path / "wide118.dta", version=118)


def test_write_dta_value_labels_at_int32_extremes_are_sorted(tmp_path):
    import struct

    from svy_io.stata import read_dta, write_dta

    lo, hi = -2_147_483_647, 2_147_483_620
    labels = {hi: "max", lo: "min"}
    out = tmp_path / "vl.dta"
    write_dta(pl.DataFrame({"v": [lo, hi]}), out, version=118, value_labels={"v": labels})

    raw = out.read_bytes()
    table = raw.index(b"<lbl>") + len(b"<lbl>") + 4 + 129 + 3
    n, _ = struct.unpack_from("<ii", raw, table)
    assert list(struct.unpack_from(f"<{n}i", raw, table + 8 + 4 * n)) == [lo, hi]

    df, meta = read_dta(str(out))
    assert df["v"].to_list() == [lo, hi]
    assert meta["value_labels"] == [
        {"set_name": "v", "mapping": {str(k): v for k, v in sorted(labels.items())}}
    ]


def test_tagged_missings_are_written(tmp_path):
    from svy_io import TaggedNA
    from svy_io.stata import read_dta, write_dta

    out = tmp_path / "tagged.dta"
    df = pl.DataFrame({"x": pl.Series([1.5, TaggedNA("a"), None, TaggedNA("z")], dtype=pl.Object)})
    write_dta(df, out, version=118)

    got, meta = read_dta(str(out))
    assert got["x"].to_list() == [1.5, TaggedNA("a"), None, TaggedNA("z")]
    assert meta["tagged_missings"] == [{"col": "x", "rows": [1, 3], "tags": ["a", "z"]}]


@pytest.mark.parametrize(
    ("rows_skip", "n_max", "expected", "file_rows"),
    [
        (0, None, [1.0, "a", None, "z", 5.0, "b", 7.0], [1, 3, 5]),
        (1, None, ["a", None, "z", 5.0, "b", 7.0], [1, 3, 5]),
        (1, 4, ["a", None, "z", 5.0], [1, 3]),
        (3, 2, ["z", 5.0], [3]),
        (4, 1, [5.0], []),
        (6, None, [7.0], []),
        (7, None, [], []),
    ],
)
def test_tagged_missings_stay_on_their_rows_when_rows_are_skipped(
    tmp_path, rows_skip, n_max, expected, file_rows
):
    from svy_io import TaggedNA
    from svy_io.stata import read_dta, write_dta

    def tagged(values):
        return [TaggedNA(v) if isinstance(v, str) else v for v in values]

    out = tmp_path / "tagged.dta"
    values = tagged([1.0, "a", None, "z", 5.0, "b", 7.0])
    write_dta(pl.DataFrame({"x": pl.Series(values, dtype=pl.Object)}), out)

    got, meta = read_dta(str(out), rows_skip=rows_skip, n_max=n_max)
    assert got["x"].to_list() == tagged(expected)
    assert [r for spec in meta["tagged_missings"] for r in spec["rows"]] == file_rows


@pytest.mark.parametrize("tag", ["A", "ab", ""])
def test_tagged_missing_outside_a_to_z_raises(tmp_path, tag):
    from svy_io import TaggedNA
    from svy_io.stata import write_dta

    df = pl.DataFrame({"x": pl.Series([1.0, TaggedNA(tag)], dtype=pl.Object)})
    with pytest.raises(ValueError, match=rf"column 'x' has {tag!r}"):
        write_dta(df, tmp_path / "bad.dta", version=118)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"col": "nope", "rows": [0], "tags": ["a"]}, "column 'nope', which is not in the data"),
        ({"col": "s", "rows": [0], "tags": ["a"]}, "column 's' holds strings"),
        ({"col": "x", "rows": [0, 1], "tags": ["a"]}, "2 tagged rows but 1 tags"),
        ({"col": "x", "rows": [0], "tags": ["A"]}, r"tag \"A\" is not one of the Stata tags a-z"),
        ({"col": "x", "rows": [2], "tags": ["a"]}, r"tagged row 2 is past the last row \(2\)"),
    ],
)
def test_native_tagged_missing_spec_is_checked(tmp_path, spec, message):
    import io
    import json

    from svy_io import svyreadstat_rs as native

    bio = io.BytesIO()
    pl.DataFrame({"x": [1.0, None], "s": ["a", "b"]}).write_ipc(bio)
    with pytest.raises(ValueError, match=message):
        native.df_write_dta_file(
            bio.getvalue(),
            str(tmp_path / "n.dta"),
            118,
            None,
            None,
            None,
            2045,
            json.dumps([spec]),
        )
