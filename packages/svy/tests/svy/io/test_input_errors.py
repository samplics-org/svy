# tests/svy/io/test_input_errors.py
"""Bad input to svy.io raises an svy error that is also the builtin it replaces."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import svy

from svy.errors import Code, IoError, SvyError


@pytest.fixture
def files(tmp_path) -> dict[str, Path]:
    df = pl.DataFrame({"y": [1.0, 2.0], "g": ["a", "b"], "w": [1.0, 1.0]})
    out = {"csv": tmp_path / "t.csv", "parquet": tmp_path / "t.parquet", "dir": tmp_path}
    df.write_csv(out["csv"])
    df.write_parquet(out["parquet"])
    return out


@pytest.fixture
def sample() -> svy.Sample:
    return svy.Sample(
        pl.DataFrame({"y": [1.0, 2.0], "g": [1, 2], "w": [1.0, 1.0]}), svy.Design(wgt="w")
    )


def _raises(area, kind, code, call, *, param=None, says=None):
    with pytest.raises(area) as err:
        call()
    e = err.value
    assert type(e) is getattr(area, kind.__name__)
    assert isinstance(e, kind) and isinstance(e, SvyError)
    assert e.code == code
    if param is not None:
        assert e.param == param
    if says is not None:
        assert says in e.detail
    return e


# ---- arguments the reader or writer does not take -----------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda f, s: svy.io.read_csv(f["csv"], nonsense=1),
        lambda f, s: svy.io.read_parquet(f["parquet"], nonsense=1),
        lambda f, s: svy.io.write_csv(s, f["dir"] / "o.csv", nonsense=1),
        lambda f, s: svy.io.write_parquet(s, f["dir"] / "o.parquet", nonsense=1),
        lambda f, s: svy.io.write_stata(s, f["dir"] / "o.dta", nonsense=1),
        lambda f, s: svy.io.write_spss(s, f["dir"] / "o.sav", nonsense=1),
    ],
    ids=["read_csv", "read_parquet", "write_csv", "write_parquet", "write_stata", "write_spss"],
)
def test_unknown_argument(files, sample, call):
    with pytest.raises(TypeError, match="nonsense"):
        call(files, sample)


def test_misspelt_argument_is_named(files):
    with pytest.raises(TypeError, match="seperator"):
        svy.io.read_csv(files["csv"], seperator=";")


def test_known_arguments_reach_the_engine(files):
    df = svy.io.read_csv(files["csv"], cols=["g"], n_rows=1).data
    assert df.to_dict(as_series=False) == {"g": ["a"]}


# ---- what the engine rejects keeps its kind ----------------------------------------


@pytest.mark.parametrize(
    "call, says",
    [
        (
            lambda s, d: svy.io.write_spss(s, d / "o.sav", compress="nope"),
            "compress must be 'byte', 'none', or 'zsav'",
        ),
        (
            lambda s, d: svy.io.write_stata(s, d / "o.dta", version=99),
            "Unsupported Stata version 99",
        ),
    ],
    ids=["spss compress", "stata version"],
)
def test_invalid_option_is_a_value_error(sample, tmp_path, call, says):
    _raises(IoError, ValueError, Code.IO_WRITE_FAILED, lambda: call(sample, tmp_path), says=says)


def test_file_that_is_not_the_format_stays_an_os_error(files):
    _raises(
        IoError,
        OSError,
        Code.IO_READ_FAILED,
        lambda: svy.io.read_parquet(files["csv"]),
        says="PAR1",
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda f: svy.io.read_csv(f["csv"], cols=["y", "nope"]),
        lambda f: svy.io.read_parquet(f["parquet"], cols=["nope"]),
    ],
    ids=["csv", "parquet"],
)
def test_missing_column(files, call):
    _raises(
        IoError,
        KeyError,
        Code.MISSING_COLUMNS,
        lambda: call(files),
        param="cols",
        says='"nope"',
    )


# ---- path and sample of the wrong type ------------------------------------------------


@pytest.mark.parametrize("path", [3, None, b"t.csv"], ids=["int", "None", "bytes"])
def test_path_of_wrong_type(path):
    _raises(IoError, TypeError, Code.INVALID_TYPE, lambda: svy.io.read_csv(path), param="path")


@pytest.mark.parametrize(
    "write",
    [
        svy.io.write_csv,
        svy.io.write_parquet,
        svy.io.write_spss,
        svy.io.write_stata,
        svy.io.write_sas,
    ],
    ids=["csv", "parquet", "spss", "stata", "sas"],
)
def test_writing_something_that_is_not_a_sample(tmp_path, write):
    e = _raises(
        IoError,
        TypeError,
        Code.INVALID_TYPE,
        lambda: write({"y": [1]}, tmp_path / "o"),
        param="sample",
    )
    assert e.expected == "a svy.Sample"


@pytest.mark.parametrize(
    "write, read, name",
    [
        (svy.io.write_csv, svy.io.read_csv, "o.csv"),
        (svy.io.write_parquet, svy.io.read_parquet, "o.parquet"),
    ],
    ids=["csv", "parquet"],
)
def test_text_writers_round_trip_a_sample(tmp_path, sample, write, read, name):
    write(sample, tmp_path / name)
    assert read(tmp_path / name).data["y"].to_list() == [1.0, 2.0]
