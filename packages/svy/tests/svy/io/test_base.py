# tests/svy/io/test_base.py
from __future__ import annotations

import polars as pl
import pytest

import svy

from svy.core.sample import Sample
from svy.errors import Code, IoError, IoWarning, UnknownNameError
from svy.io import (
    read_csv,
    read_parquet,
    read_sas,
    read_spss,
    read_stata,
    write_csv,
    write_parquet,
    write_sas,
    write_spss,
    write_stata,
)
from svy.metadata import VariableMeta


def _touch(tmp_path, name):
    p = tmp_path / name
    p.touch()
    return p


def _last(dummy, fn):
    return [c for c in dummy.calls if c.fn == fn][-1]


def test_read_spss_returns_a_labelled_sample(dummy_svyio, tmp_path):
    sample = read_spss(_touch(tmp_path, "fake.sav"))
    assert isinstance(sample, Sample)
    df = sample.data
    assert df.height == 3
    assert {"id", "sex", "wgt"}.issubset(set(df.columns))
    assert df["sex"].to_list() == [1, 2, 9]

    meta = sample.meta
    assert isinstance(meta.get("sex"), VariableMeta)
    assert meta.get("sex").label == "Sex of respondent"
    cats = meta.get("sex").labels
    assert cats[1] == "Male" and cats[2] == "Female"


@pytest.mark.parametrize(
    "reader, ext, fn", [(read_stata, ".dta", "read_stata"), (read_sas, ".sas7bdat", "read_sas")]
)
def test_read_other_formats(dummy_svyio, reader, ext, fn, tmp_path):
    s = reader(_touch(tmp_path, f"fake{ext}"), cols=["id", "sex"], encoding="latin1")
    assert isinstance(s, Sample)
    assert s.data.columns == ["id", "sex"]
    call = _last(dummy_svyio, fn)
    # Column selection happens after the read; the encoding is passed through.
    assert "columns" not in call.kwargs and "cols_skip" not in call.kwargs
    assert call.kwargs["encoding"] == "latin1"


@pytest.mark.parametrize("reader, fn", [(read_spss, "read_spss"), (read_stata, "read_stata")])
def test_row_options_reach_the_engine(dummy_svyio, reader, fn, tmp_path):
    reader(_touch(tmp_path, "fake.dat"), n_rows=2, skip_rows=1)
    call = _last(dummy_svyio, fn)
    assert (call.kwargs["n_max"], call.kwargs["rows_skip"]) == (2, 1)


def test_spss_user_missing_and_sas_catalog(dummy_svyio, tmp_path):
    read_spss(_touch(tmp_path, "fake.sav"), user_missing=True)
    assert _last(dummy_svyio, "read_spss").kwargs["user_na"] is True
    read_sas(_touch(tmp_path, "fake.sas7bdat"), catalog=tmp_path / "formats.sas7bcat")
    assert _last(dummy_svyio, "read_sas").kwargs["catalog_path"] == str(
        tmp_path / "formats.sas7bcat"
    )


def test_design_is_set_in_the_same_call(dummy_svyio, tmp_path):
    s = read_stata(_touch(tmp_path, "fake.dta"), design=svy.Design(wgt="wgt"))
    assert s.design.wgt == "wgt"
    assert s.meta.get("sex").label == "Sex of respondent"


def test_options_are_keyword_only_and_named(dummy_svyio, tmp_path):
    p = _touch(tmp_path, "fake.dta")
    with pytest.raises(TypeError):
        read_stata(p, None)
    with pytest.raises(TypeError, match="columns"):
        read_stata(p, columns=["id"])


def test_write_spss_renders_metadata_and_calls_backend(tmp_path, dummy_svyio):
    s = read_spss(_touch(tmp_path, "fake.sav"))
    write_spss(s, tmp_path / "out.sav")
    last = _last(dummy_svyio, "write_sav")
    assert last.kwargs["var_labels"]["sex"] == "Sex of respondent"
    assert last.kwargs["value_labels"]["sex"] == {1: "Male", 2: "Female"}


def test_write_stata_passes_labels_version_and_file_label(tmp_path, dummy_svyio):
    s = read_spss(_touch(tmp_path, "fake.sav"))
    write_stata(s, tmp_path / "out.dta", version=118, label="Round 1")
    call = _last(dummy_svyio, "write_stata")
    assert "metadata" not in call.kwargs
    assert call.kwargs["var_labels"]["sex"] == "Sex of respondent"
    assert call.kwargs["value_labels"]["sex"][1] == "Male"
    assert (call.kwargs["version"], call.kwargs["file_label"]) == (118, "Round 1")


def test_write_sas_passes_version_and_label(tmp_path, dummy_svyio):
    s = read_spss(_touch(tmp_path, "fake.sav"))
    with pytest.warns(IoWarning, match="IO_LABELS_NOT_WRITTEN"):
        write_sas(s, tmp_path / "out.xpt", version=5, label="Round 1")
    call = _last(dummy_svyio, "write_xpt")
    assert (call.kwargs["version"], call.kwargs["label"]) == (5, "Round 1")


@pytest.mark.parametrize("name", ["out.sas7bdat", "OUT.SAS7BDAT"])
def test_write_sas_refuses_a_sas7bdat_path(tmp_path, dummy_svyio, name):
    s = read_spss(_touch(tmp_path, "fake.sav"))
    with pytest.raises(IoError) as ei:
        write_sas(s, tmp_path / name)
    err = ei.value
    assert err.code == Code.INVALID_VALUE and err.param == "path"
    assert "XPT" in err.detail and ".xpt" in err.hint
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize("writer", [write_csv, write_parquet, write_spss, write_stata, write_sas])
def test_writers_take_a_sample(tmp_path, writer):
    with pytest.raises(IoError) as ei:
        writer(pl.DataFrame({"a": [1]}), tmp_path / "out.x")
    assert ei.value.code == Code.INVALID_TYPE and ei.value.param == "sample"
    assert "polars" in ei.value.hint


def test_read_standard_formats(tmp_path):
    p_csv = tmp_path / "data.csv"
    p_csv.write_text("id;val\n1;10\n2;20\n3;30")
    s = read_csv(p_csv, separator=";", cols="val", n_rows=2)
    assert isinstance(s, Sample)
    assert s.data["val"].to_list() == [10, 20]

    write_parquet(read_csv(p_csv, separator=";"), tmp_path / "data.parquet")
    s_pqt = read_parquet(tmp_path / "data.parquet", design=svy.Design(wgt="val"))
    assert s_pqt.data.shape == (3, 2) and s_pqt.design.wgt == "val"

    write_csv(s_pqt, tmp_path / "back.csv")
    assert pl.read_csv(tmp_path / "back.csv")["id"].to_list() == [1, 2, 3]


@pytest.mark.parametrize(
    "name, new",
    [
        ("read_sav", "svy.io.read_spss"),
        ("write_dta", "svy.io.write_stata"),
        ("read_xpt", "svy.io.read_sas"),
        ("create_from_spss", "svy.io.read_spss"),
        ("read_stata_with_labels", "svy.io.read_stata"),
        ("scan_csv", "polars.scan_csv"),
    ],
)
def test_removed_names_guide(name, new):
    with pytest.raises(UnknownNameError) as ei:
        getattr(svy.io, name)
    assert new in ei.value.detail


def test_read_stata_parse_error_surfaces_engine_hint(dummy_svyio, tmp_path, monkeypatch):
    p = _touch(tmp_path, "fake.dta")
    msg = (
        "Failed to parse .dta: Unable to convert string to the requested encoding "
        "(invalid byte sequence) (rc=17). Hint: pass encoding='utf-8' or encoding='utf8-lossy'"
    )

    def boom(path, **kwargs):
        raise RuntimeError(msg)

    monkeypatch.setattr(dummy_svyio, "read_stata", boom)
    with pytest.raises(IoError) as ei:
        read_stata(p)
    err = ei.value
    assert err.code == "READSTAT_PARSE_FAILED"
    assert err.detail.endswith("(rc=17)")
    assert "encoding='utf-8'" in err.hint and "utf8-lossy" in err.hint
    assert "encoding=" in str(err)
