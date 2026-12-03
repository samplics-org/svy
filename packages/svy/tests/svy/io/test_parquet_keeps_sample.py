"""write_parquet saves the design and metadata in the file; read_parquet restores them."""

import json
import warnings

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, IoWarning


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    n = 24
    return pl.DataFrame(
        {
            "st": np.repeat([1, 2, 3], n // 3),
            "psu": np.repeat(np.arange(1, 13), 2),
            "w": rng.uniform(1.0, 3.0, n),
            "fpc": np.repeat([40, 50, 60], n // 3),
            "y": rng.normal(10.0, 2.0, n),
            "q1": np.tile([1, 2, 3], n // 3),
            "sex": np.tile(["m", "f"], n // 2),
        }
    )


@pytest.fixture
def sample(frame) -> svy.Sample:
    s = svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w", pop_size="fpc"))
    s.meta.set_var_labels({"q1": "How satisfied are you?", "sex": "Sex"})
    s.meta.set_value_labels(
        {"q1": {1: "low", 2: "med", 3: "high"}, "sex": {"m": "Male", "f": "Female"}}
    )
    return s


def _round_trip(s: svy.Sample, path, **read) -> svy.Sample:
    svy.io.write_parquet(s, path)
    return svy.io.read_parquet(path, **read)


def _mean(s: svy.Sample, method: str = "taylor") -> list[tuple]:
    return (
        s.estimation.mean("y", method=method).to_polars().select("est", "se", "lci", "uci").rows()
    )


@pytest.mark.parametrize(
    "build, method",
    [
        (lambda s: s, "taylor"),
        (lambda s: s.weighting.poststratify({"m": 300.0, "f": 320.0}, cells="sex"), "taylor"),
        (lambda s: s.weighting.create_jk_wgts(), "replication"),
        (lambda s: s.weighting.create_bs_wgts(n_reps=10, rng=1), "replication"),
    ],
    ids=["taylor", "poststratified", "jackknife", "bootstrap"],
)
def test_the_design_reads_back_and_gives_the_same_estimates(sample, tmp_path, build, method):
    live = build(sample)
    back = _round_trip(live, tmp_path / "s.parquet")
    assert back.design == live.design
    assert back.data.equals(live.data)
    assert _mean(back, method) == _mean(live, method)


def test_labels_read_back(sample, tmp_path):
    back = _round_trip(sample, tmp_path / "s.parquet")
    assert back.meta.var_labels["q1"] == "How satisfied are you?"
    assert back.meta.value_labels["q1"] == {1: "low", 2: "med", 3: "high"}
    assert back.meta.value_labels["sex"] == {"m": "Male", "f": "Female"}
    for var in sample.meta.variables:
        assert back.meta.get(var) == sample.meta.get(var)


def test_a_scheme_reads_back(frame, tmp_path):
    catalog = svy.metadata.LabellingCatalog(
        [svy.metadata.CategoryScheme(concept="level", entries={1: "low", 2: "med", 3: "high"})]
    )
    s = svy.Sample(frame, catalog=catalog)
    s.meta.set_scheme({"q1": "level"})
    back = _round_trip(s, tmp_path / "s.parquet")
    assert back.meta.value_labels["q1"] == {1: "low", 2: "med", 3: "high"}


def test_a_given_design_replaces_the_saved_one(sample, tmp_path):
    given = svy.Design(wgt="w")
    back = _round_trip(sample, tmp_path / "s.parquet", design=given)
    assert back.design == given


def test_cols_keeps_the_design_when_it_reads_its_columns(sample, tmp_path):
    back = _round_trip(sample, tmp_path / "s.parquet", cols=["st", "psu", "w", "fpc", "q1"])
    assert back.design == sample.design
    assert back.meta.variables == ["st", "psu", "w", "fpc", "q1"]
    assert back.meta.value_labels["q1"] == {1: "low", 2: "med", 3: "high"}


def test_cols_leaving_out_design_columns_reads_without_the_design(sample, tmp_path):
    with pytest.warns(IoWarning) as caught:
        back = _round_trip(sample, tmp_path / "s.parquet", cols=["y", "q1", "psu"])
    (w,) = caught
    assert w.message.code == Code.IO_DESIGN_NOT_READ
    assert "st, w, fpc" in w.message.detail and "cols=" in w.message.hint
    assert back.design == svy.Design()
    assert back.meta.value_labels["q1"] == {1: "low", 2: "med", 3: "high"}


def test_n_rows_keeps_the_design(sample, tmp_path):
    back = _round_trip(sample, tmp_path / "s.parquet", n_rows=6)
    assert back.design == sample.design and back.data.height == 6


def test_an_empty_sample_reads_back(sample, tmp_path):
    empty = svy.Sample(sample.data.head(0), sample.design)
    back = _round_trip(empty, tmp_path / "s.parquet")
    assert back.data.height == 0 and back.design == sample.design


def test_a_sample_without_a_design_reads_back_without_one(frame, tmp_path):
    back = _round_trip(svy.Sample(frame), tmp_path / "s.parquet")
    assert back.design == svy.Design()


def test_a_file_from_another_tool_reads_as_its_data(frame, tmp_path):
    path = tmp_path / "plain.parquet"
    frame.write_parquet(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = svy.io.read_parquet(path)
    assert back.design == svy.Design()
    assert back.data.equals(frame)
    assert back.meta.var_labels == {}


def test_the_file_holds_both_payloads_under_svy_keys(sample, tmp_path):
    path = tmp_path / "s.parquet"
    svy.io.write_parquet(sample, path)
    saved = pl.read_parquet_metadata(path)
    assert json.loads(saved["svy-design"])["schema_version"] == "svy-design/1.0"
    assert json.loads(saved["svy-meta"])["schema_version"] == "svy-meta/1.0"


@pytest.mark.parametrize(
    "key, value, code",
    [
        (
            "svy-design",
            '{"kind": "design", "schema_version": "svy-design/2.0"}',
            Code.IO_DESIGN_NOT_READ,
        ),
        ("svy-design", "{not json", Code.IO_DESIGN_NOT_READ),
        (
            "svy-design",
            '{"kind": "meta", "schema_version": "svy-meta/1.0"}',
            Code.IO_DESIGN_NOT_READ,
        ),
        (
            "svy-meta",
            '{"kind": "meta", "schema_version": "svy-meta/2.0"}',
            Code.IO_METADATA_NOT_READ,
        ),
        ("svy-meta", "{not json", Code.IO_METADATA_NOT_READ),
        (
            "svy-meta",
            '{"kind": "design", "schema_version": "svy-design/1.0"}',
            Code.IO_METADATA_NOT_READ,
        ),
    ],
    ids=[
        "design newer major",
        "design malformed",
        "design wrong kind",
        "meta newer major",
        "meta malformed",
        "meta wrong kind",
    ],
)
def test_an_unreadable_payload_reads_the_data_without_it(frame, tmp_path, key, value, code):
    path = tmp_path / "s.parquet"
    frame.write_parquet(path, metadata={key: value})
    with pytest.warns(IoWarning) as caught:
        back = svy.io.read_parquet(path)
    (w,) = caught
    assert w.message.code == code and w.message.where == "io.read_parquet"
    assert back.data.equals(frame)
    assert back.design == svy.Design()


def test_a_design_that_cannot_be_saved_is_left_out_with_a_warning(frame, tmp_path):
    rule = svy.Singleton("collapse", rng=np.random.default_rng(1))
    s = svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w", singleton=rule))
    s.meta.set_var_labels({"q1": "How satisfied are you?"})
    path = tmp_path / "s.parquet"
    with pytest.warns(IoWarning) as caught:
        svy.io.write_parquet(s, path)
    (w,) = caught
    assert w.message.code == Code.IO_DESIGN_NOT_WRITTEN and "Generator" in w.message.detail
    assert set(pl.read_parquet_metadata(path)) == {"ARROW:schema", "svy-meta"}
    back = svy.io.read_parquet(path)
    assert back.design == svy.Design()
    assert back.meta.var_labels["q1"] == "How satisfied are you?"
