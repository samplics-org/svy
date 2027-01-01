# tests/svy/metadata/test_meta_import_labels.py
"""sample.meta.import_labels applies the labels svy_io.read_* returns beside the data."""

import polars as pl
import pytest
import svy_io

import svy

from svy.enums import MeasurementType
from svy.errors import LabelError
from svy.metadata import LabellingCatalog, MetadataStore


FRAME = pl.DataFrame(
    {
        "sex": [1, 2, 1, 2],
        "score": [10, 20, 99, 30],  # 99 is the only labelled code
        "age": [30, 40, 50, 60],
    }
)
VAR_LABELS = {"sex": "Sex of respondent", "score": "Test score"}
VALUE_LABELS = {"sex": {1: "Male", 2: "Female"}, "score": {99: "Refused"}}


def _write(fmt, path):
    if fmt == "spss":
        path = path / "f.sav"
        svy_io.write_sav(
            FRAME,
            path,
            var_labels=VAR_LABELS,
            value_labels=[{"col": c, "labels": m} for c, m in VALUE_LABELS.items()],
        )
        return path, svy_io.read_sav, svy.io.read_spss
    path = path / "f.dta"
    svy_io.write_dta(FRAME, path, var_labels=VAR_LABELS, value_labels=VALUE_LABELS)
    return path, svy_io.read_dta, svy.io.read_stata


@pytest.fixture(params=["spss", "stata"])
def labelled_file(request, tmp_path):
    return _write(request.param, tmp_path)


def _labels_as_ints(value_labels):
    return {var: {int(float(c)): lab for c, lab in m.items()} for var, m in value_labels.items()}


def test_imports_the_labels_written_to_the_file(labelled_file):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)

    sample.meta.import_labels(meta)

    assert dict(sample.meta.var_labels) == VAR_LABELS
    assert _labels_as_ints(sample.meta.value_labels) == VALUE_LABELS


def test_value_labels_reach_results(labelled_file):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)
    sample.meta.import_labels(meta)

    rows = sample.categorical.tabulate("sex").to_polars().select("sex", "sex_label")

    assert rows.to_dicts() == [
        {"sex": 1.0, "sex_label": "Male"},
        {"sex": 2.0, "sex_label": "Female"},
    ]


def test_matches_the_svy_reader(labelled_file):
    path, read_raw, read_svy = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)
    sample.meta.import_labels(meta)

    expected = read_svy(path)

    assert dict(sample.meta.var_labels) == dict(expected.meta.var_labels)
    assert dict(sample.meta.value_labels) == dict(expected.meta.value_labels)
    for var in FRAME.columns:
        assert sample.meta.get(var).mtype == expected.meta.get(var).mtype


def test_fully_labelled_variable_becomes_nominal_and_partly_labelled_keeps_its_type(
    labelled_file,
):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)
    score_type = sample.meta.get("score").mtype

    sample.meta.import_labels(meta)

    assert sample.meta.get("sex").mtype == MeasurementType.NOMINAL
    assert sample.meta.get("score").mtype == score_type


def test_type_set_by_hand_is_kept(labelled_file):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)
    sample.meta.set_type("sex", MeasurementType.CONTINUOUS)

    sample.meta.import_labels(meta)

    assert sample.meta.get("sex").mtype == MeasurementType.CONTINUOUS
    assert sample.meta.var_labels["sex"] == "Sex of respondent"


def test_label_the_file_lacks_is_kept(labelled_file):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data)
    sample.meta.set_var_labels({"age": "Age in years"})

    sample.meta.import_labels(meta)

    assert sample.meta.var_labels["age"] == "Age in years"


def test_variables_the_data_lacks_are_skipped(labelled_file):
    path, read_raw, _ = labelled_file
    data, meta = read_raw(path)
    sample = svy.Sample(data.drop("score"))
    store = sample.meta

    store.import_labels(meta)

    assert set(store.variables) == {"sex", "age"}
    assert dict(store.var_labels) == {"sex": "Sex of respondent"}


def test_standalone_store_takes_the_labels(labelled_file):
    path, read_raw, _ = labelled_file
    _, meta = read_raw(path)
    store = MetadataStore()

    store.import_labels(meta)

    assert dict(store.var_labels) == VAR_LABELS
    assert _labels_as_ints(store.value_labels) == VALUE_LABELS


def test_file_without_labels_changes_nothing(tmp_path):
    path = tmp_path / "plain.dta"
    svy_io.write_dta(FRAME, path)
    data, meta = svy_io.read_dta(path)
    sample = svy.Sample(data)

    sample.meta.import_labels(meta)

    assert dict(sample.meta.var_labels) == {}
    assert dict(sample.meta.value_labels) == {}


@pytest.mark.parametrize(
    "meta",
    [
        [("sex", "Sex")],
        {"sex": "Sex"},
        {"var_labels": {"sex": "Sex"}},
    ],
    ids=["list", "plain-mapping", "other-dict"],
)
def test_metadata_not_from_svy_io_raises(meta):
    sample = svy.Sample(FRAME)

    with pytest.raises(LabelError, match=r"svy_io\.read_\*"):
        sample.meta.import_labels(meta)


def _meta(*vars_):
    return {
        "vars": [{"name": v, "label": f"{v} label", "label_set": v} for v in vars_],
        "value_labels": [{"set_name": v, "mapping": {"1": "One", "2": "Two"}} for v in vars_],
    }


def test_nulls_do_not_stop_a_fully_labelled_variable_being_nominal():
    sample = svy.Sample(pl.DataFrame({"x": [1.0, None, 2.0, None]}))

    sample.meta.import_labels(_meta("x"))

    assert sample.meta.get("x").mtype == MeasurementType.NOMINAL


def test_variable_listed_twice_is_imported_once():
    sample = svy.Sample(pl.DataFrame({"x": [1.0, 2.0]}))
    meta = _meta("x")
    meta["vars"] = meta["vars"] * 2

    sample.meta.import_labels(meta)

    assert dict(sample.meta.var_labels) == {"x": "x label"}
    assert sample.meta.get("x").mtype == MeasurementType.NOMINAL


def test_object_column_takes_labels_and_keeps_its_type():
    data = pl.DataFrame({"o": pl.Series([object(), object()], dtype=pl.Object), "x": [1.0, 2.0]})
    sample = svy.Sample(data)
    o_type = sample.meta.get("o").mtype

    sample.meta.import_labels(_meta("o", "x"))

    assert sample.meta.var_labels["o"] == "o label"
    assert sample.meta.get("o").mtype == o_type
    assert sample.meta.get("x").mtype == MeasurementType.NOMINAL


@pytest.fixture
def scheme_sample():
    catalog = LabellingCatalog().add_scheme(concept="yes_no", mapping={1: "Yes", 2: "No"})
    sample = svy.Sample(pl.DataFrame({"x": [1, 2], "q1": [1, 2]}), catalog=catalog)
    sample.meta.set_scheme({"q1": "yes_no"})
    return sample


def test_imported_value_labels_replace_the_scheme(scheme_sample):
    meta = {
        "variables": {
            "x": {"label": "X"},
            "q1": {"label": "Question 1", "values": {1: "Agree", 2: "Disagree"}},
        }
    }

    scheme_sample.meta.import_labels(meta)

    assert dict(scheme_sample.meta.var_labels) == {"x": "X", "q1": "Question 1"}
    assert scheme_sample.meta.value_labels["q1"] == {1: "Agree", 2: "Disagree"}
    assert scheme_sample.meta.get("q1").scheme_ref is None


@pytest.mark.parametrize("spec", [{}, {"values": {}}], ids=["no-values", "empty-values"])
def test_scheme_is_kept_when_the_file_has_no_value_labels(scheme_sample, spec):
    scheme_sample.meta.import_labels({"variables": {"q1": {"label": "Question 1", **spec}}})

    assert scheme_sample.meta.var_labels["q1"] == "Question 1"
    assert scheme_sample.meta.value_labels["q1"] == {1: "Yes", 2: "No"}
    assert scheme_sample.meta.get("q1").scheme_ref.concept == "yes_no"
