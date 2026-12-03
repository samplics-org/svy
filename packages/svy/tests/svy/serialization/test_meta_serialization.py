"""A sample's metadata saves as svy-meta/1.0 and reads back into the store it came from."""

import json

import polars as pl
import pytest

import svy

from svy.errors import Code, SerializationError
from svy.metadata import CategoryScheme, LabellingCatalog, VariableMeta
from svy.serialize import (
    META_SCHEMA_VERSION,
    MetaData,
    from_dict,
    from_json,
    to_dict,
    to_json,
    to_meta,
)


def _back(store):
    return to_meta(from_json(to_json(store)))


@pytest.fixture
def sample() -> svy.Sample:
    df = pl.DataFrame(
        {
            "q1": [1, 2, 3, 1],
            "sex": ["m", "f", "m", "f"],
            "score": [0.5, 1.5, 0.5, 1.5],
            "smoker": [True, False, True, True],
            "agree": [1, 2, 2, 1],
        }
    )
    s = svy.Sample(
        df,
        catalog=LabellingCatalog([CategoryScheme(concept="yes_no", entries={1: "Yes", 2: "No"})]),
    )
    s.meta.set_var_labels({"q1": "How satisfied are you?", "sex": "Sex"})
    s.meta.set_value_labels(
        {
            "q1": {1: "low", 2: "med", 3: "high"},
            "sex": {"m": "Male", "f": "Female"},
            "score": {0.5: "half", 1.5: "one and a half"},
            "smoker": {True: "smokes", False: "does not"},
        }
    )
    s.meta.set_scheme({"agree": "yes_no"})
    return s


def test_every_variable_reads_back_as_it_was(sample):
    back = _back(sample.meta)
    assert back.variables == sample.meta.variables
    for var in sample.meta.variables:
        assert back.get(var) == sample.meta.get(var)


@pytest.mark.parametrize(
    "var, labels",
    [
        ("q1", {1: "low", 2: "med", 3: "high"}),
        ("sex", {"m": "Male", "f": "Female"}),
        ("score", {0.5: "half", 1.5: "one and a half"}),
        ("smoker", {True: "smokes", False: "does not"}),
    ],
    ids=["int", "str", "float", "bool"],
)
def test_codes_keep_their_type(sample, var, labels):
    back = _back(sample.meta).value_labels[var]
    assert back == labels
    assert [type(c) for c in back] == [type(c) for c in labels]


def test_a_referenced_scheme_travels_with_the_payload(sample):
    back = _back(sample.meta)
    assert back.value_labels["agree"] == {1: "Yes", 2: "No"}
    assert [s.concept for s in back.catalog.list()] == ["yes_no"]


def test_only_referenced_schemes_are_saved(sample):
    sample.meta.catalog.register(CategoryScheme(concept="unused", entries={9: "x"}))
    assert [s.concept for s in from_json(to_json(sample.meta)).schemes] == ["yes_no"]


def test_a_reference_its_catalog_cannot_resolve_is_kept():
    s = svy.Sample(pl.DataFrame({"agree": [1, 2]}))
    s.meta.set_scheme({"agree": "nowhere"})
    data = from_json(to_json(s.meta))
    assert data.schemes == []
    assert _back(s.meta).get("agree").scheme_ref.concept == "nowhere"


def test_variables_keep_type_categories_unit_and_notes():
    meta = VariableMeta(
        name="educ",
        label="Highest level",
        mtype=svy.enums.MeasurementType.ORDINAL,
        categories=(3, 1, 2),
        unit="level",
        notes="ISCED 2011",
    )
    s = svy.Sample(pl.DataFrame({"educ": [1, 2, 3]}))
    s.meta.set("educ", meta)
    assert _back(s.meta).get("educ") == meta


def test_an_empty_store_saves_and_reads_back_empty():
    s = svy.Sample(pl.DataFrame())
    data = from_json(to_json(s.meta))
    assert (data.variables, data.schemes) == ([], [])
    assert _back(s.meta).variables == []


def test_the_payload_is_tagged_versioned_and_keeps_code_types(sample):
    payload = json.loads(to_json(sample.meta))
    assert (payload["kind"], payload["schema_version"]) == ("meta", "svy-meta/1.0")
    q1 = next(v for v in payload["variables"] if v["name"] == "q1")
    assert q1["value_labels"] == [
        {"code": 1, "label": "low"},
        {"code": 2, "label": "med"},
        {"code": 3, "label": "high"},
    ]
    assert payload["schemes"][0]["concept"] == "yes_no"


def test_dict_and_json_read_back_alike(sample):
    assert from_dict(to_dict(sample.meta)) == from_json(to_json(sample.meta))


def test_a_newer_major_is_refused(sample):
    payload = {**to_dict(sample.meta), "schema_version": "svy-meta/2.0"}
    with pytest.raises(SerializationError) as e:
        from_dict(payload)
    assert e.value.code == Code.PAYLOAD_SCHEMA_MISMATCH
    assert (e.value.got, e.value.expected) == ("svy-meta/2.0", META_SCHEMA_VERSION)


def test_a_newer_minor_reads(sample):
    payload = {**to_dict(sample.meta), "schema_version": "svy-meta/1.7"}
    assert isinstance(from_dict(payload), MetaData)


def test_a_design_payload_is_not_metadata(sample):
    with pytest.raises(SerializationError) as e:
        to_meta(from_json(to_json(svy.Design(wgt="w"))))
    assert e.value.code == Code.PAYLOAD_NOT_A_META
    assert isinstance(e.value, ValueError)
    assert "got 'DesignData'" in e.value.detail


def test_a_restored_store_applies_to_a_new_sample(sample):
    fresh = svy.Sample(sample.data)
    fresh.meta.update(_back(sample.meta), overwrite=True)
    assert fresh.meta.value_labels["q1"] == {1: "low", 2: "med", 3: "high"}
    assert fresh.meta.var_labels["sex"] == "Sex"
