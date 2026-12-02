"""Labels are set on ``sample.meta``: one setter per kind, a mapping for several variables."""

import math

import polars as pl
import pytest

import svy

from svy.errors import Code, LabelError, UnknownNameError
from svy.metadata import LabellingCatalog, MetadataStore


@pytest.fixture
def s() -> svy.Sample:
    return svy.Sample(
        pl.DataFrame({"sex": [1, 2, 1], "age": [20, 30, 40], "region": ["N", "S", "N"]})
    )


class TestSetters:
    def test_several_variables_in_one_call(self, s):
        s.meta.set_var_labels({"sex": "Sex", "age": "Age in years"})
        s.meta.set_value_labels({"sex": {1: "Male", 2: "Female"}, "region": {"N": "North"}})
        assert s.meta.var_labels == {"sex": "Sex", "age": "Age in years"}
        assert s.meta.value_labels == {"sex": {1: "Male", 2: "Female"}, "region": {"N": "North"}}

    def test_the_sample_changes_in_place(self, s):
        assert s.meta.set_var_labels({"sex": "Sex"}) is None
        assert s.meta.var_labels["sex"] == "Sex"

    def test_labels_reach_the_results(self, s):
        s.meta.set_value_labels({"sex": {1: "Male", 2: "Female"}})
        table = s.categorical.tabulate("sex")
        assert table.to_polars(use_labels=True)["sex_label"].to_list() == ["Male", "Female"]
        assert "Female" in str(table)

    def test_a_scheme_from_the_samples_catalog(self):
        catalog = LabellingCatalog().add_scheme(concept="yes_no", mapping={1: "Yes", 0: "No"})
        s = svy.Sample(pl.DataFrame({"q1": [1, 0], "q2": [0, 1]}), catalog=catalog)
        s.meta.set_scheme({"q1": "yes_no", "q2": "yes_no"})
        assert s.meta.value_labels["q2"] == {1: "Yes", 0: "No"}


class TestNames:
    @pytest.mark.parametrize(
        "call, param",
        [
            (lambda m: m.set_var_labels({"sex": "Sex", "nope": "X"}), "labels"),
            (lambda m: m.set_value_labels({"nope": {1: "a"}}), "labels"),
            (lambda m: m.set_scheme({"nope": "c"}), "schemes"),
            (lambda m: m.set_type("nope", svy.enums.MeasurementType.NOMINAL), "var"),
            (lambda m: m.set_categories("nope", [1, 2]), "var"),
        ],
        ids=["var labels", "value labels", "scheme", "type", "categories"],
    )
    def test_a_name_not_in_the_data_raises(self, s, call, param):
        with pytest.raises(LabelError) as e:
            call(s.meta)
        assert e.value.code == Code.MISSING_COLUMNS and e.value.param == param
        assert e.value.got == ["nope"]
        assert "nope" not in s.meta

    def test_nothing_is_set_when_one_name_is_wrong(self, s):
        with pytest.raises(LabelError):
            s.meta.set_var_labels({"sex": "Sex", "nope": "X"})
        assert s.meta.get("sex").label is None

    def test_a_column_added_later_can_be_labelled(self, s):
        out = s.wrangling.mutate({"older": pl.col("age") > 25})
        out.meta.set_var_labels({"older": "Over 25"})
        assert out.meta.var_labels["older"] == "Over 25"

    def test_a_standalone_store_adds_the_variable(self):
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1"})
        assert store.get("q1").label == "Question 1"


class TestInputs:
    def test_labels_must_be_text(self, s):
        with pytest.raises(LabelError) as e:
            s.meta.set_value_labels({"sex": {1: 1}})
        assert e.value.code == Code.INVALID_TYPE and e.value.param == "labels['sex'][1]"

    def test_a_nan_code_is_refused(self):
        s = svy.Sample(pl.DataFrame({"x": [1.0, 2.0]}))
        with pytest.raises(LabelError) as e:
            s.meta.set_value_labels({"x": {math.nan: "Missing"}})
        assert e.value.code == Code.LABEL_NAN_KEY

    def test_keyword_form_is_gone(self, s):
        with pytest.raises(TypeError):
            s.meta.set_var_labels(sex="Sex")


@pytest.mark.parametrize(
    "owner, name, new",
    [
        ("sample", "set_var_label", "sample.meta.set_var_labels"),
        ("sample", "set_value_labels", "sample.meta.set_value_labels"),
        ("sample", "use_scheme", "sample.meta.set_scheme"),
        ("sample", "set_categories", "sample.meta.set_categories"),
        ("sample", "set_type", "sample.meta.set_type"),
        ("wrangling", "apply_labels", "sample.meta.set_var_labels"),
    ],
)
def test_removed_label_methods_guide(s, owner, name, new):
    target = s if owner == "sample" else s.wrangling
    with pytest.raises(AttributeError) as e:
        getattr(target, name)
    assert new in str(e.value)


def test_metadata_source_lives_in_enums():
    assert svy.enums.MetadataSource.USER.value == "user"
    with pytest.raises(UnknownNameError) as e:
        svy.metadata.MetadataSource
    assert "svy.enums.MetadataSource" in e.value.detail
