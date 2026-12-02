# tests/svy/core/test_sample_state_isolation.py
"""
Regression tests: derived samples (use_weight / _replace_data) must own
independent copies of mutable state (metadata, warnings) so that edits on
the derived sample never mutate the original.
"""

import polars as pl
import pytest

import svy

from svy.errors import SvyWarning


@pytest.fixture
def base_sample():
    df = pl.DataFrame(
        {
            "strat": ["A", "A", "B", "B"],
            "psu": ["1", "2", "3", "4"],
            "w": [1.0, 2.0, 3.0, 4.0],
            "w2": [1.5, 2.5, 3.5, 4.5],
            "age": [10, 20, 30, 40],
        }
    )
    design = svy.Design(stratum="strat", psu="psu", wgt="w")
    return svy.Sample(df, design)


def test_use_weight_metadata_is_isolated(base_sample):
    derived = base_sample.update_design(wgt="w2")
    derived.meta.set_var_labels({"age": "Age in years"})

    assert "age" not in base_sample.meta.var_labels
    assert derived.meta.var_labels["age"] == "Age in years"

    base_sample.meta.set_var_labels({"age": "Original label"})
    assert derived.meta.var_labels["age"] == "Age in years"


def test_use_weight_value_labels_are_isolated(base_sample):
    # Was written against set_missing; the guarantee under test is isolation of
    # metadata state, not the missing model, so it moves to a field that exists.
    derived = base_sample.update_design(wgt="w2")
    derived.meta.set_value_labels({"age": {-99: "Don't know"}})

    base_meta = base_sample.meta.get("age")
    assert base_meta is None or base_meta.value_labels is None
    assert derived.meta.get("age").labels == {-99: "Don't know"}


def test_use_weight_warnings_are_isolated(base_sample):
    derived = base_sample.update_design(wgt="w2")
    n_before = len(base_sample.warnings)
    with pytest.warns(svy.SvyWarning, match=r"\[TEST\]"):
        derived.warn(
            SvyWarning(
                code="TEST",
                title="test",
                detail="test warning",
                where="tests",
            )
        )
    assert len(base_sample.warnings) == n_before
    assert len(derived.warnings) == n_before + 1


def test_use_weight_updates_design_without_mutating_original(base_sample):
    derived = base_sample.update_design(wgt="w2")
    assert derived.design.wgt == "w2"
    assert base_sample.design.wgt == "w"


def test_replace_data_isolates_metadata(base_sample):
    derived = base_sample._replace_data(base_sample._data)
    derived.meta.set_var_labels({"age": "changed"})
    assert "age" not in base_sample.meta.var_labels


def test_wrangling_fork_metadata_is_isolated_both_ways(base_sample):
    derived = base_sample.wrangling.mutate({"age2": svy.col("age") * 2})
    derived.meta.set_value_labels({"age": {10: "ten"}})
    base_sample.meta.set_var_labels({"age": "Age"})

    base_meta = base_sample.meta.get("age")
    assert base_meta.value_labels in (None, ())
    assert derived.meta.get("age").labels == {10: "ten"}
    assert "age" not in derived.meta.var_labels


def test_wrangling_works_on_a_sample_with_a_catalog():
    from svy.metadata import CategoryScheme, LabellingCatalog

    catalog = LabellingCatalog().register(
        CategoryScheme(concept="yesno", entries={1: "Yes", 0: "No"})
    )
    s = svy.Sample(pl.DataFrame({"q": [0, 1, 1], "w": [1.0, 1.0, 2.0]}), catalog=catalog)
    s.meta.set_scheme({"q": "yesno"})

    derived = s.wrangling.mutate({"q2": svy.col("q") + 1})

    assert derived.meta.catalog is catalog
    assert derived.meta.value_labels["q"] == {1: "Yes", 0: "No"}
