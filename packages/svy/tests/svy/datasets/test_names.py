"""A dataset is a name throughout; one flag refreshes; DatasetError has one home."""

import pytest

import svy
import svy.datasets as d

from svy.errors import DatasetError, UnknownNameError


def test_the_catalog_is_keyed_by_name():
    cat = d.info(source="bundled")
    assert "hld_sample_wb_2023" in cat.names
    assert cat.get("hld_sample_wb_2023").name == "hld_sample_wb_2023"
    assert not hasattr(cat, "slugs")


@pytest.mark.parametrize(
    "call",
    [
        lambda: d.info(source="bundled", use_cache=False),
        lambda: d.load("hld_sample_wb_2023", source="bundled", force_download=True),
        lambda: d.clear_cache(slug="hld_sample_wb_2023"),
    ],
    ids=["info use_cache", "load force_download", "clear_cache slug"],
)
def test_the_old_keywords_are_gone(call):
    with pytest.raises(TypeError):
        call()


def test_refresh_is_accepted_by_both():
    assert d.info(source="bundled", refresh=True).names
    assert d.load("ea_frame_wb_2023", source="bundled", refresh=True).n_records == 133


def test_an_invalid_name_is_named_as_one():
    with pytest.raises(DatasetError) as e:
        d.clear_cache(name="../evil")
    assert e.value.code == "DATASET_INVALID_NAME" and e.value.param == "name"


def test_dataset_error_lives_in_errors():
    with pytest.raises(UnknownNameError) as e:
        svy.datasets.DatasetError
    assert "svy.errors.DatasetError" in e.value.detail
    assert "DatasetError" not in d.__all__
