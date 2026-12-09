# tests/svy/datasets/test_bundled_source.py
"""
Tests for the ``source`` policy on ``svy.datasets.load`` / ``info`` and the
offline fallback.

The autouse ``isolate_module_state`` fixture points the client at a mock
transport with no routes, so every catalog request 404s — i.e. this simulates
"catalog unreachable" without real network.
"""

from __future__ import annotations

import httpx
import pytest

import svy
import svy.datasets as d

from svy.errors._dataset import DatasetError


SLUG = "hld_sample_wb_2023"
BUNDLED_ROWS = 825


def _simulate_offline(routes) -> None:
    """Make the catalog endpoint raise a connection error (real 'internet down')."""

    def boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("simulated offline", request=req)

    routes.add("/api/data/examples/registry", boom)


def test_source_bundled_reads_package_without_network(routes):
    assert d.load(SLUG, source="bundled").n_records == BUNDLED_ROWS
    assert routes.hits == []  # never touched the network


def test_source_remote_raises_when_catalog_unreachable(routes):
    _simulate_offline(routes)
    with pytest.raises(DatasetError) as ei:
        d.load(SLUG, source="remote")
    assert ei.value.code in {"CATALOG_UNREACHABLE", "CATALOG_BAD_STATUS"}


def test_source_auto_falls_back_to_bundled_with_warning(routes):
    _simulate_offline(routes)
    with pytest.warns(UserWarning, match="bundled subset"):
        sample = d.load(SLUG, source="auto")
    assert sample.n_records == BUNDLED_ROWS


def test_offline_env_makes_auto_use_bundled_without_network(monkeypatch, routes):
    monkeypatch.setenv("SVYLAB_OFFLINE", "1")
    sample = d.load(SLUG)  # default source="auto"
    assert sample.n_records == BUNDLED_ROWS
    assert routes.hits == []


def test_source_bundled_unknown_slug_raises_not_bundled():
    with pytest.raises(DatasetError) as ei:
        d.load("does_not_exist", source="bundled")
    assert ei.value.code == "DATASET_NOT_BUNDLED"


def test_online_only_dataset_bundled_raises_clean_not_bundled():
    # The individual census exists online but is intentionally not bundled;
    # asking for it offline should point the user at source="remote".
    with pytest.raises(DatasetError) as ei:
        d.load("ind_pop_wb_2023", source="bundled")
    assert ei.value.code == "DATASET_NOT_BUNDLED"
    assert "remote" in (ei.value.hint or "")


def test_info_bundled_lists_only_bundled(routes):
    slugs = {ds.name for ds in d.info(source="bundled")}
    assert SLUG in slugs
    assert routes.hits == []


# Values from the census study page, microdata.worldbank.org catalog 5908.
@pytest.mark.parametrize(
    "slug", ["ea_frame_wb_2023", "hld_pop_wb_2023", "hld_sample_wb_2023", "ind_sample_wb_2023"]
)
def test_bundled_wb_provenance_names_the_census_study(slug):
    info = d.info(slug, source="bundled")
    assert info.source == "World Bank Microdata Library (catalog 5908)"
    assert info.license == "CC BY 4.0"
    assert "Synthetic Data for an Imaginary Country, Full Population, 2023" in info.citation
    assert "WLD_2023_SYNTH-CEN-EN_v01_M" in info.citation
    assert info.citation.endswith("https://doi.org/10.48529/78M1-AE09")


def test_info_auto_falls_back_to_bundled_metadata(routes):
    _simulate_offline(routes)
    with pytest.warns(UserWarning):
        info = d.info(SLUG, source="auto")
    assert info.name == SLUG
    assert info.design == svy.Design(stratum=("geo1", "urbrur"), psu="ea", wgt="hhweight")


# --------------------------------------------------------------------------- #
# Download-failure errors (catalog reachable, parquet fetch fails)
# --------------------------------------------------------------------------- #


def _wire_download_failure(routes, make_backend_entry):
    """Catalog lists SLUG, but its parquet download returns 500."""
    entry = make_backend_entry(slug=SLUG, download_url="https://svylab.test/data/dl.parquet")
    routes.add_json("/api/data/examples/registry", [entry])
    routes.add_status("/data/dl.parquet", 500)


def test_source_remote_download_failure_raises_typed_error(routes, make_backend_entry):
    _wire_download_failure(routes, make_backend_entry)
    with pytest.raises(DatasetError) as ei:
        d.load(SLUG, source="remote")
    assert ei.value.code == "DATASET_DOWNLOAD_FAILED"


def test_source_auto_falls_back_to_bundled_on_download_failure(routes, make_backend_entry):
    _wire_download_failure(routes, make_backend_entry)
    with pytest.warns(UserWarning, match="bundled subset"):
        sample = d.load(SLUG, source="auto")
    assert sample.n_records == BUNDLED_ROWS


# --------------------------------------------------------------------------- #
# Bundled data integrity
# --------------------------------------------------------------------------- #


def test_bundled_missing_file_raises_bundled_unavailable(monkeypatch):
    from svy.datasets import _bundled

    bogus = {SLUG: {"slug": SLUG, "filename": "does_not_exist.parquet", "version": "1.0.0"}}
    monkeypatch.setattr(_bundled, "_registry", lambda: bogus)
    with pytest.raises(DatasetError) as ei:
        d.load(SLUG, source="bundled")
    assert ei.value.code == "BUNDLED_UNAVAILABLE"


def test_corrupt_registry_degrades_to_no_bundled(monkeypatch):
    # A missing/broken _bundled dir should not crash; it means "no bundled".
    from svy.datasets import _bundled

    def _boom():
        raise FileNotFoundError("no _bundled dir")

    monkeypatch.setattr(_bundled, "_dir", _boom)
    _bundled._registry.cache_clear()
    try:
        assert _bundled.slugs() == frozenset()
        assert _bundled.has(SLUG) is False
    finally:
        _bundled._registry.cache_clear()


# --------------------------------------------------------------------------- #
# DatasetCatalog / Dataset display types
# --------------------------------------------------------------------------- #


def test_info_is_dataset_catalog_and_tuple():
    from svy.datasets import DatasetCatalog

    cat = d.info(source="bundled")
    assert isinstance(cat, DatasetCatalog)
    assert isinstance(cat, tuple)  # backward compatible: still indexable/iterable
    assert cat.get(SLUG).name == SLUG
    assert SLUG in cat.names


def test_catalog_get_returns_dataset():
    ds = d.info(source="bundled").get(SLUG)
    assert ds.name == SLUG
    assert ds.design == svy.Design(stratum=("geo1", "urbrur"), psu="ea", wgt="hhweight")


def test_catalog_get_unknown_raises_not_found():
    with pytest.raises(DatasetError) as ei:
        d.info(source="bundled").get("does_not_exist")
    assert ei.value.code == "DATASET_NOT_FOUND"


def test_catalog_to_polars():
    df = d.info(source="bundled").to_polars()
    assert df.height == 5
    assert df.columns == [
        "name", "title", "version", "n_rows", "n_cols", "size_bytes", "license", "source", "tags",
    ]  # fmt: skip
    assert df["name"].to_list() == list(d.info(source="bundled").names)


def test_bundled_datasets_carry_notes():
    # Every bundled slice of a remote dataset says so; the synthetic panel is
    # generated locally and documents its own mechanism instead.
    for ds in d.info(source="bundled"):
        assert ds.notes
        if "wb" in ds.tags:
            assert "remote" in ds.notes
        else:
            assert "synthetic" in ds.tags


def test_info_catalog_and_entry_str_render():
    cat = d.info(source="bundled")
    # DatasetCatalog renders a table listing the slugs
    assert SLUG in str(cat)
    # A single Dataset renders a panel with its slug and a Description field
    ds_str = str(cat.get(SLUG))
    assert SLUG in ds_str
    assert "Description" in ds_str
