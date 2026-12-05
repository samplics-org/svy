"""Registered accessors act on the sample they are read from."""

import copy

import polars as pl
import pytest

import svy

from svy.extensions import _sample_accessors, register_sample_accessor


NAME = "_svy_test_probe"


class Probe:
    def __init__(self, sample):
        self.sample = sample

    def rows(self) -> int:
        return self.sample.data.height


@pytest.fixture
def probe():
    register_sample_accessor(NAME)(Probe)
    yield lambda s: getattr(s, NAME)
    delattr(svy.Sample, NAME)
    _sample_accessors.pop(NAME, None)


@pytest.fixture
def parent(probe):
    s = svy.Sample(
        pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "w": [1.0] * 4, "w2": [2.0] * 4}),
        svy.Design(wgt="w"),
    )
    probe(s)  # the parent's accessor is cached before anything is derived
    return s


DERIVED = {
    "update_data": (lambda s: s.update_data(s.data.head(2)), 2),
    "update_design": (lambda s: s.update_design(wgt="w2"), 4),
    "filter_records": (lambda s: s.wrangling.filter_records(svy.col("y") > 2), 2),
    "mutate": (lambda s: s.wrangling.mutate({"z": svy.col("y") * 2}), 4),
    "clone": (lambda s: s.clone(), 4),
    "deepcopy": (copy.deepcopy, 4),
}


@pytest.mark.parametrize("derive, rows", DERIVED.values(), ids=DERIVED.keys())
def test_a_derived_sample_gets_an_accessor_on_itself(parent, probe, derive, rows):
    child = derive(parent)
    assert probe(child).sample is child
    assert probe(child).rows() == rows


@pytest.mark.parametrize("derive, rows", DERIVED.values(), ids=DERIVED.keys())
def test_deriving_leaves_the_parent_accessor_on_the_parent(parent, probe, derive, rows):
    before = probe(parent)
    probe(derive(parent))
    assert probe(parent) is before
    assert probe(parent).rows() == 4


def test_the_accessor_is_built_once_per_sample(parent, probe):
    assert probe(parent) is probe(parent)


def test_an_in_place_change_keeps_the_accessor_and_its_view(parent, probe):
    before = probe(parent)
    parent.wrangling.filter_records(svy.col("y") > 3, inplace=True)
    assert probe(parent) is before
    assert probe(parent).rows() == 1
