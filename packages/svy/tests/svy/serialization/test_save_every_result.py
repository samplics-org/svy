"""Margins, result lists, sample sizes and power save, and read back as the frames their live results give."""

import math

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, SelectionError, SerializationError
from svy.estimation import ResultList
from svy.serialize import from_json, serialize, to_json, to_polars
from svy.size import Power, SampleSize


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(9)
    n = 90
    df = pl.DataFrame(
        {
            "y": rng.normal(10.0, 2.0, n),
            "x": rng.normal(0.0, 1.0, n),
            "c": np.tile(["a", "b", "c"], n // 3),
            "w": rng.uniform(1.0, 2.0, n),
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


def _back(result):
    return from_json(to_json(result))


@pytest.mark.parametrize(
    "build",
    [
        lambda f: f.margins(at={"c": ["a", "c"]}),
        lambda f: f.margins(variables="c"),
        lambda f: f.margins(at={("x", "c"): [(0.0, "a"), (1.0, "b")]}),
    ],
    ids=["string at", "contrast", "joint"],
)
def test_margins_read_back_as_their_frame(sample, build):
    m = build(sample.glm.fit("y", x=["x", svy.Cat("c")]))
    data = _back(m)
    assert data.kind == "glm_margins"
    assert to_polars(data).equals(m.to_polars())


def test_a_nan_margin_reads_back_as_nan(sample):
    m = sample.glm.fit("y", x=["x"]).margins(variables="x")
    m = type(m)(**{**{f: getattr(m, f) for f in m.__struct_fields__}, "se": np.array([np.nan])})
    data = _back(m)
    assert math.isnan(data.se[0])


def test_an_allocation_keeps_its_sizes(sample):
    ss = SampleSize().estimate_prop(p=0.3, moe=0.05).allocate(pop_size={"a": 100, "b": 300})
    data = _back(ss)
    assert data.kind == "sample_size"
    for component in ("sizes", "allocation"):
        assert to_polars(data, component=component).equals(ss.to_polars(component))


def test_saved_sizes_refuse_what_the_live_one_refuses():
    data = _back(SampleSize().estimate_mean(sigma=2.0, moe=0.5))
    with pytest.raises(SelectionError) as e:
        to_polars(data, component="allocation")
    assert e.value.code == Code.METHOD_NOT_APPLICABLE


def test_stratified_power_by_group_reads_back(sample):
    pw = Power().compare_props(p1={"n": 0.3, "s": 0.35}, p2=0.45, n=200)
    data = _back(pw)
    assert data.kind == "power"
    assert to_polars(data).equals(pw.to_polars())


def test_a_list_of_tables_stacks_and_counts_through_its_members(sample):
    res = ResultList([sample.categorical.tabulate("c"), sample.categorical.tabulate("c", "x")])
    data = _back(res)
    assert [m.kind for m in data.members] == ["table", "table"]
    frame = to_polars(data, row_index="i")
    assert frame.drop("i").equals(res.to_polars())
    assert frame["i"].to_list() == list(range(frame.height))


def test_an_empty_list_saves_and_reads_back_empty():
    data = _back(ResultList())
    assert (data.kind, data.members) == ("result_list", [])
    assert to_polars(data).is_empty()


def test_a_list_holding_what_cannot_be_saved_names_it(sample):
    with pytest.raises(SerializationError) as e:
        serialize(ResultList([sample]))
    assert e.value.code == Code.UNSUPPORTED_RESULT_TYPE
    assert "'Sample'" in e.value.detail
