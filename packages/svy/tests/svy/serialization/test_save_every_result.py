"""Margins, result lists, sample sizes and power save, and read back as the frames their live results give."""

import math

import numpy as np
import polars as pl
import pytest

import svy

from svy.enums import PopParam
from svy.errors import Code, SelectionError, SerializationError
from svy.estimation import Estimate, ParamEst, ResultList
from svy.serialize import from_json, serialize, to_dict, to_json, to_polars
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
    m = build(sample.glm.continuous("y", x=["x", svy.Cat("c")]))
    data = _back(m)
    assert data.kind == "glm_margins"
    assert to_polars(data).equals(m.to_polars())


def test_a_nan_margin_reads_back_as_nan(sample):
    m = sample.glm.continuous("y", x=["x"]).margins(variables="x")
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


GOALS = {
    "sizes": lambda p: SampleSize().estimate_prop(p=p, moe=0.05),
    "stratified_sizes": lambda p: SampleSize().estimate_prop(p={"a": p, "b": 0.5}, moe=0.05),
    "power": lambda p: Power().compare_props(p1=p, p2=0.45, n=200),
}


@pytest.mark.parametrize("goal", GOALS.values(), ids=GOALS.keys())
def test_numpy_inputs_save_as_python_numbers(goal):
    with_numpy, plain = goal(np.float64(0.3)), goal(0.3)
    assert to_dict(with_numpy) == to_dict(plain)
    assert to_polars(_back(with_numpy)).equals(plain.to_polars())


@pytest.mark.parametrize(
    "level,expected", [(np.int64(2), 2), (np.bool_(True), True)], ids=["int64", "bool_"]
)
def test_numpy_levels_and_counts_save_as_python_values(level, expected):
    est = Estimate(PopParam.MEAN)
    est.estimates = [
        ParamEst(
            y="y",
            est=1.0,
            se=0.1,
            cv=0.1,
            lci=0.8,
            uci=1.2,
            by=("g",),
            by_level=(level,),
            n=np.int64(5),
        )
    ]
    row = _back(est).estimates[0]
    assert row.by_level == [expected] and type(row.by_level[0]) is type(expected)
    assert row.n == 5 and type(row.n) is int
