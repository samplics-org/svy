"""Calls that give several results return one ResultList, which stacks and prints as its members' kind does."""

import json

import polars as pl
import pytest

import svy

from svy.errors import UnknownNameError
from svy.estimation import Estimate, ResultList
from svy.glm import GLMMargins
from svy.serialize import from_json, to_json, to_polars


@pytest.fixture
def sample():
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [2.0, 4.0, 6.0, 9.0],
            "a": ["u", "u", "v", "v"],
            "b": [1, 1, 1, 2],
            "w": [1.0, 1.0, 1.0, 1.0],
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


@pytest.mark.parametrize(
    "call, kind, n",
    [
        (lambda s: s.estimation.mean(["y", "x"]), Estimate, 2),
        (lambda s: s.estimation.prop(["a", "b"]), Estimate, 2),
        (lambda s: s.estimation.quantile("y", p=[0.25, 0.75]), Estimate, 2),
        (lambda s: s.glm.continuous("y", x=["x"]).margins(variables=["x"]), GLMMargins, 1),
    ],
    ids=["mean", "prop", "quantile", "margins"],
)
def test_several_results_come_back_as_one_result_list(sample, call, kind, n):
    res = call(sample)
    assert type(res) is ResultList and len(res) == n
    assert all(type(m) is kind for m in res)


def test_estimates_stack_one_row_per_estimate(sample):
    frame = sample.estimation.mean(["y", "x"]).to_polars()
    # Equal weights: the means are 10/4 and 21/4.
    assert frame["y_var"].to_list() == ["y", "x"]
    assert frame["est"].to_list() == pytest.approx([2.5, 5.25])


def test_estimates_print_as_one_table(sample):
    shown = sample.estimation.mean(["y", "x"]).__plain_str__()
    assert shown.count("Estimate: MEAN") == 1
    assert "2.5" in shown and "5.25" in shown


def test_members_without_a_combined_view_stack_and_print_in_turn(sample):
    res = ResultList([sample.categorical.tabulate("a"), sample.categorical.tabulate("b")])
    frame = res.to_polars()
    # Equal weights: a is u, u, v, v and b is 1, 1, 1, 2.
    assert frame.select("a", "b", "est").rows() == [
        ("u", None, 0.5),
        ("v", None, 0.5),
        (None, 1, 0.75),
        (None, 2, 0.25),
    ]
    shown = res.__plain_str__()
    assert shown.index("Table: a") < shown.index("Table: b")


def test_an_empty_list_prints_as_a_list():
    assert str(ResultList()) == "[]"
    assert ResultList().to_polars().is_empty()


def test_the_list_is_exported_where_it_is_returned():
    assert svy.estimation.ResultList is svy.glm.ResultList is ResultList


@pytest.mark.parametrize(
    "get, says",
    [
        (lambda s: svy.EstimateList, "Use svy.estimation.ResultList."),
        (lambda s: svy.estimation.EstimateList, "Use svy.estimation.ResultList."),
        (lambda s: svy.glm.GLMMarginsList, "Use svy.glm.ResultList."),
        (
            lambda s: s.estimation.mean(["y", "x"]).contrast,
            "Use result[i].contrast(...): a list's members are estimated apart, "
            "with no covariance between them.",
        ),
    ],
    ids=["svy.EstimateList", "estimation.EstimateList", "glm.GLMMarginsList", "contrast"],
)
def test_old_names_point_to_the_new(sample, get, says):
    with pytest.raises(UnknownNameError) as e:
        get(sample)
    assert e.value.detail == says


def test_a_member_still_contrasts(sample):
    res = sample.estimation.mean(["y", "x"], by="a")
    c = res[0].contrast({"d": {"v": 1, "u": -1}})
    # y means: u = 1.5, v = 3.5.
    assert c.estimates[0].est == pytest.approx(2.0)


def test_estimates_save_as_a_result_list(sample):
    payload = json.loads(to_json(sample.estimation.mean(["y", "x"])))
    assert payload["kind"] == "result_list"
    assert [e["kind"] for e in payload["members"]] == ["estimate", "estimate"]
    assert [e["estimates"][0]["est"] for e in payload["members"]] == pytest.approx([2.5, 5.25])


def test_other_lists_save_as_a_result_list(sample):
    res = sample.glm.continuous("y", x=["x"]).margins(variables=["x"])
    data = from_json(to_json(res))
    assert (data.kind, [m.kind for m in data.members]) == ("result_list", ["glm_margins"])
    assert to_polars(data).equals(res.to_polars())
