"""SampleSize.allocate() without n splits the overall n of the goal before it."""

import pytest

import svy

from svy.errors import SelectionError


POP = {"North": 52_000, "South": 31_000}


def _settings(ss):
    df = ss.to_polars(component="allocation")
    return df["from_goal"].unique().to_list(), df["from_n"].unique().to_list()


def test_estimate_mean_then_allocate():
    goal = svy.SampleSize().estimate_mean(sigma=12, moe=1.5, deff=1.8, resp_rate=0.9)
    total = goal.n
    ss = goal.allocate(pop_size=POP)
    assert sum(ss.n.values()) == total
    assert _settings(ss) == (["mean"], [total])
    assert ss.n == svy.SampleSize().allocate(total, pop_size=POP).n


def test_allocate_keeps_the_goal():
    goal = svy.SampleSize().estimate_mean(sigma=12, moe=1.5)
    ss = goal.allocate(pop_size=POP)
    assert ss is not goal and goal.allocation is None
    assert ss.target == goal.target and ss.size == goal.size
    assert ss.to_polars(component="sizes").equals(goal.to_polars())


def test_estimate_prop_then_allocate_rounds_up():
    goal = svy.SampleSize().estimate_prop(p=0.3, moe=0.05)
    ss = goal.allocate(pop_size=POP, method="equal")
    assert sum(ss.n.values()) == goal.n
    assert _settings(ss)[0] == ["prop"]


def test_given_n_wins_and_is_not_marked():
    ss = svy.SampleSize().estimate_mean(sigma=12, moe=1.5).allocate(100, pop_size=POP)
    assert sum(ss.n.values()) == 100
    assert _settings(ss) == ([None], [None])


def test_reallocating_keeps_the_total():
    ss = svy.SampleSize().allocate(90, pop_size={"a": 100, "b": 200})
    out = ss.allocate(pop_size={"a": 100, "b": 200}, method="equal")
    assert out.n == {"a": 45, "b": 45}
    assert ss.n == {"a": 30, "b": 60}


def test_without_a_previous_goal_n_is_required():
    with pytest.raises(SelectionError, match="no n to split"):
        svy.SampleSize().allocate(pop_size=POP)


def test_a_stratified_goal_cannot_be_split_again():
    ss = svy.SampleSize().estimate_prop(p={"a": 0.3, "b": 0.5}, moe=0.05)
    with pytest.raises(SelectionError, match="stratified"):
        ss.allocate(pop_size={"a": 100, "b": 200})


def test_a_comparison_has_no_overall_n():
    ss = svy.SampleSize().compare_props(p1=0.3, p2=0.4)
    with pytest.raises(SelectionError, match="comparison group"):
        ss.allocate(pop_size=POP)
