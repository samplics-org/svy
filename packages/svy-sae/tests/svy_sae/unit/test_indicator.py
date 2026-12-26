"""`Indicator` as the one place that lists the indicators of `ebp`."""

import pickle

import pytest

from svy_sae import Indicator


def largest(y, mask, n):
    return (y * mask).max(axis=1)


FGT, CUSTOM = Indicator.FGT(1000, 0, "Poor"), Indicator.Custom(largest, "Largest")


def test_completion_lists_the_indicators_only():
    assert set(dir(Indicator)) == {
        "MEAN",
        "MEDIAN",
        "GINI",
        "QSR",
        "FGT",
        "Custom",
        "POVERTY_HEADCOUNT",
        "POVERTY_GAP",
        "POVERTY_SEVERITY",
    }


def test_fgt_and_custom_are_not_members():
    assert [str(i) for i in Indicator] == [
        "Mean",
        "Median",
        "Poverty Headcount",
        "Poverty Gap",
        "Poverty Severity",
        "Gini Coefficient",
        "Quintile Share Ratio",
    ]


def test_they_print_as_they_are_written():
    assert repr(FGT) == "Indicator.FGT(line=1000.0, alpha=(0.0,), label=('Poor',))"
    assert repr(CUSTOM).startswith("Indicator.Custom(fn=<function largest")


@pytest.mark.parametrize("indicator", [FGT, CUSTOM, Indicator.GINI])
def test_indicators_can_be_pickled(indicator):
    assert pickle.loads(pickle.dumps(indicator)) == indicator
