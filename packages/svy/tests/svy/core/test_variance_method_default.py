"""method= defaults to "taylor" on every analysis; None is not a method."""

import inspect

import polars as pl
import pytest

import svy

from svy.errors import Code, UsageError


ANALYSES = [
    (
        svy.estimation.Estimation,
        ["mean", "total", "prop", "ratio", "median", "quantile", "corr", "cov"],
    ),
    (svy.categorical.Categorical, ["tabulate", "ttest", "ranktest"]),
    (svy.glm.GLM, ["continuous", "binary", "count", "fit"]),
]


@pytest.mark.parametrize(
    "owner, name",
    [(owner, n) for owner, names in ANALYSES for n in names],
    ids=lambda x: getattr(x, "__name__", x),
)
def test_default_is_taylor(owner, name):
    assert inspect.signature(getattr(owner, name)).parameters["method"].default == "taylor"


@pytest.fixture
def sample():
    df = pl.DataFrame(
        {
            "st": ["a", "a", "a", "b", "b", "b"],
            "psu": [1, 2, 3, 4, 5, 6],
            "w": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "y": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
            "g": ["x", "y", "x", "y", "x", "y"],
        }
    )
    return svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w"))


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.estimation.mean("y", method=None),
        lambda s: s.categorical.tabulate("g", method=None),
        lambda s: s.glm.continuous("y ~ g", method=None),
    ],
    ids=["mean", "tabulate", "glm"],
)
def test_none_is_refused(sample, call):
    with pytest.raises(UsageError) as e:
        call(sample)
    assert e.value.code == Code.INVALID_TYPE and e.value.param == "method"
    assert "'taylor' or 'replication'" in str(e.value)


def test_default_matches_explicit_taylor(sample):
    default = sample.estimation.mean("y").estimates[0]
    taylor = sample.estimation.mean("y", method="taylor").estimates[0]
    assert (default.est, default.se) == (taylor.est, taylor.se)
