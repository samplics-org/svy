# tests/svy/imputation/test_other_analyses.py
"""Analyses that do not combine imputations refuse an imputed variable."""

import polars as pl
import pytest

import svy

from svy.errors import DataError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")


@pytest.fixture
def sample():
    # ``y`` is also a column, so it is not a missing name that raises.
    n = 24
    d = pl.DataFrame({"i": range(n)}).with_columns(
        w=pl.lit(1.0),
        x=(pl.col("i") * 7 % 5).cast(pl.Float64),
        g=pl.col("i") % 2,
        y=pl.when(pl.col("i") > 0).then(pl.col("i") // 2 % 2),
        y1=pl.col("i") // 2 % 2,
        y2=pl.when(pl.col("i") == 0).then(1).otherwise(pl.col("i") // 2 % 2),
    )
    s = svy.Sample(d, svy.Design(wgt="w"))
    s = s.imputation.declare("y", y_imputed=["y1", "y2"])
    return s.imputation.declare("z", y_imputed=["y1", "y2"])


CALLS = {
    "tabulate": ("categorical.tabulate", lambda s, v: s.categorical.tabulate(v, "g")),
    "tabulate col": ("categorical.tabulate", lambda s, v: s.categorical.tabulate("g", v)),
    "tabulate where": (
        "categorical.tabulate",
        lambda s, v: s.categorical.tabulate("g", where=svy.col(v) == 1),
    ),
    "ttest": ("categorical.ttest", lambda s, v: s.categorical.ttest(v, group="g")),
    "ttest group": ("categorical.ttest", lambda s, v: s.categorical.ttest("x", group=v)),
    "ttest by": ("categorical.ttest", lambda s, v: s.categorical.ttest("x", group="g", by=v)),
    "ranktest": ("categorical.ranktest", lambda s, v: s.categorical.ranktest(v, group="g")),
    "ranktest score": (
        "categorical.ranktest",
        lambda s, v: s.categorical.ranktest(v, group="g", score_fn=lambda r, n: r / n),
    ),
    "continuous": ("GLM.continuous", lambda s, v: s.glm.continuous(v, x=["x"])),
    "binary": ("GLM.binary", lambda s, v: s.glm.binary(v, x=["x"])),
    "count": ("GLM.count", lambda s, v: s.glm.count(v, x=["x"])),
    "ordinal": ("GLM.ordinal", lambda s, v: s.glm.ordinal(v, x=["x"])),
    "multinomial": ("GLM.multinomial", lambda s, v: s.glm.multinomial(v, x=["x"])),
    "glm predictor": ("GLM.continuous", lambda s, v: s.glm.continuous("x", x=[svy.Cat(v)])),
    "glm where": (
        "GLM.continuous",
        lambda s, v: s.glm.continuous("x", x=["g"], where=svy.col(v) == 1),
    ),
    "glm offset": ("GLM.count", lambda s, v: s.glm.count("g", x=["x"], offset=v)),
}


@pytest.mark.parametrize("name", ["y", "z"], ids=["also a column", "only declared"])
@pytest.mark.parametrize(("method", "call"), CALLS.values(), ids=CALLS)
def test_an_imputed_variable_is_refused(sample, method, call, name):
    with pytest.raises(DataError, match=f"'{name}' has several imputations") as err:
        call(sample, name)
    assert err.value.code == "IMPUTATION_NOT_COMBINED"
    assert err.value.where.endswith(method)
    assert "sample.estimation combines them" in str(err.value)


def test_one_imputation_can_still_be_analyzed(sample):
    assert sample.categorical.tabulate("y1", "g").to_polars().height == 4
    assert sample.glm.continuous("x", x=["y1"]).coefs
