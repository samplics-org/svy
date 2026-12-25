# tests/svy/imputation/test_other_analyses.py
"""An analysis that does not combine imputations refuses an imputed variable."""

import polars as pl
import pytest

import svy

from svy.core.data_prep import prepare_data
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


@pytest.mark.parametrize("name", ["y", "z"], ids=["also a column", "only declared"])
@pytest.mark.parametrize(
    "use",
    [
        lambda v: {"y": v},
        lambda v: {"y": "x", "group": v},
        lambda v: {"y": "x", "by": ["g", v]},
        lambda v: {"y": "x", "where": svy.col(v) == 1},
    ],
    ids=["y", "group", "by", "where"],
)
def test_an_imputed_variable_is_refused(sample, use, name):
    # The preparation every analysis shares: a new one is covered before it combines imputations.
    with pytest.raises(DataError, match=f"'{name}' has several imputations") as err:
        prepare_data(
            sample,
            **use(name),
            drop_nulls=False,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.other.analysis",
        )
    assert err.value.code == "IMPUTATION_NOT_COMBINED"
    assert err.value.where == "Sample.other.analysis"
    assert "sample.estimation, sample.glm and sample.categorical combine them" in str(err.value)


def test_a_variable_svy_imputed_is_refused(sample):
    imputed = sample.imputation.impute("y", method="hotdeck", rng=1, on_existing="ignore")
    with pytest.raises(DataError, match="(?s)'y' was imputed by svy.* 'y_imp'") as err:
        prepare_data(
            imputed,
            y="y",
            drop_nulls=False,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.other.analysis",
        )
    assert err.value.code == "IMPUTATION_NOT_COMBINED"
    assert err.value.where == "Sample.other.analysis"


def test_one_imputation_can_still_be_analyzed(sample):
    assert sample.categorical.tabulate("y1", "g").to_polars().height == 4
    assert sample.glm.continuous("x", x=["y1"]).coefs
