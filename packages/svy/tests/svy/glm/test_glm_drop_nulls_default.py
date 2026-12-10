"""glm.fit refuses missing values unless drop_nulls=True, as every other analysis does."""

import inspect

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, DataError


@pytest.fixture
def sample():
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0],
            "x": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0],
            "w": [1.0] * 8,
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


def test_missing_values_raise_by_default(sample):
    with pytest.raises(DataError) as e:
        sample.glm.continuous("y", x=["x"])
    err = e.value
    assert err.code == Code.MISSING_VALUES
    assert "y (NULL)" in err.detail and "x (NULL)" in err.detail
    assert "drop_nulls=True" in err.hint


def test_drop_nulls_fits_the_complete_rows(sample):
    fit = sample.glm.continuous("y", x=["x"], drop_nulls=True)
    assert fit.stats.n == 6
    # Equal weights: the fit is OLS on the six complete rows.
    x = np.array([1.0, 4.0, 5.0, 6.0, 7.0, 9.0])
    y = np.array([1.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    slope, intercept = np.polyfit(x, y, 1)
    assert [c.est for c in fit.coefs] == pytest.approx([intercept, slope], rel=1e-10)


@pytest.mark.parametrize(
    "owner, name",
    [
        (svy.glm.GLM, "continuous"),
        (svy.glm.GLM, "binary"),
        (svy.glm.GLM, "count"),
        (svy.glm.GLM, "fit"),
        (svy.estimation.Estimation, "mean"),
        (svy.categorical.Categorical, "tabulate"),
        (svy.categorical.Categorical, "ttest"),
    ],
    ids=lambda x: getattr(x, "__name__", x),
)
def test_every_analysis_defaults_to_false(owner, name):
    assert inspect.signature(getattr(owner, name)).parameters["drop_nulls"].default is False
