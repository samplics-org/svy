"""ebp warns when a single bootstrap replicate makes up much of an indicator's MSE."""

import warnings

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning
from svy_sae import Poverty, UnitLevel
from svy_sae._common.utils import warn_dominant_replicate


TITLE = "one replicate dominates"


@pytest.mark.parametrize(
    "share, n_reps, warns",
    [
        (0.26, 200, True),
        (0.25, 200, False),
        (0.13, 100, False),  # over 12 equal shares, but a small part of the MSE
        (0.61, 20, True),
        (0.59, 20, False),  # with few replicates one is large by chance
        (1.0, 12, False),
        (0.0, 100, False),
    ],
)
def test_a_replicate_dominates_past_a_quarter_and_twelve_equal_shares(share, n_reps, warns):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_dominant_replicate({"Mean": share}, n_reps, hint="")
    assert len(caught) == warns


def test_only_the_dominated_indicators_are_named():
    with pytest.warns(ModelWarning, match=TITLE) as caught:
        warn_dominant_replicate({"Mean": 0.5, "Median": 0.02, "Gini": 0.955}, 100, hint="")
    assert "one of 100" in str(caught[0].message)
    assert "(50% for Mean, 96% for Gini)" in str(caught[0].message)
    assert "Median" not in str(caught[0].message)


def _ebp(transformation):
    """Outcomes so skewed that a Box-Cox lambda near -1 puts the pole within the data's reach."""
    rng = np.random.default_rng(3)
    area, x = np.repeat(np.arange(12), 40), rng.normal(size=480)
    effects = rng.normal(size=12) * 0.2
    t = 0.5 * (0.3 * x + effects[area] + rng.normal(size=480) * 0.4)
    census = pl.DataFrame({"area": area, "x": x})
    sample = census.with_columns(y=pl.Series(50 * (1 - 1.1 * t) ** (-1 / 1.1)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = UnitLevel(sample.filter(np.arange(480) % 40 < 6)).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            indicators=["mean", Poverty(line=40.0, measures="headcount")],
            transformation=transformation,
            n_mc=20,
            n_reps=50,
            rng=5,
            progress_bar=False,
        )
    mse = np.array([p.mse for p in res.prediction if p.indicator == "Mean"])
    return mse, [w for w in caught if TITLE in str(w.message)]


def test_ebp_warns_about_the_mean_under_boxcox_and_not_under_the_log():
    mse, (warning,) = _ebp("boxcox")
    assert "for Mean" in str(warning.message)
    assert "Headcount" not in str(warning.message)
    assert 'transformation="log"' in warning.message.hint
    assert warning.filename == __file__

    mse_log, no_warning = _ebp("log")
    assert no_warning == []
    assert mse.sum() > 2 * mse_log.sum()
