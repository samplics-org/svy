# tests/svy/weighting/test_wgt_raking_template.py
import numpy as np
import polars as pl
import pytest

from svy.core.sample import Design, Sample
from svy.errors import WeightingError


@pytest.fixture
def base_df():
    return pl.DataFrame(
        {
            "initial_weight": [10.0] * 8,
            "age_group": ["18-34", "35-54", "55+", "18-34", "35-54", "55+", "18-34", "35-54"],
            "region": ["North", "North", "North", "North", "South", "South", "South", "South"],
        }
    )


@pytest.fixture
def sample(base_df):
    return Sample(data=base_df, design=Design(wgt="initial_weight"))


def test_rake_template_basic(sample):
    tmpl = sample.weighting.rake_template(margins=["age_group", "region"], na="level")
    assert list(tmpl) == ["age_group", "region"]
    assert list(tmpl["age_group"].keys()) == ["18-34", "35-54", "55+"]
    assert all(np.isnan(v) for v in tmpl["age_group"].values())
    assert list(tmpl["region"].keys()) == ["North", "South"]


def test_rake_template_includes_na_with_level_policy(sample):
    df2 = sample.data.with_columns(
        pl.when(pl.arange(0, pl.len()) == 0).then(None).otherwise(pl.col("region")).alias("region")
    )
    sample2 = Sample(data=df2, design=Design(wgt="initial_weight"))
    tmpl = sample2.weighting.rake_template(margins="region", na="level")
    assert "__NA__" in tmpl["region"]
    assert all(np.isnan(v) for v in tmpl["region"].values())


def test_rake_template_na_error_raises_on_nulls(sample):
    df2 = sample.data.with_columns(
        pl.when(pl.arange(0, pl.len()) == 1)
        .then(None)
        .otherwise(pl.col("age_group"))
        .alias("age_group")
    )
    sample2 = Sample(data=df2, design=Design(wgt="initial_weight"))
    with pytest.raises(WeightingError) as ei:
        sample2.weighting.rake_template(margins="age_group", na="error")
    msg = str(ei.value)
    assert "Missing values in margin column" in msg or "MARGIN_NA" in msg


def test_rake_template_unknown_column_raises(sample):
    with pytest.raises(WeightingError) as ei:
        sample.weighting.rake_template(margins="not_a_column")
    assert ei.value.code == "MISSING_COLUMNS"


@pytest.mark.parametrize("margins", [123, [1], ["region", 2], {"region": 1}])
def test_rake_template_requires_column_names(sample, margins):
    with pytest.raises(WeightingError) as ei:
        sample.weighting.rake_template(margins=margins)  # type: ignore[arg-type]
    assert ei.value.code == "INVALID_TYPE"


def test_rake_template_natural_sort_for_numeric_like_strings():
    df = pl.DataFrame(
        {
            "initial_weight": [1.0] * 6,
            "hhsize_cat": ["1", "10+", "2", "3", "9", "2"],
        }
    )
    s = Sample(data=df, design=Design(wgt="initial_weight"))
    tmpl = s.weighting.rake_template(margins="hhsize_cat", na="level")
    assert list(tmpl["hhsize_cat"].keys()) == ["1", "2", "3", "9", "10+"]
    assert all(np.isnan(v) for v in tmpl["hhsize_cat"].values())
