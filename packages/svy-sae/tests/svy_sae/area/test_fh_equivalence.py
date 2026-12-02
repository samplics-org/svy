import numpy as np
import polars as pl
import pytest

from svy import Design, Sample
from svy_sae import AreaLevel


# -------------------------------------------------------------------------
# Fixtures: Create Fake Data
# -------------------------------------------------------------------------


@pytest.fixture
def fake_data():
    """
    Creates a synthetic dataset with:
    - 10 Areas (county_id)
    - Stratified design (region_id)
    - Weights, Income (Y), Age (X)
    """
    np.random.seed(42)  # Ensure reproducibility
    n_per_area = 50
    n_areas = 10

    # 1. Create Sample Data
    data = []
    for i in range(n_areas):
        area_id = i + 1
        region_id = 1 if i < 5 else 2

        # Simulate data
        # True Income depends on Age + Area Random Effect
        area_effect = np.random.normal(0, 2000)

        for j in range(n_per_area):
            age = np.random.uniform(20, 80)
            # Y = 20000 + 500*Age + Area_Effect + Noise
            income = 20000 + 500 * age + area_effect + np.random.normal(0, 5000)
            weight = np.random.uniform(0.5, 1.5)

            data.append(
                {
                    "county_id": area_id,
                    "region_id": region_id,
                    "psu_id": f"{area_id}_{j}",
                    "survey_weight": weight,
                    "income": income,
                }
            )

    sample_df = pl.DataFrame(data)

    # 2. Create Census Data (Population means for X)
    census_data = []
    for i in range(n_areas):
        area_id = i + 1
        # Random mean age for the area (between 30 and 50)
        mean_age = np.random.uniform(30, 50)
        census_data.append({"county_id": area_id, "mean_age": mean_age})

    census_df = pl.DataFrame(census_data)

    return sample_df, census_df


# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["reml", "ml", "REML"])
def test_fh_from_aggregated_survey(fake_data, method):
    """Fit from direct estimates computed with svy; the method name is case-insensitive."""
    sample_df, census_df = fake_data
    sample = Sample(
        data=sample_df, design=Design(stratum="region_id", psu="psu_id", wgt="survey_weight")
    )

    direct = (
        sample.estimation.mean(y="income", by="county_id")
        .to_polars()
        .with_columns(variance_y=pl.col("se") ** 2)
        .rename({"est": "mean_y"})
        .select(["county_id", "mean_y", "variance_y"])
        .with_columns(pl.col("county_id").cast(pl.Int64))
    )
    areas = direct.join(
        census_df.with_columns(pl.col("county_id").cast(pl.Int64)), on="county_id", how="inner"
    )

    result = AreaLevel(areas).fh(
        y="mean_y", x=["mean_age"], variance="variance_y", area="county_id", method=method
    )

    assert result.stats.method == method.upper()
    assert result.component("area").est ** 0.5 > 0
    preds = result.to_polars(component="predictions")
    assert preds.height == areas.height
    assert preds["pred"].is_finite().all()
