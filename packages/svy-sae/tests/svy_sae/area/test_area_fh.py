from pathlib import Path

import polars as pl
import pytest

import svy

from svy import Design, Sample
from svy_sae import AreaLevel


# -------------------------------------------------------------------------
# Fixture: Pre-Aggregated Area Data (Mode 2)
# -------------------------------------------------------------------------
@pytest.fixture
def area_data_paths(tmp_path):
    """
    Creates a synthetic Area-Level dataset (y, var, x) and writes to disk.
    """
    data = {
        "area_id": [str(i) for i in range(1, 11)],
        "y_direct": [12.1, 14.2, 15.5, 13.0, 18.1, 11.5, 16.2, 14.8, 13.5, 17.0],
        "variance": [1.0, 0.8, 1.2, 0.5, 1.5, 0.9, 1.1, 0.7, 1.0, 1.3],
        "x_feat": [1.0, 2.0, 2.5, 1.5, 4.0, 0.5, 3.0, 2.2, 1.8, 3.5],
    }

    df = pl.DataFrame(data)
    path = tmp_path / "area_data.csv"
    df.write_csv(path)
    return path


# -------------------------------------------------------------------------
# Fixture: Raw Unit Data for Aggregation (Mode 1)
# -------------------------------------------------------------------------
@pytest.fixture
def unit_data_paths(tmp_path):
    """
    Creates synthetic Unit-Level data to test the auto-aggregation feature.
    """
    unit_data = {
        "area_id": [1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5],
        "income": [10, 12, 11, 20, 22, 15, 14, 16, 15, 30, 32, 25, 24],
        "weight": [1.0] * 13,
    }

    pop_data = {"area_id": [1, 2, 3, 4, 5], "literacy_rate": [0.8, 0.9, 0.85, 0.95, 0.88]}

    smp_df = pl.DataFrame(unit_data)
    pop_df = pl.DataFrame(pop_data)

    smp_path = tmp_path / "unit_sample.csv"
    pop_path = tmp_path / "pop_census.csv"

    smp_df.write_csv(smp_path)
    pop_df.write_csv(pop_path)

    return smp_path, pop_path


# -------------------------------------------------------------------------
# Fixture: Milk Data (Integration)
# -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def milk_data():
    """
    Locates and loads the 'milk.csv' dataset using robust path finding.
    """
    current_path = Path(__file__).resolve()

    # Robustly find data directory
    data_dir = None
    for level in range(4):
        candidate = current_path.parents[level] / "data/R"
        if candidate.exists():
            data_dir = candidate
            break

    if data_dir is None:
        pytest.skip("Could not find 'data/R/' directory. Skipping integration test.")

    data_path = data_dir / "milk.csv"
    if not data_path.exists():
        pytest.skip("milk.csv not found.")

    # Load and prep variance
    return svy.io.read_csv(data_path).with_columns(variance=pl.col("SD") ** 2)


# -------------------------------------------------------------------------
# Test 1: Aggregate Mode (Standard FH)
# -------------------------------------------------------------------------
def test_fh_aggregate_mode(area_data_paths):
    df = pl.read_csv(area_data_paths)
    model = AreaLevel(df)

    result = model.fh(
        y="y_direct",
        x=["x_feat"],
        area="area_id",
        variance="variance",
        method="reml",
        mse="analytical",
    )

    assert "Fay-Herriot" in result.model_type
    assert result.stats.method == "REML"
    assert result.component("area").est > 0
    assert result.component("residual") is None

    for p in result.prediction:
        assert p.mse > 0
        assert isinstance(p.pred, float)


# -------------------------------------------------------------------------
# Test 2: Sample Mode (Auto-Aggregation)
# -------------------------------------------------------------------------
def test_fh_from_a_survey_via_svy(unit_data_paths):
    """Direct estimates and their variances come from svy; fh fits them as an area frame."""
    smp_path, pop_path = unit_data_paths
    sample = Sample(data=pl.read_csv(smp_path), design=Design(wgt="weight"))

    direct = (
        sample.estimation.mean(y="income", by="area_id")
        .to_polars()
        .with_columns(direct_var=pl.col("se") ** 2)
        .rename({"est": "direct_est"})
        .select(["area_id", "direct_est", "direct_var"])
    )
    # svy versions differ on the dtype of `by=` keys, which is not what this pins.
    pop = pl.read_csv(pop_path).with_columns(pl.col("area_id").cast(direct.schema["area_id"]))
    areas = direct.join(pop, on="area_id", how="inner")

    result = AreaLevel(areas).fh(
        y="direct_est",
        x="literacy_rate",
        area="area_id",
        variance="direct_var",
        method="ml",
        mse="analytical",
    )

    assert result.stats.n_areas == 5
    assert result.stats.method == "ML"
    preds = {str(p.area): p.pred for p in result.prediction}
    assert 28.0 < preds["4"] < 34.0


# -------------------------------------------------------------------------
# Test 3: Bootstrap MSE (Validation)
# -------------------------------------------------------------------------
def test_fh_bootstrap(area_data_paths):
    df = pl.read_csv(area_data_paths)
    model = AreaLevel(df)

    result = model.fh(
        y="y_direct",
        x="x_feat",
        area="area_id",
        variance="variance",
        method="reml",
        mse="bootstrap",
        n_reps=50,
        rstate=42,
    )

    # This assertion should now pass with the string format fix
    assert "Fay-Herriot" in str(result.model_type)
    assert "Bootstrap" in str(result.model_type)

    for p in result.prediction:
        assert p.mse > 0


# -------------------------------------------------------------------------
# Test 4: Null Dropping Logic
# -------------------------------------------------------------------------
def test_fh_null_dropping(tmp_path):
    data = {
        "area": [1, 2, 3, 4, 5],
        "y": [10.0, None, 12.0, 14.0, 11.0],
        "v": [1.0, 1.0, None, 1.0, 1.0],
        "x": [1.0, 1.0, 1.0, None, 2.0],
        "unused": [None, 1, 1, 1, 1],
    }

    df = pl.DataFrame(data)
    path = tmp_path / "dirty_area.csv"
    df.write_csv(path)

    df_loaded = pl.read_csv(path)
    model = AreaLevel(df_loaded)

    res = model.fh(y="y", x="x", area="area", variance="v", drop_nulls=True, method="reml")
    assert res.stats.n_obs == 2
    assert [p.area for p in res.prediction] == [1, 5]

    with pytest.raises(Exception):
        model.fh(y="y", x="x", area="area", variance="v", drop_nulls=False, method="reml")
