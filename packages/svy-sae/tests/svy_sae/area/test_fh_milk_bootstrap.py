from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy_sae import AreaLevel


# --- Fixture to Load Data ---


@pytest.fixture(scope="module")
def milk_data():
    """
    Locates and loads the 'milk.csv' dataset.
    """
    current_path = Path(__file__).resolve()
    data_path = current_path.parents[1] / "data" / "milk.csv"

    if data_path is None:
        pytest.skip("Could not find 'data/R/milk.csv'. Skipping integration test.")

    return svy.io.read_csv(data_path).data.with_columns(variance=pl.col("SD") ** 2)


# --- Bootstrap Test ---


def test_fh_milk_bootstrap_execution(milk_data):
    """
    Verifies that the Bootstrap MSE path runs end-to-end without error,
    produces positive estimates, and generally aligns with analytical benchmarks.
    """
    model = AreaLevel(milk_data)

    # 1. Run with Bootstrap
    # We use a small B=50 to keep the test fast, but sufficient for validation.
    results_boot = model.fh(
        y="yi",
        x=svy.Cat("MajorArea", ref=1),
        variance="variance",
        area="SmallArea",
        method="reml",
        mse="bootstrap",
        n_reps=50,
        rstate=12345,
    )

    # 2. Run with Analytical (Prasad-Rao) for comparison baseline
    results_analytical = model.fh(
        y="yi",
        x=svy.Cat("MajorArea", ref=1),
        variance="variance",
        area="SmallArea",
        method="reml",
        mse="analytical",
    )

    preds_boot = results_boot.to_polars("predictions")
    preds_anal = results_analytical.to_polars("predictions")

    # 3. Basic Validity Checks
    # -------------------------------------------------------------------------
    # MSE must be computed and strictly positive
    assert preds_boot["mse"].null_count() == 0
    assert preds_boot["mse"].min() > 0

    # Point estimates (predictions) should be identical regardless of MSE method
    # (Because Beta and Sigma_u are estimated the same way)
    pred_vals_boot = preds_boot["pred"].to_numpy()
    pred_vals_anal = preds_anal["pred"].to_numpy()
    assert np.allclose(pred_vals_boot, pred_vals_anal, atol=1e-8), (
        "Point predictions should be identical between MSE methods."
    )

    # 4. Compare Bootstrap MSE vs Analytical MSE
    # -------------------------------------------------------------------------
    mse_boot = preds_boot["mse"].to_numpy()
    mse_anal = preds_anal["mse"].to_numpy()

    # A. Prove that they are NOT identical (i.e., we didn't just return analytical)
    assert not np.allclose(mse_boot, mse_anal), (
        "Bootstrap MSEs should differ slightly from Analytical MSEs."
    )

    # B. Prove they are statistically similar (sanity check)
    # With B=50, there is noise, but they should be in the same ballpark.
    # We check that the median relative difference is reasonable (< 50%)
    rel_diff = np.abs(mse_boot - mse_anal) / mse_anal
    median_rel_diff = np.median(rel_diff)

    # Typically this is < 10% for large B, but < 50% is a safe check for B=50
    assert median_rel_diff < 0.5, (
        f"Bootstrap MSEs diverged too much from Analytical (Median Rel Diff: {median_rel_diff:.2f})"
    )
