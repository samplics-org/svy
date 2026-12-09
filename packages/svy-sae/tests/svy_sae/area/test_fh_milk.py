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
    Searches parent directories for the 'data' folder to ensure robustness.
    """
    current_path = Path(__file__).resolve()
    data_path = current_path.parents[1] / "data/milk.csv"

    if data_path is None:
        pytest.skip("Could not find 'data/R/milk.csv'. Skipping integration test.")

    # Load and prep variance
    return svy.io.read_csv(data_path).data.with_columns(variance=pl.col("SD") ** 2)


# --- Integration Test ---


def test_fh_milk_reml_full_reproduction(milk_data):
    """
    Integration Test: Replicates 'examples/area/fh_milk.py' and asserts
    exact numerical results against the known R 'sae' package baseline.
    """

    # 1. Fit Model
    # -------------------------------------------------------------------------
    model = AreaLevel(milk_data)
    results = model.fh(
        y="yi",
        x=svy.Cat("MajorArea", ref=1),
        variance="variance",
        area="SmallArea",
        method="reml",
    )

    # 2. Assert Global Statistics (Likelihood & Variance)
    # -------------------------------------------------------------------------
    stats = results.stats

    # Log-Likelihood (Target: 12.6775)
    assert np.isclose(stats.log_likelihood, 12.6775, atol=1e-4), (
        f"Log-Likelihood mismatch. Got {stats.log_likelihood}"
    )

    sigma_u2 = results.component("area").est

    # Sigma_u (Raw: 0.1362)
    assert np.isclose(sigma_u2**0.5, 0.1362, atol=1e-4), f"Sigma_u mismatch. Got {sigma_u2**0.5}"

    # Sigma_u^2 (Target: 0.0186)
    assert np.isclose(sigma_u2, 0.01855, atol=1e-4), f"Sigma_u^2 mismatch. Got {sigma_u2}"

    # 3. Assert Goodness of Fit (AIC, BIC, KIC)
    # -------------------------------------------------------------------------
    # Target AIC: -15.3549
    assert np.isclose(stats.aic, -15.3549, atol=1e-4), f"AIC mismatch. Got {stats.aic}"

    # Target BIC: -6.5489
    assert np.isclose(stats.bic, -6.5489, atol=1e-4), f"BIC mismatch. Got {stats.bic}"

    # Target KIC: -10.3549
    assert np.isclose(stats.kic, -10.3549, atol=1e-4), f"KIC mismatch. Got {stats.kic}"

    # Mean shrinkage factor, formerly reported as the ICC (Target: 0.5134)
    mean_gamma = results.to_polars("diagnostics")["gamma"].mean()
    assert np.isclose(mean_gamma, 0.5134, atol=1e-4), f"Mean gamma mismatch. Got {mean_gamma}"

    # 4. Assert Fixed Effects (Coefficients & SE)
    # -------------------------------------------------------------------------
    # Expected Values:
    # Intercept:    0.9682 (SE: 0.0694)
    # MajorArea_2:  0.1328 (SE: 0.1030)
    # MajorArea_3:  0.2269 (SE: 0.0923)
    # MajorArea_4: -0.2413 (SE: 0.0816)

    fe_dict = {fe.term: fe for fe in results.fixed_effects}

    # Check Intercept
    assert "Intercept" in fe_dict
    assert np.isclose(fe_dict["Intercept"].est, 0.9682, atol=1e-4)
    assert np.isclose(fe_dict["Intercept"].se, 0.0694, atol=1e-4)

    # Check Categorical Dummies
    assert np.isclose(fe_dict["MajorArea_2"].est, 0.1328, atol=1e-4)
    assert np.isclose(fe_dict["MajorArea_2"].se, 0.1030, atol=1e-4)

    assert np.isclose(fe_dict["MajorArea_3"].est, 0.2269, atol=1e-4)
    assert np.isclose(fe_dict["MajorArea_4"].est, -0.2413, atol=1e-4)

    # 5. Assert Specific Area Predictions
    # -------------------------------------------------------------------------
    preds_df = results.to_polars("predictions")

    # Spot Check: Area 1
    # Expected: Pred=1.0220, MSE=0.0135
    area_1 = preds_df.filter(pl.col("area") == 1)
    assert area_1.height == 1
    assert np.isclose(area_1["pred"][0], 1.02197, atol=1e-4)
    assert np.isclose(area_1["mse"][0], 0.01346, atol=1e-4)

    # Spot Check: Area 4 (Significant Shrinkage)
    # Expected: Pred=0.7608, MSE=0.0085
    area_4 = preds_df.filter(pl.col("area") == 4)
    assert np.isclose(area_4["pred"][0], 0.7608, atol=1e-4)
    assert np.isclose(area_4["mse"][0], 0.0085, atol=1e-4)

    # Spot Check: Area 43 (Last Area)
    # Expected: Pred=0.6811, MSE=0.0099
    area_43 = preds_df.filter(pl.col("area") == 43)
    assert np.isclose(area_43["pred"][0], 0.6811, atol=1e-4)
    assert np.isclose(area_43["mse"][0], 0.0099, atol=1e-4)
