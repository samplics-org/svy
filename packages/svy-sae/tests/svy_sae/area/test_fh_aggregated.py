from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel


@pytest.fixture
def aggregated_df():
    """
    Standard aggregated input: 1 row per area.
    """
    return pl.DataFrame(
        {
            "county_id": [1, 2, 3, 4],
            "mean_income": [50.0, 55.0, 45.0, 60.0],
            "var_income": [2.0, 1.5, 2.5, 1.0],
            "unemployment_rate": [0.05, 0.04, 0.06, 0.03],
        }
    )


@pytest.fixture
def mock_optimizer_result():
    mock_res = MagicMock()
    mock_res.success = True
    # Params: [beta_0, beta_1, log(sigma_u)]
    # Note: The model logic descales these. For a unit test with mocks,
    # we just want to ensure the plumbing works, so exact values depend on the
    # scaling logic inside fh().
    mock_res.params = np.array([0.5, -0.5, 0.0])
    mock_res.hessian_inv = np.identity(2) * 0.01
    mock_res.fun = -100.0
    return mock_res


# --- UNIT TESTS (Mocked) ---


@patch("svy_sae.area._model.fit_fay_herriot_reml", create=True)
def test_fh_works_with_raw_dataframe(mock_opt, aggregated_df, mock_optimizer_result):
    """
    Verify that FH can be initialized and fitted with a simple Polars DataFrame,
    bypassing the 'Sample' object requirement by providing 'variance'.
    """
    mock_opt.return_value = mock_optimizer_result

    # 1. Init with DataFrame
    model = AreaLevel(aggregated_df)

    # 2. Fit using public API
    results = model.fh(
        y="mean_income", x=["unemployment_rate"], variance="var_income", area="county_id"
    )

    # 3. Assertions
    assert model.fitted is not None
    assert results.stats.n_obs == 4
    # Check that we got fixed effects back
    assert len(results.fixed_effects) == 2  # Intercept + unemployment_rate


@patch("svy_sae.area._model.fit_fay_herriot_reml", create=True)
def test_fh_predictions_generated(mock_opt, aggregated_df, mock_optimizer_result):
    """
    Verify that EBLUP predictions are generated and accessible via to_polars().
    """
    mock_opt.return_value = mock_optimizer_result

    model = AreaLevel(aggregated_df)
    results = model.fh(
        y="mean_income", x=["unemployment_rate"], variance="var_income", area="county_id"
    )

    # Retrieve predictions
    preds = results.to_polars("predictions")

    assert preds.height == 4
    assert "pred" in preds.columns
    assert "mse" in preds.columns
    # Ensure they are not null
    assert preds["pred"].null_count() == 0


# --- INTEGRATION TEST (Real Math) ---


def test_fh_works_with_real_kernel(aggregated_df):
    """
    Runs the actual JAX optimization logic (no mocks).
    """
    model = AreaLevel(aggregated_df)

    # 1. Run Fit
    results = model.fh(
        y="mean_income",
        x=["unemployment_rate"],
        variance="var_income",
        area="county_id",
        method="reml",
    )

    # Real math checks

    # 2. Check Fixed Effects
    # Slope should be negative (higher unemployment -> lower income)
    slope = results.fixed_effects[1].est
    assert slope < 0, f"Expected negative slope, got {slope}"

    # 3. Check Random Effect Variance
    # Data is quite noisy, so sigma_u should be estimated > 0
    assert results.component("area").est ** 0.5 > 0
