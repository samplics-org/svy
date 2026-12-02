from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import AreaLevel


# --- Fixtures ---


@pytest.fixture
def mock_dataframe():
    """Creates a dummy DataFrame with area-level aggregates."""
    return pl.DataFrame(
        {
            "area_id": ["1", "2", "3", "4", "5"],
            "direct_est": [10.0, 12.0, 15.0, 11.0, 14.0],
            "variance": [1.0, 0.5, 2.0, 1.5, 0.8],
            "poverty_rate": [0.2, 0.3, 0.4, 0.25, 0.35],
        }
    )


@pytest.fixture
def mock_optimizer_result():
    """Returns a mock object mimicking the JAX optimization result."""
    mock_res = MagicMock()
    mock_res.success = True
    # Params: [beta_0, beta_1, log(sigma_u)]
    # Note: These are "Scaled" parameters in the code, but for testing the flow,
    # we just check that these numbers propagate to the result object.
    mock_res.params = np.array([0.5, 1.5, 0.0])  # beta_0, beta_1, log_sigma
    mock_res.hessian_inv = np.identity(2) * 0.1  # 2x2 for Betas (Intercept + Slope)
    mock_res.fun = -50.0  # Log-Likelihood
    return mock_res


# --- Tests ---


def test_fh_initialization(mock_dataframe):
    model = AreaLevel(mock_dataframe)
    assert isinstance(model._data, pl.LazyFrame)
    assert model.fitted is None


def test_fh_rejects_a_sample(mock_dataframe):
    """AreaLevel takes area-level rows; aggregating a survey is svy's job.

    Accepting a Sample is how a survey could be fitted as though every microdata
    row were its own area — 2,933 rows became 2,933 "areas", silently.
    """
    import svy

    with pytest.raises(TypeError, match="one row per area"):
        AreaLevel(svy.Sample(data=mock_dataframe, design=svy.Design()))


@patch("svy_sae.area._model.fit_fay_herriot_reml", create=True)
def test_fh_fit_success(mock_opt, mock_dataframe, mock_optimizer_result):
    """Test that fh() correctly orchestrates data prep, optimization, and result building."""
    mock_opt.return_value = mock_optimizer_result

    model = AreaLevel(mock_dataframe)

    # We run in 'Aggregate Mode' (providing variance) to bypass sample estimation logic
    results = model.fh(
        y="direct_est", x=["poverty_rate"], variance="variance", area="area_id", method="reml"
    )

    # 1. Verify Optimization was called
    assert mock_opt.called

    # 2. Verify Result Object Structure
    assert model.fitted is not None
    assert results.model_type == "Fay-Herriot (MSE: Prasad-Rao)"

    # 3. Verify Parameters were extracted
    # Note: Values will differ from mock_params due to internal scaling,
    # so we just check existence and types here.
    assert len(results.fixed_effects) == 2  # Intercept + poverty_rate
    assert results.fixed_effects[0].term == "Intercept"
    assert results.fixed_effects[1].term == "poverty_rate"

    # 4. Verify Sigma U extraction
    assert results.component("area").est > 0


@patch("svy_sae.area._model.fit_fay_herriot_reml", create=True)
def test_fh_fit_optimization_failure(mock_opt, mock_dataframe):
    """Test that a ModelError is raised if JAX optimization fails."""
    fail_res = MagicMock()
    fail_res.success = False
    fail_res.message = "Convergence failed"
    mock_opt.return_value = fail_res

    model = AreaLevel(mock_dataframe)

    with pytest.raises(ModelError, match="Optimization failed"):
        model.fh(y="direct_est", x=["poverty_rate"], variance="variance", area="area_id")


def test_fh_requires_variance(mock_dataframe):
    """Omitting the sampling variance fails at the call, not inside the fit."""
    model = AreaLevel(mock_dataframe)
    with pytest.raises(TypeError, match="variance"):
        model.fh(y="direct_est", x=["poverty_rate"], area="area_id")


def test_predictions_generated(mock_dataframe, mock_optimizer_result):
    """
    Verifies that fh() generates the predictions list populated with EBLUPs.
    """
    with patch("svy_sae.area._model.fit_fay_herriot_reml", create=True) as mock_opt:
        mock_opt.return_value = mock_optimizer_result

        model = AreaLevel(mock_dataframe)
        results = model.fh(y="direct_est", x=["poverty_rate"], variance="variance", area="area_id")

        preds = results.to_polars("predictions")

        # Check structure
        assert "pred" in preds.columns
        assert "mse" in preds.columns
        assert preds.height == 5  # 5 areas in mock data
        assert preds["mse"].null_count() == 0
