from pathlib import Path

import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="income", x=["age", "education"], area="county_id")


@pytest.fixture(scope="module")
def frames():
    return (
        pl.read_csv(DATA_DIR / "sae_sample_20251230.csv"),
        pl.read_csv(DATA_DIR / "sae_census_20251230.csv"),
    )


@pytest.mark.parametrize(
    "predictor, kw",
    [("eblup", {}), ("ebp", dict(indicators=Indicator.FGT(line=30000.0), n_mc=10, n_reps=0))],
)
def test_non_convergence_names_the_predictor_that_failed(frames, predictor, kw):
    sample, census = frames
    fit = getattr(UnitLevel(sample), predictor)
    with pytest.raises(ModelError, match="Optimization failed") as err:
        fit(**MODEL, pop_data=census, max_iter=1, **kw)
    message = str(err.value)
    assert f"the {predictor.upper()}" in message
    assert "max_iter" in message
    if predictor == "ebp":
        assert "EBLUP" not in message
