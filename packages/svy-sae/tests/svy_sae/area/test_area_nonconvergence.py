from pathlib import Path

import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import SAR, AreaLevel, PairsProx


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="grapehect", x=["area", "workdays"], area="area_id", variance="var")


@pytest.fixture(scope="module")
def grapes():
    return pl.read_csv(DATA_DIR / "grapes.csv")


@pytest.mark.parametrize("random", ["independent", "sar"])
def test_non_convergence_says_what_to_try(grapes, random):
    pairs = pl.read_csv(DATA_DIR / "grapes_W.csv")
    kw = {"sar": dict(random=SAR(PairsProx(neighbors=pairs, area="from", neighbor="to")))}
    with pytest.raises(ModelError, match="Optimization failed") as err:
        AreaLevel(grapes).fh(**MODEL, max_iter=0, **kw.get(random, {}))
    assert "max_iter" in str(err.value)
