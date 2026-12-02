import warnings

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning
from svy_sae import SAR, AreaLevel, PairsProx


M = 20
RING = pl.DataFrame({"from": np.arange(1, M + 1), "to": np.roll(np.arange(1, M + 1), -1)})
RANDOM = {"fh": {}, "sar": dict(random=SAR(PairsProx(neighbors=RING, area="from", neighbor="to")))}


def _fit(seed, model, **controls):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=M)
    D = rng.uniform(0.5, 2.0, M)
    y = 1 + x + rng.normal(size=M) * 0.3 + rng.normal(size=M) * np.sqrt(D)
    df = pl.DataFrame({"area": np.arange(1, M + 1), "y": y, "x": x, "D": D})
    return AreaLevel(df).fh(
        y="y",
        x="x",
        area="area",
        variance="D",
        mse="bootstrap",
        n_reps=100,
        rstate=1,
        **RANDOM[model],
        **controls,
    )


# A max_iter the point fit meets but some refits, on other draws, do not.
@pytest.mark.parametrize("model, max_iter", [("fh", 2), ("sar", 4)])
def test_unconverged_refits_warn_with_their_count_at_the_caller(model, max_iter):
    with pytest.warns(
        ModelWarning, match=r"[1-9]\d* of 100 bootstrap refits did not converge"
    ) as rec:
        _fit(0, model, max_iter=max_iter)
    assert any(w.filename == __file__ for w in rec if "refits" in str(w.message))


@pytest.mark.parametrize("model", ["fh", "sar"])
def test_converged_refits_do_not_warn(model):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _fit(0, model)
    assert not [w for w in rec if "bootstrap refits" in str(w.message)]
