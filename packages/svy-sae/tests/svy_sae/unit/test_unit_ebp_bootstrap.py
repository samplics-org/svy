import numpy as np
import polars as pl
import pytest

from svy_sae import UnitLevel


N_REPS = 400


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n_areas, n, N = 40, 10, 500
    u = rng.normal(0, 0.5, n_areas)
    area = np.repeat(np.arange(n_areas), n)
    x = rng.normal(0, 1, n_areas * n)
    smp = pl.DataFrame({"area": area, "x": x, "y": 1 + 2 * x + u[area] + rng.normal(0, 1, len(x))})
    # Far out in x, so the census areas' predictions lean on the estimated slope.
    census = pl.DataFrame({"area": np.repeat([0, 1], N), "x": rng.normal(3, 1, 2 * N)})
    return smp, census


def _mse(smp, pop, rstate):
    res = UnitLevel(smp).ebp(
        y="y",
        x=["x"],
        area="area",
        pop_data=pop,
        threshold=0.0,
        indicators=["mean"],
        n_mc=20,
        n_reps=N_REPS,
        rstate=rstate,
        transformation="none",
    )
    preds = res.to_polars("predictions").filter(pl.col("area") < 2).sort("area")
    return preds["mse"].to_numpy()


def test_census_eb_mse_refits_on_sample_areas_missing_from_the_census(data):
    smp, census = data
    # Covering every sampled area changes nothing for the census areas' MSE.
    covered = pl.concat([census, smp.filter(pl.col("area") >= 2).select("area", "x")])

    ratio = _mse(smp, census, rstate=1) / _mse(smp, covered, rstate=2)

    # Each B=400 MSE is off by ~sqrt(2/400) = 7%, so a ratio by 10%; two areas average it.
    # Refitting on the census areas alone inflates it about 7x.
    assert ratio.mean() == pytest.approx(1.0, abs=3 * 0.10 / np.sqrt(2))
