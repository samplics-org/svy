"""Unit-level bootstrap MSE, against R and against its own definition.

This path had no test at all, which is how it shipped with a REML criterion
missing its residual quadratic form. The omission left an objective that depended
only on the variance parameters and the design, never on the resampled y — so
every replicate refit to the same answer and the bootstrap captured none of the
variance-component uncertainty it exists to measure. It still returned
plausible-looking numbers, roughly 7% high against R.

Two tests, because the loose one alone would not have caught it:

- a property test on the batched fitter, which is deterministic and fails hard
  on exactly that defect;
- an end-to-end comparison against R, which is subject to Monte Carlo noise and
  so can only be given a band.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy_sae import UnitLevel
from svy_sae.kernels.unit.bootstrap import fit_lmm_reml_newton


DATA_DIR = Path(__file__).parents[1] / "data"

#: MSE per county from R's sae::pbmseBHF on cornsoybean, as used in
#: examples/unit/eblup_cornsoybean.py.
R_BOOTSTRAP_MSE = {
    1: 79.98240,
    2: 74.29900,
    3: 75.29188,
    4: 69.53676,
    5: 50.80202,
    6: 59.09959,
    7: 46.02328,
    8: 55.13364,
    9: 49.37478,
    10: 41.31504,
    11: 38.72655,
    12: 37.19752,
}


@pytest.fixture(scope="module")
def corn_soybean():
    return (
        pl.read_csv(DATA_DIR / "cornsoybean.csv"),
        pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv"),
    )


def test_bootstrap_objective_depends_on_the_resampled_data():
    """Variance components must respond to y. They once did not.

    The criterion is a REML log-likelihood, so two samples an order of magnitude
    apart in scale cannot possibly share variance components. When the residual
    term was missing they were bit-identical, and both were driven to ~0.0025 —
    the degenerate minimum of a determinant-only objective.
    """
    rng = np.random.default_rng(0)
    n_areas, per_area, p, batch = 6, 5, 3, 4

    X = rng.normal(size=(n_areas * per_area, p))
    Xt_X = jnp.array(X.T @ X)
    sum_X = jnp.array(X.reshape(n_areas, per_area, p).sum(axis=1))
    n_i = jnp.array(np.full(n_areas, float(per_area)))
    init = jnp.array(np.tile([-0.5, -0.5], (batch, 1)))

    def fit(scale):
        y = rng.normal(size=(n_areas * per_area,)) * scale
        return jax.vmap(fit_lmm_reml_newton, in_axes=(0, 0, None, None, 0, 0, None))(
            init,
            jnp.array(np.tile(X.T @ y, (batch, 1))),
            Xt_X,
            sum_X,
            jnp.array(np.tile(y.reshape(n_areas, per_area).sum(axis=1), (batch, 1))),
            jnp.array(np.full(batch, float(y @ y))),
            n_i,
        )

    _, sigma_e_small, sigma_u_small = fit(1.0)
    _, sigma_e_large, sigma_u_large = fit(10.0)

    assert not np.allclose(sigma_e_small, sigma_e_large), (
        "sigma_e is identical across samples an order of magnitude apart — the "
        "criterion is not reading y"
    )
    assert not np.allclose(sigma_u_small, sigma_u_large), "sigma_u is not reading y"

    # And the scale should move roughly with the data, not sit at a fixed point.
    assert float(sigma_e_large[0]) > 3.0 * float(sigma_e_small[0])


def test_bootstrap_mse_matches_r(corn_soybean):
    """End-to-end agreement with R's parametric bootstrap MSE.

    Banded rather than pinned: the estimator is Monte Carlo, and across seeds at
    n_reps=300 the mean ratio spans about [0.99, 1.04]. The upper bound is what
    carries the regression — the missing residual term put this at 1.07.
    """
    sample, population = corn_soybean

    result = UnitLevel(sample).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=population,
        pop_size="PopnSegments",
        method="reml",
        mse="bootstrap",
        n_reps=300,
        intercept=True,
        max_iter=500,
        tol=1e-4,
        rng=42,
    )

    ratios = [p.mse / R_BOOTSTRAP_MSE[p.area] for p in result.prediction]
    assert len(ratios) == len(R_BOOTSTRAP_MSE), "expected one prediction per county"
    assert all(np.isfinite(ratios)), "non-finite MSE"

    mean_ratio = float(np.mean(ratios))
    assert 0.90 < mean_ratio < 1.06, (
        f"mean MSE ratio to R is {mean_ratio:.4f}; outside [0.90, 1.06] suggests the "
        "bootstrap criterion has drifted from R's"
    )
    assert max(ratios) < 1.6, f"worst county ratio {max(ratios):.3f}"


@pytest.fixture(scope="module")
def two_area_census():
    rng = np.random.default_rng(7)
    n_areas, n, N = 40, 10, 500
    u = rng.normal(0, 0.5, n_areas)
    area = np.repeat(np.arange(n_areas), n)
    x = rng.normal(0, 1, n_areas * n)
    smp = pl.DataFrame({"area": area, "x": x, "y": 1 + 2 * x + u[area] + rng.normal(0, 1, len(x))})
    # Far out in x, so the census areas' predictions lean on the estimated slope.
    census = pl.DataFrame({"area": np.repeat([0, 1], N), "x": rng.normal(3, 1, 2 * N)})
    return smp, census


def test_bootstrap_mse_refits_on_sample_areas_missing_from_the_census(two_area_census):
    smp, census = two_area_census
    # Covering every sampled area changes nothing for the census areas' MSE.
    covered = pl.concat([census, smp.filter(pl.col("area") >= 2).select("area", "x")])

    def mse(pop, rng):
        res = UnitLevel(smp).eblup(
            y="y", x=["x"], area="area", pop_data=pop, mse="bootstrap", n_reps=400, rng=rng
        )
        return np.array([p.mse for p in sorted(res.prediction, key=lambda p: p.area)[:2]])

    ratio = mse(census, rng=1) / mse(covered, rng=2)

    # Each B=400 MSE is off by ~sqrt(2/400) = 7%, so a ratio by 10%; two areas average it.
    assert ratio.mean() == pytest.approx(1.0, abs=3 * 0.10 / np.sqrt(2))
