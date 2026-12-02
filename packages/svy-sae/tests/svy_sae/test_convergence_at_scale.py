"""Variance-component recovery at a realistic sample size.

The suite's fixtures are small — cornsoybean is 37 rows across 12 areas — and
that is what let a convergence defect ship. Both fits minimise a log-likelihood
summed over observations while BFGS starts from an identity Hessian, so the
first step is the raw gradient and grows with the sample. At 37 rows the line
search copes; at 8,000 it cannot, and the optimizer stopped far from the optimum
with sigma_u driven to zero. A zero area variance silently reduces an EBLUP to a
synthetic regression with no borrowing of strength.

Data is generated here rather than read from disk: the sizes that matter are
larger than anything worth committing, and generating means the true variance
components are known, so recovery can be asserted rather than pinned to whatever
the code happened to produce.
"""

import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel, UnitLevel


def _nested_error_sample(n_areas, per_area, sigma_u, sigma_e, seed=0):
    """A textbook unit-level model: y = 2 + 0.8*x1 - 0.5*x2 + u_area + e."""
    rng = np.random.default_rng(seed)
    rows = []
    for area in range(n_areas):
        u = rng.normal(0.0, sigma_u)
        for _ in range(per_area):
            x1, x2 = rng.normal(), rng.normal()
            y = 2.0 + 0.8 * x1 - 0.5 * x2 + u + rng.normal(0.0, sigma_e)
            rows.append((area, x1, x2, y))
    return pl.DataFrame(rows, schema=["area", "x1", "x2", "y"], orient="row")


@pytest.mark.parametrize(
    "n_areas,per_area", [(60, 133), (300, 25)], ids=["few-large-areas", "many-small-areas"]
)
def test_unit_level_recovers_variance_components(n_areas, per_area):
    """Both area shapes matter: the defect surfaced differently in each.

    Scaling the objective fixed the 60-area case; the 300-area case still stalled
    afterwards, because conditioning between the two variance directions is worse
    there, and needed the optimizer restart as well.
    """
    sigma_u, sigma_e = 0.45, 0.90
    df = _nested_error_sample(n_areas, per_area, sigma_u, sigma_e)

    result = UnitLevel(df).eblup(
        y="y",
        x=["x1", "x2"],
        area="area",
        pop_data=df,
        method="reml",
        mse="analytical",
        intercept=True,
        max_iter=200,
        tol=1e-4,
    )

    assert result.component("area").est ** 0.5 > 0.0, (
        "sigma_u collapsed to zero — the optimizer did not converge, and an EBLUP "
        "with no area variance is just a synthetic regression"
    )
    assert result.component("area").est ** 0.5 == pytest.approx(sigma_u, rel=0.20)
    assert result.component("residual").est ** 0.5 == pytest.approx(sigma_e, rel=0.10)


@pytest.mark.parametrize("n_areas", [43, 500, 2000])
def test_area_level_fits_at_many_areas(n_areas):
    """43 is the milk fixture's size."""
    rng = np.random.default_rng(1)
    sigma_u = 0.4
    x1 = rng.normal(size=n_areas)
    variance = np.abs(rng.normal(size=n_areas)) * 0.2 + 0.05
    y = 2.0 + 0.5 * x1 + rng.normal(0.0, sigma_u, n_areas) + rng.normal(0.0, np.sqrt(variance))
    df = pl.DataFrame(
        {"area": [str(i) for i in range(n_areas)], "x1": x1, "y": y, "variance": variance}
    )

    result = AreaLevel(df).fh(y="y", x=["x1"], area="area", variance="variance", method="reml")

    assert result.component("area").est ** 0.5 == pytest.approx(sigma_u, rel=0.35)
    assert len(result.prediction) == n_areas
