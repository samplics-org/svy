from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize, minimize_scalar

from svy_sae import AreaLevel, UnitLevel


DATA_DIR = Path(__file__).parent / "data"


def _restricted_nll(V, X, y):
    Vi = np.linalg.inv(V)
    A = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(A, X.T @ Vi @ y)
    return 0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ Vi @ r)


@pytest.fixture(scope="module")
def milk():
    return pl.read_csv(DATA_DIR / "milk.csv").with_columns(variance=pl.col("SD") ** 2)


@pytest.fixture(scope="module")
def milk_reml(milk):
    X = np.column_stack([np.ones(milk.height), milk["MajorArea"].to_numpy()])
    y, D = milk["yi"].to_numpy(), milk["variance"].to_numpy()
    fit = minimize_scalar(
        lambda s2: _restricted_nll(np.diag(s2 + D), X, y),
        bounds=(1e-8, 1.0),
        method="bounded",
        options={"xatol": 1e-14},
    )
    return fit.x


@pytest.fixture(scope="module")
def corn():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv").drop_nulls(
        ["CornHec", "CornPix", "SoyBeansPix"]
    )
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    return smp, pop


@pytest.fixture(scope="module")
def corn_reml(corn):
    smp, _ = corn
    X = np.column_stack([np.ones(smp.height), smp["CornPix"], smp["SoyBeansPix"]])
    y = smp["CornHec"].to_numpy()
    same_area = (smp["County"].to_numpy()[:, None] == smp["County"].to_numpy()[None, :]) * 1.0

    def nll(log_s2):
        s2_u, s2_e = np.exp(log_s2)
        return _restricted_nll(s2_u * same_area + s2_e * np.eye(smp.height), X, y)

    fit = minimize(
        nll,
        np.log([50.0, 300.0]),
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 5000},
    )
    return np.exp(fit.x)


def test_fh_tol_tightens_the_fit(milk, milk_reml):
    def fit(tol):
        res = AreaLevel(milk).fh(
            y="yi", x="MajorArea", area="SmallArea", variance="variance", tol=tol, max_iter=1000
        )
        return res.component("area").est

    # The default gradient tolerance leaves sigma_u^2 good to about 1e-5; 1e-10 reaches the optimum.
    assert fit(1e-10) == pytest.approx(milk_reml, rel=1e-7)


def test_unit_tol_tightens_the_fit(corn, corn_reml):
    smp, pop = corn
    res = UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        tol=1e-8,
        max_iter=1000,
    )
    got = [res.component("area").est, res.component("residual").est]
    # Within ~3e-7 of the optimum the objective (~130) changes by less than its rounding, so 1e-6
    # is as close as any optimizer gets; the default tolerance stops about 7e-6 away.
    np.testing.assert_allclose(got, corn_reml, rtol=1e-6)
