from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import AreaLevel, Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
X = ["age", "education"]
# Both sides stop at their optimizer tolerance, which moves the variance components ~1e-5.
RTOL = 1e-4
# Residual checks are on conditional residuals (nlme level 1, as sae); emdi uses marginal ones.
TESTS = {
    "skew_cond": "skewness_residuals",
    "kurt_cond": "kurtosis_residuals",
    "sw_cond": "shapiro_residuals",
    "skew_ran": "skewness_area_effects",
    "kurt_ran": "kurtosis_area_effects",
    "sw_ran": "shapiro_area_effects",
    "r2m": "r2_marginal",
    "r2c": "r2_conditional",
    "icc": "icc",
}


@pytest.fixture(scope="module")
def smp():
    # Sorted by area as in the reference script, so units line up with emdi's order.
    return pl.read_csv(DATA_DIR / "sae_sample_20251230.csv").sort("county_id", maintain_order=True)


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "sae_census_20251230.csv")


@pytest.fixture(scope="module")
def ref():
    return {
        name: pl.read_csv(DATA_DIR / f"unit_diagnostics_{name}.csv", null_values="NA")
        for name in ("stats", "units", "areas")
    }


@pytest.fixture(scope="module")
def fits(smp, pop, ref):
    means = pop.group_by("county_id").agg(pl.col(X).mean(), N=pl.len())
    lam = ref["stats"].filter(pl.col("transformation") == "box.cox")["lambda"][0]
    return {
        # No transformation is the BHF model, which emdi fits with ebp(transformation="no").
        "no": UnitLevel(smp).eblup(
            y="income", x=X, area="county_id", pop_data=means, pop_size="N"
        ),
        "box.cox": UnitLevel(smp).ebp(
            y="income",
            x=X,
            area="county_id",
            pop_data=pop,
            indicators=Indicator.FGT(line=30000.0),
            transformation="boxcox",
            boxcox_param=lam,
            n_mc=5,
            n_reps=0,
            rng=1,
        ),
    }


@pytest.mark.parametrize("transformation", ["no", "box.cox"])
def test_model_checks_match_the_r_reference(fits, ref, transformation):
    expected = ref["stats"].filter(pl.col("transformation") == transformation).row(0, named=True)
    d = fits[transformation].diagnostics
    for col, name in TESTS.items():
        assert d.test(name).statistic == pytest.approx(expected[col], rel=RTOL), name
    assert d.test("shapiro_residuals").p_value == pytest.approx(expected["swp_cond"], rel=RTOL)
    assert d.test("shapiro_area_effects").p_value == pytest.approx(expected["swp_ran"], rel=RTOL)


@pytest.mark.parametrize("transformation", ["no", "box.cox"])
def test_unit_residuals_and_area_effects_match_nlme(fits, ref, transformation):
    res = fits[transformation]
    units = res.to_polars("units").sort("row")
    expected = ref["units"].filter(pl.col("transformation") == transformation).sort("row")
    assert units["row"].to_list() == expected["row"].to_list()
    # Pearson residuals are O(1): an absolute tolerance at the optimizer's precision.
    np.testing.assert_allclose(units["resid_pearson"], expected["resid_pearson"], atol=1e-4)
    np.testing.assert_allclose(units["resid_std"], expected["resid_std"], atol=1e-4)
    for col in ("fitted_marginal", "fitted_conditional"):
        np.testing.assert_allclose(units[col], expected[col], rtol=RTOL)
    areas = res.to_polars("diagnostics").filter(pl.col("in_sample")).sort("area")
    u_ref = ref["areas"].filter(pl.col("transformation") == transformation).sort("county_id")
    np.testing.assert_allclose(areas["u_hat"], u_ref["u_hat"], rtol=RTOL)


def test_boxcox_parameters_are_reported(fits, ref):
    lam = ref["stats"].filter(pl.col("transformation") == "box.cox")["lambda"][0]
    d = fits["box.cox"].diagnostics
    assert d.test("boxcox_lambda").statistic == pytest.approx(lam)
    assert d.test("boxcox_shift").statistic == 0.0
    assert fits["no"].diagnostics.test("boxcox_lambda") is None


@pytest.fixture(scope="module")
def corn():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv").drop_nulls(
        ["CornHec", "CornPix", "SoyBeansPix"]
    )
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    res = UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
    )
    return smp, res


def _gls(X, y, V):
    Vi = np.linalg.inv(V)
    return np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)


def test_cooks_distances_equal_deletion_refits(corn):
    smp, res = corn
    s2u, s2e = res.component("area").est, res.component("residual").est
    area = smp["County"].to_numpy()
    X = np.column_stack([np.ones(smp.height), smp["CornPix"], smp["SoyBeansPix"]])
    y = smp["CornHec"].to_numpy()
    V = s2u * (area[:, None] == area[None, :]) + s2e * np.eye(len(y))
    A = X.T @ np.linalg.inv(V) @ X
    beta = _gls(X, y, V)

    def cooks(drop):
        keep = ~drop
        d = beta - _gls(X[keep], y[keep], V[np.ix_(keep, keep)])
        return d @ A @ d / X.shape[1]

    units = res.to_polars("units").sort("row")
    by_unit = [cooks(np.arange(len(y)) == j) for j in units["row"].to_list()]
    np.testing.assert_allclose(units["cooks_d"], by_unit, rtol=1e-8)
    areas = res.to_polars("diagnostics").filter(pl.col("in_sample")).sort("area")
    by_area = [cooks(area == a) for a in areas["area"].to_list()]
    np.testing.assert_allclose(areas["cooks_d"], by_area, rtol=1e-8)


def _irregular(sizes):
    rng = np.random.default_rng(3)
    index = np.repeat(np.arange(len(sizes)), sizes)
    x1, x2 = rng.normal(size=len(index)), rng.uniform(1, 3, len(index))
    y = 2 + x1 - 0.5 * x2 + rng.normal(0, 0.6, len(sizes))[index] + rng.normal(0, 0.5, len(index))
    # Labels that are not 0..m-1, in shuffled row order.
    frame = pl.DataFrame({"area": index * 10 + 5, "x1": x1, "x2": x2, "y": y})
    return frame.sample(fraction=1.0, shuffle=True, seed=1)


@pytest.mark.parametrize(
    "sizes, intercept",
    [
        pytest.param([1, 1, 7, 30, 2, 1, 12], True, id="singleton areas"),
        pytest.param([5, 9, 6], True, id="three areas"),
        pytest.param([4, 6, 3, 8, 5, 7], False, id="no intercept"),
    ],
)
def test_area_cooks_distances_equal_deletion_refits_on_irregular_samples(sizes, intercept):
    smp = _irregular(sizes)
    res = UnitLevel(smp).eblup(
        y="y", x=["x1", "x2"], area="area", pop_data=smp.drop("y"), intercept=intercept
    )
    s2u, s2e = res.component("area").est, res.component("residual").est
    area, y = smp["area"].to_numpy(), smp["y"].to_numpy()
    X = np.column_stack(([np.ones(smp.height)] if intercept else []) + [smp["x1"], smp["x2"]])
    V = s2u * (area[:, None] == area[None, :]) + s2e * np.eye(len(y))
    A = X.T @ np.linalg.inv(V) @ X
    beta = _gls(X, y, V)

    def cooks(keep):
        d = beta - _gls(X[keep], y[keep], V[np.ix_(keep, keep)])
        return d @ A @ d / X.shape[1]

    areas = res.to_polars("diagnostics").sort("area")
    assert areas["in_sample"].all()
    by_area = [cooks(area != a) for a in areas["area"].to_list()]
    np.testing.assert_allclose(areas["cooks_d"], by_area, rtol=1e-8)


def test_area_cooks_distance_builds_no_unit_by_unit_matrix():
    import tracemalloc

    smp = _irregular([6000, 40, 40, 40, 40, 40])
    tracemalloc.start()
    res = UnitLevel(smp).eblup(y="y", x=["x1", "x2"], area="area", pop_data=smp.drop("y"))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res.to_polars("diagnostics")["cooks_d"].is_not_null().all()
    # One 6,000 x 6,000 float64 matrix is 288 MB.
    assert peak < 100e6


def test_residuals_are_tested_against_the_fitted_values_only(corn):
    # Conditional residuals are orthogonal to X by the GLS equations: r with a covariate is 0.
    smp, res = corn
    s2u, s2e = res.component("area").est, res.component("residual").est
    area = smp["County"].to_numpy()
    X = np.column_stack([np.ones(smp.height), smp["CornPix"], smp["SoyBeansPix"]])
    y = smp["CornHec"].to_numpy()
    V = s2u * (area[:, None] == area[None, :]) + s2e * np.eye(len(y))
    r = y - X @ _gls(X, y, V)
    labels, idx = np.unique(area, return_inverse=True)
    n = np.bincount(idx)
    u = s2u / (s2u + s2e / n) * np.bincount(idx, weights=r) / n
    resid, fitted = r - u[idx], y - r + u[idx]

    tests = [t.name for t in res.diagnostics.tests if t.name.startswith("resid_vs_")]
    assert tests == ["resid_vs_fitted"]
    expected = np.corrcoef(resid, fitted)[0, 1]
    assert res.diagnostics.test("resid_vs_fitted").statistic == pytest.approx(expected, rel=1e-8)


def test_residual_plot_against_a_covariate_has_no_correlation(corn):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    _, res = corn
    assert res.plots.residuals(against="CornPix").get_title() == "Residuals against CornPix"
    assert "(r = " in res.plots.residuals().get_title()


def test_unit_rows_point_back_to_the_callers_data(smp, pop):
    shuffled = smp.sample(fraction=1.0, shuffle=True, seed=5)
    means = pop.group_by("county_id").agg(pl.col(X).mean(), N=pl.len())
    res = UnitLevel(shuffled).eblup(
        y="income", x=X, area="county_id", pop_data=means, pop_size="N"
    )
    units = res.to_polars("units")
    assert sorted(units["row"].to_list()) == list(range(shuffled.height))
    np.testing.assert_array_equal(
        units["y"], shuffled["income"].to_numpy()[units["row"].to_numpy()]
    )
    assert units["area"].dtype == smp["county_id"].dtype


def test_without_an_intercept_every_column_is_a_covariate(corn):
    smp, _ = corn
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    res = UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        intercept=False,
    )
    cols = res.to_polars("units").columns
    assert "x_CornPix" in cols and "x_SoyBeansPix" in cols and "x_Intercept" not in cols


@pytest.mark.parametrize("transformation", ["no", "box.cox"])
def test_unit_vif_is_one_over_one_minus_r2(fits, smp, transformation):
    r = np.corrcoef(smp["age"], smp["education"])[0, 1]
    for name in X:
        got = fits[transformation].diagnostics.test(f"vif_{name}").statistic
        assert got == pytest.approx(1 / (1 - r**2), rel=1e-10)


def test_findings_use_unit_level_rules(fits):
    d = fits["no"].diagnostics
    codes = [f.code for f in d.findings()]
    assert "SAE_NONNORMAL_RESIDUALS" not in codes  # Shapiro p = 0.88 in R
    assert "SAE_SIGMA_U_BOUNDARY" not in codes
    # An ICC of 0.40 is below a threshold of 0.5.
    assert "SAE_SIGMA_U_BOUNDARY" in [f.code for f in d.findings(boundary_tol=0.5)]


def test_units_table_is_unit_level_only():
    milk = pl.read_csv(DATA_DIR / "milk.csv").with_columns(variance=pl.col("SD") ** 2)
    res = AreaLevel(milk).fh(y="yi", x="MajorArea", area="SmallArea", variance="variance")
    with pytest.raises(ValueError, match="unit-level fits only"):
        res.to_polars("units")


def test_unit_plots(fits):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    res = fits["no"]
    ax = res.plots.qq(level="residual")
    assert len(ax.lines[0].get_xdata()) == res.to_polars("units").height
    assert len(res.plots.qq().lines[0].get_xdata()) == 19  # sampled areas
    res.plots.residuals(against="age")
    with pytest.raises(UsageError, match="unit-level"):
        res.plots.shrinkage()
