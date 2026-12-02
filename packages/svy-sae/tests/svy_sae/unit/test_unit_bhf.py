from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import UnitLevel
from svy_sae.kernels.unit.mse import variance_components_cov_bhf


# -------------------------------------------------------------------------
# Fixture: Locate Data Files on Disk
# -------------------------------------------------------------------------
@pytest.fixture
def corn_soybean_paths():
    current_path = Path(__file__).resolve()
    data_dir = current_path.parents[1] / "data"

    if data_dir is None:
        pytest.fail("Could not locate 'data' directory within 3 levels of test file.")

    smp_path = data_dir / "cornsoybean.csv"
    pop_path = data_dir / "cornsoybeanmeans.csv"

    if not smp_path.exists():
        pytest.fail(f"Sample data not found at: {smp_path}")
    if not pop_path.exists():
        pytest.fail(f"Population data not found at: {pop_path}")

    return smp_path, pop_path


# -------------------------------------------------------------------------
# Test 1: REML Accuracy (Benchmarks: R 'sae' package)
# -------------------------------------------------------------------------
def test_eblup_bhf_reml_benchmark(corn_soybean_paths):
    smp_path, pop_path = corn_soybean_paths

    smp_df = pl.read_csv(smp_path)
    pop_df = pl.read_csv(pop_path)

    model = UnitLevel(smp_df)

    # Run EBLUP (REML)
    result = model.eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop_df,
        pop_size="PopnSegments",
        method="reml",
        mse="analytical",
        intercept=True,
        drop_nulls=True,
    )

    # 1. Variances (Exact Match with R sae)
    # R: sigma_e^2 = 297.7128, sigma_u^2 = 63.3149
    assert result.component("residual").est == pytest.approx(297.7128, rel=1e-3)
    assert result.component("area").est == pytest.approx(63.3149, rel=1e-3)

    # 2. Log-Likelihood (Exact Match with R)
    # R: -161.0058
    assert result.stats.log_likelihood == pytest.approx(-161.006, rel=1e-3)

    # 3. Fixed Effects
    # R: Intercept=17.96, CornPix=0.366, SoyBeansPix=-0.030
    coeffs = {fe.term: fe.est for fe in result.fixed_effects}
    assert coeffs["Intercept"] == pytest.approx(17.95, abs=0.1)
    assert coeffs["CornPix"] == pytest.approx(0.366, abs=0.01)

    # 4. Predictions (EBLUP & MSE)
    # County 1 (R: EBLUP=122.58)
    preds = {p.area: p for p in result.prediction}
    assert preds[1].pred == pytest.approx(122.56, abs=0.1)
    # Prasad-Rao reference computed in R; see R_PRASAD_RAO_MSE below.
    assert preds[1].mse == pytest.approx(85.495425, rel=1e-4)


# -------------------------------------------------------------------------
# Test 2: ML Accuracy (Benchmarks: Your Python Output)
# -------------------------------------------------------------------------
def test_eblup_bhf_ml_accuracy(corn_soybean_paths):
    smp_path, pop_path = corn_soybean_paths
    smp_df = pl.read_csv(smp_path)
    pop_df = pl.read_csv(pop_path)

    model = UnitLevel(smp_df)

    # Run ML
    result = model.eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop_df,
        pop_size="PopnSegments",
        method="ml",
        mse="analytical",
        intercept=True,
        drop_nulls=True,
    )

    assert result.stats.method == "ML"

    # Benchmarks from Python Output
    # -159.198 = -156.4413 - p*log(2*pi)/2: the ML deviance constant is now
    # n*log(2*pi) rather than REML's (n-p)*log(2*pi), which the old baseline
    # mistakenly used for both methods.
    assert result.stats.log_likelihood == pytest.approx(-159.198, rel=1e-3)

    # Sigma_e^2: 280.2312
    assert result.component("residual").est == pytest.approx(280.2312, rel=1e-3)

    # Sigma_u^2: 47.7956
    assert result.component("area").est == pytest.approx(47.7956, rel=1e-3)


# -------------------------------------------------------------------------
# Test 3: Bootstrap MSE (Pipeline Check)
# -------------------------------------------------------------------------
def test_eblup_bhf_bootstrap_pipeline(corn_soybean_paths):
    smp_path, pop_path = corn_soybean_paths
    smp_df = pl.read_csv(smp_path)
    pop_df = pl.read_csv(pop_path)

    model = UnitLevel(smp_df)

    # Run with small reps to ensure pipeline integrity
    result_boot = model.eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop_df,
        method="reml",
        mse="bootstrap",
        drop_nulls=True,
        n_reps=10,
        rstate=42,
    )

    assert result_boot.model_type == "BHF (EBLUP) - MSE: Bootstrap"

    for p in result_boot.prediction:
        assert p.mse > 0
        assert p.cv > 0


# -------------------------------------------------------------------------
# Test 4: Data Validation (Null Dropping via Temp File)
# -------------------------------------------------------------------------
def test_eblup_null_dropping(tmp_path):
    """
    Writes dirty data to disk and verifies drop_nulls=True works.
    """
    # Create data with nulls
    df = pl.DataFrame(
        {
            "area": [1, 2, 3, 1],
            "y": [10.0, 12.0, None, 14.0],  # One null in Y (should drop row 3)
            "x": [1.0, 2.0, 3.0, 4.0],
            "unused": [None, 1, 1, 1],  # Null in unused (should NOT drop row 1)
        }
    )

    pop_df = pl.DataFrame({"area": [1, 2, 3], "x": [1.5, 2.5, 3.5], "N": [10, 10, 10]})

    # Write to temp files
    smp_path = tmp_path / "test_nulls.csv"
    pop_path = tmp_path / "test_pop.csv"
    df.write_csv(smp_path)
    pop_df.write_csv(pop_path)

    # Load from disk
    df_loaded = pl.read_csv(smp_path)
    pop_loaded = pl.read_csv(pop_path)

    model = UnitLevel(df_loaded)

    # 1. Run with drop_nulls=True
    # Original N=4. Row 3 dropped. Row 1 kept. Result N=3.
    res = model.eblup(y="y", x="x", area="area", pop_data=pop_loaded, drop_nulls=True)
    assert res.stats.n_obs == 3

    # 2. Run with drop_nulls=False -> Should raise error or crash optimizer
    with pytest.raises(Exception):
        model.eblup(y="y", x="x", area="area", pop_data=pop_loaded, drop_nulls=False)


# -------------------------------------------------------------------------
# Outcome scale: estimates must be equivariant (references: R nlme::lme REML)
# -------------------------------------------------------------------------
R_FIXED_EFFECTS = {
    "Intercept": (17.96397865613, 30.97450429440),
    "CornPix": (0.36633523257, 0.06495868425),
    "SoyBeansPix": (-0.03036379638, 0.06757615759),
}

# Prasad-Rao g1 + g2 + 2*g3 with g3 from the inverse Fisher information, computed in R
# from dense V, (X'V^-1X)^-1 and 0.5*tr(V^-1 dV V^-1 dV) at the nlme REML estimates.
R_PRASAD_RAO_MSE = [
    85.495425, 85.64897996, 85.00473519, 83.23601283, 72.01701892, 73.3569719,
    72.00754103, 73.58004001, 65.29905955, 58.42626003, 57.51824625, 53.87676297,
]  # fmt: skip


def _corn_eblup(corn_soybean_paths, scale):
    smp_path, pop_path = corn_soybean_paths
    smp_df = pl.read_csv(smp_path).with_columns(pl.col("CornHec") * scale)
    return UnitLevel(smp_df).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pl.read_csv(pop_path),
        pop_size="PopnSegments",
        method="reml",
        mse="analytical",
        intercept=True,
        drop_nulls=True,
    )


# rel=1e-4: both sides stop at their optimizer tolerance, which moves the variance
# components (and everything downstream) around 1e-6 relative.
@pytest.mark.parametrize("scale", [1.0, 1e3, 1e5])
def test_fixed_effects_match_r_at_any_outcome_scale(corn_soybean_paths, scale):
    result = _corn_eblup(corn_soybean_paths, scale)

    for fe in result.fixed_effects:
        est, se = R_FIXED_EFFECTS[fe.term]
        assert fe.est / scale == pytest.approx(est, rel=1e-4)
        assert fe.se / scale == pytest.approx(se, rel=1e-4)


@pytest.mark.parametrize("scale", [1.0, 1e3])
def test_analytical_mse_matches_prasad_rao_reference(corn_soybean_paths, scale):
    result = _corn_eblup(corn_soybean_paths, scale)

    mse = [p.mse / scale**2 for p in sorted(result.prediction, key=lambda p: p.area)]
    assert mse == pytest.approx(R_PRASAD_RAO_MSE, rel=1e-4)


def _dense_fisher_inverse(sigma_u2, sigma_e2, n_i):
    z = np.repeat(np.arange(len(n_i)), n_i)
    dv_u = (z[:, None] == z[None, :]).astype(float)
    dv_e = np.eye(len(z))
    v_inv = np.linalg.inv(sigma_e2 * dv_e + sigma_u2 * dv_u)
    derivs = (dv_e, dv_u)
    info = [[0.5 * np.trace(v_inv @ a @ v_inv @ b) for b in derivs] for a in derivs]
    return np.linalg.inv(info)


@pytest.mark.parametrize(
    "n_i",
    [[1, 2, 5], [3, 3, 3, 3], [1, 1, 1, 10], [40], [2, 7, 1, 4, 12, 1, 3]],
)
@pytest.mark.parametrize("sigma_u2, sigma_e2", [(63.3, 297.7), (1e-3, 5.0), (40.0, 0.5)])
def test_variance_components_cov_matches_dense_fisher_information(n_i, sigma_u2, sigma_e2):
    got = variance_components_cov_bhf(sigma_u2, sigma_e2, np.array(n_i))

    expected = _dense_fisher_inverse(sigma_u2, sigma_e2, np.array(n_i))
    # The dense reference is good to ~cond(V) * cond(info) * eps; worst case here
    # ([40], 40.0, 0.5) is 3.2e3 * 2.5e5 * 2.2e-16 ~ 2e-7.
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got), np.asarray(got).T)


@pytest.mark.parametrize(
    "x, intercept",
    [(["x"], True), (["x", "x2"], False)],
    ids=["constant-duplicates-intercept", "proportional-columns"],
)
def test_eblup_rejects_collinear_covariates(x, intercept):
    smp = pl.DataFrame(
        {
            "area": [1, 1, 2, 2, 3, 3],
            "y": [10.0, 12.0, 9.0, 14.0, 11.0, 13.0],
            "x": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] if intercept else [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x2": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    pop = pl.DataFrame({"area": [1, 2, 3], "x": [1.0, 1.0, 1.0], "x2": [2.0, 2.0, 2.0]})

    with pytest.raises(ModelError, match="Collinear covariates"):
        UnitLevel(smp).eblup(y="y", x=x, area="area", pop_data=pop, intercept=intercept)
