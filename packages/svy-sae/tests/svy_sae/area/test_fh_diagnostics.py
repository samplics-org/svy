"""Fay-Herriot diagnostics. Reference: tests/svy_sae/data/diagnostics_reference.R (emdi)."""

import warnings

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel, Benchmark
from svy_sae.results import Diagnostics


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")
CASES = {"none": {}, "log": dict(transformation="log", mse="bootstrap", n_reps=20, rstate=1)}


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def fits(smp, pop):
    return {
        k: AreaLevel(smp).fh(pop_data=pop, tol=1e-10, max_iter=1000, **MODEL, **kw)
        for k, kw in CASES.items()
    }


@pytest.fixture(scope="module")
def ref_areas():
    return pl.read_csv(DATA_DIR / "eusilcA_diagnostics_areas.csv")


@pytest.fixture(scope="module")
def ref_tests():
    return pl.read_csv(DATA_DIR / "eusilcA_diagnostics_tests.csv")


def _table(res):
    return res.to_polars("diagnostics").sort("area")


def _stat(res, name, field="statistic"):
    return getattr(res.diagnostics.test(name), field)


@pytest.mark.parametrize("case", list(CASES))
def test_area_columns_match_emdi(fits, ref_areas, case):
    got = _table(fits[case])
    ref = ref_areas.filter(pl.col("case") == case).sort("Domain")
    assert got["area"].to_list() == ref["Domain"].to_list()
    # sigma_u^2: emdi's untransformed fit differs from ours by ~2e-5; on the log fit
    # emdi is exact and our optimizer stops within ~1e-5 of the optimum.
    rtol = 1e-4 if case == "none" else 2e-5
    for col in ("gamma", "u_hat", "resid_std"):
        np.testing.assert_allclose(got[col], ref[col], rtol=rtol, atol=1e-8)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize(
    "ours, field, theirs",
    [
        ("shapiro_residuals", "statistic", "sw_w_resid"),
        ("shapiro_residuals", "p_value", "sw_p_resid"),
        ("skewness_residuals", "statistic", "skew_resid"),
        ("kurtosis_residuals", "statistic", "kurt_resid"),
        ("shapiro_area_effects", "statistic", "sw_w_area"),
        ("shapiro_area_effects", "p_value", "sw_p_area"),
        ("skewness_area_effects", "statistic", "skew_area"),
        ("kurtosis_area_effects", "statistic", "kurt_area"),
        ("adj_r2", "statistic", "adj_r2"),
        ("fh_r2", "statistic", "fh_r2"),
    ],
)
def test_tests_match_emdi(fits, ref_tests, case, ours, field, theirs):
    ref = ref_tests.filter(pl.col("case") == case)[theirs][0]
    np.testing.assert_allclose(_stat(fits[case], ours, field), ref, rtol=1e-3)


def test_brown_and_synthetic_correlation_match_emdi(fits, ref_tests):
    # Untransformed only: on the log scale emdi recovers x'b from the back-transformed
    # estimates, while ours stays on the model scale.
    ref = ref_tests.filter(pl.col("case") == "none")
    res = fits["none"]
    np.testing.assert_allclose(_stat(res, "brown"), ref["brown_w"][0], rtol=1e-3)
    assert _stat(res, "brown", "df") == ref["brown_df"][0]
    np.testing.assert_allclose(_stat(res, "brown", "p_value"), ref["brown_p"][0], rtol=1e-3)
    np.testing.assert_allclose(
        _stat(res, "synthetic_direct_correlation"), ref["syn_dir_cor"][0], rtol=1e-6
    )


def test_cooks_distance_matches_deletion_refits(fits, smp, pop):
    res = fits["none"]
    got = _table(res)
    d = smp.join(pop, on="Domain").sort("Domain")
    X = np.column_stack([np.ones(d.height), d["cash"].to_numpy(), d["self_empl"].to_numpy()])
    y, D = d["Mean"].to_numpy(), d["Var_Mean"].to_numpy()
    s2 = res.component("area").est

    def gls(keep):
        Vi = 1 / (s2 + D[keep])
        A = (X[keep].T * Vi) @ X[keep]
        return np.linalg.solve(A, (X[keep].T * Vi) @ y[keep]), A

    beta, A = gls(np.ones(d.height, dtype=bool))
    expected = []
    for i in range(d.height):
        keep = np.arange(d.height) != i
        diff = beta - gls(keep)[0]
        expected.append(diff @ A @ diff / X.shape[1])
    np.testing.assert_allclose(got["cooks_d"], expected, rtol=1e-8)


def test_identities_hold_in_the_table(fits):
    t = _table(fits["none"])
    ins = t.filter(pl.col("in_sample"))
    np.testing.assert_allclose(
        ins["pred"],
        ins["gamma"] * ins["direct"] + (1 - ins["gamma"]) * ins["synthetic"],
        rtol=1e-10,
    )
    np.testing.assert_allclose(ins["direct_cv"], ins["direct_var"].sqrt() / ins["direct"])
    np.testing.assert_allclose(ins["cv"], ins["mse"].sqrt() / ins["pred"])
    assert ins["u_std"].mean() == pytest.approx(0, abs=1e-12)
    assert ins["u_std"].std() == pytest.approx(1, rel=1e-12)


def test_out_of_sample_rows(smp, pop):
    res = AreaLevel(smp.filter(pl.col("Domain") != "Baden")).fh(pop_data=pop, **MODEL)
    row = _table(res).filter(pl.col("area") == "Baden")
    assert not row["in_sample"][0]
    assert row["gamma"][0] == 0
    assert row["pred"][0] == pytest.approx(row["synthetic"][0], rel=1e-12)
    for col in ("direct", "direct_var", "u_hat", "resid_std", "cooks_d"):
        assert row[col][0] is None
    assert row["x_cash"][0] == pop.filter(pl.col("Domain") == "Baden")["cash"][0]


def test_rows_follow_prediction_order(fits):
    res = fits["none"]
    assert res.to_polars("diagnostics")["area"].to_list() == [p.area for p in res.prediction]


def test_transformed_fit_keeps_both_scales(fits):
    t = _table(fits["log"])
    np.testing.assert_allclose(t["direct_t"], np.log(t["direct"].to_numpy()), rtol=1e-12)
    np.testing.assert_allclose(t["direct_var_t"], t["direct_var"] / t["direct"] ** 2, rtol=1e-12)
    assert t["pred"].mean() > 1000  # original scale


def test_untransformed_fit_has_no_model_scale_columns(fits):
    assert "direct_t" not in fits["none"].to_polars("diagnostics").columns


def test_benchmarked_fit_keeps_the_estimate_before(smp, pop):
    sizes = pop.select("Domain", "ratio_n")
    plain = _table(AreaLevel(smp).fh(pop_data=pop, **MODEL))
    target = 1.05 * (plain["pred"] * pop.sort("Domain")["ratio_n"]).sum()
    bm = Benchmark(method="ratio", targets=target, sizes=sizes, area="Domain", size="ratio_n")
    res = AreaLevel(smp).fh(pop_data=pop, benchmark=bm, mse="bootstrap", n_reps=20, **MODEL)
    t = _table(res)
    np.testing.assert_allclose(t["pred_unbenchmarked"], plain["pred"], rtol=1e-10)
    codes = [f.code for f in res.diagnostics.findings(shift_max=0.01)]
    assert "SAE_BENCHMARK_LARGE" in codes
    assert "SAE_BENCHMARK_LARGE" not in [f.code for f in res.diagnostics.findings(shift_max=0.1)]


def test_settings_are_recorded(fits):
    s = fits["log"].diagnostics.settings
    assert (s.method, s.mse, s.n_reps, s.seed, s.transformation, s.backtransform) == (
        "reml",
        "bootstrap",
        20,
        1,
        "log",
        "bc",
    )


@pytest.mark.parametrize("case", list(CASES))
def test_residuals_are_checked_against_the_synthetic_part(fits, case):
    # The EBLUP contains the residual, so correlating with it would flag most fits.
    d = _table(fits[case]).filter("in_sample")
    expected = np.corrcoef(d["resid_std"], d["synthetic"])[0, 1]
    assert _stat(fits[case], "resid_vs_synthetic") == pytest.approx(expected, rel=1e-12)


# --- Findings -------------------------------------------------------------------------


def _codes(res, **kw):
    return {f.code for f in res.diagnostics.findings(**kw)}


def test_default_findings(fits):
    assert _codes(fits["none"]) == {"SAE_INFLUENTIAL_AREAS", "SAE_RESIDUAL_PATTERN"}


def test_thresholds_are_the_callers(fits):
    res = fits["none"]
    # Eisenstadt (Stadt), 10 households, has Cook's D 1.11; nothing else exceeds 0.13.
    influential = [
        f for f in res.diagnostics.findings(cooks_max=1.0) if f.code == "SAE_INFLUENTIAL_AREAS"
    ]
    assert len(influential) == 1 and "Eisenstadt (Stadt)" in influential[0].detail
    assert "SAE_INFLUENTIAL_AREAS" not in _codes(res, cooks_max=2.0)
    # Shapiro p is 0.25 and 0.28 here; Brown p is ~1.
    assert {"SAE_NONNORMAL_RESIDUALS", "SAE_NONNORMAL_AREA_EFFECTS"} <= _codes(res, alpha=0.3)
    assert "SAE_BIAS_VS_DIRECT" in _codes(res, alpha=1.0)
    assert "SAE_HIGH_CV" in _codes(res, cv_max=0.05)
    assert "SAE_HIGH_CV" not in _codes(res, cv_max=0.5)
    assert "SAE_RESIDUAL_PATTERN" not in _codes(res, alpha=0.001)


def test_collinearity_is_flagged_above_vif_max(fits):
    vif = max(_stat(fits["none"], f"vif_{c}") for c in MODEL["x"])
    assert "SAE_COLLINEARITY" not in _codes(fits["none"])  # VIF ~1 here
    found = [f for f in fits["none"].diagnostics.findings(vif_max=vif / 2)]
    collinear = [f for f in found if f.code == "SAE_COLLINEARITY"]
    assert len(collinear) == 1 and "cash" in collinear[0].detail
    assert "SAE_COLLINEARITY" not in _codes(fits["none"], vif_max=vif)


def test_boundary_variance_is_flagged(smp, pop):
    # Direct estimates spread less than their sampling variances allow: sigma_u^2 -> 0.
    d = smp.join(pop, on="Domain")
    rng = np.random.default_rng(3)
    calm = d.with_columns(
        Mean=8000
        + pl.col("cash")
        + 0.1 * pl.col("Var_Mean").sqrt() * rng.standard_normal(d.height)
    )
    res = AreaLevel(calm).fh(**MODEL)
    assert res.component("area").est < 1e-3 * np.median(d["Var_Mean"].to_numpy())
    assert "SAE_SIGMA_U_BOUNDARY" in _codes(res)
    assert "SAE_SIGMA_U_BOUNDARY" not in _codes(AreaLevel(smp).fh(pop_data=pop, **MODEL))


def test_cv_gain_finding_absent_when_model_is_more_precise(fits):
    t = _table(fits["none"]).filter(pl.col("in_sample"))
    assert (t["cv"] < t["direct_cv"]).all()
    assert "SAE_NO_CV_GAIN" not in _codes(fits["none"])


# --- Export and self-containment -------------------------------------------------------


def test_tests_and_findings_export(fits):
    res = fits["none"]
    tests = res.to_polars("tests")
    assert tests.columns == ["name", "applies_to", "statistic", "df", "p_value"]
    assert "brown" in tests["name"].to_list()
    found = res.to_polars("findings")
    assert found.columns == ["code", "level", "title", "detail", "hint"]
    assert set(found["code"]) == _codes(res)


def test_benchmark_export(smp, pop):
    sizes = pop.select("Domain", "ratio_n")
    bm = Benchmark(method="raking", targets=20000.0, sizes=sizes, area="Domain", size="ratio_n")
    res = AreaLevel(smp).fh(pop_data=pop, benchmark=bm, mse="bootstrap", n_reps=20, **MODEL)
    b = res.to_polars("benchmark")
    assert b.columns == ["group", "target", "before", "change"]
    assert b["change"][0] == pytest.approx(20000.0 / b["before"][0] - 1)


def test_benchmark_export_without_a_benchmark_raises(fits):
    with pytest.raises(ValueError, match="not benchmarked"):
        fits["none"].to_polars("benchmark")


def test_unknown_component_lists_the_valid_ones(fits):
    with pytest.raises(ValueError, match="'diagnostics', 'tests', 'findings', 'benchmark'"):
        fits["none"].to_polars("plots")


def test_diagnostics_survive_a_json_round_trip(fits):
    d = fits["none"].diagnostics
    back = msgspec.json.decode(msgspec.json.encode(d), type=Diagnostics)
    assert back.findings() == d.findings()
    assert back.tests == d.tests


def test_print_lists_the_findings(fits):
    text = str(fits["none"])
    assert "Findings:" in text and "influential areas" in text


def test_too_few_areas_for_deletion_leaves_cooks_empty():
    one = pl.DataFrame({"area": [1], "y": [10.0], "v": [1.0], "x": [1.0]})
    res = AreaLevel(one).fh(y="y", x=[], area="area", variance="v")
    assert res.to_polars("diagnostics")["cooks_d"].to_list() == [None]
    assert res.diagnostics.test("shapiro_residuals") is None


def test_an_area_with_leverage_one_has_no_cooks_distance(smp, pop):
    data = smp.with_columns(single=(pl.col("Domain") == "Baden").cast(pl.Float64))
    model = MODEL | dict(x=["cash", "self_empl", "single"])
    res = AreaLevel(data).fh(pop_data=pop, tol=1e-10, max_iter=1000, **model)
    table = res.to_polars("diagnostics")
    assert table.filter(pl.col("area") == "Baden")["cooks_d"].to_list() == [None]
    others = table.filter(pl.col("in_sample") & (pl.col("area") != "Baden"))
    assert others["cooks_d"].null_count() == 0
    influential = [f for f in res.diagnostics.findings() if f.code == "SAE_INFLUENTIAL_AREAS"]
    assert all("Baden" not in f.detail for f in influential)


def test_shapiro_is_left_out_past_5000_areas():
    rng = np.random.default_rng(0)
    m = 5001
    D = rng.uniform(0.5, 2, m)
    x = rng.normal(size=m)
    df = pl.DataFrame(
        {
            "a": np.arange(m),
            "y": 2 * x + rng.normal(0, 1, m) + rng.normal(0, np.sqrt(D)),
            "D": D,
            "x": x,
        }
    )
    res = AreaLevel(df).fh(y="y", x="x", area="a", variance="D")
    assert res.diagnostics.test("shapiro_residuals") is None
    assert res.diagnostics.test("skewness_residuals").statistic is not None


def test_fh_r2_is_finite_when_sampling_variance_dwarfs_the_residuals():
    # exp(2D/MSE) overflows in the direct formula once D is ~400 times the residual MSE.
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    df = pl.DataFrame(
        {"a": np.arange(50), "y": 3 * x + rng.normal(0, 0.01, 50), "D": np.full(50, 1e3), "x": x}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = AreaLevel(df).fh(y="y", x="x", area="a", variance="D")
    assert np.isfinite(res.diagnostics.test("fh_r2").statistic)


def test_r2_of_an_intercept_only_fit_is_exactly_zero():
    # x'b is the mean of y, so both are 0; on this draw 1 - mse/mst leaves rounding noise.
    rng = np.random.default_rng(8)
    df = pl.DataFrame(
        {"a": np.arange(30), "y": rng.normal(0.3, 0.1, 30), "D": rng.uniform(0.001, 0.01, 30)}
    )
    res = AreaLevel(df).fh(y="y", x=[], area="a", variance="D")
    assert res.diagnostics.test("adj_r2").statistic == 0.0
    assert res.diagnostics.test("fh_r2").statistic == 0.0


# --- Collinearity ----------------------------------------------------------------------


def test_vif_of_two_covariates_is_one_over_one_minus_r2(fits, smp, pop):
    d = smp.join(pop, on="Domain")
    r = np.corrcoef(d["cash"], d["self_empl"])[0, 1]
    for name in ("cash", "self_empl"):
        assert _stat(fits["none"], f"vif_{name}") == pytest.approx(1 / (1 - r**2), rel=1e-10)


def test_vif_is_the_diagonal_of_the_inverse_correlation_matrix(smp, pop):
    x = ["cash", "self_empl", "unempl_ben", "rent"]
    res = AreaLevel(smp).fh(pop_data=pop, **(MODEL | dict(x=x)))
    d = smp.join(pop, on="Domain")
    expected = np.diag(np.linalg.inv(np.corrcoef(d.select(x).to_numpy(), rowvar=False)))
    got = [_stat(res, f"vif_{name}") for name in x]
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_vif_of_a_single_covariate_is_one(smp, pop):
    res = AreaLevel(smp).fh(pop_data=pop, **(MODEL | dict(x=["cash"])))
    assert _stat(res, "vif_cash") == pytest.approx(1.0)
