from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import AreaLevel, UnitLevel


DATA_DIR = Path(__file__).parent / "data"
N_MC = 200


@pytest.fixture(scope="module")
def ref():
    return pl.read_csv(DATA_DIR / "intercept_only_reference.csv", null_values="NA")


def _ref(ref, model, method):
    rows = ref.filter((pl.col("model") == model) & (pl.col("method") == method))
    scalars = dict(rows.filter(pl.col("area").is_null()).select("quantity", "value").iter_rows())
    per_area = rows.filter(pl.col("area").is_not_null()).sort("area")
    return scalars, per_area


@pytest.mark.parametrize("method", ["ML", "REML"])
def test_fh_without_covariates_matches_sae(ref, method):
    expected, per_area = _ref(ref, "fh", method)
    res = AreaLevel(pl.read_csv(DATA_DIR / "grapes.csv")).fh(
        y="grapehect",
        x=[],
        area="area_id",
        variance="var",
        method=method.lower(),
        tol=1e-9,
        max_iter=1000,
    )
    preds = res.to_polars("predictions").sort("area")
    # Both sides converge to ~1e-9; 1e-6 leaves room for platform linear algebra.
    rtol = 1e-6
    assert [f.term for f in res.fixed_effects] == ["Intercept"]
    assert res.fixed_effects[0].est == pytest.approx(expected["beta"], rel=rtol)
    assert res.fixed_effects[0].se == pytest.approx(expected["beta_se"], rel=rtol)
    assert res.component("area").est == pytest.approx(expected["sigma_u2"], rel=rtol)
    assert res.stats.log_likelihood == pytest.approx(expected["loglike"], rel=rtol)
    assert res.stats.aic == pytest.approx(expected["aic"], rel=rtol)
    assert res.stats.bic == pytest.approx(expected["bic"], rel=rtol)
    np.testing.assert_allclose(
        preds["pred"], per_area.filter(pl.col("quantity") == "pred")["value"], rtol=rtol
    )
    np.testing.assert_allclose(
        preds["mse"], per_area.filter(pl.col("quantity") == "mse")["value"], rtol=rtol
    )


def test_fh_without_covariates_predicts_out_of_sample_areas_at_the_intercept(ref):
    expected, _ = _ref(ref, "fh", "REML")
    res = AreaLevel(pl.read_csv(DATA_DIR / "grapes.csv")).fh(
        y="grapehect",
        x=[],
        area="area_id",
        variance="var",
        pop_data=pl.DataFrame({"area_id": [1, 2, 9999]}),
        method="reml",
        tol=1e-9,
        max_iter=1000,
    )
    oos = res.to_polars("predictions").filter(pl.col("area") == 9999)
    # Synthetic estimate beta_0, with MSE sigma_u^2 + Var(beta_0).
    assert oos["pred"].item() == pytest.approx(expected["beta"], rel=1e-6)
    expected_mse = expected["sigma_u2"] + expected["beta_se"] ** 2
    assert oos["mse"].item() == pytest.approx(expected_mse, rel=1e-6)


def test_eblup_without_covariates_matches_sae(ref):
    expected, _ = _ref(ref, "eblup", "REML")
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    res = UnitLevel(smp).eblup(
        y="CornHec",
        x=[],
        area="County",
        pop_data=pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv"),
        pop_size="PopnSegments",
        method="reml",
        tol=1e-9,
        max_iter=1000,
    )
    rtol = 1e-5  # nlme's REML optimum is good to about 1e-6 relative
    assert [f.term for f in res.fixed_effects] == ["Intercept"]
    assert res.fixed_effects[0].est == pytest.approx(expected["beta"], rel=rtol)
    assert res.component("area").est == pytest.approx(expected["sigma_u2"], rel=rtol)
    assert res.component("residual").est == pytest.approx(expected["sigma_e2"], rel=rtol)

    # sae's eblup keeps the sampled units; ours is beta + gamma_a (ybar_a - beta).
    beta, s2u, s2e = expected["beta"], expected["sigma_u2"], expected["sigma_e2"]
    areas = (
        smp.group_by("County")
        .agg(n=pl.len(), ybar=pl.col("CornHec").mean())
        .sort("County")
        .with_columns(gamma=s2u / (s2u + s2e / pl.col("n")))
    )
    preds = res.to_polars("predictions").sort("area")
    np.testing.assert_allclose(
        preds["pred"], beta + areas["gamma"] * (areas["ybar"] - beta), rtol=rtol
    )


def test_eblup_with_no_covariates_and_no_intercept_is_refused():
    smp = pl.DataFrame({"area": [1, 1, 2, 2], "y": [1.0, 2.0, 3.0, 4.0]})
    pop = pl.DataFrame({"area": [1, 2]})
    with pytest.raises(UsageError, match="No fixed effects") as exc:
        UnitLevel(smp).eblup(y="y", x=[], area="area", pop_data=pop, intercept=False)
    assert "intercept=True" in str(exc.value)


def test_ebp_without_covariates_matches_nlme(ref, sample_df, census_df):
    expected, _ = _ref(ref, "ebp", "REML")
    res = UnitLevel(sample_df).ebp(
        y="income",
        x=[],
        area="county_id",
        pop_data=census_df,
        threshold=30000.0,
        indicators=["mean"],
        transformation="none",
        n_mc=N_MC,
        n_reps=0,
        rstate=1,
        tol=1e-9,
        max_iter=1000,
    )
    rtol = 1e-5  # nlme's REML optimum is good to about 1e-6 relative
    assert [f.term for f in res.fixed_effects] == ["Intercept"]
    assert res.fixed_effects[0].est == pytest.approx(expected["beta"], rel=rtol)
    assert res.component("area").est == pytest.approx(expected["sigma_u2"], rel=rtol)
    assert res.component("residual").est == pytest.approx(expected["sigma_e2"], rel=rtol)

    # E[area mean] = beta + gamma_a (ybar_a - beta); ours is a Monte Carlo draw around it.
    beta, s2u, s2e = expected["beta"], expected["sigma_u2"], expected["sigma_e2"]
    smp = sample_df.group_by("county_id").agg(n=pl.len(), ybar=pl.col("income").mean())
    areas = (
        census_df.group_by("county_id")
        .agg(N=pl.len())
        .join(smp, on="county_id", how="left")
        .with_columns(gamma=(s2u / (s2u + s2e / pl.col("n"))).fill_null(0.0))
        .with_columns(mean=beta + (pl.col("gamma") * (pl.col("ybar") - beta)).fill_null(0.0))
        .join(res.to_polars("predictions"), left_on="county_id", right_on="area")
    )
    assert areas.height == census_df["county_id"].n_unique()
    for a in areas.iter_rows(named=True):
        var_draw = s2u * (1 - a["gamma"]) + s2e / a["N"]
        assert abs(a["pred"] - a["mean"]) < 5 * np.sqrt(var_draw / N_MC), a["county_id"]
