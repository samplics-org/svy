"""Unit-level stepwise covariate selection for nested-error LMMs (EBLUP and EBP)."""

import msgspec
import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy.optimize import minimize

import svy

from svy.errors import ModelError, UsageError
from svy_sae import Candidate, Indicator, SAEResults, Stepwise, UnitLevel, compare


def _dense_lmm_ml(X: np.ndarray, y: np.ndarray, area_idx: np.ndarray, n_areas: int):
    """Independent ML fit of the nested-error LMM via block-diagonal multivariate normal."""
    n = len(y)
    groups = [np.flatnonzero(area_idx == a) for a in range(n_areas)]

    def neg_2_ll(q):
        se2, su2 = np.exp(2 * q[0]), np.exp(2 * q[1])
        logdet = 0.0
        XtVinvX = np.zeros((X.shape[1], X.shape[1]))
        XtVinvy = np.zeros(X.shape[1])
        yVinvy = 0.0
        for g in groups:
            ng = len(g)
            Vg = se2 * np.eye(ng) + su2 * np.ones((ng, ng))
            logdet += np.linalg.slogdet(Vg)[1]
            Vi = np.linalg.inv(Vg)
            Xg, yg = X[g], y[g]
            XtVinvX += Xg.T @ Vi @ Xg
            XtVinvy += Xg.T @ Vi @ yg
            yVinvy += yg @ Vi @ yg
        beta = np.linalg.solve(XtVinvX, XtVinvy)
        rss = yVinvy - beta @ XtVinvy
        return float(n * np.log(2 * np.pi) + logdet + rss)

    starts = [(a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)]
    best = min(
        (
            minimize(neg_2_ll, x0, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12))
            for x0 in starts
        ),
        key=lambda r: r.fun,
    )
    se2, su2 = float(np.exp(2 * best.x[0])), float(np.exp(2 * best.x[1]))
    ll = -0.5 * float(best.fun)
    k = X.shape[1] + 2
    return dict(
        loglik=ll,
        aic=float(best.fun + 2 * k),
        bic=float(best.fun + k * np.log(n)),
        kic=float(best.fun + 3 * k),
        sigma_e2=se2,
        sigma_u2=su2,
    )


@pytest.fixture(scope="module")
def unit_data():
    rng = np.random.default_rng(2026)
    n_areas = 20
    pop_per_area = 40
    smp_per_area = 10
    areas_pop = np.repeat([f"A{i:02d}" for i in range(n_areas)], pop_per_area)
    n_pop = len(areas_pop)

    x1 = rng.normal(size=n_pop)
    x2 = rng.normal(size=n_pop)
    x_collinear = x1 + rng.normal(scale=0.05, size=n_pop)
    z1 = rng.normal(size=n_pop)
    z2 = rng.normal(size=n_pop)
    grp = rng.choice(["low", "mid", "high"], size=n_pop)

    u = rng.normal(0.0, 0.7, size=n_areas)[np.repeat(np.arange(n_areas), pop_per_area)]
    e = rng.normal(0.0, 0.8, size=n_pop)
    grp_eff = np.where(grp == "high", 1.2, np.where(grp == "mid", 0.5, 0.0))
    y_lin = 5.0 + 1.5 * x1 - 0.9 * x2 + grp_eff + u + e
    y_pos = np.exp(3.0 + 0.4 * x1 - 0.25 * x2 + 0.3 * (grp == "high") + 0.25 * u + 0.3 * e)

    full = pl.DataFrame(
        {
            "area": areas_pop,
            "y": y_lin,
            "y_pos": y_pos,
            "x1": x1,
            "x2": x2,
            "x_collinear": x_collinear,
            "z1": z1,
            "z2": z2,
            "grp": grp,
        }
    )
    smp_idx = np.concatenate([a * pop_per_area + np.arange(smp_per_area) for a in range(n_areas)])
    smp = full[smp_idx]
    pop = full.drop("y", "y_pos")
    return smp, pop


def test_ml_stats_match_independent_dense_likelihood(unit_data):
    smp, _ = unit_data
    candidates = ["x1", "x2", "z1", "z2"]
    sw = UnitLevel(smp).stepwise(
        y="y",
        x=candidates,
        area="area",
        criterion="bic",
        direction="forward",
        tol=1e-10,
        max_iter=500,
    )
    assert isinstance(sw, Stepwise)
    assert sw.n_obs == smp.height
    assert sw.n_areas == smp["area"].n_unique()
    assert "x1" in sw.terms and "x2" in sw.terms
    assert sw.best() == sw.path[-1]

    y = smp["y"].to_numpy()
    area_vec = smp["area"].to_numpy()
    uniq = np.unique(area_vec)
    aidx = np.searchsorted(uniq, area_vec)

    def ref_for(terms):
        cols = [np.ones(len(y)), *(smp[c].to_numpy() for c in terms)]
        return _dense_lmm_ml(np.column_stack(cols), y, aidx, len(uniq))

    # Independent forward BIC search using the dense MVN likelihood picks the exact same terms.
    cur: list[str] = []
    cur_bic = ref_for(cur)["bic"]
    while True:
        moves = [(ref_for(cur + [t])["bic"], t) for t in candidates if t not in cur]
        if not moves:
            break
        best_bic, best_t = min(moves, key=lambda pair: pair[0])
        if best_bic >= cur_bic:
            break
        cur, cur_bic = cur + [best_t], best_bic
    assert set(sw.terms) == set(cur)

    # Verify both intercept-only ("m0") and the selected model against dense MVN ML.
    for cand in (sw["m0"], sw.best()):
        ref = ref_for(cand.terms)
        assert cand.log_likelihood == pytest.approx(ref["loglik"], rel=1e-7)
        assert cand.aic == pytest.approx(ref["aic"], rel=1e-7)
        assert cand.bic == pytest.approx(ref["bic"], rel=1e-7)
        assert cand.kic == pytest.approx(ref["kic"], rel=1e-7)
        assert cand.sigma_u2 == pytest.approx(ref["sigma_u2"], rel=1e-4)
        assert cand.sigma_e2 == pytest.approx(ref["sigma_e2"], rel=1e-4)


@pytest.mark.parametrize("direction", ["forward", "backward", "both"])
@pytest.mark.parametrize("criterion", ["aic", "bic", "kic"])
def test_directions_and_criteria_match_eblup_ml(unit_data, direction, criterion):
    smp, pop = unit_data
    sw = UnitLevel(smp).stepwise(
        y="y",
        x=["x1", "x2", "z1", "z2"],
        area="area",
        direction=direction,
        criterion=criterion,
        tol=1e-8,
        max_iter=500,
    )
    assert "x1" in sw.terms and "x2" in sw.terms
    ml_fit = sw.eblup(pop_data=pop, method="ml", tol=1e-8, max_iter=500)
    assert sw.value == pytest.approx(getattr(ml_fit.stats, criterion), rel=1e-7)
    assert sw.best().log_likelihood == pytest.approx(ml_fit.stats.log_likelihood, rel=1e-7)
    assert sw.best().sigma_u2 == pytest.approx(ml_fit.component("area").est, rel=1e-5)
    assert sw.best().sigma_e2 == pytest.approx(ml_fit.component("residual").est, rel=1e-5)


def test_candidates_storage_memoization_polars_and_rendering(unit_data):
    smp, _ = unit_data
    sw = UnitLevel(smp).stepwise(
        y="y", x=["x1", "x2", "z1", "z2"], area="area", direction="both", start=[]
    )
    assert sw.ids == [f"m{i}" for i in range(len(sw))]
    assert sw["m0"].step == 0 and sw["m0"].change == "" and sw["m0"].terms == []
    assert sw["m0"].max_vif is None
    subsets = [frozenset(m.terms) for m in sw.models]
    assert len(subsets) == len(set(subsets))
    assert len(sw) > len(sw.path)

    df = sw.to_polars()
    assert df.schema["terms"] == pl.List(pl.Utf8)
    assert "sigma_e2" in df.columns
    assert "rho" not in df.columns
    assert df.height == len(sw)
    path_df = df.filter(pl.col("step").is_not_null()).sort("step")
    assert path_df["id"].to_list() == [c.id for c in sw.path]
    assert path_df["aic"].is_sorted(descending=True)

    rendered = str(sw)
    assert sw.best().id in rendered
    assert "sigma_e2" in rendered
    assert ".eblup()" in rendered and ".ebp()" in rendered


def test_vif_cap_blocks_collinear_addition(unit_data):
    smp, _ = unit_data
    sw = UnitLevel(smp).stepwise(
        y="y",
        x=["x1", "x_collinear", "x2"],
        area="area",
        direction="forward",
        criterion="aic",
        vif_max=5.0,
    )
    assert not ({"x1", "x_collinear"} <= set(sw.terms))
    assert all(c.max_vif is None or c.max_vif <= 5.0 for c in sw)


def test_categorical_moves_as_one_term(unit_data):
    smp, pop = unit_data
    cat = svy.Cat("grp", ref="low")
    sw = UnitLevel(smp).stepwise(
        y="y", x=["x1", cat, "z1"], area="area", direction="forward", criterion="bic"
    )
    assert sw.terms == ["x1", cat]
    res = sw.eblup(pop_data=pop)
    assert [fe.term for fe in res.fixed_effects] == ["Intercept", "x1", "grp_high", "grp_mid"]


def test_eblup_and_ebp_fitting_overrides_and_compare(unit_data):
    smp, pop = unit_data
    sw = UnitLevel(smp).stepwise(
        y="y",
        x=["x1", "x2", "z1", "z2"],
        area="area",
        pop_data=pop,
        criterion="bic",
        direction="forward",
    )
    res = sw.eblup()
    direct = UnitLevel(smp).eblup(y="y", x=sw.terms, area="area", pop_data=pop, method="reml")
    assert isinstance(res, SAEResults)
    assert res.stats.method == "REML"
    assert_frame_equal(res.to_polars("fixed"), direct.to_polars("fixed"))
    assert_frame_equal(res.to_polars("predictions"), direct.to_polars("predictions"))

    # Plural fitting returns list[SAEResults] and auto-labels in compare().
    top_cands = sw.top(3, criterion="bic")
    fits = sw.eblup(top=3, criterion="bic")
    assert isinstance(fits, list) and len(fits) == 3
    assert compare(*fits)["label"].to_list() == [c.id for c in top_cands]

    by_ids = sw.eblup(models=["m0", sw.best().id])
    assert isinstance(by_ids, list) and len(by_ids) == 2
    assert compare(*by_ids)["label"].to_list() == ["m0", sw.best().id]

    # Single-element plural still returns a list.
    assert isinstance(sw.eblup(top=1), list)

    # Same untransformed Stepwise also chains into ebp().
    ebp_res = sw.ebp(indicators=Indicator.MEAN, n_mc=30, n_reps=0, rng=1)
    assert isinstance(ebp_res, SAEResults)
    assert "EBP (none)" in ebp_res.model_type


@pytest.mark.parametrize(
    "transform_kw",
    [
        dict(transformation="log"),
        dict(transformation="boxcox", boxcox_param=0.5),
        dict(transformation="boxcox", boxcox_param=0.25, transform_shift=1.0),
    ],
)
def test_transformed_stepwise_matches_ebp_ml(unit_data, transform_kw):
    smp, pop = unit_data
    sw = UnitLevel(smp).stepwise(
        y="y_pos",
        x=["x1", "x2", "z1", "z2"],
        area="area",
        criterion="bic",
        direction="forward",
        tol=1e-8,
        max_iter=500,
        **transform_kw,
    )
    assert "x1" in sw.terms and "x2" in sw.terms
    ebp_ml = sw.ebp(
        pop_data=pop,
        indicators=Indicator.MEAN,
        method="ml",
        n_mc=20,
        n_reps=0,
        rng=1,
        tol=1e-8,
        max_iter=500,
    )
    assert sw.best().log_likelihood == pytest.approx(ebp_ml.stats.log_likelihood, rel=1e-7)
    assert sw.best().bic == pytest.approx(ebp_ml.stats.bic, rel=1e-7)
    assert sw.best().sigma_u2 == pytest.approx(ebp_ml.component("area").est, rel=1e-5)
    assert sw.best().sigma_e2 == pytest.approx(ebp_ml.component("residual").est, rel=1e-5)
    # Every candidate's BIC in sw matches an independent ebp(..., method="ml") fit.
    for cand in (sw["m0"], sw.best()):
        ref = UnitLevel(smp).ebp(
            y="y_pos",
            x=cand.terms,
            area="area",
            pop_data=pop,
            indicators=Indicator.MEAN,
            method="ml",
            n_mc=10,
            n_reps=0,
            rng=1,
            tol=1e-8,
            max_iter=500,
            **transform_kw,
        )
        assert cand.bic == pytest.approx(ref.stats.bic, rel=1e-7)

    # eblup() is refused on a transformed stepwise result.
    with pytest.raises(UsageError, match="eblup\\(\\) does not take a transformation"):
        sw.eblup(pop_data=pop)


def test_drop_nulls_and_error_paths(unit_data):
    smp, pop = unit_data
    smp_null = smp.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("z1")).alias("z1")
    )
    with pytest.raises(ModelError, match="Nulls in the candidate covariates"):
        UnitLevel(smp_null).stepwise(y="y", x=["x1", "z1"], area="area")
    sw_clean = UnitLevel(smp_null).stepwise(y="y", x=["x1", "z1"], area="area", drop_nulls=True)
    assert sw_clean.n_obs == smp.height - 1

    # Missing pop_data / indicators on sw.eblup() / sw.ebp(), wrong estimator sw.fh(), blocked args.
    with pytest.raises(UsageError, match="pop_data is required"):
        sw_clean.eblup()
    with pytest.raises(UsageError, match="pop_data is required"):
        sw_clean.ebp(indicators=Indicator.MEAN)
    with pytest.raises(UsageError, match="indicators is required"):
        sw_clean.ebp(pop_data=pop)
    with pytest.raises(UsageError, match="fh\\(\\) is not available"):
        sw_clean.fh()
    for kw in (dict(y="y_pos"), dict(x=["x1"]), dict(area="area")):
        with pytest.raises(UsageError, match="Argument fixed by stepwise selection"):
            sw_clean.eblup(pop_data=pop, **kw)

    # Box-Cox and transformation validation.
    with pytest.raises(UsageError, match="Box-Cox stepwise needs a fixed boxcox_param"):
        UnitLevel(smp).stepwise(y="y_pos", x=["x1"], area="area", transformation="boxcox")
    with pytest.raises(UsageError, match="boxcox_param requires transformation='boxcox'"):
        UnitLevel(smp).stepwise(
            y="y_pos", x=["x1"], area="area", transformation="log", boxcox_param=0.5
        )
    with pytest.raises(UsageError, match="Unknown transformation"):
        UnitLevel(smp).stepwise(y="y_pos", x=["x1"], area="area", transformation="logit")  # type: ignore[arg-type]

    smp_nonpos = smp.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(-1.0).otherwise(pl.col("y_pos")).alias("y_pos")
    )
    with pytest.raises(ModelError, match="Non-positive outcome"):
        UnitLevel(smp_nonpos).stepwise(y="y_pos", x=["x1"], area="area", transformation="log")

    # Decoded Stepwise cannot fit.
    decoded = msgspec.json.decode(msgspec.json.encode(sw_clean), type=Stepwise)
    assert isinstance(decoded.best(), Candidate)
    with pytest.raises(UsageError, match="Nothing to fit"):
        decoded.eblup(pop_data=pop)
