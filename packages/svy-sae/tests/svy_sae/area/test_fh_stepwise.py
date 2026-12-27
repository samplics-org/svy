"""Stepwise covariate selection. Reference: tests/svy_sae/data/stepwise_reference.R."""

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy.optimize import minimize

from svy.errors import UsageError
from svy_sae import (
    AR1,
    SAR,
    ArcsinTransform,
    AreaLevel,
    Candidate,
    Independent,
    PairsProx,
    SAEResults,
    Stepwise,
    compare,
)


DATA_DIR = Path(__file__).parents[1] / "data"
CANDIDATES = [
    "eqsize", "cash", "self_empl", "unempl_ben", "age_ben", "surv_ben", "sick_ben",
    "dis_ben", "rent", "fam_allow", "house_allow", "cap_inv", "tax_adj",
]  # fmt: skip
MODELS = {
    "Mean": dict(y="Mean", variance="Var_Mean"),
    "MTMED": dict(y="MTMED", variance="Var_MTMED"),
    "Cash": dict(y="Cash", variance="Var_Cash"),
    "MTMED_arcsin": dict(
        y="MTMED", variance="Var_MTMED", transformation=ArcsinTransform(eff_size="n")
    ),
}
# As the reference: backward from all candidates, forward and both from none.
START = {"backward": None, "forward": [], "both": []}
REFERENCE = pl.read_csv(DATA_DIR / "stepwise_reference.csv")
VIF_REFERENCE = pl.read_csv(DATA_DIR / "stepwise_vif_reference.csv")


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


def _select(smp, pop, model, **kw):
    return AreaLevel(smp).stepwise(
        **MODELS[model], x=CANDIDATES, area="Domain", pop_data=pop, **kw
    )


@pytest.mark.parametrize(
    "ref",
    list(REFERENCE.iter_rows(named=True)),
    ids=lambda r: "-".join([r["model"], r["criterion"], r["direction"]]),
)
def test_matches_an_exact_ml_search(smp, pop, ref):
    got = _select(
        smp,
        pop,
        ref["model"],
        criterion=ref["criterion"],
        direction=ref["direction"],
        start=START[ref["direction"]],
        tol=1e-10,
        max_iter=1000,
    )
    assert sorted(got.terms) == ref["terms"].split(",")
    # The reference maximises each likelihood to 1e-14 in sigma_u^2.
    assert getattr(got.path[0], got.criterion) == pytest.approx(ref["start"], rel=1e-8)
    assert got.value == pytest.approx(ref["final"], rel=1e-8)


@pytest.mark.parametrize(
    "ref",
    list(VIF_REFERENCE.iter_rows(named=True)),
    ids=lambda r: f"{r['model']}-{r['direction']}-vif{r['vif_max']:g}",
)
def test_vif_cap_matches_an_exact_ml_search(smp, pop, ref):
    got = _select(
        smp,
        pop,
        ref["model"],
        criterion=ref["criterion"],
        direction=ref["direction"],
        start=[],
        vif_max=ref["vif_max"],
        tol=1e-10,
        max_iter=1000,
    )
    assert sorted(got.terms) == ref["terms"].split(",")
    assert got.value == pytest.approx(ref["final"], rel=1e-8)


def test_vif_cap_leaves_backward_drops_free(smp, pop):
    ref = REFERENCE.filter(
        (pl.col("model") == "MTMED")
        & (pl.col("criterion") == "AIC")
        & (pl.col("direction") == "backward")
    ).row(0, named=True)
    # The full MTMED model has VIFs near 40, far above the cap.
    got = _select(
        smp, pop, "MTMED", criterion="aic", direction="backward", vif_max=1.5,
        tol=1e-10, max_iter=1000,
    )  # fmt: skip
    assert sorted(got.terms) == ref["terms"].split(",")


@pytest.mark.parametrize("criterion", ["aic", "bic", "kic"])
def test_criterion_is_the_ml_fit_of_the_chosen_model(smp, pop, criterion):
    got = _select(smp, pop, "MTMED", criterion=criterion)
    res = AreaLevel(smp).fh(
        **MODELS["MTMED"], x=got.terms, area="Domain", pop_data=pop, method="ml"
    )
    assert got.value == pytest.approx(getattr(res.stats, criterion), rel=1e-8)


def test_path_records_each_change(smp, pop):
    got = _select(smp, pop, "Cash", criterion="bic", direction="forward")
    assert isinstance(got, Stepwise)
    assert [c.change for c in got.path] == ["", "+cash"]
    assert [c.step for c in got.path] == [0, 1]
    assert got.path[-1].bic == got.value and got.start == []
    df = got.to_polars()
    assert df.schema["terms"] == pl.List(pl.Utf8)
    assert "rho" not in df.columns
    path_df = df.filter(pl.col("step").is_not_null()).sort("step")
    assert path_df["change"].to_list() == ["", "+cash"]
    assert path_df["bic"].is_sorted(descending=True)
    assert path_df["bic"][-1] == got.value


def test_both_can_drop_a_term_it_added(smp, pop):
    got = _select(smp, pop, "MTMED", criterion="aic", direction="both", start=[])
    changes = [c.change for c in got.path]
    added = [c[1:] for c in changes if c and c.startswith("+")]
    assert set(got.terms) == {t for t in added if f"-{t}" not in changes}


def test_candidates_are_stored_with_ids_and_consistent_stats(smp, pop):
    sw = _select(smp, pop, "MTMED", criterion="aic", direction="both", start=[])
    assert sw.ids == [f"m{i}" for i in range(len(sw))]
    assert sw["m0"].step == 0 and sw["m0"].change == "" and sw["m0"].terms == []
    assert sw["m0"].max_vif is None
    # Memoization: every distinct subset is evaluated at most once.
    subsets = [frozenset(m.terms) for m in sw.models]
    assert len(subsets) == len(set(subsets))
    assert len(sw) > len(sw.path)
    # Information criteria match the stored log-likelihood, n_params and n_areas.
    m = sw.n_areas
    for c in sw:
        assert isinstance(c, Candidate)
        assert c.aic == pytest.approx(-2 * c.log_likelihood + 2 * c.n_params)
        assert c.bic == pytest.approx(-2 * c.log_likelihood + c.n_params * np.log(m))
        assert c.kic == pytest.approx(-2 * c.log_likelihood + 3 * c.n_params)
    # Default best() is always the stopping model on the path.
    assert sw.best() == sw.path[-1]
    assert sw.terms == sw.best().terms
    assert sw.value == sw.best().aic
    # Ranking by another criterion re-ranks stored models without refitting.
    best_bic = sw.best("bic")
    assert best_bic.id in sw
    assert best_bic.bic == min(c.bic for c in sw)
    top3 = sw.top(3, criterion="kic")
    assert len(top3) == 3
    assert [c.kic for c in top3] == sorted(c.kic for c in sw)[:3]
    # ML fit matches candidate stats (log_likelihood, sigma_u2, criteria).
    ml_fit = sw.fh(method="ml")
    assert sw.best().sigma_u2 == pytest.approx(ml_fit.component("area").est, rel=1e-6)
    assert sw.best().log_likelihood == pytest.approx(ml_fit.stats.log_likelihood, rel=1e-8)
    assert sw.best().id in str(sw)
    assert sw.best().id in str(sw.best())


def test_lookup_and_ranking_errors(smp, pop):
    sw = _select(smp, pop, "Cash", criterion="bic", direction="forward")
    assert "m0" in sw and "m999" not in sw
    with pytest.raises(UsageError, match="Model ID must be a string"):
        _ = sw[0]  # type: ignore[index]
    with pytest.raises(UsageError, match="Unknown model ID"):
        _ = sw["m999"]
    with pytest.raises(UsageError, match="Unknown criterion"):
        sw.best("aicc")  # type: ignore[arg-type]
    for bad_n in (0, -2, True):
        with pytest.raises(UsageError, match="Invalid n"):
            sw.top(bad_n)


def test_stepwise_fh_single_overrides_and_plural(smp, pop):
    sw = _select(smp, pop, "MTMED", criterion="bic", direction="forward")
    # Default sw.fh() fits the winner with REML, matching a direct AreaLevel.fh() call.
    res = sw.fh()
    direct = AreaLevel(smp).fh(
        **MODELS["MTMED"], x=sw.terms, area="Domain", pop_data=pop, method="reml"
    )
    assert isinstance(res, SAEResults)
    assert res.stats.method == "REML"
    assert_frame_equal(res.to_polars("fixed"), direct.to_polars("fixed"))
    assert_frame_equal(res.to_polars("predictions"), direct.to_polars("predictions"))
    # refit() continues to work on results returned by sw.fh().
    assert res.refit(method="ml").stats.method == "ML"

    # Explicit model ID, criterion override, transformation & variance overrides.
    res_m0 = sw.fh(model="m0", method="ml")
    assert [fe.term for fe in res_m0.fixed_effects] == ["Intercept"]
    assert res_m0.stats.bic == pytest.approx(sw["m0"].bic, rel=1e-8)

    res_aic = sw.fh(criterion="aic")
    expected_aic_terms = ["Intercept", *sw.best("aic").terms]
    assert [fe.term for fe in res_aic.fixed_effects] == expected_aic_terms

    res_arcsin = sw.fh(transformation=ArcsinTransform(eff_size="n"))
    direct_arcsin = AreaLevel(smp).fh(
        **MODELS["MTMED_arcsin"], x=sw.terms, area="Domain", pop_data=pop
    )
    assert "arcsin" in res_arcsin.model_type
    assert_frame_equal(res_arcsin.to_polars("predictions"), direct_arcsin.to_polars("predictions"))

    smp_scaled = smp.with_columns(var_alt=pl.col("Var_MTMED") * 1.5)
    sw_alt = AreaLevel(smp_scaled).stepwise(
        y="MTMED", x=["cash", "eqsize"], area="Domain", variance="Var_MTMED", pop_data=pop
    )
    res_alt = sw_alt.fh(variance="var_alt")
    direct_alt = AreaLevel(smp_scaled).fh(
        y="MTMED", x=sw_alt.terms, area="Domain", variance="var_alt", pop_data=pop
    )
    assert_frame_equal(res_alt.to_polars("predictions"), direct_alt.to_polars("predictions"))

    # Plural calls always return list[SAEResults] and auto-label in compare().
    top_cands = sw.top(3, criterion="bic")
    fits = sw.fh(top=3, criterion="bic")
    assert isinstance(fits, list) and len(fits) == 3
    cmp_df = compare(*fits)
    assert cmp_df["label"].to_list() == [c.id for c in top_cands]
    assert compare(*fits, labels=["A", "B", "C"])["label"].to_list() == ["A", "B", "C"]

    one_list = sw.fh(top=1)
    assert isinstance(one_list, list) and len(one_list) == 1
    by_ids = sw.fh(models=["m0", sw.best().id])
    assert isinstance(by_ids, list) and len(by_ids) == 2
    assert compare(*by_ids)["label"].to_list() == ["m0", sw.best().id]


def test_stepwise_fh_errors(smp, pop):
    sw = _select(smp, pop, "Cash", criterion="bic", direction="forward")
    for kw in (dict(y="Mean"), dict(x=["cash"]), dict(area="Domain")):
        with pytest.raises(UsageError, match="Argument fixed by stepwise selection"):
            sw.fh(**kw)
    with pytest.raises(UsageError, match="Choose one way to pick"):
        sw.fh(model="m0", top=2)  # type: ignore[call-overload]
    with pytest.raises(UsageError, match="Choose one way to pick"):
        sw.fh(model="m0", models=["m0"])  # type: ignore[call-overload]
    with pytest.raises(UsageError, match="Choose one way to pick"):
        sw.fh(models=["m0"], top=2)  # type: ignore[call-overload]
    with pytest.raises(UsageError, match="criterion= cannot be combined"):
        sw.fh(model="m0", criterion="aic")
    with pytest.raises(UsageError, match="criterion= cannot be combined"):
        sw.fh(models=["m0"], criterion="aic")  # type: ignore[call-overload]
    with pytest.raises(UsageError, match="models= takes a sequence of IDs"):
        sw.fh(models="m0")
    with pytest.raises(UsageError, match="No models specified"):
        sw.fh(models=[])
    with pytest.raises(UsageError, match="Unknown argument"):
        sw.fh(bogus=1)
    decoded = msgspec.json.decode(msgspec.json.encode(sw), type=Stepwise)
    with pytest.raises(UsageError, match="Nothing to fit"):
        decoded.fh()


def test_start_must_be_among_the_candidates(smp, pop):
    with pytest.raises(UsageError, match="Start terms outside the candidates"):
        _select(smp, pop, "Mean", start=["region"])


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(criterion="aicc"), "Unknown criterion"),
        (dict(direction="sideways"), "Unknown direction"),
        (dict(vif_max=0.9), "VIF cap below 1"),
    ],
)
def test_unknown_options_raise(smp, pop, kw, message):
    with pytest.raises(UsageError, match=message):
        _select(smp, pop, "Mean", **kw)


def test_repeated_candidates_raise(smp, pop):
    with pytest.raises(UsageError, match="Repeated covariates"):
        AreaLevel(smp).stepwise(
            "Mean", x=["cash", "cash"], area="Domain", variance="Var_Mean", pop_data=pop
        )


SPATIAL_CANDIDATES = ["x1", "x2", "z1", "z2", "z3", "z4"]
SPATIAL_MODELS = {"y": {}, "y_arcsin": {"transformation": ArcsinTransform()}}
SPATIAL_REFERENCE = pl.read_csv(DATA_DIR / "stepwise_spatial_reference.csv")


@pytest.fixture(scope="module")
def spatial():
    sim = pl.read_csv(DATA_DIR / "spatial_sim.csv")
    return sim.join(pl.read_csv(DATA_DIR / "stepwise_spatial_candidates.csv"), on="area_id")


@pytest.fixture(scope="module")
def sar():
    pairs = pl.read_csv(DATA_DIR / "grapes_W.csv")
    return SAR(PairsProx(neighbors=pairs, area="from", neighbor="to", value="weight"))


def _select_spatial(spatial, model, random, **kw):
    return AreaLevel(spatial).stepwise(
        "y", x=SPATIAL_CANDIDATES, area="area_id", variance="v", random=random,
        **SPATIAL_MODELS[model], **kw,
    )  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize(
    "ref",
    list(SPATIAL_REFERENCE.iter_rows(named=True)),
    ids=lambda r: "-".join([r["model"], r["criterion"], r["direction"]]),
)
def test_sar_search_matches_an_exact_ml_search(spatial, sar, ref):
    got = _select_spatial(
        spatial, ref["model"], sar, criterion=ref["criterion"], direction=ref["direction"],
        start=START[ref["direction"]], tol=1e-10, max_iter=1000,
    )  # fmt: skip
    assert sorted(got.terms) == ref["terms"].split(",")
    assert getattr(got.path[0], got.criterion) == pytest.approx(ref["start"], rel=1e-8)
    assert got.value == pytest.approx(ref["final"], rel=1e-8)


@pytest.mark.slow
def test_sar_criterion_is_the_ml_fit_of_the_chosen_model(spatial, sar):
    got = _select_spatial(spatial, "y", sar, criterion="bic", tol=1e-10, max_iter=1000)
    res = AreaLevel(spatial).fh(
        "y", x=got.terms, area="area_id", variance="v", random=sar, method="ml",
        tol=1e-10, max_iter=1000,
    )  # fmt: skip
    assert got.value == pytest.approx(res.stats.bic, rel=1e-10)


@pytest.mark.slow
def test_sar_drops_a_covariate_that_stands_in_for_the_spatial_effects(spatial, sar):
    # z1 is the neighbours' mean direct: kept with independent effects, not with SAR.
    kw = dict(criterion="bic", tol=1e-10, max_iter=1000)
    assert "z1" in _select_spatial(spatial, "y", Independent(), **kw).terms
    assert "z1" not in _select_spatial(spatial, "y", sar, **kw).terms


def _dense_sar_ml_bic(X, y, D, W):
    def neg_loglik(q):
        s2, rho = np.exp(2 * q[0]), np.tanh(q[1])
        B = np.eye(len(y)) - rho * W
        V = s2 * np.linalg.inv(B.T @ B) + np.diag(D)
        Vi = np.linalg.inv(V)
        r = y - X @ np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
        return 0.5 * (len(y) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ Vi @ r)

    opts = dict(xatol=1e-10, fatol=1e-12, maxiter=5000)
    starts = [(s, z) for s in (-1.0, 0.0, 1.0) for z in (-1.0, 0.0, 1.0)]
    best = min((minimize(neg_loglik, x0, method="Nelder-Mead", options=opts) for x0 in starts),
               key=lambda r: r.fun)  # fmt: skip
    return 2 * best.fun + (X.shape[1] + 2) * np.log(len(y))


def test_sar_forward_search_picks_the_planted_covariate_by_its_ml_bic():
    m = 30
    rng = np.random.default_rng(2)
    W = np.zeros((m, m))
    W[np.arange(m), (np.arange(m) + 1) % m] = W[np.arange(m), (np.arange(m) - 1) % m] = 0.5
    x1, x2, D = rng.normal(size=m), rng.normal(size=m), rng.uniform(0.3, 1.0, m)
    u = np.linalg.solve(np.eye(m) - 0.5 * W, rng.normal(size=m))
    y = 1 + 2 * x1 + u + rng.normal(size=m) * np.sqrt(D)
    ring = pl.DataFrame({"a": np.arange(m), "b": (np.arange(m) + 1) % m})
    ring = pl.concat([ring, ring.select(a="b", b="a")])

    got = AreaLevel(pl.DataFrame({"a": np.arange(m), "y": y, "x1": x1, "x2": x2, "D": D})).stepwise(
        "y", x=["x1", "x2"], area="a", variance="D", criterion="bic", direction="forward",
        random=SAR(PairsProx(neighbors=ring, area="a", neighbor="b")), tol=1e-10, max_iter=1000,
    )  # fmt: skip
    assert got.terms == ["x1"]
    # Both optimise the same smooth likelihood to ~1e-10 in the parameters.
    assert got.path[0].bic == pytest.approx(_dense_sar_ml_bic(np.ones((m, 1)), y, D, W), rel=1e-8)
    assert got.value == pytest.approx(
        _dense_sar_ml_bic(np.column_stack([np.ones(m), x1]), y, D, W), rel=1e-8
    )
    # SAR candidates record rho and sigma_u2 and chain into sw.fh().
    assert "rho" in got.to_polars().columns
    assert all(c.rho is not None for c in got)
    res = got.fh(method="ml")
    assert got.best().rho == pytest.approx(res.component("rho_spatial").est, rel=1e-6)
    assert got.best().sigma_u2 == pytest.approx(res.component("area").est, rel=1e-6)


def test_temporal_effects_are_refused(spatial):
    with pytest.raises(UsageError, match="independent or SAR area effects"):
        _select_spatial(spatial, "y", AR1())
