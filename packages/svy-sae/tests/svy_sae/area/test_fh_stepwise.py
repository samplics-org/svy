"""Stepwise covariate selection. Reference: tests/svy_sae/data/stepwise_reference.R."""

from pathlib import Path

import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import AR1, SAR, ArcsinTransform, AreaLevel, Independent, PairsProx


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
    REFERENCE.iter_rows(named=True),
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
    assert got.path[0].criterion == pytest.approx(ref["start"], rel=1e-8)
    assert got.value == pytest.approx(ref["final"], rel=1e-8)


@pytest.mark.parametrize(
    "ref",
    VIF_REFERENCE.iter_rows(named=True),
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
    path = got.to_polars()
    assert path["change"].to_list() == ["", "+cash"]
    assert path["criterion"].is_sorted(descending=True)
    assert path["criterion"][-1] == got.value and got.start == []


def test_both_can_drop_a_term_it_added(smp, pop):
    got = _select(smp, pop, "MTMED", criterion="aic", direction="both", start=[])
    changes = got.to_polars()["change"].to_list()
    added = [c[1:] for c in changes if c.startswith("+")]
    assert set(got.terms) == {t for t in added if f"-{t}" not in changes}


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


# Both responses, criteria and two directions on every PR; the other cases run with -m slow.
_PR_SEARCHES = {("y", "AIC", "both"), ("y_arcsin", "BIC", "backward")}


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param(
            r,
            marks=()
            if (r["model"], r["criterion"], r["direction"]) in _PR_SEARCHES
            else pytest.mark.slow,
        )
        for r in SPATIAL_REFERENCE.iter_rows(named=True)
    ],
    ids=lambda r: "-".join([r["model"], r["criterion"], r["direction"]]),
)
def test_sar_search_matches_an_exact_ml_search(spatial, sar, ref):
    got = _select_spatial(
        spatial, ref["model"], sar, criterion=ref["criterion"], direction=ref["direction"],
        start=START[ref["direction"]], tol=1e-10, max_iter=1000,
    )  # fmt: skip
    assert sorted(got.terms) == ref["terms"].split(",")
    assert got.path[0].criterion == pytest.approx(ref["start"], rel=1e-8)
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


def test_temporal_effects_are_refused(spatial):
    with pytest.raises(UsageError, match="independent or SAR area effects"):
        _select_spatial(spatial, "y", AR1())
