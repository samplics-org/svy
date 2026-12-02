from pathlib import Path

import msgspec
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import SAR, AreaLevel, Benchmark, PairsProx, SAEResults, UnitLevel
from svy_sae.results import enc_hook


DATA_DIR = Path(__file__).parent / "data"
MODEL = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def fit(smp, pop):
    return AreaLevel(smp).fh(pop_data=pop, **MODEL)


def _same(a, b):
    assert a.to_dict() == b.to_dict()


def test_refit_without_changes_reproduces_the_fit(fit):
    _same(fit.refit(), fit)


def test_refit_equals_the_explicit_call(fit, smp, pop):
    targets = pl.read_csv(DATA_DIR / "eusilcA_benchmark_targets.csv")
    sizes = pop.select("Domain", "ratio_n")
    bench = Benchmark(method="ratio", targets=targets["target"][0], sizes=sizes,
                      area="Domain", size="ratio_n")  # fmt: skip
    change = dict(benchmark=bench, mse="bootstrap", n_reps=20, rstate=7)
    _same(fit.refit(**change), AreaLevel(smp).fh(pop_data=pop, **MODEL, **change))


def test_refit_leaves_the_original_alone(fit):
    before = fit.to_dict()
    fit.refit(x=["cash"])
    assert fit.to_dict() == before


def test_refits_chain(fit, smp, pop):
    _same(fit.refit(method="ml").refit(x=["cash"]),
          AreaLevel(smp).fh(pop_data=pop, **(MODEL | dict(x=["cash"], method="ml"))))  # fmt: skip


def test_positional_arguments_are_kept():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    full = UnitLevel(smp).eblup("CornHec", ["CornPix", "SoyBeansPix"], "County", pop,
                                pop_size="PopnSegments", drop_nulls=True)  # fmt: skip
    explicit = UnitLevel(smp).eblup(
        "CornHec", ["CornPix"], "County", pop, pop_size="PopnSegments", drop_nulls=True
    )
    _same(full.refit(x=["CornPix"]), explicit)


def test_unknown_argument(fit):
    with pytest.raises(UsageError, match="fh\\(\\) has no argument 'bogus'"):
        fit.refit(bogus=1)


def test_decoded_results_cannot_refit(fit):
    decoded = msgspec.json.decode(msgspec.json.encode(fit, enc_hook=enc_hook), type=SAEResults)
    with pytest.raises(UsageError, match="Nothing to refit"):
        decoded.refit()


def test_findings_at_default_thresholds_are_the_exported_ones(fit):
    assert fit.findings().equals(fit.to_polars("findings"))


@pytest.mark.parametrize("cv_max", [0.0, 0.05, 0.1, 10.0])
def test_findings_count_areas_above_cv_max(fit, cv_max):
    cvs = fit.to_polars("diagnostics")["cv"]
    above = int((cvs > cv_max).sum())
    high = fit.findings(cv_max=cv_max).filter(pl.col("code") == "SAE_HIGH_CV")
    if above == 0:
        assert high.height == 0
        return
    assert high["title"].item() == f"{above} of {cvs.len()} areas with CV above {cv_max}"


def test_findings_thresholds_turn_rules_off(fit):
    codes = set(fit.findings()["code"])
    assert "SAE_INFLUENTIAL_AREAS" in codes
    quiet = fit.findings(cooks_max=float("inf"), alpha=0.0, cv_max=float("inf"))
    assert {"SAE_INFLUENTIAL_AREAS", "SAE_HIGH_CV", "SAE_BIAS_VS_DIRECT"}.isdisjoint(quiet["code"])
    assert quiet.columns == ["code", "level", "title", "detail", "hint"]


def test_findings_need_diagnostics():
    grapes = pl.read_csv(DATA_DIR / "grapes.csv")
    pairs = pl.read_csv(DATA_DIR / "grapes_W.csv")
    sar = SAR(PairsProx(neighbors=pairs, area="from", neighbor="to", value="weight"))
    spatial = AreaLevel(grapes).fh(
        y="grapehect", x=["area", "workdays"], area="area_id", variance="var", random=sar
    )
    with pytest.raises(ValueError, match="No diagnostics"):
        spatial.findings()
