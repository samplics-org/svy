"""Deletion refits. Reference: tests/svy_sae/data/influence_reference.R (sae::eblupFH)."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import ArcsinTransform, AreaLevel, LogTransform


DATA_DIR = Path(__file__).parents[1] / "data"
EUSILC = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")
SIM = dict(y="y", x=["x1", "x2"], area="area_id", variance="v")
CASES = {
    "none_reml": ("eusilc", EUSILC, {}),
    "none_ml": ("eusilc", EUSILC, dict(method="ml")),
    "log_reml": ("eusilc", EUSILC, dict(transformation=LogTransform())),
    "arcsin_reml": ("sim", SIM, dict(transformation=ArcsinTransform(backtransform="bc"))),
}
FIT = dict(tol=1e-10, max_iter=1000)
# Optimizer precision: R stops at 1e-12, svy-sae at a gradient of 1e-10 per area, and a
# change is a difference of two fits, so its relative error exceeds either fit's.
RTOL, DFBETAS_ATOL = 1e-6, 1e-7


@pytest.fixture(scope="module")
def frames():
    smp = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    pop = pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")
    sim = pl.read_csv(DATA_DIR / "spatial_sim.csv")
    return {
        "eusilc": smp.join(pop, on="Domain"),
        "sim": sim.with_columns(pl.col("area_id").cast(pl.Utf8)),
    }


@pytest.fixture(scope="module")
def ref():
    return pl.read_csv(DATA_DIR / "influence_reference.csv")


def _influence(frames, case, **kw):
    data, model, options = CASES[case]
    return AreaLevel(frames[data]).influence(**model, **options, **FIT, **kw)


@pytest.mark.parametrize("case", list(CASES))
def test_refits_match_sae(frames, ref, case):
    expected = ref.filter(pl.col("case") == case).sort("area")
    got = _influence(frames, case, areas=expected["area"].to_list()).sort("area")
    assert got["area"].to_list() == expected["area"].to_list()
    for col in ("cooks_d", "cooks_d_refit", "sigma_u2_change", "max_pred_change"):
        np.testing.assert_allclose(got[col], expected[col], rtol=RTOL, err_msg=col)
    dfbetas = [c for c in got.columns if c.startswith("dfbetas_")]
    for j, col in enumerate(dfbetas):
        np.testing.assert_allclose(
            got[col], expected[f"dfbetas_{j}"], rtol=RTOL, atol=DFBETAS_ATOL, err_msg=col
        )
    assert got["max_pred_change_area"].to_list() == expected["max_pred_change_area"].to_list()


@pytest.mark.parametrize("case", list(CASES))
def test_default_areas_are_those_above_4_over_m(frames, ref, case):
    expected = ref.filter(pl.col("case") == case)
    flagged = expected.filter(pl.col("cooks_d") > 4 / expected.height)
    got = _influence(frames, case)
    assert sorted(got["area"].to_list()) == sorted(flagged["area"].to_list())
    assert got["cooks_d"].to_list() == sorted(got["cooks_d"].to_list(), reverse=True)


def test_a_single_area_can_be_named(frames, ref):
    expected = ref.filter((pl.col("case") == "none_reml") & (pl.col("area") == "Baden"))
    got = _influence(frames, "none_reml", areas="Baden")
    assert got["area"].to_list() == ["Baden"]
    np.testing.assert_allclose(got["cooks_d_refit"], expected["cooks_d_refit"], rtol=RTOL)


def test_no_areas_give_an_empty_table(frames):
    got = _influence(frames, "none_reml", areas=[])
    assert got.height == 0
    assert got.columns == [
        "area",
        "cooks_d",
        "cooks_d_refit",
        "sigma_u2_change",
        "dfbetas_Intercept",
        "dfbetas_cash",
        "dfbetas_self_empl",
        "max_pred_change",
        "max_pred_change_area",
    ]


def test_deleting_the_only_area_with_a_category_leaves_the_refit_empty(frames):
    data = frames["eusilc"].with_columns(single=(pl.col("Domain") == "Baden").cast(pl.Float64))
    model = EUSILC | dict(x=["cash", "self_empl", "single"])
    got = AreaLevel(data).influence(**model, **FIT, areas=["Baden", "Amstetten"])
    baden = got.filter(pl.col("area") == "Baden").row(0, named=True)
    assert all(v is None for k, v in baden.items() if k != "area")
    amstetten = got.filter(pl.col("area") == "Amstetten").row(0, named=True)
    assert all(v is not None for v in amstetten.values())


def test_unknown_areas_are_refused(frames):
    with pytest.raises(UsageError, match="Areas not in the fit") as e:
        _influence(frames, "none_reml", areas=["Baden", "Atlantis"])
    assert "Atlantis" in str(e.value)
