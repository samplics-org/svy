# tests/svy/glm/test_glm_ordinal_parity.py
"""
glm.ordinal() against R's svyolr and Stata's svy: ologit / oprobit.

Model: mealcat ~ avg.ed + mobility + stype, mealcat = meals cut at 25, 50, 75.
References: scripts/gen_r_ordinal_reference.R (survey 4.5, reltol = 0, ndeps = 1e-5; a patched
svyolr for cloglog and cauchit; replicate refits at the full fit's control and link) and
scripts/gen_stata_ordinal_reference.do (StataNow 18, missing avg_ed out of the subpopulation).
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.repwgts import BrrWgts, JackknifeWgts


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA_DIR = Path(__file__).parents[2] / "test_data"
R_REF = json.loads((Path(__file__).parent / "ordinal_r_reference.json").read_text())
STATA_REF = pl.read_csv(Path(__file__).parent / "ordinal_stata_reference.csv")

# Both references sit ~1e-8 from the optimum (BFGS in R, Stata's tolerances), and svy's
# Newton fit at tol=1e-8 is exact to ~1e-12; 1e-6 is the bar svy holds R to.
RTOL = 1e-6
# Bounds and p-values near zero are compared on the scale of the estimate.
ATOL = 1e-7

X = ["avg.ed", "mobility", svy.Cat("stype")]
STYPE_POP = {"E": 4421.0, "H": 755.0, "M": 1018.0}
SCHWIDE_POP = {"No": 1000.0, "Yes": 5194.0}


def _load(name: str) -> pl.DataFrame:
    df = pl.read_csv(DATA_DIR / name, null_values=["NA", ""], infer_schema_length=None)
    meals = pl.col("meals")
    return df.with_columns(mealcat=1 + (meals > 25).cast(pl.Int64) + (meals > 50) + (meals > 75))


def _clus1() -> svy.Sample:
    return svy.Sample(_load("apiclus1.csv"), svy.Design(psu="dnum", wgt="pw", pop_size="fpc"))


def _replicate(design: str) -> pl.DataFrame:
    return _load("ordinal_api_rep_10122026.csv").filter(pl.col("design") == design)


def _sample(design: str) -> tuple[svy.Sample, dict]:
    if design == "srs":
        return svy.Sample(_load("apisrs.csv"), svy.Design(wgt="pw", pop_size="fpc")), {}
    if design == "strat":
        d = svy.Design(stratum="stype", wgt="pw", pop_size="fpc")
        return svy.Sample(_load("apistrat.csv"), d), {}
    if design == "clus1":
        return _clus1(), {}
    if design == "clus2":
        d = svy.Design(psu="dnum", ssu="snum", wgt="pw")
        return svy.Sample(_load("apiclus2.csv"), d), {}
    if design == "where":
        return _clus1(), {"where": svy.col("sch.wide") == "Yes"}
    if design == "raked":
        raked = _clus1().weighting.rake(
            controls={"stype": STYPE_POP, "sch.wide": SCHWIDE_POP}, tol=1e-12, max_iter=200
        )
        return raked, {}
    if design == "jk1":
        rw = JackknifeWgts(prefix="jk", n_reps=15)
        d = svy.Design(psu="dnum", wgt="pw", rep_wgts=rw)
        return svy.Sample(_replicate("jk1"), d), {"method": "replication"}
    assert design == "brr"
    rw = BrrWgts(prefix="brr", n_reps=R_REF["brr_logit"]["n_reps"], df=R_REF["brr_logit"]["degf"])
    d = svy.Design(wgt="pw", rep_wgts=rw)
    return svy.Sample(_replicate("brr"), d), {"method": "replication"}


def _fit(case: str) -> svy.glm.OrdinalFit:
    design, link = case.split("_")
    sample, kw = _sample(design)
    return sample.glm.ordinal("mealcat", x=X, link=link, drop_nulls=True, **kw)


@pytest.fixture(scope="module")
def fits():
    cache: dict[str, svy.glm.OrdinalFit] = {}

    def get(case: str) -> svy.glm.OrdinalFit:
        if case not in cache:
            cache[case] = _fit(case)
        return cache[case]

    return get


@pytest.mark.parametrize("case", sorted(R_REF))
def test_matches_r_svyolr(fits, case):
    ref = R_REF[case]
    fit = fits(case)
    rows = fit.coefs + fit.cuts
    assert [c.term for c in fit.cuts] == ref["terms"][4:]
    for field in ("est", "se", "lci", "uci"):
        got = [getattr(c, field) for c in rows]
        np.testing.assert_allclose(got, ref[field], rtol=RTOL, atol=ATOL, err_msg=field)
    np.testing.assert_allclose(
        [c.wald.p_value for c in rows], ref["p"], rtol=RTOL, atol=ATOL, err_msg="p"
    )
    assert {c.wald.df for c in rows} == {ref["df"]}
    np.testing.assert_allclose(fit.stats.deviance, ref["deviance"], rtol=1e-12)
    st = fit.stats
    np.testing.assert_allclose(st.wald.value, ref["f"], rtol=RTOL)
    assert (st.wald.df_num, st.wald.df_den) == (4, ref["df"])
    # The adjusted F of svyglm's regTermTest(..., df = Inf) folded back: F (d - q + 1) / d.
    d = ref["df"]
    np.testing.assert_allclose(st.wald_adj.value, ref["f"] * (d - 3) / d, rtol=RTOL)
    assert st.wald_adj.df_den == d - 3
    assert st.converged


@pytest.mark.parametrize("case", sorted(STATA_REF["case"].unique()))
def test_matches_stata_svy_ologit(fits, case):
    ref = STATA_REF.filter(pl.col("case") == case)
    fit = fits(case)
    rows = fit.coefs + fit.cuts
    np.testing.assert_allclose([c.est for c in rows], ref["est"], rtol=RTOL)
    np.testing.assert_allclose([c.se for c in rows], ref["se"], rtol=RTOL)


def test_every_link_and_design_is_covered():
    links = {case.split("_")[1] for case in R_REF}
    designs = {case.split("_")[0] for case in R_REF}
    assert links == {"logit", "probit", "cloglog", "loglog", "cauchit"}
    assert designs == {"srs", "strat", "clus1", "clus2", "where", "raked", "jk1", "brr"}


def test_r_cloglog_is_svy_loglog(fits):
    """R's svyolr(method = "cloglog") is the reference for svy's loglog, not its cloglog."""
    loglog, cloglog = fits("clus1_loglog"), fits("clus1_cloglog")
    assert loglog.coefs[0].est == pytest.approx(R_REF["clus1_loglog"]["est"][0], rel=RTOL)
    assert abs(cloglog.coefs[0].est - loglog.coefs[0].est) > 0.5


def test_replicate_df_is_the_replicate_df_less_the_slopes(fits):
    assert fits("jk1_logit").stats.wald.df_den == R_REF["jk1_logit"]["degf"] - 4
    assert fits("brr_logit").stats.wald.df_den == R_REF["brr_logit"]["degf"] - 4
    assert fits("jk1_logit").variance == "Jackknife"
