# tests/svy/glm/test_glm_ordinal_parallel_parity.py
"""
OrdinalFit.parallel_test() against R: per-cut binary fits, their influence functions through
svyrecvar (replicate refits for BRR and JK1), and for the cluster design the stacked svyglm +
regTermTest.

Model: mealcat ~ avg.ed + mobility + stype. Reference: scripts/gen_r_ordinal_parallel_reference.R.
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.repwgts import BrrWgts, JackknifeWgts
from svy.errors import Code


pytestmark = pytest.mark.filterwarnings(
    "ignore::svy.errors.ExperimentalWarning", "ignore::svy.errors.ModelWarning"
)

DATA_DIR = Path(__file__).parents[2] / "test_data"
R_REF = json.loads((Path(__file__).parent / "ordinal_parallel_r_reference.json").read_text())

# R's fits are Newton-polished to the optimum and svy's Newton at tol 1e-8 is exact to ~1e-12;
# 1e-6 is the bar svy holds R to.
RTOL = 1e-6
# A JK1 refit without one cluster separates stype at a cut: R's refit stops at a huge slope.
SEPARATED = {"jk1_logit": "stype"}

X = ["avg.ed", "mobility", svy.Cat("stype")]
TERMS = ["_all_", "avg.ed", "mobility", "stype"]
STYPE_POP = {"E": 4421.0, "H": 755.0, "M": 1018.0}
SCHWIDE_POP = {"No": 1000.0, "Yes": 5194.0}


def _load(name: str) -> pl.DataFrame:
    df = pl.read_csv(DATA_DIR / name, null_values=["NA", ""], infer_schema_length=None)
    meals = pl.col("meals")
    return df.with_columns(mealcat=1 + (meals > 25).cast(pl.Int64) + (meals > 50) + (meals > 75))


def _clus1() -> svy.Sample:
    return svy.Sample(_load("apiclus1.csv"), svy.Design(psu="dnum", wgt="pw", pop_size="fpc"))


def _sample(design: str) -> tuple[svy.Sample, dict]:
    if design == "clus1":
        return _clus1(), {}
    if design == "strat":
        d = svy.Design(stratum="stype", wgt="pw", pop_size="fpc")
        return svy.Sample(_load("apistrat.csv"), d), {}
    if design == "where":
        return _clus1(), {"where": svy.col("sch.wide") == "Yes"}
    if design == "raked":
        controls = {"stype": STYPE_POP, "sch.wide": SCHWIDE_POP}
        return _clus1().weighting.rake(controls=controls, tol=1e-12, max_iter=200), {}
    data = _load("ordinal_api_rep_10122026.csv").filter(pl.col("design") == design)
    if design == "jk1":
        d = svy.Design(psu="dnum", wgt="pw", rep_wgts=JackknifeWgts(prefix="jk", n_reps=15))
        return svy.Sample(data, d), {"method": "replication"}
    assert design == "brr"
    ref = R_REF["brr_logit"]
    rw = BrrWgts(prefix="brr", n_reps=ref["n_reps"], df=ref["degf"])
    return svy.Sample(data, svy.Design(wgt="pw", rep_wgts=rw)), {"method": "replication"}


@pytest.fixture(scope="module")
def tests():
    cache: dict[str, svy.glm.ParallelTest] = {}

    def get(case: str) -> svy.glm.ParallelTest:
        if case not in cache:
            design, link = case.split("_")
            sample, kw = _sample(design)
            fit = sample.glm.ordinal("mealcat", x=X, link=link, drop_nulls=True, **kw)
            cache[case] = fit.parallel_test()
        return cache[case]

    return get


@pytest.mark.parametrize("case", sorted(set(R_REF) - set(SEPARATED)))
def test_matches_r_per_cut_influence(tests, case):
    ref = R_REF[case]
    got = tests(case).to_polars()
    assert got["term"].to_list() == TERMS == ref["term"]
    for col in ("df_num", "df_den", "df_den_adj"):
        assert got[col].to_list() == ref[col], col
    for col in ("f", "p", "f_adj", "p_adj"):
        np.testing.assert_allclose(got[col].to_numpy(), ref[col], rtol=RTOL, err_msg=col)


@pytest.mark.parametrize("case", sorted(c for c in R_REF if "stacked_f" in R_REF[c]))
def test_matches_r_stacked_svyglm(tests, case):
    got = tests(case).to_polars()["f"].to_numpy()
    np.testing.assert_allclose(got, R_REF[case]["stacked_f"], rtol=RTOL)


def test_replicate_separation_is_nan_and_the_other_terms_match_r(tests):
    ref = R_REF["jk1_logit"]
    pt = tests("jk1_logit")
    got = pt.to_polars()
    keep = [i for i, t in enumerate(ref["term"]) if t not in ("_all_", SEPARATED["jk1_logit"])]
    for col in ("f", "p", "f_adj", "p_adj"):
        np.testing.assert_allclose(
            got[col].to_numpy()[keep], np.array(ref[col])[keep], rtol=RTOL, err_msg=col
        )
        assert got.filter(pl.col("term").is_in(["_all_", "stype"]))[col].is_nan().all()
    (w,) = [f for f in pt.findings if f.code == Code.ORDINAL_PARALLEL_SEPARATION]
    assert w.var == "stype"
    assert w.got == {"not_identified": {"stype": ["3|4"]}}
    assert "in some replicate refits" in w.detail


def test_cases_cover_the_designs_and_links():
    designs = {case.split("_")[0] for case in R_REF}
    links = {case.split("_")[1] for case in R_REF}
    assert designs == {"clus1", "strat", "where", "raked", "brr", "jk1"}
    assert links == {"logit", "probit", "loglog", "cloglog"}
