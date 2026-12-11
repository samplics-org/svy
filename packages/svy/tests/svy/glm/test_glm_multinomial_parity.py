# tests/svy/glm/test_glm_multinomial_parity.py
"""
glm.multinomial() against Stata's svy: mlogit and an independent R route.

Model: mealcat3 ~ avg.ed + mobility + stype, mealcat3 = meals cut at 33 and 66, base level 1.
References: scripts/gen_stata_multinomial_reference.do (StataNow 18; r(table), the model F,
test / testparm with and without the design adjustment) and scripts/gen_r_multinomial_reference.R
(survey 4.5: Newton on the analytic score, influence functions through svyrecvar, replicate
refits through svrVar). Stata's raking variance is not R's sweep, so the raked case is R's only.
"""

from __future__ import annotations

import json
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.repwgts import BrrWgts, JackknifeWgts


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA_DIR = Path(__file__).parents[2] / "test_data"
R_REF = json.loads((Path(__file__).parent / "multinomial_r_reference.json").read_text())
STATA_REF = pl.read_csv(Path(__file__).parent / "multinomial_stata_reference.csv")
STATA_TESTS = pl.read_csv(Path(__file__).parent / "multinomial_stata_tests.csv")

# Both references are Newton fits to ~1e-12 (R and Stata agree to that); svy's at tol=1e-8 is
# as close, so 1e-6 is the bar with room to spare.
RTOL = 1e-6
# Bounds and p-values near zero are compared on the scale of the estimate.
ATOL = 1e-9

X3 = ["avg.ed", "mobility", svy.Cat("stype")]
STYPE_POP = {"E": 4421.0, "H": 755.0, "M": 1018.0}
SCHWIDE_POP = {"No": 1000.0, "Yes": 5194.0}
STATA_TERMS = {"_intercept_": "_cons", "stype_H": "2.stype_f", "stype_M": "3.stype_f"}
# Stata's subpop() keeps the full design's df; svy counts the domain's, as R's subset(). apisrs has
# 7 rows missing avg.ed, so there only estimates and SEs are Stata's.
STATA_FULL_DESIGN_DF = {"srs"}


def _cut(meals: pl.Expr, at: list[int]) -> pl.Expr:
    return 1 + sum((meals > a).cast(pl.Int64) for a in at)


def _load(name: str) -> pl.DataFrame:
    df = pl.read_csv(DATA_DIR / name, null_values=["NA", ""], infer_schema_length=None)
    meals = pl.col("meals")
    return df.with_columns(mealcat3=_cut(meals, [33, 66]), mealcat4=_cut(meals, [25, 50, 75]))


def _clus1(df: pl.DataFrame | None = None) -> svy.Sample:
    data = _load("apiclus1.csv") if df is None else df
    return svy.Sample(data, svy.Design(psu="dnum", wgt="pw", pop_size="fpc"))


def _replicate(design: str) -> pl.DataFrame:
    return _load("ordinal_api_rep_10122026.csv").filter(pl.col("design") == design)


def _sample(case: str) -> tuple[svy.Sample, dict]:
    if case == "srs":
        return svy.Sample(_load("apisrs.csv"), svy.Design(wgt="pw", pop_size="fpc")), {}
    if case == "strat":
        d = svy.Design(stratum="stype", wgt="pw", pop_size="fpc")
        return svy.Sample(_load("apistrat.csv"), d), {}
    if case == "clus2":
        d = svy.Design(psu="dnum", ssu="snum", wgt="pw")
        return svy.Sample(_load("apiclus2.csv"), d), {}
    if case == "where":
        return _clus1(), {"where": svy.col("sch.wide") == "Yes"}
    if case == "ps":
        return _clus1().weighting.poststratify(controls=STYPE_POP, cells="stype"), {}
    if case == "raked":
        raked = _clus1().weighting.rake(
            controls={"stype": STYPE_POP, "sch.wide": SCHWIDE_POP}, tol=1e-12, max_iter=200
        )
        return raked, {}
    if case == "jk1":
        rw = JackknifeWgts(prefix="jk", n_reps=15)
        d = svy.Design(psu="dnum", wgt="pw", rep_wgts=rw)
        return svy.Sample(_replicate("jk1"), d), {"method": "replication"}
    if case == "brr":
        rw = BrrWgts(prefix="brr", n_reps=R_REF["brr"]["n_reps"])
        d = svy.Design(wgt="pw", rep_wgts=rw)
        return svy.Sample(_replicate("brr"), d), {"method": "replication"}
    return _clus1(), {}


def _fit(case: str) -> svy.glm.MultinomialFit:
    sample, kw = _sample(case)
    if case == "base3":
        return sample.glm.multinomial(svy.Cat("mealcat3", ref=3), x=X3, drop_nulls=True)
    if case == "noint":
        return sample.glm.multinomial("mealcat3", x=X3, intercept=False, drop_nulls=True)
    if case == "j4":
        return sample.glm.multinomial("mealcat4", x=["avg.ed", "mobility"], drop_nulls=True)
    if case == "stype":
        return sample.glm.multinomial("stype", x=["avg.ed", "mobility", "meals"], drop_nulls=True)
    return sample.glm.multinomial("mealcat3", x=X3, drop_nulls=True, **kw)


@pytest.fixture(scope="module")
def fits():
    cache: dict[str, svy.glm.MultinomialFit] = {}

    def get(case: str) -> svy.glm.MultinomialFit:
        if case not in cache:
            cache[case] = _fit(case)
        return cache[case]

    return get


def _rows(fit: svy.glm.MultinomialFit) -> list:
    return [c for rows in fit.coefs.values() for c in rows]


def _close(got, want, name: str) -> None:
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=ATOL, err_msg=name)


TAYLOR_AND_REPLICATE = sorted(c for c in R_REF if not c.startswith("sep_"))


@pytest.mark.parametrize("case", TAYLOR_AND_REPLICATE)
def test_matches_r(fits, case):
    ref = R_REF[case]
    fit = fits(case)
    rows = _rows(fit)
    assert [f"{o}:{t}" for o, t in fit.keys()] == ref["terms"]
    for field in ("est", "se", "lci", "uci"):
        _close([getattr(c, field) for c in rows], ref[field], field)
    _close([c.wald.p_value for c in rows], ref["p"], "p")
    assert {c.wald.df for c in rows} == {ref["df"]}
    np.testing.assert_allclose(fit.stats.deviance, ref["deviance"], rtol=1e-10)

    st, w = fit.stats, ref["wald"]
    assert (st.wald.df_num, st.wald.df_den) == (w["df_num"], w["df_den"])
    assert (st.wald_adj.df_num, st.wald_adj.df_den) == (w["df_num"], w["df_den_adj"])
    _close([st.wald.value, st.wald.p_value], [w["f"], w["p"]], "wald")
    _close([st.wald_adj.value, st.wald_adj.p_value], [w["f_adj"], w["p_adj"]], "wald_adj")
    assert st.converged

    for term, t in (ref["term_tests"] or {}).items():
        got = fit.term_test(term)
        assert (got.df_num, got.df_den) == (t["df_num"], t["df_den"])
        _close([got.value, got.p_value], [t["f"], t["p"]], f"term_test({term})")


def _stata_name(outcome, term: str) -> str:
    return f"{outcome}:{STATA_TERMS.get(term, term).replace('.ed', '_ed')}"


@pytest.mark.parametrize("case", sorted(STATA_REF["case"].unique()))
def test_matches_stata_svy_mlogit(fits, case):
    fit = fits(case)
    ref = STATA_REF.filter(pl.col("case") == case)
    by_name = {row["param"]: row for row in ref.iter_rows(named=True)}
    rows = _rows(fit)
    assert len(rows) == ref.height
    want = [by_name[_stata_name(o, t)] for o, t in fit.keys()]
    for field in ("est", "se"):
        _close([getattr(c, field) for c in rows], [w[field] for w in want], field)
    if case in STATA_FULL_DESIGN_DF:
        assert {c.wald.df for c in rows} == {R_REF[case]["df"]} != {w["df"] for w in want}
        return
    for field in ("lci", "uci"):
        _close([getattr(c, field) for c in rows], [w[field] for w in want], field)
    _close([c.wald.p_value for c in rows], [w["p"] for w in want], "p")
    assert {c.wald.df for c in rows} == {w["df"] for w in want}


@pytest.mark.parametrize("case", sorted(set(STATA_TESTS["case"]) - STATA_FULL_DESIGN_DF))
def test_wald_tests_match_stata(fits, case):
    """The model F is Stata's adjusted one; term tests match ``test`` with and without it."""
    from scipy import stats

    fit = fits(case)
    for t in STATA_TESTS.filter(pl.col("case") == case).iter_rows(named=True):
        if t["test"] == "model":
            f = fit.stats.wald_adj
            got = (f.value, f.df_num, f.df_den, f.p_value)
        else:
            f = fit.term_test({"avg_ed": "avg.ed"}.get(t["test"], t["test"]))
            got = (f.value, f.df_num, f.df_den, f.p_value)
            if t["adjusted"]:
                q, d = f.df_num, f.df_den
                f_adj = f.value * (d - q + 1) / d
                got = (f_adj, q, d - q + 1, stats.f.sf(f_adj, q, d - q + 1))
        assert got[1:3] == (t["df_num"], t["df_den"]), t["test"]
        _close([got[0], got[3]], [t["f"], t["p"]], f"{t['test']} adjusted={t['adjusted']}")


def test_every_design_is_covered():
    assert set(TAYLOR_AND_REPLICATE) >= {
        "srs", "strat", "clus1", "clus2", "where", "ps", "raked", "jk1", "brr",
    }  # fmt: skip
    assert set(STATA_REF["case"].unique()) == set(TAYLOR_AND_REPLICATE) - {"raked"}


def test_df_is_the_design_df_as_stata(fits):
    """No coefficient is subtracted: Stata's e(df_r), unlike svyglm's residual df."""
    assert fits("clus1").stats.wald.df_den == 14
    assert fits("strat").stats.wald.df_den == 197
    assert fits("jk1").stats.wald.df_den == 14
    assert fits("brr").stats.wald.df_den == R_REF["brr"]["n_reps"] - 1
    assert fits("jk1").variance == "Jackknife"


# --- Separation: the identified coefficients are the limit fit's ---


def _separated(cut_level: int) -> svy.glm.MultinomialFit:
    df = _load("apiclus1.csv")
    stuck = (pl.col("stype") == "H") & (pl.col("mealcat3") == cut_level)
    df = df.with_columns(pl.when(stuck).then(2).otherwise(pl.col("mealcat3")).alias("mealcat3"))
    return _clus1(df).glm.multinomial("mealcat3", x=X3, drop_nulls=True)


@pytest.mark.parametrize(
    ("case", "cut_level", "unidentified"),
    [("sep_nonbase", 3, ["3:stype_H"]), ("sep_base", 1, ["2:stype_H", "3:stype_H"])],
)
def test_separated_fit_matches_the_limit(case, cut_level, unidentified):
    ref = R_REF[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", svy.errors.ModelWarning)
        fit = _separated(cut_level)
    assert "MULTINOMIAL_SEPARATION" in {w.message.code for w in caught}
    names = [f"{o}:{t}" for o, t in fit.keys()]
    rows = dict(zip(names, _rows(fit)))
    for name in unidentified:
        assert np.isnan([rows[name].se, rows[name].lci, rows[name].wald.p_value]).all()
    # The limit keeps the difference of the two stype_H coefficients as 3:stype_H.
    kept = [n for n in names if n not in unidentified]
    if case == "sep_base":
        kept.insert(kept.index("3:stype_M"), "3:stype_H")
    assert kept == ref["terms"]
    finite = [i for i, n in enumerate(ref["terms"]) if n not in unidentified]
    for field in ("est", "se", "lci", "uci"):
        got = [getattr(rows[ref["terms"][i]], field) for i in finite]
        _close(got, [ref[field][i] for i in finite], field)
    _close(
        [rows[ref["terms"][i]].wald.p_value for i in finite], [ref["p"][i] for i in finite], "p"
    )
    assert np.isnan(fit.stats.wald.value) and np.isnan(fit.stats.wald_adj.p_value)

    if case == "sep_base":
        finding = next(f for f in fit.findings if f.code == "MULTINOMIAL_SEPARATION")
        diff = rows["2:stype_H"].est - rows["3:stype_H"].est
        assert f"2:stype_H - 3:stype_H is identified: {diff:.6g}." in finding.detail
        np.testing.assert_allclose(diff, -ref["est"][ref["terms"].index("3:stype_H")], rtol=1e-6)
