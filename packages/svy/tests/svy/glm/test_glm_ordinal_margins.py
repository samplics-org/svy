# tests/svy/glm/test_glm_ordinal_margins.py
"""
OrdinalFit.predict() and margins() against Stata's predict / margins after svy: ologit and
oprobit, R's predict.svyolr (cloglog), and an independent probability model built here from
scipy's distributions with central-difference gradients (every link).

References: scripts/gen_stata_ordinal_margins.do (StataNow 18) and scripts/gen_r_ordinal_predict.R,
on the model and data of test_glm_ordinal_parity.py.
"""

from __future__ import annotations

import json
import math
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats

import svy

from svy.core.repwgts import JackknifeWgts
from svy.errors import Code, ModelError, UsageError
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA_DIR = Path(__file__).parents[2] / "test_data"
STATA_REF = pl.read_csv(Path(__file__).parent / "ordinal_margins_stata_reference.csv")
R_PRED = json.loads((Path(__file__).parent / "ordinal_predict_r_reference.json").read_text())

# Stata's fits stop ~1e-8 from the optimum and svy's within ~1e-12 (as in the parity tests);
# 1e-6 is the bar svy holds its references to.
RTOL = 1e-6
X = ["avg.ed", "mobility", svy.Cat("stype")]
PROFILES = pl.DataFrame(
    {"avg.ed": [2.5, 3.2, 1.8], "mobility": [10, 25, 5], "stype": ["E", "H", "M"]}
)


def _load(name: str) -> pl.DataFrame:
    df = pl.read_csv(DATA_DIR / name, null_values=["NA", ""], infer_schema_length=None)
    meals = pl.col("meals")
    return df.with_columns(mealcat=1 + (meals > 25).cast(pl.Int64) + (meals > 50) + (meals > 75))


def _clus1() -> svy.Sample:
    return svy.Sample(_load("apiclus1.csv"), svy.Design(psu="dnum", wgt="pw", pop_size="fpc"))


def _fit(case: str) -> svy.glm.OrdinalFit:
    design, link = case.split("_")
    kw: dict = {}
    if design == "jk1":
        df = _load("ordinal_api_rep_10122026.csv").filter(pl.col("design") == "jk1")
        d = svy.Design(psu="dnum", wgt="pw", rep_wgts=JackknifeWgts(prefix="jk", n_reps=15))
        sample, kw = svy.Sample(df, d), {"method": "replication"}
    else:
        sample = _clus1()
        if design == "where":
            kw = {"where": svy.col("sch.wide") == "Yes"}
    return sample.glm.ordinal("mealcat", x=X, link=link, drop_nulls=True, **kw)


@pytest.fixture(scope="module")
def fits():
    cache: dict[str, svy.glm.OrdinalFit] = {}

    def get(case: str) -> svy.glm.OrdinalFit:
        if case not in cache:
            cache[case] = _fit(case)
        return cache[case]

    return get


def _svy_query(fit: svy.glm.OrdinalFit, query: str, outcome: int) -> pl.DataFrame:
    """The svy call matching each Stata query, for one outcome."""
    level = fit.levels[outcome - 1]
    if query == "pred":
        return fit.predict(PROFILES).to_polars().filter(pl.col("level") == level)
    if query == "stype":
        return fit.margins(at={"stype": None}, outcome=level).to_polars()
    if query == "avged":
        return fit.margins(at={"avg.ed": [2, 3.5]}, outcome=level).to_polars()
    if query == "dydx":
        ames = fit.margins(variables=["avg.ed", "mobility", "stype"], outcome=level)
        return ames.to_polars()
    assert query == "cond"
    return fit.margins(at={"stype": None}, variables="avg.ed", outcome=level).to_polars()


STATA_CASES = STATA_REF.select("case", "query").unique(maintain_order=True).rows()


@pytest.mark.parametrize("case,query", STATA_CASES, ids=[f"{c}-{q}" for c, q in STATA_CASES])
def test_matches_stata_margins(fits, case, query):
    fit = fits(case)
    ref = STATA_REF.filter((pl.col("case") == case) & (pl.col("query") == query))
    for outcome in range(1, 5):
        want = ref.filter(pl.col("outcome") == outcome)
        got = _svy_query(fit, query, outcome)
        assert got.height == want.height
        np.testing.assert_allclose(got["est"], want["est"], rtol=RTOL, err_msg=f"est {outcome}")
        np.testing.assert_allclose(got["se"], want["se"], rtol=RTOL, err_msg=f"se {outcome}")


def test_stata_cases_cover_links_domain_and_replication():
    cases = set(STATA_REF["case"])
    assert {"clus1_logit", "clus1_probit", "where_logit", "jk1_logit", "jk1_probit"} <= cases
    assert set(STATA_REF["query"]) == {"pred", "stype", "avged", "dydx", "cond"}


def test_cloglog_predictions_match_r(fits):
    ref = R_PRED["clus1_cloglog"]
    fit = fits("clus1_cloglog")
    np.testing.assert_allclose([c.est for c in fit.coefs + fit.cuts], ref["coef"], rtol=RTOL)
    pred = fit.predict(pl.DataFrame(ref["profiles"]))
    np.testing.assert_allclose(pred.est, ref["probs"], rtol=RTOL)


# ---------------------------------------------------------------------------
# Every link against an independent model: scipy's F, central differences
# ---------------------------------------------------------------------------

# F of each link as a scipy distribution, with MASS polr's meanings.
DIST = {
    "logit": stats.logistic,
    "probit": stats.norm,
    "cloglog": stats.gumbel_l,  # 1 - exp(-exp(q))
    "loglog": stats.gumbel_r,  # exp(-exp(-q))
    "cauchit": stats.cauchy,
}
# Five-point central differences: truncation ~(h deta/dh)^4 f^(5), rounding ~eps / h. In theta,
# h = 1e-4 keeps both below 1e-9 though a slope's step moves eta by up to 50 h (mobility); in
# mobility, whose slope is ~0.03, h = 0.05 moves eta by ~1e-3 and keeps the nested difference
# (an AME's gradient) clear of rounding.
H_THETA, H_X = 1e-4, 0.05


def _diff(fun, step, h):
    return (8 * (fun(step) - fun(-step)) - (fun(2 * step) - fun(-2 * step))) / (12 * h)


def _design_x(df: pl.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            df["avg.ed"].to_numpy(),
            df["mobility"].to_numpy(),
            (df["stype"] == "H").to_numpy(),
            (df["stype"] == "M").to_numpy(),
        ]
    ).astype(float)


def _probs(link: str, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """n x 4 level probabilities of the cumulative link model, from the tail each level is in."""
    a = theta[4:][None, :] - (x @ theta[:4])[:, None]
    n = len(a)
    cdf = np.hstack([np.zeros((n, 1)), DIST[link].cdf(a), np.ones((n, 1))])
    sf = np.hstack([np.ones((n, 1)), DIST[link].sf(a), np.zeros((n, 1))])
    lower = np.hstack([np.full((n, 1), -np.inf), a])
    return np.where(lower > 0, sf[:, :-1] - sf[:, 1:], cdf[:, 1:] - cdf[:, :-1])


def _jacobian(fun, theta: np.ndarray) -> np.ndarray:
    cols = []
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = H_THETA
        cols.append(_diff(lambda d: fun(theta + d), step, H_THETA))
    return np.stack(cols, axis=-1)


def _delta_se(jac: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...p,pq,...q->...", jac, cov, jac))


def _fitted(fit: svy.glm.OrdinalFit) -> tuple[pl.DataFrame, np.ndarray]:
    df = _load("apiclus1.csv").filter(pl.col("avg.ed").is_not_null())
    return df, df["pw"].to_numpy()


LINKS = ["logit", "probit", "cloglog", "loglog", "cauchit"]


@pytest.mark.parametrize("link", LINKS)
def test_predict_against_independent_model(fits, link):
    fit = fits(f"clus1_{link}")
    theta = np.array([c.est for c in fit.coefs + fit.cuts])
    x = _design_x(PROFILES)
    pred = fit.predict(PROFILES)
    np.testing.assert_allclose(pred.est, _probs(link, theta, x).ravel(), rtol=1e-12)
    jac = _jacobian(lambda t: _probs(link, t, x), theta)
    np.testing.assert_allclose(pred.se, _delta_se(jac, fit.covariance).ravel(), rtol=RTOL)
    q = stats.t.ppf(0.975, fit.cuts[0].wald.df)
    np.testing.assert_allclose(pred.lci, pred.est - q * pred.se, rtol=1e-12)
    np.testing.assert_allclose(pred.uci, pred.est + q * pred.se, rtol=1e-12)


@pytest.mark.parametrize("link", LINKS)
def test_margins_against_independent_model(fits, link):
    fit = fits(f"clus1_{link}")
    theta = np.array([c.est for c in fit.coefs + fit.cuts])
    df, w = _fitted(fit)
    x = _design_x(df)

    def predictive(t, value):
        xc = x.copy()
        xc[:, 0] = value
        return w @ _probs(link, t, xc) / w.sum()

    pm = fit.margins(at={"avg.ed": [2.0, 3.5]})
    want = np.concatenate([predictive(theta, v) for v in (2.0, 3.5)])
    jac = np.concatenate([_jacobian(lambda t: predictive(t, v), theta) for v in (2.0, 3.5)])
    np.testing.assert_allclose(pm.est, want, rtol=1e-12)
    np.testing.assert_allclose(pm.se, _delta_se(jac, fit.covariance), rtol=RTOL)

    def ame(t):
        def shifted(d):
            xs = x.copy()
            xs[:, 1] += d
            return w @ _probs(link, t, xs) / w.sum()

        return _diff(shifted, H_X, H_X)

    eff = fit.margins(variables="mobility")
    np.testing.assert_allclose(eff.est, ame(theta), rtol=1e-9)
    np.testing.assert_allclose(eff.se, _delta_se(_jacobian(ame, theta), fit.covariance), rtol=RTOL)


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("link", LINKS)
def test_level_probabilities_sum_to_one_with_no_variance(fits, link):
    from svy.glm._response import response_of
    from svy.glm.glm import delta_var

    fit = fits(f"clus1_{link}")
    pred = fit.predict(PROFILES).to_polars()
    sums = pred.group_by("row").agg(pl.col("est").sum()).sort("row")["est"]
    np.testing.assert_allclose(sums, 1.0, rtol=0, atol=1e-15)
    resp = response_of(fit)
    grads = resp.row_grads(_design_x(PROFILES), 0.0).sum(axis=1)
    sd_sum = np.sqrt(np.maximum(delta_var(grads, fit.covariance), 0))
    assert (sd_sum < 1e-12 * np.sqrt(np.diag(fit.covariance)).max()).all()


def test_margins_over_outcomes_sum_to_one_and_effects_to_zero(fits):
    fit = fits("clus1_probit")
    pm = fit.margins(at={"stype": None}).to_polars()
    np.testing.assert_allclose(
        pm.group_by("stype").agg(pl.col("est").sum())["est"], 1.0, atol=1e-15
    )
    for m in fit.margins(variables=["avg.ed", "stype"]):
        f = m.to_polars()
        keys = ["contrast"] if "contrast" in f.columns else ["term"]
        np.testing.assert_allclose(f.group_by(keys).agg(pl.col("est").sum())["est"], 0, atol=1e-15)


def test_predict_and_margins_agree_at_a_row(fits):
    fit = fits("where_logit")
    row = PROFILES.row(1, named=True)
    pred = fit.predict(PROFILES.slice(1, 1)).to_polars()
    cell = (row["avg.ed"], row["mobility"], row["stype"])
    marg = fit.margins(at={("avg.ed", "mobility", "stype"): [cell]}).to_polars()
    assert pred["level"].to_list() == marg["outcome"].to_list() == [1, 2, 3, 4]
    for col in ("est", "se"):
        np.testing.assert_allclose(marg[col], pred[col], rtol=1e-13, err_msg=col)
    # A bound is est -/+ t * se: the difference loses relative accuracy near zero.
    for col in ("lci", "uci"):
        np.testing.assert_allclose(marg[col], pred[col], rtol=0, atol=1e-13, err_msg=col)


def test_level_varies_fastest_in_predict(fits):
    fit = fits("clus1_logit")
    out = fit.predict(PROFILES).to_polars()
    assert out.columns[:4] == ["row", "y_var", "level", "est"]
    assert out["row"].to_list() == [0] * 4 + [1] * 4 + [2] * 4
    assert out["level"].to_list() == [1, 2, 3, 4] * 3
    assert out["df"].unique().to_list() == [fit.cuts[0].wald.df]
    assert len(fit.predict(PROFILES)) == 12


def test_outcome_varies_fastest_in_margins(fits):
    fit = fits("clus1_logit")
    out = fit.margins(at={"stype": None}).to_polars()
    assert out.columns[:4] == ["term", "y_var", "stype", "outcome"]
    assert out["stype"].to_list() == ["E"] * 4 + ["H"] * 4 + ["M"] * 4
    assert out["outcome"].to_list() == [1, 2, 3, 4] * 3
    ame = fit.margins(variables="stype").to_polars()
    assert ame["contrast"].to_list() == ["H - E"] * 4 + ["M - E"] * 4


# ---------------------------------------------------------------------------
# outcome=
# ---------------------------------------------------------------------------


def _labelled() -> svy.glm.OrdinalFit:
    s = _clus1()
    s.meta.set_value_labels({"mealcat": {1: "low", 2: "mid", 3: "high", 4: "top"}})
    return s.glm.ordinal("mealcat", x=X, drop_nulls=True)


def test_outcome_by_code_or_label_selects_in_level_order(fits):
    fit, lab = fits("clus1_logit"), _labelled()
    full = fit.margins(at={"avg.ed": [3.0]}).to_polars()
    by_code = fit.margins(at={"avg.ed": [3.0]}, outcome=[4, 2]).to_polars()
    by_label = lab.margins(at={"avg.ed": [3.0]}, outcome=["top", 2]).to_polars()
    assert by_code["outcome"].to_list() == by_label["outcome"].to_list() == [2, 4]
    want = full.filter(pl.col("outcome").is_in([2, 4]))
    for got in (by_code, by_label):
        np.testing.assert_array_equal(got["est"], want["est"])
        np.testing.assert_array_equal(got["se"], want["se"])
    assert fit.margins(variables="avg.ed", outcome=3).to_polars()["outcome"].to_list() == [3]


@pytest.mark.parametrize(
    "outcome,names",
    [(5, "[5]"), ("top", "['top']"), ([1, "none", 9], "['none', 9]"), (True, "[True]")],
)
def test_unknown_outcome_raises_naming_it(fits, outcome, names):
    with pytest.raises(ModelError) as err:
        fits("clus1_logit").margins(variables="avg.ed", outcome=outcome)
    e = err.value
    assert isinstance(e, ValueError)
    assert e.code == Code.MARGINS_UNKNOWN_OUTCOME
    assert e.where == "OrdinalFit.margins" and e.param == "outcome"
    assert names in str(e)
    assert e.expected == [1, 2, 3, 4]


def test_empty_outcome_raises(fits):
    with pytest.raises(ModelError) as err:
        fits("clus1_logit").margins(variables="avg.ed", outcome=[])
    assert err.value.code == Code.MARGINS_UNKNOWN_OUTCOME
    assert "selects no level" in str(err.value)


def test_glm_margins_has_no_outcome():
    s = _clus1()
    glm = s.glm.continuous("api00", x=["avg.ed"], drop_nulls=True)
    with pytest.raises(TypeError, match="outcome"):
        glm.margins(variables="avg.ed", outcome=1)
    m = glm.margins(variables="avg.ed")
    assert m.outcome is None and "outcome" not in m.to_polars().columns
    pred = glm.predict(PROFILES)
    assert pred.level is None and "level" not in pred.to_polars().columns


def test_predict_errors(fits):
    fit = fits("clus1_logit")
    with pytest.raises(ModelError) as err:
        fit.predict(PROFILES.to_dict(as_series=False))
    assert err.value.code == Code.INVALID_TYPE
    with pytest.raises(ModelError) as err:
        fit.predict(PROFILES.drop("mobility"))
    assert err.value.code == Code.PRED_COLUMN_MISSING and "mobility" in str(err.value)
    with pytest.raises(UsageError) as err:
        fit.predict(PROFILES, alpha=1.5)
    assert err.value.code == Code.INVALID_RANGE and err.value.param == "alpha"


def test_alpha_sets_the_interval(fits):
    fit = fits("clus1_logit")
    pred = fit.predict(PROFILES, alpha=0.1)
    q = stats.t.ppf(0.95, fit.cuts[0].wald.df)
    np.testing.assert_allclose(pred.uci, pred.est + q * pred.se, rtol=1e-12)
    m = fit.margins(at={"avg.ed": [3.0]}, alpha=0.1)
    assert m.alpha == 0.1
    np.testing.assert_allclose(m.lci, m.est - q * m.se, rtol=1e-12)


# ---------------------------------------------------------------------------
# Separation
# ---------------------------------------------------------------------------


def _separated() -> svy.glm.OrdinalFit:
    """g == 'c' is always at the top level: g_c is not identified."""
    rng = np.random.default_rng(7)
    n = 240
    x = rng.normal(size=n)
    g = np.repeat(["a", "b", "c"], n // 3)
    latent = 0.8 * x + 0.5 * (g == "b") + rng.logistic(size=n)
    y = 1 + (latent > -1).astype(np.int64) + (latent > 0.5) + (latent > 1.5)
    y[g == "c"] = 4
    psu = np.repeat(np.arange(24), n // 24)
    df = pl.DataFrame(
        {"y": y, "x": x, "g": g, "psu": psu, "st": psu // 6, "w": rng.uniform(1, 3, n)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w")).glm.ordinal(
            "y", x=["x", svy.Cat("g")]
        )


def test_separation_gives_nan_only_where_the_gradient_touches_it():
    fit = _separated()
    est = {c.term: c.est for c in fit.coefs + fit.cuts}
    assert math.isnan(fit.coefs[2].se)
    # A g == 'c' row whose eta sits on the middle cut is off the boundary: it depends on g_c.
    x_mid = (est["2|3"] - est["g_c"]) / est["x"]
    new = pl.DataFrame({"x": [0.0, 0.0, 0.0, x_mid], "g": ["a", "b", "c", "c"]})
    out = fit.predict(new).to_polars()
    se = {r: out.filter(pl.col("row") == r)["se"].to_numpy() for r in range(4)}
    assert np.isfinite(se[0]).all() and np.isfinite(se[1]).all() and (se[0] > 1e-3).all()
    # Observed g == 'c' rows sit at the top level, where every density has collapsed.
    assert np.isfinite(se[2]).all() and (se[2] < 1e-12).all()
    assert np.isnan(se[3]).all()
    assert out["est"].is_finite().all()

    pm = fit.margins(at={("x", "g"): [(0.0, "a"), (x_mid, "c")]}).to_polars()
    assert pm.filter(pl.col("g") == "a")["se"].is_finite().all()
    assert pm.filter(pl.col("g") == "c")["se"].is_nan().all()
    for m in fit.margins(variables=["x", "g"]):
        assert np.isfinite(m.se).all()


# ---------------------------------------------------------------------------
# Serialization and printing
# ---------------------------------------------------------------------------


def test_round_trip(fits):
    fit = fits("jk1_logit")
    for result in (
        fit.predict(PROFILES),
        fit.margins(at={"stype": None}, outcome=[1, 4]),
        fit.margins(variables=["avg.ed", "stype"]),
    ):
        data = from_json(to_json(result))
        assert_frame_equal(to_polars(data), result.to_polars())
    pred = from_json(to_json(fit.predict(PROFILES)))
    assert pred.kind == "glm_pred" and pred.level == [1, 2, 3, 4] * 3
    marg = from_json(to_json(fit.margins(at={"stype": None}, outcome=[1, 4])))
    assert marg.kind == "glm_margins" and marg.outcome == [1, 4] * 3


def test_older_payloads_have_no_level_or_outcome():
    from svy.serialize import GLMMarginsData, GLMPredData

    assert GLMPredData(df=1.0, alpha=0.05, est=[], se=[], lci=[], uci=[]).level is None
    m = GLMMarginsData(
        y="y", term="x", est=[], se=[], lci=[], uci=[], df=1.0, alpha=0.05, margin_type="ame"
    )
    assert m.outcome is None


def test_printing(fits):
    fit = fits("clus1_logit")
    pred = fit.predict(PROFILES)
    text = str(pred)
    assert "Predicted probabilities (95% CI)" in text
    probs = pred.to_polars().filter(pl.col("level") == 2)["est"].mean()
    assert "P(2)" in text and f"{probs:.4f}" in text
    assert repr(pred) == "GLMPred(n=12, 95% CI, df=10.0, 4 levels)"
    plain = pred.__plain_str__()
    assert plain.splitlines()[0] == "Predicted probabilities (95% CI)"
    assert "n         : 3" in plain

    m = fit.margins(at={"stype": None}, outcome=[1, 4])
    text = str(m)
    assert "Outcome" in text and "stype" in text
    assert m.__plain_str__().splitlines()[2].split() == [
        "stype",
        "Outcome",
        "Margin",
        "SE",
        "95%",
        "CI",
    ]
    assert repr(m) == "GLMMargins(term='stype', n=6, 95% CI, type=predictive)"


def test_predict_on_no_rows_and_one_row(fits):
    fit = fits("clus1_logit")
    empty = fit.predict(PROFILES.clear())
    assert len(empty) == 0
    out = empty.to_polars()
    assert out.height == 0 and out.schema["level"] == pl.Int64
    assert "│ n  0  DF" in str(empty)
    one = fit.predict(PROFILES.head(1)).to_polars()
    assert one["row"].to_list() == [0] * 4 and one["est"].sum() == pytest.approx(1, abs=1e-15)
