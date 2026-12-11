# tests/svy/glm/test_glm_multinomial_margins.py
"""
MultinomialFit.predict() and margins() against Stata's predict / margins after svy: mlogit, and
an independent probability model built here from scipy's softmax with central-difference
gradients.

References: scripts/gen_stata_multinomial_margins.do (StataNow 18), on the model and data of
test_glm_multinomial_parity.py.
"""

from __future__ import annotations

import math
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats
from scipy.special import softmax

import svy

from svy.core.repwgts import JackknifeWgts
from svy.errors import Code, ModelError, UsageError
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA_DIR = Path(__file__).parents[2] / "test_data"
STATA_REF = pl.read_csv(Path(__file__).parent / "multinomial_margins_stata_reference.csv")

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
    return df.with_columns(mealcat3=1 + (meals > 33).cast(pl.Int64) + (meals > 66))


def _clus1() -> svy.Sample:
    return svy.Sample(_load("apiclus1.csv"), svy.Design(psu="dnum", wgt="pw", pop_size="fpc"))


def _fit(case: str) -> svy.glm.MultinomialFit:
    kw: dict = {"drop_nulls": True}
    y: str | svy.Cat = "mealcat3"
    if case == "jk1":
        df = _load("ordinal_api_rep_10122026.csv").filter(pl.col("design") == "jk1")
        d = svy.Design(psu="dnum", wgt="pw", rep_wgts=JackknifeWgts(prefix="jk", n_reps=15))
        return svy.Sample(df, d).glm.multinomial(y, x=X, method="replication", **kw)
    if case == "where":
        kw["where"] = svy.col("sch.wide") == "Yes"
    if case == "base3":
        y = svy.Cat("mealcat3", ref=3)
    if case == "noint":
        kw["intercept"] = False
    return _clus1().glm.multinomial(y, x=X, **kw)


@pytest.fixture(scope="module")
def fits():
    cache: dict[str, svy.glm.MultinomialFit] = {}

    def get(case: str) -> svy.glm.MultinomialFit:
        if case not in cache:
            cache[case] = _fit(case)
        return cache[case]

    return get


def _svy_query(fit: svy.glm.MultinomialFit, query: str, outcome: int) -> pl.DataFrame:
    """The svy call matching each Stata query, for one outcome."""
    if query == "pred":
        return fit.predict(PROFILES).to_polars().filter(pl.col("level") == outcome)
    if query == "stype":
        return fit.margins(at={"stype": None}, outcome=outcome).to_polars()
    if query == "avged":
        return fit.margins(at={"avg.ed": [2, 3.5]}, outcome=outcome).to_polars()
    if query == "dydx":
        ames = fit.margins(variables=["avg.ed", "mobility", "stype"], outcome=outcome)
        return ames.to_polars()
    assert query == "cond"
    return fit.margins(at={"stype": None}, variables="avg.ed", outcome=outcome).to_polars()


STATA_CASES = STATA_REF.select("case", "query").unique(maintain_order=True).rows()


@pytest.mark.parametrize("case,query", STATA_CASES, ids=[f"{c}-{q}" for c, q in STATA_CASES])
def test_matches_stata_margins(fits, case, query):
    fit = fits(case)
    ref = STATA_REF.filter((pl.col("case") == case) & (pl.col("query") == query))
    for outcome in (1, 2, 3):
        want = ref.filter(pl.col("outcome") == outcome)
        got = _svy_query(fit, query, outcome)
        assert got.height == want.height
        np.testing.assert_allclose(got["est"], want["est"], rtol=RTOL, err_msg=f"est {outcome}")
        np.testing.assert_allclose(got["se"], want["se"], rtol=RTOL, err_msg=f"se {outcome}")


def test_stata_cases_cover_designs_base_and_intercept():
    assert set(STATA_REF["case"]) == {"clus1", "where", "jk1", "base3", "noint"}
    assert set(STATA_REF["query"]) == {"pred", "stype", "avged", "dydx", "cond"}


# ---------------------------------------------------------------------------
# An independent model: scipy's softmax, central differences
# ---------------------------------------------------------------------------

# Five-point central differences: truncation ~(h deta/dh)^4 and rounding ~eps / h stay below
# 1e-9 at h = 1e-4 in theta; in mobility, whose slopes are ~0.1, h = 0.05 keeps the nested
# difference (an AME's gradient) clear of rounding.
H_THETA, H_X = 1e-4, 0.05


def _diff(fun, step, h):
    return (8 * (fun(step) - fun(-step)) - (fun(2 * step) - fun(-2 * step))) / (12 * h)


def _design_x(df: pl.DataFrame, intercept: bool) -> np.ndarray:
    cols = [
        df["avg.ed"].to_numpy(),
        df["mobility"].to_numpy(),
        (df["stype"] == "H").to_numpy(),
        (df["stype"] == "M").to_numpy(),
    ]
    if intercept:
        cols.insert(0, np.ones(df.height))
    return np.column_stack(cols).astype(float)


def _theta(fit: svy.glm.MultinomialFit) -> np.ndarray:
    return fit.to_polars()["est"].to_numpy()


def _probs(fit: svy.glm.MultinomialFit, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """n x 3 level probabilities in level order, the base's linear predictor zero."""
    k = x.shape[1]
    eta = np.zeros((len(x), len(fit.levels)))
    for i, outcome in enumerate(fit.coefs):
        eta[:, fit.levels.index(outcome)] = x @ theta[i * k : (i + 1) * k]
    return softmax(eta, axis=1)


def _jacobian(fun, theta: np.ndarray) -> np.ndarray:
    cols = []
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = H_THETA
        cols.append(_diff(lambda d: fun(theta + d), step, H_THETA))
    return np.stack(cols, axis=-1)


def _delta_se(jac: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...p,pq,...q->...", jac, cov, jac))


INDEPENDENT = ["clus1", "base3", "noint"]


@pytest.mark.parametrize("case", INDEPENDENT)
def test_predict_against_independent_model(fits, case):
    fit = fits(case)
    theta = _theta(fit)
    x = _design_x(PROFILES, intercept=case != "noint")
    pred = fit.predict(PROFILES)
    np.testing.assert_allclose(pred.est, _probs(fit, theta, x).ravel(), rtol=1e-12)
    jac = _jacobian(lambda t: _probs(fit, t, x), theta)
    np.testing.assert_allclose(pred.se, _delta_se(jac, fit.covariance).ravel(), rtol=RTOL)
    q = stats.t.ppf(0.975, 14)
    np.testing.assert_allclose(pred.lci, pred.est - q * pred.se, rtol=1e-12)
    np.testing.assert_allclose(pred.uci, pred.est + q * pred.se, rtol=1e-12)


@pytest.mark.parametrize("case", INDEPENDENT)
def test_margins_against_independent_model(fits, case):
    fit = fits(case)
    theta = _theta(fit)
    df = _load("apiclus1.csv").filter(pl.col("avg.ed").is_not_null())
    w = df["pw"].to_numpy()
    x = _design_x(df, intercept=case != "noint")
    col = {"avg.ed": 1, "mobility": 2} if case != "noint" else {"avg.ed": 0, "mobility": 1}

    def predictive(t, value):
        xc = x.copy()
        xc[:, col["avg.ed"]] = value
        return w @ _probs(fit, t, xc) / w.sum()

    pm = fit.margins(at={"avg.ed": [2.0, 3.5]})
    want = np.concatenate([predictive(theta, v) for v in (2.0, 3.5)])
    jac = np.concatenate([_jacobian(lambda t: predictive(t, v), theta) for v in (2.0, 3.5)])
    np.testing.assert_allclose(pm.est, want, rtol=1e-12)
    np.testing.assert_allclose(pm.se, _delta_se(jac, fit.covariance), rtol=RTOL)

    def ame(t):
        def shifted(d):
            xs = x.copy()
            xs[:, col["mobility"]] += d
            return w @ _probs(fit, t, xs) / w.sum()

        return _diff(shifted, H_X, H_X)

    eff = fit.margins(variables="mobility")
    np.testing.assert_allclose(eff.est, ame(theta), rtol=1e-8)
    np.testing.assert_allclose(eff.se, _delta_se(_jacobian(ame, theta), fit.covariance), rtol=RTOL)


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["clus1", "where", "jk1", "base3", "noint"])
def test_level_probabilities_sum_to_one_with_no_variance(fits, case):
    from svy.glm._response import response_of
    from svy.glm.glm import delta_var

    fit = fits(case)
    pred = fit.predict(PROFILES).to_polars()
    sums = pred.group_by("row").agg(pl.col("est").sum()).sort("row")["est"]
    np.testing.assert_allclose(sums, 1.0, rtol=0, atol=1e-15)
    grads = response_of(fit).row_grads(_design_x(PROFILES, case != "noint"), 0.0).sum(axis=1)
    sd_sum = np.sqrt(np.maximum(delta_var(grads, fit.covariance), 0))
    assert (sd_sum < 1e-12 * np.sqrt(np.diag(fit.covariance)).max()).all()


def test_margins_over_outcomes_sum_to_one_and_effects_to_zero(fits):
    fit = fits("where")
    pm = fit.margins(at={"stype": None}).to_polars()
    np.testing.assert_allclose(
        pm.group_by("stype").agg(pl.col("est").sum())["est"], 1.0, atol=1e-15
    )
    for m in fit.margins(variables=["avg.ed", "stype"]):
        f = m.to_polars()
        keys = ["contrast"] if "contrast" in f.columns else ["term"]
        np.testing.assert_allclose(f.group_by(keys).agg(pl.col("est").sum())["est"], 0, atol=1e-15)


def test_base_does_not_change_predictions_or_margins(fits):
    # Both fits converge to ~1e-12; the probabilities are the same function of either.
    one, three = fits("clus1"), fits("base3")
    assert (one.base, three.base) == (1, 3)
    pairs = [(one.predict(PROFILES), three.predict(PROFILES))]
    pairs.append((one.margins(at={"stype": None}), three.margins(at={"stype": None})))
    ames = [f.margins(variables=["avg.ed", "stype"]) for f in (one, three)]
    pairs += zip(*ames)
    numbers = ["est", "se", "lci", "uci"]
    for a, b in pairs:
        fa, fb = a.to_polars(), b.to_polars()
        assert_frame_equal(fa.drop(numbers), fb.drop(numbers))
        for col in numbers:
            np.testing.assert_allclose(fa[col], fb[col], rtol=1e-10, err_msg=col)


def test_predict_and_margins_agree_at_a_row(fits):
    fit = fits("where")
    row = PROFILES.row(1, named=True)
    pred = fit.predict(PROFILES.slice(1, 1)).to_polars()
    cell = (row["avg.ed"], row["mobility"], row["stype"])
    marg = fit.margins(at={("avg.ed", "mobility", "stype"): [cell]}).to_polars()
    assert pred["level"].to_list() == marg["outcome"].to_list() == [1, 2, 3]
    for col in ("est", "se", "lci", "uci"):
        np.testing.assert_allclose(marg[col], pred[col], rtol=1e-13, err_msg=col)


def test_every_level_the_base_included_varies_fastest(fits):
    fit = fits("base3")
    out = fit.predict(PROFILES).to_polars()
    assert out.columns[:4] == ["row", "y_var", "level", "est"]
    assert out["row"].to_list() == [0] * 3 + [1] * 3 + [2] * 3
    assert out["level"].to_list() == [1, 2, 3] * 3
    assert out["df"].unique().to_list() == [14.0]
    m = fit.margins(at={"stype": None}).to_polars()
    assert m.columns[:4] == ["term", "y_var", "stype", "outcome"]
    assert m["outcome"].to_list() == [1, 2, 3] * 3
    ame = fit.margins(variables="stype").to_polars()
    assert ame["contrast"].to_list() == ["H - E"] * 3 + ["M - E"] * 3


def test_text_outcome_levels():
    fit = _clus1().glm.multinomial("stype", x=["avg.ed", "meals"], drop_nulls=True)
    new = pl.DataFrame({"avg.ed": [3.0, 2.0], "meals": [50, 20]})
    out = fit.predict(new).to_polars()
    assert out.schema["level"] == pl.String
    assert out["level"].to_list() == ["E", "H", "M"] * 2
    m = fit.margins(variables="meals", outcome=["M", "E"]).to_polars()
    assert m["outcome"].to_list() == ["E", "M"]


# ---------------------------------------------------------------------------
# outcome=
# ---------------------------------------------------------------------------


def _labelled() -> svy.glm.MultinomialFit:
    s = _clus1()
    s.meta.set_value_labels({"mealcat3": {1: "low", 2: "mid", 3: "high"}})
    return s.glm.multinomial(svy.Cat("mealcat3", ref="mid"), x=X, drop_nulls=True)


def test_outcome_by_code_or_label_selects_in_level_order(fits):
    fit, lab = fits("clus1"), _labelled()
    assert lab.base == 2
    full = fit.margins(at={"avg.ed": [3.0]}).to_polars()
    by_code = fit.margins(at={"avg.ed": [3.0]}, outcome=[3, 1]).to_polars()
    by_label = lab.margins(at={"avg.ed": [3.0]}, outcome=["high", 1]).to_polars()
    assert by_code["outcome"].to_list() == by_label["outcome"].to_list() == [1, 3]
    want = full.filter(pl.col("outcome").is_in([1, 3]))
    np.testing.assert_array_equal(by_code["est"], want["est"])
    np.testing.assert_array_equal(by_code["se"], want["se"])
    # A different base: the same numbers, to its convergence.
    np.testing.assert_allclose(by_label["est"], want["est"], rtol=1e-10)
    np.testing.assert_allclose(by_label["se"], want["se"], rtol=1e-10)
    base = lab.margins(variables="avg.ed", outcome="mid").to_polars()
    assert base["outcome"].to_list() == [2]


@pytest.mark.parametrize(
    "outcome,names",
    [(4, "[4]"), ("top", "['top']"), ([1, "none", 9], "['none', 9]"), (True, "[True]")],
)
def test_unknown_outcome_raises_naming_it(fits, outcome, names):
    with pytest.raises(ModelError) as err:
        fits("clus1").margins(variables="avg.ed", outcome=outcome)
    e = err.value
    assert isinstance(e, ValueError)
    assert e.code == Code.MARGINS_UNKNOWN_OUTCOME
    assert e.where == "MultinomialFit.margins" and e.param == "outcome"
    assert names in str(e)
    assert e.expected == [1, 2, 3]


def test_empty_outcome_raises(fits):
    with pytest.raises(ModelError) as err:
        fits("clus1").margins(variables="avg.ed", outcome=[])
    assert err.value.code == Code.MARGINS_UNKNOWN_OUTCOME
    assert "selects no level" in str(err.value)


def test_predict_errors(fits):
    fit = fits("clus1")
    with pytest.raises(ModelError) as err:
        fit.predict(PROFILES.to_dict(as_series=False))
    assert err.value.code == Code.INVALID_TYPE
    with pytest.raises(ModelError) as err:
        fit.predict(PROFILES.drop("mobility"))
    assert err.value.code == Code.PRED_COLUMN_MISSING and "mobility" in str(err.value)
    with pytest.raises(ModelError) as err:
        fit.predict(PROFILES.with_columns(stype=pl.lit("X")))
    assert err.value.code == Code.PRED_UNKNOWN_LEVEL
    with pytest.raises(UsageError) as err:
        fit.predict(PROFILES, alpha=1.5)
    assert err.value.code == Code.INVALID_RANGE and err.value.param == "alpha"
    assert err.value.where == "MultinomialFit.predict"


def test_margins_errors(fits):
    fit = fits("clus1")
    with pytest.raises(ModelError) as err:
        fit.margins(variables="meals")
    assert err.value.code == Code.MARGINS_UNKNOWN_VARIABLE
    with pytest.raises(UsageError) as err:
        fit.margins(variables="avg.ed", alpha=0)
    assert err.value.code == Code.INVALID_RANGE and err.value.where == "MultinomialFit.margins"


def test_alpha_sets_the_interval(fits):
    fit = fits("clus1")
    pred = fit.predict(PROFILES, alpha=0.1)
    q = stats.t.ppf(0.95, 14)
    np.testing.assert_allclose(pred.uci, pred.est + q * pred.se, rtol=1e-12)
    m = fit.margins(at={"avg.ed": [3.0]}, alpha=0.1)
    assert m.alpha == 0.1
    np.testing.assert_allclose(m.lci, m.est - q * m.se, rtol=1e-12)


# ---------------------------------------------------------------------------
# Separation
# ---------------------------------------------------------------------------


def _separated() -> svy.glm.MultinomialFit:
    """g == 'c' never reaches level 3: that equation's g_c is not identified."""
    rng = np.random.default_rng(7)
    n = 240
    x = rng.normal(size=n)
    g = np.repeat(["a", "b", "c"], n // 3)
    eta = np.column_stack(
        [np.zeros(n), 0.3 + 0.8 * x + 0.5 * (g == "b"), -0.2 - 0.6 * x + 0.4 * (g == "b")]
    )
    p = softmax(eta, axis=1)
    u = rng.uniform(size=n)
    y = 1 + (u > p[:, 0]).astype(np.int64) + (u > p[:, 0] + p[:, 1])
    y[(g == "c") & (y == 3)] = 2
    psu = np.repeat(np.arange(24), n // 24)
    df = pl.DataFrame(
        {"y": y, "x": x, "g": g, "psu": psu, "st": psu // 6, "w": rng.uniform(1, 3, n)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w")).glm.multinomial(
            "y", x=["x", svy.Cat("g")]
        )


def test_separation_gives_nan_only_where_the_gradient_touches_it():
    fit = _separated()
    est = dict(zip(fit.keys(), fit.to_polars()["est"]))
    assert math.isnan(fit.coefs[3][3].se) and fit.coefs[3][3].term == "g_c"
    # A g == 'c' row where level 3's linear predictor is back at the base's.
    x_tie = -(est[(3, "_intercept_")] + est[(3, "g_c")]) / est[(3, "x")]
    new = pl.DataFrame({"x": [0.0, 0.0, 0.0, x_tie], "g": ["a", "b", "c", "c"]})
    out = fit.predict(new).to_polars()
    se = {r: out.filter(pl.col("row") == r)["se"].to_numpy() for r in range(4)}
    assert np.isfinite(se[0]).all() and np.isfinite(se[1]).all() and (se[0] > 1e-3).all()
    # Observed g == 'c' rows put level 3 at probability ~0, where its gradient has collapsed.
    assert np.isfinite(se[2]).all()
    # At the tie levels 1 and 3 depend on g_c; level 2 is at ~0 there.
    assert np.isnan(se[3][[0, 2]]).all() and np.isfinite(se[3][1])
    assert out["est"].is_finite().all()

    pm = fit.margins(at={("x", "g"): [(0.0, "a"), (x_tie, "c")]}).to_polars()
    assert pm.filter(pl.col("g") == "a")["se"].is_finite().all()
    assert pm.filter(pl.col("g") == "c")["se"].is_nan().to_list() == [True, False, True]
    for m in fit.margins(variables=["x", "g"]):
        assert np.isfinite(m.se).all()


# ---------------------------------------------------------------------------
# Serialization and printing
# ---------------------------------------------------------------------------


def test_round_trip(fits):
    fit = fits("jk1")
    for result in (
        fit.predict(PROFILES),
        fit.margins(at={"stype": None}, outcome=[1, 3]),
        fit.margins(variables=["avg.ed", "stype"]),
    ):
        data = from_json(to_json(result))
        assert_frame_equal(to_polars(data), result.to_polars())
    pred = from_json(to_json(fit.predict(PROFILES)))
    assert pred.kind == "glm_pred" and pred.level == [1, 2, 3] * 3
    marg = from_json(to_json(fit.margins(at={"stype": None}, outcome=[1, 3])))
    assert marg.kind == "glm_margins" and marg.outcome == [1, 3] * 3


def test_round_trip_of_the_fit_keeps_no_rows(fits):
    data = from_json(to_json(fits("clus1")))
    assert not hasattr(data, "_rows") and not hasattr(data, "margins")


def test_printing(fits):
    fit = fits("clus1")
    pred = fit.predict(PROFILES)
    text = str(pred)
    assert "Predicted probabilities (95% CI)" in text
    probs = pred.to_polars().filter(pl.col("level") == 3)["est"].mean()
    assert "P(3)" in text and f"{probs:.4f}" in text
    assert repr(pred) == "GLMPred(n=9, 95% CI, df=14.0, 3 levels)"
    plain = pred.__plain_str__()
    assert plain.splitlines()[0] == "Predicted probabilities (95% CI)"
    assert "n         : 3" in plain

    m = fit.margins(at={"stype": None}, outcome=[1, 3])
    assert "Outcome" in str(m) and "stype" in str(m)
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
    fit = fits("clus1")
    empty = fit.predict(PROFILES.clear())
    assert len(empty) == 0
    out = empty.to_polars()
    assert out.height == 0 and out.schema["level"] == pl.Int64
    one = fit.predict(PROFILES.head(1)).to_polars()
    assert one["row"].to_list() == [0] * 3 and one["est"].sum() == pytest.approx(1, abs=1e-15)
