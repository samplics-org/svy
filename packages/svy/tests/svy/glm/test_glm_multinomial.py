# tests/svy/glm/test_glm_multinomial.py
"""glm.multinomial(): the outcome and its base, errors, separation, and the MultinomialFit result."""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import polars as pl
import pytest

from scipy import stats

import svy

from svy.core.repwgts import JackknifeWgts
from svy.errors import Code, ExperimentalWarning, ModelError
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 240


def _frame(seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    g = np.repeat(["a", "b", "c"], N // 3)
    u = rng.gumbel(size=(N, 3)) + np.column_stack(
        [np.zeros(N), 0.3 + 0.8 * x + 0.5 * (g == "b"), -0.2 - 0.6 * x + 0.7 * (g == "c")]
    )
    psu = np.repeat(np.arange(24), N // 24)
    return pl.DataFrame(
        {
            "y": u.argmax(axis=1) + 1,
            "x": x,
            "g": g,
            "psu": psu,
            "st": psu // 6,
            "w": rng.uniform(1, 3, N),
        }
    )


def _sample(df: pl.DataFrame | None = None) -> svy.Sample:
    return svy.Sample(_frame() if df is None else df, svy.Design(stratum="st", psu="psu", wgt="w"))


@pytest.fixture(scope="module")
def fit() -> svy.glm.MultinomialFit:
    return _sample().glm.multinomial("y", x=["x", svy.Cat("g")])


def _est(fit) -> np.ndarray:
    return np.array([c.est for rows in fit.coefs.values() for c in rows])


def _se(fit) -> np.ndarray:
    return np.array([c.se for rows in fit.coefs.values() for c in rows])


def _raises(kind, code, call, *, says):
    with pytest.raises(ModelError) as err:
        call()
    assert isinstance(err.value, kind)
    assert err.value.code == code
    assert err.value.where == "GLM.multinomial"
    for text in says:
        assert text in str(err.value)
    return err.value


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


def test_one_equation_per_non_base_level(fit):
    assert fit.base == 1 and fit.levels == (1, 2, 3)
    assert list(fit.coefs) == [2, 3]
    terms = ["_intercept_", "x", "g_b", "g_c"]
    assert [[c.term for c in rows] for rows in fit.coefs.values()] == [terms, terms]
    assert fit.keys() == [(2, t) for t in terms] + [(3, t) for t in terms]
    assert fit.covariance.shape == (8, 8)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.covariance)), _se(fit), rtol=1e-15)


def test_df_is_the_design_df(fit):
    """24 PSUs in 4 strata: 20, with no coefficient subtracted (Stata's svy: mlogit)."""
    rows = [c for rows in fit.coefs.values() for c in rows]
    assert {c.wald.df for c in rows} == {20.0}
    st = fit.stats
    assert (st.wald.df_num, st.wald.df_den) == (6, 20)
    assert (st.wald_adj.df_num, st.wald_adj.df_den) == (6, 15)


def test_intervals_and_tests_from_the_t_reference(fit):
    t = stats.t.ppf(0.975, 20)
    for c in (c for rows in fit.coefs.values() for c in rows):
        assert c.lci == pytest.approx(c.est - t * c.se, rel=1e-14)
        assert c.uci == pytest.approx(c.est + t * c.se, rel=1e-14)
        assert c.wald.p_value == pytest.approx(2 * stats.t.sf(abs(c.est / c.se), 20), rel=1e-12)


def test_slope_wald_tests_follow_their_formulas(fit):
    slopes = [i for i, (_, t) in enumerate(fit.keys()) if t != "_intercept_"]
    b = _est(fit)[slopes]
    f = b @ np.linalg.solve(fit.covariance[np.ix_(slopes, slopes)], b) / 6
    assert fit.stats.wald.value == pytest.approx(f, rel=1e-12)
    assert fit.stats.wald_adj.value == pytest.approx(f * 15 / 20, rel=1e-12)
    assert fit.stats.wald_adj.p_value == pytest.approx(stats.f.sf(f * 15 / 20, 6, 15), rel=1e-10)


def test_null_model_intercepts_are_the_log_share_ratios():
    df = _frame()
    f = _sample(df).glm.multinomial("y")
    share = df.group_by("y").agg(pl.col("w").sum()).sort("y")["w"].to_numpy()
    np.testing.assert_allclose(_est(f), np.log(share[1:] / share[0]), rtol=1e-9)
    assert f.stats.wald.df_num == 0 and f.stats.wald.value == 0.0


def test_another_base_changes_only_the_parametrisation(fit):
    """beta_j against base 2 is beta_j - beta_2 against base 1; the model is the same."""
    f2 = _sample().glm.multinomial(svy.Cat("y", ref=2), x=["x", svy.Cat("g")])
    assert f2.base == 2 and list(f2.coefs) == [1, 3]
    b = dict(zip(fit.keys(), _est(fit)))
    terms = [c.term for c in fit.coefs[2]]
    want_1 = [-b[(2, t)] for t in terms]
    want_3 = [b[(3, t)] - b[(2, t)] for t in terms]
    np.testing.assert_allclose(_est(f2), want_1 + want_3, rtol=1e-7, atol=1e-9)
    # SEs of the differences from the base-1 covariance.
    k = len(terms)
    lin = np.hstack([-np.eye(k), np.eye(k)])
    var_3 = np.diag(lin @ fit.covariance @ lin.T)
    np.testing.assert_allclose(
        _se(f2), np.sqrt(np.r_[np.diag(fit.covariance)[:k], var_3]), rtol=1e-6
    )
    assert f2.stats.deviance == pytest.approx(fit.stats.deviance, rel=1e-10)
    assert f2.stats.wald.value == pytest.approx(fit.stats.wald.value, rel=1e-7)
    assert f2.term_test("g").value == pytest.approx(fit.term_test("g").value, rel=1e-7)


def test_contrast_across_equations_is_the_other_base(fit):
    f2 = _sample().glm.multinomial(svy.Cat("y", ref=2), x=["x", svy.Cat("g")])
    c = fit.contrast(svy.estd(3, "x") - svy.estd(2, "x"))
    (row,) = c.to_polars().iter_rows(named=True)
    want = f2.coefs[3][1]
    assert row["est"] == pytest.approx(want.est, rel=1e-7)
    assert row["se"] == pytest.approx(want.se, rel=1e-6)
    assert row["p_value"] == pytest.approx(want.wald.p_value, rel=1e-5)


def test_without_intercept():
    f = _sample().glm.multinomial("y", x=["x", svy.Cat("g")], intercept=False)
    assert f.keys() == [(o, t) for o in (2, 3) for t in ("x", "g_b", "g_c")]
    assert f.stats.wald.df_num == 6  # every coefficient is a slope
    assert f.stats.deviance > _sample().glm.multinomial("y", x=["x", svy.Cat("g")]).stats.deviance


def test_string_outcome_sorts_its_levels():
    df = _frame().with_columns(pl.col("y").replace_strict({1: "red", 2: "blue", 3: "green"}))
    f = _sample(df).glm.multinomial("y", x=["x"])
    assert f.levels == ("blue", "green", "red") and f.base == "blue"
    g = _sample(df).glm.multinomial(svy.Cat("y", ref="red"), x=["x"])
    assert list(g.coefs) == ["blue", "green"]
    num = _sample().glm.multinomial("y", x=["x"])  # red = 1 is the base there too
    np.testing.assert_allclose(_est(g), _est(num), rtol=1e-12)


def test_enum_outcome_keeps_its_category_order():
    enum = pl.Enum(["red", "blue", "green"])
    df = _frame().with_columns(
        pl.col("y").replace_strict({1: "red", 2: "blue", 3: "green"}).cast(enum)
    )
    f = _sample(df).glm.multinomial("y", x=["x"])
    assert f.levels == ("red", "blue", "green") and f.base == "red"
    np.testing.assert_allclose(_est(f), _est(_sample().glm.multinomial("y", x=["x"])), rtol=1e-12)


def test_value_labels_print_and_codes_stay_the_identity():
    s = _sample()
    s.meta.set_value_labels({"y": {1: "bus", 2: "car", 3: "bike"}})
    f = s.glm.multinomial("y", x=["x"])
    assert list(f.coefs) == [2, 3] and f.base == 1
    plain = f.__plain_str__()
    assert "Base outcome: bus" in plain
    assert "Outcome car:" in plain and "Outcome bike:" in plain
    assert "Outcome car" in str(f)
    df = f.to_polars()
    assert df["outcome"].to_list() == [2, 2, 3, 3]
    assert df["outcome_label"].to_list() == ["car", "car", "bike", "bike"]
    by_label = s.glm.multinomial(svy.Cat("y", ref="car"), x=["x"])
    assert by_label.base == 2 and list(by_label.coefs) == [1, 3]
    c = f.contrast(svy.estd("bike", "x") - svy.estd("car", "x"))
    assert c.to_polars()["est"][0] == pytest.approx(f.coefs[3][1].est - f.coefs[2][1].est)


def test_where_counts_the_domain_psus_in_the_df():
    f = _sample().glm.multinomial("y", x=["x"], where=svy.col("psu") < 18)
    assert f.stats.wald.df_den == 18 - 3  # 18 PSUs in 3 strata
    assert f.where is not None and "where" in f.__plain_str__()


def test_drop_nulls_keeps_rows_out_of_the_fit():
    df = _frame().with_columns(x=pl.when(pl.int_range(N) % 8 == 0).then(None).otherwise("x"))
    f = _sample(df).glm.multinomial("y", x=["x"], drop_nulls=True)
    assert f.stats.n == N - N // 8
    assert f.stats.wald.df_den == 20  # every PSU keeps rows in the fit


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_ord_outcome_points_to_ordinal():
    e = _raises(
        ModelError.TypeError,
        Code.MULTINOMIAL_Y_ORDERED,
        lambda: _sample().glm.multinomial(svy.Ord("y"), x=["x"]),
        says=["svy.Ord('y')", "sample.glm.ordinal(", "svy.Cat('y'"],
    )
    assert e.param == "y"


def test_other_outcome_types_raise():
    _raises(
        ModelError.TypeError,
        Code.INVALID_TYPE,
        lambda: _sample().glm.multinomial(3, x=["x"]),
        says=["a column name or svy.Cat"],
    )


def test_two_levels_point_to_binary():
    df = _frame().with_columns(y=pl.col("y").clip(1, 2))
    _raises(
        ModelError.ValueError,
        Code.MULTINOMIAL_TOO_FEW_LEVELS,
        lambda: _sample(df).glm.multinomial("y", x=["x"]),
        says=["at least 3 levels of 'y'", "2 found: [1, 2]", "sample.glm.binary()"],
    )


def _four_levels() -> pl.DataFrame:
    return _frame().with_columns(
        y=pl.when((pl.col("y") == 3) & (pl.col("x") > 0.5)).then(4).otherwise(pl.col("y"))
    )


def test_levels_counted_in_the_domain():
    """A level present in the data but not in the domain is named."""
    df = _four_levels().with_columns(
        y=pl.when((pl.col("psu") < 6) & (pl.col("y") == 4)).then(3).otherwise(pl.col("y"))
    )
    e = _raises(
        ModelError.ValueError,
        Code.MULTINOMIAL_EMPTY_LEVEL,
        lambda: _sample(df).glm.multinomial("y", x=["x"], where=svy.col("psu") < 6),
        says=["Level(s) [4] of 'y' carry no weight"],
    )
    assert e.got == [4] and e.expected == [1, 2, 3, 4]


def test_zero_weight_level_is_empty():
    df = _four_levels().with_columns(w=pl.when(pl.col("y") == 2).then(0.0).otherwise(pl.col("w")))
    _raises(
        ModelError.ValueError,
        Code.MULTINOMIAL_EMPTY_LEVEL,
        lambda: _sample(df).glm.multinomial("y", x=["x"]),
        says=["Level(s) [2]"],
    )


def test_too_few_levels_counted_in_the_domain():
    _raises(
        ModelError.ValueError,
        Code.MULTINOMIAL_TOO_FEW_LEVELS,
        lambda: _sample().glm.multinomial("y", x=["x"], where=svy.col("y") < 3),
        says=["2 found: [1, 2]"],
    )


def test_unknown_base_raises():
    e = _raises(
        ModelError.ValueError,
        Code.CAT_REF_NOT_FOUND,
        lambda: _sample().glm.multinomial(svy.Cat("y", ref=7), x=["x"]),
        says=["Cat('y', ref=7)", "base outcome"],
    )
    assert e.expected == [1, 2, 3]


def test_no_family_link_or_offset():
    params = inspect.signature(svy.glm.GLM.multinomial).parameters
    assert not {"family", "link", "offset"} & set(params)
    with pytest.raises(TypeError):
        _sample().glm.multinomial("y", x=["x"], offset="x")


@pytest.mark.parametrize(
    ("kw", "param"),
    [({"alpha": 1.5}, "alpha"), ({"tol": 0}, "tol"), ({"max_iter": 0}, "max_iter")],
)
def test_controls_are_checked(kw, param):
    with pytest.raises(svy.errors.SvyError) as err:
        _sample().glm.multinomial("y", x=["x"], **kw)
    assert err.value.param == param and err.value.where == "GLM.multinomial"


def test_not_converged_is_a_finding():
    with pytest.warns(svy.SvyWarning, match=r"\[MULTINOMIAL_NOT_CONVERGED\]"):
        f = _sample().glm.multinomial("y", x=["x"], max_iter=1)
    assert not f.stats.converged and f.stats.iterations == 1
    assert [w.code for w in f.findings if w.code != Code.EXPERIMENTAL] == [
        Code.MULTINOMIAL_NOT_CONVERGED
    ]


# ---------------------------------------------------------------------------
# Separation
# ---------------------------------------------------------------------------


def _separated(df: pl.DataFrame, sample=None, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s = _sample(df) if sample is None else sample
        f = s.glm.multinomial("y", x=["x", svy.Cat("g")], **kw)
    codes = [w.message.code for w in rec if not isinstance(w.message, ExperimentalWarning)]
    return f, codes


def _nan_coef(f, key) -> None:
    j = f.keys().index(key)
    c = f.coefs[key[0]][[r.term for r in f.coefs[key[0]]].index(key[1])]
    for v in (c.se, c.lci, c.uci, c.wald.value, c.wald.p_value):
        assert math.isnan(v)
    assert math.isfinite(c.est)
    assert np.isnan(f.covariance[j]).all() and np.isnan(f.covariance[:, j]).all()


@pytest.mark.filterwarnings(r"ignore:\[MULTINOMIAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_outcome_absent_from_a_level_flags_its_equation_only():
    df = _frame().with_columns(
        y=pl.when((pl.col("g") == "c") & (pl.col("y") == 3)).then(2).otherwise(pl.col("y"))
    )
    f, codes = _separated(df)
    assert codes == [Code.MULTINOMIAL_NOT_CONVERGED, Code.MULTINOMIAL_SEPARATION]
    _nan_coef(f, (3, "g_c"))
    j = f.keys().index((3, "g_c"))
    others = [i for i in range(len(f.keys())) if i != j]
    assert np.isfinite(f.covariance[np.ix_(others, others)]).all()
    assert math.isnan(f.stats.wald.value) and math.isnan(f.stats.wald_adj.p_value)
    (w,) = [w for w in f.findings if w.code == Code.MULTINOMIAL_SEPARATION]
    assert w.detail.startswith("The fit rules out a level of 'y' on 80 of 240 rows")
    assert "predicted perfectly" not in w.detail
    assert "'3:g_c'" in w.detail and "as is the model Wald test" in w.detail
    assert "'y' is never 3 in rows with g == 'c'" in w.hint
    assert w.got == {"not_identified": ["3:g_c"], "boundary_rows": 80}


@pytest.mark.filterwarnings(r"ignore:\[MULTINOMIAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_base_absent_from_a_level_flags_every_equation_but_their_difference():
    df = _frame().with_columns(
        y=pl.when((pl.col("g") == "b") & (pl.col("y") == 1)).then(3).otherwise(pl.col("y"))
    )
    f, codes = _separated(df)
    assert Code.MULTINOMIAL_SEPARATION in codes
    _nan_coef(f, (2, "g_b"))
    _nan_coef(f, (3, "g_b"))
    (w,) = [w for w in f.findings if w.code == Code.MULTINOMIAL_SEPARATION]
    assert w.got["not_identified"] == ["2:g_b", "3:g_b"]
    diff = f.coefs[2][2].est - f.coefs[3][2].est
    assert f"The combination 2:g_b - 3:g_b is identified: {diff:.6g}." in w.detail
    assert "'y' is never 1 in rows with g == 'b'" in w.hint


@pytest.mark.filterwarnings(r"ignore:\[MULTINOMIAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_separation_in_some_replicates_is_unioned():
    """g == 'c' never reaches 3 except on one row: the refit without that row's PSU separates."""
    df = _frame()
    one = (pl.col("g") == "c") & (pl.col("psu") == 20) & (pl.int_range(N) % 10 == 0)
    df = df.with_columns(
        y=pl.when(one)
        .then(3)
        .when((pl.col("g") == "c") & (pl.col("y") == 3))
        .then(2)
        .otherwise(pl.col("y"))
    )
    df = df.with_columns(
        (pl.col("w") * (pl.col("psu") != r) * 24 / 23).alias(f"jk{r + 1}") for r in range(24)
    )
    design = svy.Design(psu="psu", wgt="w", rep_wgts=JackknifeWgts(prefix="jk", n_reps=24))
    f, codes = _separated(df, svy.Sample(df, design), method="replication")
    assert codes == [Code.MULTINOMIAL_SEPARATION]
    _nan_coef(f, (3, "g_c"))
    assert sum(math.isfinite(se) for se in _se(f)) == 7
    (w,) = [w for w in f.findings if w.code == Code.MULTINOMIAL_SEPARATION]
    assert w.got["replicate_refits"] == {"3:g_c": 1}
    assert "a level of 'y' is ruled out on rows that do not have it" in w.detail
    assert "'3:g_c' in 1 of 24" in w.detail


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------


def test_term_test_spans_every_equation(fit):
    got = fit.term_test(svy.Cat("g"))
    idx = [i for i, (_, t) in enumerate(fit.keys()) if t in ("g_b", "g_c")]
    b = _est(fit)[idx]
    f = b @ np.linalg.solve(fit.covariance[np.ix_(idx, idx)], b) / 4
    assert (got.df_num, got.df_den) == (4, 20)
    assert got.value == pytest.approx(f, rel=1e-12)
    assert got.p_value == pytest.approx(stats.f.sf(f, 4, 20), rel=1e-10)
    assert fit.term_test("x").df_num == 2
    with pytest.raises(ModelError) as err:
        fit.term_test("z")
    assert err.value.code == Code.GLM_UNKNOWN_TERM


def test_contrast_keys(fit):
    c = fit.contrast({"x3": {(3, "x"): 1}})
    (row,) = c.to_polars().iter_rows(named=True)
    assert row["est"] == pytest.approx(fit.coefs[3][1].est, rel=1e-15)
    assert row["se"] == pytest.approx(fit.coefs[3][1].se, rel=1e-12)
    with pytest.raises(svy.errors.EstimationError) as err:
        fit.contrast(svy.estd(4, "x"))
    assert err.value.code == Code.CONTRAST_UNKNOWN_KEY


def test_contrast_adds_coefficients_of_one_outcome_named_twice():
    s = _sample()
    s.meta.set_value_labels({"y": {1: "bus", 2: "car", 3: "bike"}})
    f = s.glm.multinomial("y", x=["x"])
    (row,) = f.contrast({(2, "x"): 1, ("car", "x"): 1}).estimates
    want = f.coefs[2][1]
    assert want.term == "x"
    assert (row.est, row.se) == pytest.approx((2 * want.est, 2 * want.se), rel=1e-12)


def test_to_polars_components(fit):
    coefs = fit.to_polars()
    assert coefs.columns == [
        "outcome", "term", "y_var", "est", "se", "lci", "uci", "t", "df", "p_value",
        "base", "where", "variance", "alpha",
    ]  # fmt: skip
    assert coefs["outcome"].to_list() == [2] * 4 + [3] * 4
    assert coefs["outcome"].dtype == coefs["base"].dtype == pl.Int64
    np.testing.assert_array_equal(coefs["est"], _est(fit))
    st = fit.to_polars(component="stats").row(0, named=True)
    assert st["n"] == N and st["converged"] is True and st["base"] == 1
    assert st["f"] == fit.stats.wald.value and st["adj_df_den"] == 15.0
    assert "scale" not in st and "aic" not in st and "r_squared" not in st
    with pytest.raises(ModelError) as err:
        fit.to_polars(component="cuts")
    assert err.value.code == Code.INVALID_CHOICE


def test_exponentiate_gives_relative_risk_ratios(fit):
    ratios = fit.to_polars(exponentiate=True)
    assert "rrr" in ratios.columns and "est" not in ratios.columns
    np.testing.assert_allclose(ratios["rrr"], np.exp(_est(fit)), rtol=1e-15)
    np.testing.assert_allclose(ratios["se"], _se(fit), rtol=0)
    text = fit.style(exponentiate=True).__plain_str__()
    assert "RRR" in text and f"{math.exp(fit.coefs[2][1].est):.5f}" in text
    assert "Relative-risk ratios against the base outcome" in text


def test_printing(fit):
    plain = fit.__plain_str__()
    assert plain.startswith("GLM: Multinomial (logit)\n  Modeling : y\n  Base outcome: 1")
    assert "Design DF    : 20" in plain
    assert plain.index("Outcome 2:") < plain.index("Outcome 3:")
    assert "Scale" not in plain and "AIC" not in plain
    rich = str(fit)
    assert "GLM: Multinomial (logit)" in rich and "Outcome 3" in rich and "g_c" in rich
    assert repr(fit) == "MultinomialFit(y='y', base=1, n=240, outcomes=2, coefs=8)"


def test_serialization_round_trip(fit):
    data = from_json(to_json(fit))
    assert data.kind == "multinomial_fit"
    assert data.base == 1 and data.levels == [1, 2, 3] and data.level_labels is None
    assert [eq.outcome for eq in data.coefs] == [2, 3]
    assert [t.name for t in data.terms] == ["x", "g"]
    for component in ("coefs", "stats"):
        assert to_polars(data, component=component).equals(fit.to_polars(component=component))
    assert to_polars(data, exponentiate=True).equals(fit.to_polars(exponentiate=True))


@pytest.mark.filterwarnings(r"ignore:\[MULTINOMIAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_serialized_labels_and_findings():
    s = _sample()
    s.meta.set_value_labels({"y": {1: "bus", 2: "car", 3: "bike"}})
    f = s.glm.multinomial("y", x=["x"], max_iter=1)
    data = from_json(to_json(f))
    assert [(lv.code, lv.label) for lv in data.level_labels] == [
        (1, "bus"), (2, "car"), (3, "bike")
    ]  # fmt: skip
    assert to_polars(data).equals(f.to_polars())
    assert [w.code for w in data.findings] == [Code.MULTINOMIAL_NOT_CONVERGED, Code.EXPERIMENTAL]


def test_predict_and_margins_return_glm_results(fit):
    pred = fit.predict(pl.DataFrame({"x": [0.0], "g": ["b"]}))
    assert isinstance(pred, svy.glm.GLMPred)
    assert pred.level.tolist() == [1, 2, 3]
    marg = fit.margins(variables="x")
    assert isinstance(marg, svy.glm.GLMMargins)
    assert marg.outcome.tolist() == [1, 2, 3]


def test_method_and_result_are_experimental():
    assert svy.glm.GLM.multinomial.__svy_experimental__
    assert svy.glm.MultinomialFit.__svy_experimental__
    assert "**Experimental.**" in svy.glm.GLM.multinomial.__doc__
    assert "**Experimental.**" in svy.glm.MultinomialFit.__doc__
    f = _sample().glm.multinomial("y")
    assert Code.EXPERIMENTAL in [w.code for w in f.findings]
