# tests/svy/glm/test_glm_ordinal.py
"""glm.ordinal(): the outcome's levels, errors, separation, and the OrdinalFit result."""

from __future__ import annotations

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


def _frame(seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    g = np.repeat(["a", "b", "c"], N // 3)
    latent = 0.8 * x + 0.5 * (g == "b") + rng.logistic(size=N)
    y = 1 + (latent > -1).astype(np.int64) + (latent > 0.5) + (latent > 1.5)
    psu = np.repeat(np.arange(24), N // 24)
    return pl.DataFrame(
        {
            "y": y,
            "x": x,
            "g": g,
            "psu": psu,
            "st": psu // 6,
            "w": rng.uniform(1, 3, N),
            "off": np.full(N, 0.7),
        }
    )


def _sample(df: pl.DataFrame | None = None) -> svy.Sample:
    return svy.Sample(_frame() if df is None else df, svy.Design(stratum="st", psu="psu", wgt="w"))


@pytest.fixture(scope="module")
def fit() -> svy.glm.OrdinalFit:
    return _sample().glm.ordinal("y", x=["x", svy.Cat("g")])


def _est(fit) -> np.ndarray:
    return np.array([c.est for c in fit.coefs + fit.cuts])


def _se(fit) -> np.ndarray:
    return np.array([c.se for c in fit.coefs + fit.cuts])


def _raises(kind, code, call, *, says):
    with pytest.raises(ModelError) as err:
        call()
    assert isinstance(err.value, kind)
    assert err.value.code == code
    assert err.value.where == "GLM.ordinal"
    for text in says:
        assert text in str(err.value)
    return err.value


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


def test_slopes_cuts_and_covariance_order(fit):
    assert [c.term for c in fit.coefs] == ["x", "g_b", "g_c"]
    assert [c.term for c in fit.cuts] == ["1|2", "2|3", "3|4"]
    assert fit.keys() == ["x", "g_b", "g_c", "1|2", "2|3", "3|4"]
    assert fit.levels == (1, 2, 3, 4)
    assert fit.covariance.shape == (6, 6)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.covariance)), _se(fit), rtol=1e-15)
    assert all(a.est < b.est for a, b in zip(fit.cuts, fit.cuts[1:]))
    assert fit.stats.n == N and fit.stats.converged


def test_df_is_the_design_df_less_the_slopes(fit):
    # 24 PSUs in 4 strata: 20 design df; 3 slopes.
    assert {c.wald.df for c in fit.coefs + fit.cuts} == {17}
    assert (fit.stats.wald.df_num, fit.stats.wald.df_den) == (3, 17)
    assert fit.stats.wald_adj.df_den == 15


def test_intervals_and_tests_from_the_t_reference(fit):
    q = stats.t.ppf(0.975, 17)
    for c in fit.coefs + fit.cuts:
        assert c.lci == pytest.approx(c.est - q * c.se, rel=1e-12)
        assert c.uci == pytest.approx(c.est + q * c.se, rel=1e-12)
        assert c.wald.p_value == pytest.approx(2 * stats.t.sf(abs(c.est / c.se), 17), rel=1e-10)


def test_slope_wald_tests_follow_their_formulas(fit):
    b, v = _est(fit)[:3], fit.covariance[:3, :3]
    f = float(b @ np.linalg.solve(v, b)) / 3
    assert fit.stats.wald.value == pytest.approx(f, rel=1e-12)
    assert fit.stats.wald_adj.value == pytest.approx(f * 15 / 17, rel=1e-12)
    assert fit.stats.wald_adj.p_value == pytest.approx(stats.f.sf(f * 15 / 17, 3, 15), rel=1e-10)


def test_alpha_sets_the_interval_level():
    f = _sample().glm.ordinal("y", x=["x"], alpha=0.1)
    q = stats.t.ppf(0.95, 19)
    assert f.coefs[0].lci == pytest.approx(f.coefs[0].est - q * f.coefs[0].se, rel=1e-12)
    assert f.alpha == 0.1


def test_null_model_cuts_are_the_cumulative_shares():
    """Without predictors the MLE of kappa_j is F^-1 of the weighted share at or below level j."""
    df = _frame()
    w, y = df["w"].to_numpy(), df["y"].to_numpy()
    shares = [w[y <= j].sum() / w.sum() for j in (1, 2, 3)]
    for link, quantile in [("logit", stats.logistic.ppf), ("probit", stats.norm.ppf)]:
        f = _sample(df).glm.ordinal("y", link=link)
        assert f.coefs == []
        np.testing.assert_allclose([c.est for c in f.cuts], quantile(shares), rtol=1e-9)
        assert (f.stats.wald.df_num, f.stats.wald.value) == (0, 0.0)
        assert f.to_polars().height == 0


def test_offset_shifts_every_cut():
    """P(Y <= j) = F(kappa_j - x'b - c): a constant offset c moves the cuts by c, not the slopes."""
    s = _sample()
    base = s.glm.ordinal("y", x=["x"])
    shifted = s.glm.ordinal("y", x=["x"], offset="off")
    np.testing.assert_allclose(_est(shifted)[:1], _est(base)[:1], rtol=1e-9)
    np.testing.assert_allclose(_est(shifted)[1:], _est(base)[1:] + 0.7, rtol=1e-9)
    np.testing.assert_allclose(_se(shifted), _se(base), rtol=1e-8)
    assert shifted.offset == "off"


def test_reversed_order_negates_a_symmetric_link():
    """Logit and probit are symmetric: reversing the levels negates the slopes and mirrors the cuts."""
    s = _sample()
    for link in ("logit", "probit"):
        up = s.glm.ordinal(svy.Ord("y"), x=["x"], link=link)
        down = s.glm.ordinal(svy.Ord("y", levels=[4, 3, 2, 1]), x=["x"], link=link)
        assert [c.term for c in down.cuts] == ["4|3", "3|2", "2|1"]
        np.testing.assert_allclose(down.coefs[0].est, -up.coefs[0].est, rtol=1e-9)
        np.testing.assert_allclose(
            [c.est for c in down.cuts], [-c.est for c in reversed(up.cuts)], rtol=1e-9
        )
        np.testing.assert_allclose(_se(down), np.r_[_se(up)[:1], _se(up)[1:][::-1]], rtol=1e-8)


def test_ord_levels_order_a_string_outcome():
    df = _frame().with_columns(
        lab=pl.col("y").replace_strict({1: "low", 2: "mid", 3: "high", 4: "top"})
    )
    s = _sample(df)
    coded = s.glm.ordinal("y", x=["x"])
    named = s.glm.ordinal(svy.Ord("lab", levels=["low", "mid", "high", "top"]), x=["x"])
    np.testing.assert_allclose(_est(named), _est(coded), rtol=1e-12)
    assert [c.term for c in named.cuts] == ["low|mid", "mid|high", "high|top"]


def test_enum_outcome_keeps_its_category_order():
    order = ["top", "high", "mid", "low"]
    df = _frame().with_columns(
        lab=pl.col("y")
        .replace_strict({1: "low", 2: "mid", 3: "high", 4: "top"})
        .cast(pl.Enum(order))
    )
    s = _sample(df)
    f = s.glm.ordinal("lab", x=["x"])
    assert f.levels == tuple(order)
    reversed_codes = s.glm.ordinal(svy.Ord("y", levels=[4, 3, 2, 1]), x=["x"])
    np.testing.assert_allclose(_est(f), _est(reversed_codes), rtol=1e-12)


def test_value_labels_print_and_codes_stay_the_terms():
    s = _sample()
    s.meta.set_value_labels({"y": {1: "none", 2: "some", 3: "most", 4: "all"}})
    f = s.glm.ordinal("y", x=["x"])
    assert [c.term for c in f.cuts] == ["1|2", "2|3", "3|4"]
    assert [c.label for c in f.cuts] == ["none|some", "some|most", "most|all"]
    assert "none|some" in f.__plain_str__() and "none|some" in str(f)
    cuts = f.to_polars(component="cuts")
    assert cuts["term"].to_list() == ["1|2", "2|3", "3|4"]
    assert cuts["term_label"].to_list() == ["none|some", "some|most", "most|all"]


def test_float_codes_name_cuts_as_r_does():
    df = _frame().with_columns(pl.col("y").cast(pl.Float64))
    f = _sample(df).glm.ordinal("y", x=["x"])
    assert [c.term for c in f.cuts] == ["1|2", "2|3", "3|4"]


def test_where_counts_the_domain_psus_in_the_df():
    s = _sample()
    dom = s.glm.ordinal("y", x=["x"], where=svy.col("g") != "c")
    assert dom.stats.n == 160
    assert dom.where is not None
    # Domain rows sit in 16 PSUs of 3 strata, as R's degf counts them; less one slope.
    assert dom.cuts[0].wald.df == 12


def test_drop_nulls_keeps_rows_out_of_the_fit():
    df = _frame().with_columns(
        x=pl.when(pl.int_range(N) % 10 == 0).then(None).otherwise(pl.col("x"))
    )
    s = _sample(df)
    with pytest.raises(svy.errors.DataError):
        s.glm.ordinal("y", x=["x"])
    f = s.glm.ordinal("y", x=["x"], drop_nulls=True)
    assert f.stats.n == N - N // 10
    assert f.cuts[0].wald.df == 19


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_string_outcome_without_order_raises():
    df = _frame().with_columns(lab=pl.col("y").replace_strict({1: "a", 2: "b", 3: "c", 4: "d"}))
    s = _sample(df)
    for y in ("lab", svy.Ord("lab")):
        _raises(
            TypeError,
            Code.ORDINAL_Y_UNORDERED,
            lambda: s.glm.ordinal(y, x=["x"]),
            says=["'lab'", "svy.Ord('lab', levels=[...])"],
        )


def test_two_levels_point_to_binary():
    df = _frame().with_columns(y=(pl.col("y") > 2).cast(pl.Int64))
    _raises(
        ValueError,
        Code.ORDINAL_TOO_FEW_LEVELS,
        lambda: _sample(df).glm.ordinal("y", x=["x"]),
        says=["at least 3 levels", "sample.glm.binary()"],
    )


def test_levels_counted_in_the_domain():
    s = _sample(
        _frame().with_columns(
            y=pl.when(pl.col("g") == "a")
            .then(pl.col("y").replace({3: 2}))
            .when(pl.col("g") == "b")
            .then(pl.col("y").clip(1, 2))
            .otherwise(pl.col("y"))
        )
    )
    _raises(
        ValueError,
        Code.ORDINAL_EMPTY_LEVEL,
        lambda: s.glm.ordinal("y", x=["x"], where=svy.col("g") == "a"),
        says=["[3]", "'y'"],
    )
    _raises(
        ValueError,
        Code.ORDINAL_TOO_FEW_LEVELS,
        lambda: s.glm.ordinal("y", x=["x"], where=svy.col("g") == "b"),
        says=["sample.glm.binary()"],
    )


def test_listed_level_without_weight_raises():
    _raises(
        ValueError,
        Code.ORDINAL_EMPTY_LEVEL,
        lambda: _sample().glm.ordinal(svy.Ord("y", levels=[1, 2, 3, 4, 5]), x=["x"]),
        says=["[5]"],
    )


def test_ord_levels_must_cover_the_values():
    with pytest.raises(ModelError) as err:
        _sample().glm.ordinal(svy.Ord("y", levels=[1, 2, 3]), x=["x"])
    assert err.value.code == Code.ORD_LEVEL_MISSING


def test_cat_outcome_points_to_ord():
    err = _raises(
        TypeError,
        Code.INVALID_TYPE,
        lambda: _sample().glm.ordinal(svy.Cat("y"), x=["x"]),
        says=["svy.Ord('y', levels=[...])"],
    )
    assert err.param == "y"


@pytest.mark.parametrize(
    "link, hint", [("logistic", "Spell it link='logit'."), ("identity", None), ("LOGIT", None)]
)
def test_link_names(link, hint):
    s = _sample()
    if link == "LOGIT":
        assert s.glm.ordinal("y", x=["x"], link=link).link == "logit"
        return
    err = _raises(
        ValueError, Code.INVALID_CHOICE, lambda: s.glm.ordinal("y", link=link), says=["'loglog'"]
    )
    assert err.hint == hint


@pytest.mark.parametrize(
    "kw, param", [({"tol": 0.0}, "tol"), ({"max_iter": 0}, "max_iter"), ({"alpha": 1.5}, "alpha")]
)
def test_controls_are_checked(kw, param):
    with pytest.raises(svy.errors.SvyError) as err:
        _sample().glm.ordinal("y", **kw)
    assert err.value.param == param


def test_not_converged_is_a_finding():
    s = _sample()
    with pytest.warns(svy.SvyWarning, match=r"\[ORDINAL_NOT_CONVERGED\]"):
        f = s.glm.ordinal("y", x=["x"], max_iter=1)
    assert not f.stats.converged and f.stats.iterations == 1
    assert [w.code for w in f.findings if w.code != Code.EXPERIMENTAL] == [
        Code.ORDINAL_NOT_CONVERGED
    ]


# ---------------------------------------------------------------------------
# Separation
# ---------------------------------------------------------------------------


def _separated(df: pl.DataFrame, **kw) -> tuple[svy.glm.OrdinalFit, list]:
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        f = _sample(df).glm.ordinal("y", x=["x", svy.Cat("g")], **kw)
    codes = [w.message.code for w in rec if not isinstance(w.message, ExperimentalWarning)]
    return f, codes


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "loglog", "cauchit"])
def test_a_level_spread_over_the_top_levels_separates_with_no_row_predicted_perfectly(link):
    """c == 'yes' holds levels 3 and 4 and no other row does: 2|3 splits them, c_yes moves with 3|4."""
    i = np.arange(90)
    x = np.sin(1.7 * i)
    c = i % 3 == 2
    y = 1 + 2 * c + (x + np.cos(2.3 * i) > 0.1)
    df = pl.DataFrame({"y": y, "x": x, "c": np.where(c, "yes", "no"), "w": np.ones(90)})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        f = svy.Sample(df, svy.Design(wgt="w")).glm.ordinal("y", x=["x", svy.Cat("c")], link=link)

    assert not f.stats.converged
    (w,) = [w for w in f.findings if w.code == Code.ORDINAL_SEPARATION]
    # Levels 2 and 3 each lose the edge at 2|3; no row is at probability 1.
    inner = int(((y == 2) | (y == 3)).sum())
    assert w.got == {"not_identified": ["c_yes", "2|3", "3|4"], "boundary_rows": inner}
    assert f"above or below the observed one on {inner} of 90 rows" in w.detail
    assert "predicted perfectly" not in w.detail
    assert "The combination c_yes - 3|4 is identified" in w.detail
    by_term = dict(zip(f.keys(), [*f.coefs, *f.cuts]))
    assert all(math.isnan(by_term[t].se) for t in ("c_yes", "2|3", "3|4"))
    assert all(math.isfinite(by_term[t].se) for t in ("x", "1|2"))


def _hint(y: np.ndarray, x: np.ndarray, c: np.ndarray) -> str:
    df = pl.DataFrame({"y": y, "x": x, "c": np.where(c, "yes", "no"), "w": np.ones(len(y))})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        f = svy.Sample(df, svy.Design(wgt="w")).glm.ordinal("y", x=["x", svy.Cat("c")])
    (w,) = [w for w in f.findings if w.code == Code.ORDINAL_SEPARATION]
    return w.hint


@pytest.mark.parametrize(
    ("top", "said"),
    [
        (True, "'y' is at 3 or above in every row with c == 'yes' and below 3 in every other row"),
        (
            False,
            "'y' is at 2 or below in every row with c == 'yes' and above 2 in every other row",
        ),
    ],
)
def test_the_hint_names_a_level_confined_to_one_end_of_the_outcome(top, said):
    i = np.arange(90)
    x = np.sin(1.7 * i)
    c = i % 3 == 2
    y = 1 + 2 * (c if top else ~c) + (x + np.cos(2.3 * i) > 0.1)
    assert _hint(y, x, c) == f"{said}. Collapse those levels of 'c' or drop it from x."


def test_the_hint_without_a_confined_level_does_not_say_constant():
    # x alone orders the outcome: every row is at the boundary, so no slope is identified.
    i = np.arange(90)
    x = np.sin(1.7 * i)
    y = 1 + (x > -0.5) + (x > 0.0) + (x > 0.5)
    assert _hint(y, x, i % 3 == 2) == (
        "Find the rows on which 'y' stays on one side of a cut point given 'x', 'c', then "
        "drop or recode the term that singles them out."
    )


@pytest.mark.filterwarnings(r"ignore:\[ORDINAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_level_always_at_the_top_is_not_identified():
    df = _frame().with_columns(y=pl.when(pl.col("g") == "c").then(4).otherwise(pl.col("y")))
    f, codes = _separated(df)
    assert codes == [Code.ORDINAL_NOT_CONVERGED, Code.ORDINAL_SEPARATION]
    j = f.keys().index("g_c")
    c = f.coefs[j]
    assert c.est > 5
    for v in (c.se, c.lci, c.uci, c.wald.value, c.wald.p_value):
        assert math.isnan(v)
    assert np.isnan(f.covariance[j]).all() and np.isnan(f.covariance[:, j]).all()
    others = [i for i in range(len(f.keys())) if i != j]
    assert np.isfinite(f.covariance[np.ix_(others, others)]).all()
    assert math.isnan(f.stats.wald.value) and math.isnan(f.stats.wald_adj.p_value)
    (w,) = [w for w in f.findings if w.code == Code.ORDINAL_SEPARATION]
    assert "'g_c'" in w.detail and "80 of 240 rows" in w.detail
    assert "as is the model Wald test" in w.detail
    assert "at its highest level (4) in every row with g == 'c'" in w.hint
    assert w.got == {"not_identified": ["g_c"], "boundary_rows": 80}


@pytest.mark.filterwarnings(r"ignore:\[ORDINAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_separation_in_some_replicates_is_unioned():
    """g == 'c' sits at the bottom except on one row: the refit without that row's PSU separates."""
    df = _frame()
    one = (pl.col("g") == "c") & (pl.col("psu") == 20) & (pl.int_range(N) % 10 == 0)
    df = df.with_columns(
        y=pl.when(one).then(3).when(pl.col("g") == "c").then(1).otherwise(pl.col("y"))
    )
    df = df.with_columns(
        (pl.col("w") * (pl.col("psu") != r) * 24 / 23).alias(f"jk{r + 1}") for r in range(24)
    )
    design = svy.Design(psu="psu", wgt="w", rep_wgts=JackknifeWgts(prefix="jk", n_reps=24))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        f = svy.Sample(df, design).glm.ordinal("y", x=["x", svy.Cat("g")], method="replication")
    codes = [w.message.code for w in rec if not isinstance(w.message, ExperimentalWarning)]
    assert codes == [Code.ORDINAL_SEPARATION]
    j = f.keys().index("g_c")
    assert math.isnan(f.coefs[j].se) and math.isfinite(f.coefs[j].est)
    assert all(math.isfinite(c.se) for i, c in enumerate(f.coefs + f.cuts) if i != j)
    (w,) = [w for w in f.findings if w.code == Code.ORDINAL_SEPARATION]
    assert w.got["replicate_refits"] == {"g_c": 1}
    assert "1 of 24" in w.detail


@pytest.mark.parametrize("link", ["probit", "cloglog", "loglog", "cauchit"])
def test_every_link_fits_without_findings(link):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ExperimentalWarning)
        f = _sample().glm.ordinal("y", x=["x", svy.Cat("g")], link=link)
    assert f.link == link and f.stats.converged
    assert np.isfinite(f.covariance).all()


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------


def test_contrast_between_cut_points(fit):
    con = fit.contrast({"2|3": 1, "1|2": -1})
    i, j = fit.keys().index("2|3"), fit.keys().index("1|2")
    v = fit.covariance
    (row,) = con.to_polars().to_dicts()
    assert row["est"] == pytest.approx(fit.cuts[1].est - fit.cuts[0].est, rel=1e-12)
    assert row["se"] == pytest.approx(math.sqrt(v[i, i] + v[j, j] - 2 * v[i, j]), rel=1e-12)
    assert row["df"] == 17


def test_term_test_of_a_categorical(fit):
    idx = [fit.keys().index(t) for t in ("g_b", "g_c")]
    b = _est(fit)[idx]
    f = float(b @ np.linalg.solve(fit.covariance[np.ix_(idx, idx)], b)) / 2
    got = fit.term_test(svy.Cat("g"))
    assert (got.df_num, got.df_den) == (2, 17)
    assert got.value == pytest.approx(f, rel=1e-12)
    assert fit.term_test("x").value == pytest.approx(
        (fit.coefs[0].est / fit.coefs[0].se) ** 2, rel=1e-12
    )
    with pytest.raises(ModelError) as err:
        fit.term_test("nope")
    assert err.value.code == Code.GLM_UNKNOWN_TERM


def test_to_polars_components(fit):
    coefs = fit.to_polars()
    assert coefs.columns == [
        "term", "y_var", "est", "se", "lci", "uci", "t", "df", "p_value",
        "link", "where", "variance", "alpha",
    ]  # fmt: skip
    assert coefs["term"].to_list() == ["x", "g_b", "g_c"]
    assert fit.to_polars(component="cuts")["est"].to_list() == [c.est for c in fit.cuts]
    st = fit.to_polars(component="stats").row(0, named=True)
    assert st["n"] == N and st["converged"] is True
    assert st["f"] == fit.stats.wald.value and st["adj_df_den"] == 15.0
    assert st["link"] == "logit" and st["variance"] == "Taylor"
    with pytest.raises(ModelError) as err:
        fit.to_polars(component="scale")
    assert err.value.code == Code.INVALID_CHOICE


def test_exponentiate_gives_cumulative_odds_ratios(fit):
    ratios = fit.to_polars(exponentiate=True)
    assert "odds_ratio" in ratios.columns and "est" not in ratios.columns
    np.testing.assert_allclose(ratios["odds_ratio"], np.exp(_est(fit)[:3]), rtol=1e-15)
    np.testing.assert_allclose(ratios["lci"], np.exp([c.lci for c in fit.coefs]), rtol=1e-15)
    np.testing.assert_allclose(ratios["se"], _se(fit)[:3], rtol=0)
    with pytest.raises(ModelError) as err:
        fit.to_polars(component="cuts", exponentiate=True)
    assert err.value.code == Code.EXPONENTIATE_NOT_RATIO
    text = fit.style(exponentiate=True).__plain_str__()
    assert "Odds ratio" in text and f"{math.exp(fit.coefs[0].est):.5f}" in text
    assert f"{fit.cuts[0].est:.5f}" in text


def test_exponentiate_is_logit_only():
    probit = _sample().glm.ordinal("y", x=["x"], link="probit")
    for call in (
        lambda: probit.style(exponentiate=True),
        lambda: probit.to_polars(exponentiate=True),
    ):
        with pytest.raises(ModelError) as err:
            call()
        assert err.value.code == Code.EXPONENTIATE_NOT_RATIO
        assert err.value.expected == ["logit"]


def test_printing(fit):
    plain = fit.__plain_str__()
    assert plain.startswith("GLM: Ordinal (logit)\n  Modeling : y")
    assert plain.index("Coefficients:") < plain.index("Cut points:") < plain.index("1|2")
    assert "DF Residuals : 17" in plain
    assert "Scale" not in plain and "AIC" not in plain
    rich = str(fit)
    assert "GLM: Ordinal (logit)" in rich and "Cut points" in rich and "g_c" in rich
    assert repr(fit) == "OrdinalFit(y='y', link='logit', n=240, coefs=3, cuts=3)"


def test_serialization_round_trip(fit):
    data = from_json(to_json(fit))
    assert data.kind == "ordinal_fit"
    assert data.levels == [1, 2, 3, 4] and data.level_labels is None
    assert [t.name for t in data.terms] == ["x", "g"]
    for component in ("coefs", "cuts", "stats"):
        assert to_polars(data, component=component).equals(fit.to_polars(component=component))
    assert to_polars(data, exponentiate=True).equals(fit.to_polars(exponentiate=True))


@pytest.mark.filterwarnings(r"ignore:\[ORDINAL_NOT_CONVERGED\]:svy.SvyWarning")
def test_serialized_labels_and_findings():
    s = _sample()
    s.meta.set_value_labels({"y": {1: "none", 2: "some", 3: "most", 4: "all"}})
    f = s.glm.ordinal("y", x=["x"], max_iter=1)
    data = from_json(to_json(f))
    assert [(lv.code, lv.label) for lv in data.level_labels] == [
        (1, "none"), (2, "some"), (3, "most"), (4, "all")
    ]  # fmt: skip
    assert [c.label for c in data.cuts] == ["none|some", "some|most", "most|all"]
    assert [w.code for w in data.findings] == [Code.ORDINAL_NOT_CONVERGED, Code.EXPERIMENTAL]


def test_predict_and_margins_return_glm_results(fit):
    pred = fit.predict(pl.DataFrame({"x": [0.0], "g": ["b"]}))
    assert isinstance(pred, svy.glm.GLMPred)
    assert pred.level.tolist() == [1, 2, 3, 4]
    marg = fit.margins(variables="x")
    assert isinstance(marg, svy.glm.GLMMargins)
    assert marg.outcome.tolist() == [1, 2, 3, 4]


def test_method_and_result_are_experimental():
    assert svy.glm.GLM.ordinal.__svy_experimental__
    assert svy.glm.OrdinalFit.__svy_experimental__
    assert "**Experimental.**" in svy.glm.GLM.ordinal.__doc__
    assert "**Experimental.**" in svy.glm.OrdinalFit.__doc__
    f = _sample().glm.ordinal("y")
    assert Code.EXPERIMENTAL in [w.code for w in f.findings]
