# tests/svy/core/test_ord_term.py
"""svy.Ord: level order, Cat's dummies as a GLM predictor, refused by every other term taker."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, EstimationError, ExperimentalWarning, ModelError, WeightingError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

SAT = ["low"] * 4 + ["mid"] * 4 + ["high"] * 4
Y = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 6.0, 8.0, 10.0, 12.0, 11.0, 9.0]
W = [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 1.0, 1.0]
CODE = {"low": 1, "mid": 2, "high": 3}

# Weighted means of y per level, by hand: low 16/6, mid 40/6, high 62/6.
MEAN = {"low": 8 / 3, "mid": 20 / 3, "high": 31 / 3}

# Built at collection, where the marker's filter does not apply yet.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ExperimentalWarning)
    REPRS = [
        (svy.Ord("sat"), "Ord('sat')"),
        (svy.Ord("sat", levels=["low", "mid"]), "Ord('sat', levels=['low', 'mid'])"),
        (svy.Ord("code", levels=[3, 1]), "Ord('code', levels=[3, 1])"),
    ]
    AS_CAT = [
        (svy.Ord("sat", levels=["low", "mid", "high"]), svy.Cat("sat", ref="low")),
        (svy.Ord("sat", levels=["mid", "high", "low"]), svy.Cat("sat", ref="mid")),
        (svy.Ord("sat"), svy.Cat("sat")),
        (svy.Ord("code"), svy.Cat("code", ref=1)),
        (svy.Ord("sat_e"), svy.Cat("sat_e")),
    ]
    MISSING = [
        (svy.Ord("sat", levels=["low", "mid"]), "'high'"),
        (svy.Ord("code", levels=["1", "2", "3"]), "1"),
    ]
    CALIBRATION_TERMS = [svy.Ord("sat"), svy.Cross(svy.Ord("sat"), svy.Cat("code"))]
    CELLS = [svy.Ord("sat"), ["code", svy.Ord("sat")]]


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "y": Y,
            "w": W,
            "sat": SAT,
            "sat_e": pl.Series(SAT, dtype=pl.Enum(["low", "mid", "high"])),
            "code": [CODE[s] for s in SAT],
            "code_f": [float(CODE[s]) for s in SAT],
            "x": [0.3, 1.1, 0.7, 2.0, 1.4, 0.2, 0.9, 1.8, 0.5, 1.6, 1.2, 0.8],
            "stratum": [1, 1, 2, 2] * 3,
            "psu": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        }
    )


def _sample(df: pl.DataFrame | None = None) -> svy.Sample:
    return svy.Sample(_frame() if df is None else df, svy.Design(wgt="w"))


def _coefs(fit) -> dict[str, float]:
    return {c.term: c.est for c in fit.coefs}


def _level_coefs(fit, name: str) -> list[tuple[str, float]]:
    return [(c.term, c.est) for c in fit.coefs if c.term.startswith(f"{name}_")]


def _intercept(fit) -> float:
    (est,) = [c.est for c in fit.coefs if not c.term.startswith(("sat", "code", "x"))]
    return est


# ---- the term itself -----------------------------------------------------------


def test_is_a_term_but_not_a_cat():
    o = svy.Ord("sat")
    assert isinstance(o, svy.core.terms.Term)
    assert not isinstance(o, svy.Cat)
    assert o != svy.Cat("sat")


def test_levels_are_kept_as_a_tuple_so_the_term_is_hashable():
    o = svy.Ord("sat", levels=["low", "mid", "high"])
    assert o.levels == ("low", "mid", "high")
    assert hash(o) == hash(svy.Ord("sat", levels=("low", "mid", "high")))
    assert {o: 1}[svy.Ord("sat", levels=["low", "mid", "high"])] == 1


@pytest.mark.parametrize(("term", "text"), REPRS)
def test_repr(term, text):
    assert repr(term) == text


def test_is_experimental(monkeypatch):
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    assert svy.Ord.__svy_experimental__ is True
    assert "**Experimental.**" in svy.Ord.__doc__
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        svy.Ord("sat")
        svy.Ord("code")
    (only,) = [r for r in rec if isinstance(r.message, ExperimentalWarning)]
    assert only.message.code == Code.EXPERIMENTAL
    assert "Ord() is experimental" in only.message.detail
    assert only.filename == __file__


# ---- as a GLM predictor: hand-computed group means -----------------------------


def test_explicit_order_sets_reference_and_dummies():
    fit = _sample().glm.continuous("y", x=[svy.Ord("sat", levels=["low", "mid", "high"])])
    assert _intercept(fit) == pytest.approx(MEAN["low"], abs=1e-10)
    got = _level_coefs(fit, "sat")
    assert [t for t, _ in got] == ["sat_mid", "sat_high"]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN["mid"] - MEAN["low"], MEAN["high"] - MEAN["low"]], atol=1e-10
    )


def test_reversed_order_moves_the_reference_to_the_other_end():
    fit = _sample().glm.continuous("y", x=[svy.Ord("sat", levels=["high", "mid", "low"])])
    assert _intercept(fit) == pytest.approx(MEAN["high"], abs=1e-10)
    got = _level_coefs(fit, "sat")
    assert [t for t, _ in got] == ["sat_mid", "sat_low"]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN["mid"] - MEAN["high"], MEAN["low"] - MEAN["high"]], atol=1e-10
    )


def test_string_without_levels_sorts_like_cat():
    # Alphabetical: high < low < mid, so "high" is the reference.
    fit = _sample().glm.continuous("y", x=[svy.Ord("sat")])
    assert _intercept(fit) == pytest.approx(MEAN["high"], abs=1e-10)
    got = _level_coefs(fit, "sat")
    assert [t for t, _ in got] == ["sat_low", "sat_mid"]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN["low"] - MEAN["high"], MEAN["mid"] - MEAN["high"]], atol=1e-10
    )


def test_numeric_codes_ascend():
    fit = _sample().glm.continuous("y", x=[svy.Ord("code")])
    assert _intercept(fit) == pytest.approx(MEAN["low"], abs=1e-10)
    got = _level_coefs(fit, "code")
    assert [t for t, _ in got] == ["code_2", "code_3"]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN["mid"] - MEAN["low"], MEAN["high"] - MEAN["low"]], atol=1e-10
    )


def test_numeric_levels_match_float_codes_and_keep_their_dummy_names():
    fit = _sample().glm.continuous("y", x=[svy.Ord("code_f", levels=[3, 1, 2])])
    assert _intercept(fit) == pytest.approx(MEAN["high"], abs=1e-10)
    got = _level_coefs(fit, "code_f")
    assert [t for t, _ in got] == ["code_f_1.0", "code_f_2.0"]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN["low"] - MEAN["high"], MEAN["mid"] - MEAN["high"]], atol=1e-10
    )


@pytest.mark.parametrize(
    ("levels", "ref", "dummies"),
    [
        (None, "low", ["mid", "high"]),
        (["high", "low", "mid"], "high", ["low", "mid"]),
    ],
)
def test_enum_keeps_its_category_order_unless_levels_given(levels, ref, dummies):
    fit = _sample().glm.continuous("y", x=[svy.Ord("sat_e", levels=levels)])
    assert _intercept(fit) == pytest.approx(MEAN[ref], abs=1e-10)
    got = _level_coefs(fit, "sat_e")
    assert [t for t, _ in got] == [f"sat_e_{d}" for d in dummies]
    np.testing.assert_allclose(
        [e for _, e in got], [MEAN[d] - MEAN[ref] for d in dummies], atol=1e-10
    )


def test_null_is_not_a_level():
    df = pl.concat(
        [_frame(), _frame().head(1).with_columns(sat=None, y=pl.lit(100.0), w=pl.lit(5.0))]
    )
    fit = _sample(df).glm.continuous(
        "y", x=[svy.Ord("sat", levels=["low", "mid", "high"])], drop_nulls=True
    )
    assert _intercept(fit) == pytest.approx(MEAN["low"], abs=1e-10)
    np.testing.assert_allclose(
        [e for _, e in _level_coefs(fit, "sat")],
        [MEAN["mid"] - MEAN["low"], MEAN["high"] - MEAN["low"]],
        atol=1e-10,
    )


def test_a_listed_level_absent_from_the_domain_is_skipped():
    # Without "low" rows, the first level present, "mid", is the reference.
    fit = _sample().glm.continuous(
        "y", x=[svy.Ord("sat", levels=["low", "mid", "high"])], where=svy.col("sat") != "low"
    )
    assert _intercept(fit) == pytest.approx(MEAN["mid"], abs=1e-10)
    assert _level_coefs(fit, "sat") == [
        ("sat_high", pytest.approx(MEAN["high"] - MEAN["mid"], abs=1e-10))
    ]


@pytest.mark.parametrize("levels", [None, ["low", "mid", "high"]])
def test_a_single_level_drops_the_term_as_cat_does(levels):
    df = _frame().with_columns(sat=pl.lit("low"))
    with pytest.warns(svy.errors.ModelWarning, match="GLM_TERM_DROPPED"):
        fit = _sample(df).glm.continuous("y", x=["x", svy.Ord("sat", levels=levels)])
    assert [c.term for c in fit.coefs if c.term.startswith("sat")] == []


# ---- as a GLM predictor: the same fit as the matching Cat ----------------------


def _design_sample() -> svy.Sample:
    return svy.Sample(_frame(), svy.Design(stratum="stratum", psu="psu", wgt="w"))


@pytest.mark.parametrize(("ord_term", "cat_term"), AS_CAT)
@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_same_fit_as_cat_with_the_first_level_as_reference(ord_term, cat_term, family):
    s = _design_sample()
    fit = s.glm.count if family == "poisson" else s.glm.continuous
    o = fit("y", x=["x", ord_term], family=family, tol=1e-12)
    c = fit("y", x=["x", cat_term], family=family, tol=1e-12)
    co = {t.term: (t.est, t.se) for t in o.coefs}
    cc = {t.term: (t.est, t.se) for t in c.coefs}
    assert co.keys() == cc.keys()
    for term in co:
        np.testing.assert_allclose(co[term], cc[term], rtol=0, atol=1e-12)
    assert o.stats.deviance == pytest.approx(c.stats.deviance, abs=1e-12)


def test_cross_with_ord_matches_cross_with_cat():
    s = _design_sample()
    o = s.glm.continuous("y", x=[svy.Cross(svy.Ord("sat", levels=["mid", "low", "high"]), "x")])
    c = s.glm.continuous("y", x=[svy.Cross(svy.Cat("sat", ref="mid"), "x")])
    assert _coefs(o) == pytest.approx(_coefs(c), abs=1e-12)
    assert [t.term for t in o.coefs if ":" in t.term] == ["sat_low:x", "sat_high:x"]


# ---- error paths ---------------------------------------------------------------


def test_duplicate_level_raises_naming_it():
    with pytest.raises(ModelError) as err:
        svy.Ord("sat", levels=["low", "mid", "low"])
    assert isinstance(err.value, ValueError)
    assert err.value.code == Code.ORD_LEVEL_DUPLICATE
    assert "'low'" in err.value.detail


@pytest.mark.parametrize(("term", "value"), MISSING)
def test_observed_value_missing_from_levels_raises_naming_it(term, value):
    with pytest.raises(ModelError) as err:
        _sample().glm.continuous("y", x=[term])
    assert isinstance(err.value, ValueError)
    assert err.value.code == Code.ORD_LEVEL_MISSING
    assert f"the value {value} is observed" in err.value.detail


@pytest.mark.parametrize("levels", ["low", 3])
def test_levels_not_a_list_raises(levels):
    with pytest.raises(ModelError) as err:
        svy.Ord("sat", levels=levels)
    assert isinstance(err.value, TypeError)
    assert err.value.code == Code.INVALID_TYPE and err.value.param == "levels"


@pytest.mark.parametrize("levels", [[], ["low", None, "high"]])
def test_empty_or_null_levels_raise(levels):
    with pytest.raises(ModelError) as err:
        svy.Ord("sat", levels=levels)
    assert isinstance(err.value, ValueError)
    assert err.value.code == Code.INVALID_VALUE and "null is not a level" in err.value.detail


def _assert_refused(err, use: str) -> None:
    assert isinstance(err.value, TypeError)
    assert err.value.code == Code.ORD_NOT_ACCEPTED
    assert "sample.glm" in err.value.hint and use in err.value.hint


@pytest.mark.parametrize("term", CALIBRATION_TERMS)
def test_calibration_refuses_ord(term):
    with pytest.raises(WeightingError) as err:
        _sample().weighting.calibrate(controls={term: {"low": 1.0}})
    _assert_refused(err, "svy.Cat('sat')")


def test_calibration_matrix_terms_refuse_ord():
    with pytest.raises(WeightingError) as err:
        _sample().weighting.calibrate_template(x=["x", svy.Ord("sat")])
    _assert_refused(err, "svy.Cat('sat')")


def test_raking_refuses_ord():
    with pytest.raises(WeightingError) as err:
        _sample().weighting.rake(controls={svy.Ord("sat"): {"low": 1.0, "mid": 1.0, "high": 1.0}})
    _assert_refused(err, "'sat'")


@pytest.mark.parametrize("cells", CELLS)
def test_poststratification_cells_refuse_ord(cells):
    with pytest.raises(WeightingError) as err:
        _sample().weighting.poststratify(controls=10.0, cells=cells)
    _assert_refused(err, "'sat'")


@pytest.mark.parametrize("param", ["row", "col"])
def test_tabulate_refuses_ord(param):
    args = {"row": "code", "col": None, param: svy.Ord("sat")}
    with pytest.raises(EstimationError) as err:
        _sample().categorical.tabulate(**args)
    _assert_refused(err, "'sat'")
