# tests/svy/imputation/test_weighting_guard.py
"""Guards and warnings when imputed variables are passed to calibrate, rake, or poststratify."""

import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, DataError, WeightingWarning


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA = pl.read_csv(
    Path(__file__).parents[2] / "test_data" / "imputation_24122026.csv"
).with_columns(sex=pl.int_range(pl.len()) * 7 % 5 % 2)


@pytest.fixture
def imputed_single():
    s = svy.Sample(DATA, svy.Design(stratum="st", psu="psu", wgt="w"))
    return s.imputation.impute("e", method="hotdeck", cells="g", rng=2).imputation.impute(
        "y", method="regression", x="x", cells="g"
    )


@pytest.fixture
def imputed_multi():
    s = svy.Sample(DATA, svy.Design(stratum="st", psu="psu", wgt="w"))
    return s.imputation.impute(
        "e", method="hotdeck", cells="g", n_imputations=3, rng=2
    ).imputation.impute("y", method="hotdeck", cells="g", n_imputations=3, rng=3)


@pytest.fixture
def declared_only():
    d = DATA.with_columns(
        e1=pl.col("e").fill_null(1),
        e2=pl.col("e").fill_null(2),
    )
    return svy.Sample(d, svy.Design(stratum="st", psu="psu", wgt="w")).imputation.declare(
        "z", y_imputed=["e1", "e2"]
    )


# ── Refusal when passing the imputed variable name directly ──────────────────


@pytest.mark.parametrize(
    ("where", "call"),
    [
        (
            "Sample.weighting.poststratify",
            lambda s, col: s.weighting.poststratify({1: 300, 2: 300, 3: 300}, cells=col),
        ),
        (
            "Sample.weighting.poststratify",
            lambda s, col: s.weighting.poststratify(
                {0: 300, 1: 300}, cells="sex", where=svy.col(col) > 1
            ),
        ),
        (
            "Sample.weighting.rake",
            lambda s, col: s.weighting.rake(
                controls={col: {1: 300, 2: 300, 3: 300}, "sex": {0: 450, 1: 450}}
            ),
        ),
        (
            "Sample.weighting.rake",
            lambda s, col: s.weighting.rake(
                shares={"sex": {0: 0.5, 1: 0.5}, "g": {1: 0.3, 2: 0.3, 3: 0.4}},
                where=svy.col(col) > 1,
            ),
        ),
        (
            "Sample.weighting.rake_template",
            lambda s, col: s.weighting.rake_template(margins=[col, "sex"]),
        ),
        (
            "Sample.weighting.calibrate",
            lambda s, col: s.weighting.calibrate(
                controls={svy.Cat(col): {1: 300, 2: 300, 3: 300}}
            ),
        ),
        (
            "Sample.weighting.calibrate",
            lambda s, col: s.weighting.calibrate(
                controls={svy.Cross(svy.Cat(col), "x"): {1: 1000, 2: 1000, 3: 1000}}
            ),
        ),
        (
            "Sample.weighting.calibrate",
            lambda s, col: s.weighting.calibrate(
                controls={1: {"x": 2000}, 2: {"x": 2000}, 3: {"x": 2000}}, by=col
            ),
        ),
        (
            "Sample.weighting.calibrate",
            lambda s, col: s.weighting.calibrate(controls={"x": 2000}, where=svy.col(col) > 1),
        ),
        (
            "Sample.weighting.build_aux_matrix",
            lambda s, col: s.weighting.calibrate_template(x=[svy.Cat(col)]),
        ),
        (
            "Sample.weighting.calibrate_matrix",
            lambda s, col: s.weighting.calibrate_matrix(
                aux_vars=np.ones((DATA.height, 1)),
                controls={1: [300.0], 2: [300.0], 3: [300.0]},
                by=col,
            ),
        ),
    ],
    ids=[
        "poststratify_cells",
        "poststratify_where",
        "rake_controls",
        "rake_where",
        "rake_template",
        "calibrate_cat",
        "calibrate_cross",
        "calibrate_by",
        "calibrate_where",
        "calibrate_template",
        "calibrate_matrix_by",
    ],
)
def test_imputed_variable_name_is_refused(
    imputed_single, imputed_multi, declared_only, where, call
):
    for sample, col in ((imputed_single, "e"), (imputed_multi, "e"), (declared_only, "z")):
        with pytest.raises(DataError) as err:
            call(sample, col)
        assert err.value.code == Code.IMPUTATION_NOT_COMBINED
        assert err.value.where == where


# ── Warning when passing a completed imputed column ──────────────────────────


@pytest.mark.parametrize(
    ("where", "expected_got", "call"),
    [
        (
            "Sample.weighting.poststratify",
            {"e_imp": "e"},
            lambda s: s.weighting.poststratify(
                {1: 300.0, 2: 300.0, 3: 300.0}, cells="e_imp", wgt_name="w_ps"
            ),
        ),
        (
            "Sample.weighting.poststratify",
            {"e_imp": "e"},
            lambda s: s.weighting.poststratify(
                {0: 300.0, 1: 300.0}, cells="sex", where=svy.col("e_imp") > 1, wgt_name="w_ps"
            ),
        ),
        (
            "Sample.weighting.rake",
            {"e_imp": "e"},
            lambda s: s.weighting.rake(
                controls={"e_imp": {1: 300.0, 2: 300.0, 3: 300.0}, "sex": {0: 450.0, 1: 450.0}},
                wgt_name="w_rk",
            ),
        ),
        (
            "Sample.weighting.rake",
            {"e_imp": "e"},
            lambda s: s.weighting.rake(
                shares={"e_imp": {1: 0.3, 2: 0.3, 3: 0.4}, "sex": {0: 0.5, 1: 0.5}},
                bounds=(0.2, 5.0),
                wgt_name="w_rk",
            ),
        ),
        (
            "Sample.weighting.calibrate",
            {"y_imp": "y"},
            lambda s: s.weighting.calibrate(controls={"y_imp": 20000.0}, wgt_name="w_cal"),
        ),
        (
            "Sample.weighting.calibrate",
            {"e_imp": "e", "y_imp": "y"},
            lambda s: s.weighting.calibrate(
                controls={svy.Cat("e_imp"): {1: 300.0, 2: 300.0, 3: 300.0}, "y_imp": 20000.0},
                wgt_name="w_cal",
            ),
        ),
        (
            "Sample.weighting.calibrate",
            {"e_imp": "e"},
            lambda s: s.weighting.calibrate(
                controls={"x": 5000.0}, where=svy.col("e_imp") > 1, wgt_name="w_cal"
            ),
        ),
        (
            "Sample.weighting.calibrate_matrix",
            {"e_imp": "e"},
            lambda s: s.weighting.calibrate_matrix(
                aux_vars=np.ones((DATA.height, 1)),
                controls={1: [300.0], 2: [300.0], 3: [300.0]},
                by="e_imp",
                wgt_name="w_cal",
            ),
        ),
    ],
    ids=[
        "poststratify_cells",
        "poststratify_where",
        "rake_controls",
        "rake_bounded",
        "calibrate_continuous",
        "calibrate_multiple_imputed",
        "calibrate_where",
        "calibrate_matrix_by",
    ],
)
def test_completed_imputed_column_warns_and_records(imputed_single, where, expected_got, call):
    with pytest.warns(WeightingWarning, match=r"\[IMPUTED_AUXILIARY\]") as caught:
        out = call(imputed_single)
    found = out.warnings.list(code=Code.IMPUTED_AUXILIARY)
    assert len(found) == 1
    assert len([w for w in caught if w.message.code == Code.IMPUTED_AUXILIARY]) == 1
    rec = found[0]
    assert rec.where == where
    assert rec.got == expected_got
    assert rec.extra["wgt_name"] == out.design.wgt


def test_duplicate_column_in_cells_and_where_warns_once(imputed_single):
    with pytest.warns(WeightingWarning, match=r"\[IMPUTED_AUXILIARY\]"):
        out = imputed_single.weighting.poststratify(
            {2: 300.0, 3: 300.0}, cells="e_imp", where=svy.col("e_imp") > 1, wgt_name="w_ps"
        )
    assert len(out.warnings.list(code=Code.IMPUTED_AUXILIARY)) == 1


def test_declared_completed_column_also_warns(declared_only):
    with pytest.warns(WeightingWarning, match=r"\[IMPUTED_AUXILIARY\]"):
        out = declared_only.weighting.poststratify(
            {1: 300.0, 2: 300.0, 3: 300.0}, cells="e1", wgt_name="w_ps"
        )
    (rec,) = out.warnings.list(code=Code.IMPUTED_AUXILIARY)
    assert rec.got == {"e1": "z"}


def test_observed_auxiliaries_do_not_warn_when_other_variable_is_imputed(imputed_single):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_ps = imputed_single.weighting.poststratify({0: 450.0, 1: 450.0}, cells="sex")
        out_rk = imputed_single.weighting.rake(
            controls={"sex": {0: 450.0, 1: 450.0}, "g": {1: 300.0, 2: 300.0, 3: 300.0}}
        )
        out_cal = imputed_single.weighting.calibrate(controls={"x": 8000.0})
    for out in (out_ps, out_rk, out_cal):
        assert not out.warnings.list(code=Code.IMPUTED_AUXILIARY)
    assert not [w for w in caught if getattr(w.message, "code", None) == Code.IMPUTED_AUXILIARY]
