# tests/svy/imputation/test_impute.py
"""``sample.imputation.impute()``: what it writes, records and refuses, and how that follows the data.

The values and standard errors are checked against R in test_reimputed_estimates.py.
"""

import sys
import warnings

from datetime import date

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import DataError, ExperimentalWarning, SvyError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

REP = {"method": "replication"}
DATA = pl.DataFrame(
    {
        "id": [1, 2, 3, 4, 5, 6, 7, 8],
        "w": [1.0, 3.0, 2.0, 1.0, 2.0, 2.0, 1.0, 4.0],
        "region": ["N", "N", "N", "N", "S", "S", "S", "S"],
        "size": [2.0, 4.0, 3.0, 1.0, 10.0, 20.0, 5.0, 0.0],
        "income": [10.0, 30.0, None, None, 50.0, 90.0, None, None],
        "sex": ["f", "m", None, "f", "m", None, "f", "m"],
    }
)


@pytest.fixture
def sample():
    return svy.Sample(DATA, svy.Design(wgt="w"))


def _imputed(sample, y, **kwargs):
    out = sample.imputation.impute(y, **kwargs)
    return out.data.filter(pl.col(f"{y}_flag"))[f"{y}_imp"].to_list()


# ── Values, by hand ──────────────────────────────────────────────────────────


def test_a_mean_is_weighted_and_by_cell(sample):
    # N: (1*10 + 3*30) / 4 = 25.  S: (2*50 + 2*90) / 4 = 70.  All: 380 / 8 = 47.5.
    assert _imputed(sample, "income", method="mean", cells="region") == pytest.approx(
        [25, 25, 70, 70]
    )
    assert _imputed(sample, "income", method="mean") == pytest.approx([47.5] * 4)


def test_a_ratio_is_of_weighted_totals(sample):
    # N: 100 / (1*2 + 3*4) * size.  S: 280 / (2*10 + 2*20) * size; a size of 0 gives 0.
    out = _imputed(sample, "income", method="ratio", x="size", cells="region")
    assert out == pytest.approx([100 / 14 * 3, 100 / 14 * 1, 280 / 60 * 5, 0])


def test_a_regression_extends_the_line_of_the_respondents(sample):
    # Two respondents a cell: N rises 10 per unit of size from (2, 10), S 4 from (10, 50).
    out = _imputed(sample, "income", method="regression", x="size", cells="region")
    assert out == pytest.approx([20, 0, 30, 10])


def test_a_redundant_predictor_changes_nothing(sample):
    s = sample.wrangling.mutate({"square_feet": svy.col("size") * 43560})
    x = ["size", "square_feet"]
    out = _imputed(s, "income", method="regression", x=x, cells="region")
    assert out == pytest.approx([20, 0, 30, 10])


def test_a_regression_predicts_as_sample_glm_does(sample):
    x = [svy.Cat("region", ref="S"), "size"]
    out = sample.imputation.impute("income", method="regression", x=x).data
    missing = pl.col("income").is_null()
    fit = sample.glm.continuous("income", x=x, drop_nulls=True)
    predicted = fit.predict(DATA.filter(missing)).est
    assert out.filter(missing)["income_imp"].to_list() == pytest.approx(list(predicted))


def test_no_weight_counts_every_respondent_once():
    plain = svy.Sample(DATA, svy.Design())
    assert _imputed(plain, "income", method="mean") == pytest.approx([45] * 4)


@pytest.mark.parametrize(
    "values",
    [
        pl.Series([3, None, 5, None], dtype=pl.Int16),
        pl.Series([True, None, False, None]),
        pl.Series(["a", None, "b", None]),
        pl.Series(["a", None, "b", None], dtype=pl.Categorical),
        pl.Series(["b", None, "a", None], dtype=pl.Enum(["b", "a"])),
        pl.Series([date(2026, 1, 1), None, date(2025, 1, 1), None]),
    ],
    ids=lambda s: str(s.dtype).split("(")[0],
)
def test_a_hot_deck_takes_any_variable(values):
    s = svy.Sample(pl.DataFrame({"y": values, "c": [1, 1, 2, 2]}), svy.Design())
    out = s.imputation.impute("y", method="hotdeck", cells="c", rng=1).data["y_imp"]
    assert out.dtype == values.dtype
    assert out.to_list() == [values[0], values[0], values[2], values[2]]


def test_a_hot_deck_draws_donors_in_proportion_to_their_weight():
    n = 40_000
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0] + [None] * n, "w": [1.0, 0.0, 3.0] + [1.0] * n})
    out = _imputed(svy.Sample(data, svy.Design(wgt="w")), "y", method="hotdeck", rng=4)
    shares = {v: out.count(v) / n for v in set(out)}
    assert set(shares) == {1.0, 3.0}  # a donor without weight is never drawn
    assert shares[3.0] == pytest.approx(0.75, abs=5 * np.sqrt(0.75 * 0.25 / n))


def test_a_random_regression_adds_the_residual_of_a_respondent(sample):
    x = {"method": "regression", "x": svy.Cat("region")}
    fixed = np.array(_imputed(sample, "income", **x))
    drawn = np.array(_imputed(sample, "income", add_residual=True, rng=1, **x))
    # The respondents are 10 and 30 around 25, 50 and 90 around 70.
    residuals = np.array([-15, 5, -20, 20])
    assert all(np.isclose(residuals, r).any() for r in drawn - fixed)
    assert len(set(drawn - fixed)) > 1


def test_the_seed_gives_the_values(sample):
    draw = {"method": "hotdeck", "cells": "region"}
    first = _imputed(sample, "income", rng=5, **draw)
    assert first == _imputed(sample, "income", rng=5, **draw)
    assert first == _imputed(sample, "income", rng=np.random.default_rng(5), **draw)
    assert any(first != _imputed(sample, "income", rng=seed, **draw) for seed in range(20))


def test_an_infinite_value_is_imputed(sample):
    s = sample.wrangling.mutate({"size": pl.Series([2.0, np.inf, 3, 1, 10, 20, 5, 0])})
    assert _imputed(s, "size", method="mean", cells="region") == pytest.approx([(2 + 6 + 1) / 4])


def test_rows_outside_where_need_no_auxiliaries(sample):
    # sex is missing on rows 3 and 6; the women are rows 1, 4 and 7.
    out = sample.imputation.impute(
        "income", method="mean", cells="sex", where=svy.col("sex").is_not_null()
    )
    assert out.data["income_imp"].to_list() == pytest.approx([10, 30, None, 10, 50, 90, 10, 38])


def test_nothing_missing(sample):
    out = sample.imputation.impute("size", method="mean")
    assert out.data["size_imp"].to_list() == DATA["size"].to_list()
    assert not out.data["size_flag"].any()


# ── What it writes ───────────────────────────────────────────────────────────


def test_the_variable_stays_and_columns_are_added(sample):
    out = sample.imputation.impute("income", method="mean", cells=["region"])
    assert out.data["income"].equals(DATA["income"])
    assert out.data.columns[:8] == [*DATA.columns, "income_imp", "income_flag"]
    assert out.data["income_flag"].to_list() == DATA["income"].is_null().to_list()
    assert out.data["income_imp"].filter(~out.data["income_flag"]).to_list() == [10, 30, 50, 90]
    (record,) = out.imputation.records
    assert (record.y, record.y_imputed, record.method) == ("income", ("income_imp",), "mean")
    assert (record.y_flag, record.cells, record.x) == ("income_flag", ("region",), ())
    assert "income (mean)" in str(out)
    assert sample.imputation.records == ()
    assert sample.data.columns == DATA.columns


def test_inplace(sample):
    out = sample.imputation.impute("income", method="mean", inplace=True)
    assert out is sample
    assert "income_imp" in sample.data.columns
    assert len(sample.imputation.records) == 1


def test_a_refused_call_leaves_the_sample_as_it_was(sample):
    with pytest.raises(DataError):
        sample.imputation.impute("income", method="mean", cells="sex", inplace=True)
    assert sample.data.columns == DATA.columns
    assert sample.imputation.records == ()


def test_the_columns_can_be_named(sample):
    out = sample.imputation.impute("income", method="mean", y_imputed="inc", y_flag="was_missing")
    assert out.data["inc"].null_count() == 0
    assert out.data["was_missing"].sum() == 4
    assert "income_imp" not in out.data.columns


def test_imputing_again_replaces_the_columns(sample):
    first = sample.imputation.impute("income", method="mean", y_imputed="inc")
    with pytest.warns(svy.errors.DataWarning, match="already imputed") as caught:
        again = first.imputation.impute("income", method="hotdeck", cells="region", rng=1)
    assert [w.message.code for w in caught] == ["IMPUTATION_REPLACED"]
    assert "inc" not in again.data.columns
    assert [r.method for r in again.imputation.records] == ["hotdeck"]
    same = again.imputation.impute("income", method="mean", on_existing="ignore")
    assert same.data.columns == again.data.columns
    assert same.data["income_imp"][2] == pytest.approx(47.5)


def test_on_existing_controls_reimputation(sample):
    first = sample.imputation.impute("income", method="mean")
    with pytest.raises(DataError, match="already has an imputation") as err:
        first.imputation.impute("income", method="hotdeck", rng=1, on_existing="error")
    assert err.value.code == "IMPUTATION_REPLACED"
    assert err.value.where == "Sample.imputation.impute"

    with pytest.warns(svy.errors.DataWarning, match="already imputed") as caught:
        warned = first.imputation.impute("income", method="hotdeck", rng=1, on_existing="warn")
    assert [w.message.code for w in caught] == ["IMPUTATION_REPLACED"]
    assert warned.imputation.records[0].method == "hotdeck"

    import warnings

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        silent = first.imputation.impute("income", method="hotdeck", rng=1, on_existing="ignore")
    assert not [w for w in seen if issubclass(w.category, svy.errors.DataWarning)]
    assert silent.imputation.records[0].method == "hotdeck"

    with pytest.raises(svy.errors.UsageError) as uerr:
        first.imputation.impute("income", method="hotdeck", on_existing="overwrite")  # type: ignore[arg-type]
    assert uerr.value.code == "INVALID_CHOICE"


def test_imputing_a_declared_variable_replaces_the_record(sample):
    s = sample.wrangling.mutate(
        {"i1": pl.col("income").fill_null(1.0), "i2": pl.col("income").fill_null(2.0)}
    )
    s = s.imputation.declare("income", y_imputed=["i1", "i2"])
    with pytest.warns(svy.errors.DataWarning, match="already declared") as caught:
        out = s.imputation.impute("income", method="mean")
    codes = [w.message.code for w in caught if not isinstance(w.message, ExperimentalWarning)]
    assert codes == ["IMPUTATION_REPLACED"]
    assert [r.y_imputed for r in out.imputation.records] == [("income_imp",)]
    assert {"i1", "i2"} <= set(out.data.columns)


def test_labels_follow(sample):
    s = sample.wrangling.mutate({"code": pl.Series([1, 2, None, 1, 2, None, 1, 2])})
    s.meta.set_var_labels({"income": "Monthly income", "code": "Sex"})
    s.meta.set_value_labels({"code": {1: "Women", 2: "Men"}})
    out = s.imputation.impute("income", method="mean").imputation.impute("code", method="hotdeck")
    assert out.meta.var_labels["income_imp"] == "Monthly income (imputed)"
    assert out.meta.value_labels["code_imp"] == {1: "Women", 2: "Men"}
    assert out.meta.var_labels["income"] == "Monthly income"
    as_number = s.imputation.impute("code", method="mean")
    assert not as_number.meta.value_labels.get("code_imp")


def test_impute_is_experimental(sample, monkeypatch):
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    with pytest.warns(ExperimentalWarning, match="Imputation.impute"):
        sample.imputation.impute("income", method="mean")


# ── What it refuses ──────────────────────────────────────────────────────────

INVALID = {
    "no such variable": ({"y": "incom"}, "MISSING_COLUMNS", "incom"),
    "y is not a name": ({"y": 3}, "INVALID_TYPE", "column name"),
    "unknown method": ({"method": "median"}, "INVALID_CHOICE", "hotdeck"),
    "mean of text": ({"y": "sex"}, "COLUMN_NOT_NUMERIC", 'method="hotdeck"'),
    "x with a mean": ({"x": "size"}, "METHOD_NOT_APPLICABLE", "cells="),
    "x with a hot deck": ({"method": "hotdeck", "x": "size"}, "METHOD_NOT_APPLICABLE", "cells="),
    "ratio without x": ({"method": "ratio"}, "INVALID_TYPE", "one numeric variable"),
    "ratio on two": (
        {"method": "ratio", "x": ["size", "id"]},
        "INVALID_TYPE",
        "one numeric variable",
    ),
    "ratio on text": ({"method": "ratio", "x": "region"}, "COLUMN_NOT_NUMERIC", "region"),
    "ratio on negatives": ({"method": "ratio", "x": "minus"}, "INVALID_VALUE", "negative"),
    "ratio on zeros": (
        {"method": "ratio", "x": "zero_observed"},
        "IMPUTATION_NO_DONORS",
        "do not determine 'income' for 4 row",
    ),
    "regression without x": ({"method": "regression"}, "INVALID_TYPE", "predictors"),
    "regression on text": (
        {"method": "regression", "x": "region"},
        "COLUMN_NOT_NUMERIC",
        "svy.Cat\\('region'\\)",
    ),
    "another term": (
        {"method": "regression", "x": svy.RE("region")},
        "INVALID_TYPE",
        "svy.Cat or svy.Cross",
    ),
    "no such x": ({"method": "regression", "x": svy.Cat("reg")}, "MISSING_COLUMNS", "reg"),
    "no such cell": ({"cells": ["region", "area"]}, "MISSING_COLUMNS", "area"),
    "no such column in where": ({"where": svy.col("area") == 1}, "MISSING_COLUMNS", "area"),
    "where is not a condition": ({"where": svy.col("size")}, "INVALID_TYPE", "condition"),
    "a residual with a mean": ({"add_residual": True}, "METHOD_NOT_APPLICABLE", "regression"),
    "add_residual is not a boolean": (
        {"method": "regression", "add_residual": 1},
        "INVALID_TYPE",
        "True",
    ),
    "imputed from itself": ({"cells": "income"}, "METHOD_NOT_APPLICABLE", "from itself"),
    "missing in a cell": ({"cells": "sex"}, "MISSING_VALUES", "'sex' \\(2 rows\\)"),
    "name taken": ({"y_imputed": "size"}, "OUTPUT_COLUMN_EXISTS", "'size' is taken"),
    "flag taken": ({"y_flag": "sex"}, "OUTPUT_COLUMN_EXISTS", "'sex' is taken"),
    "one name for both": (
        {"y_imputed": "new", "y_flag": "new"},
        "OUTPUT_COLUMN_EXISTS",
        "y_flag=",
    ),
    "a reserved name": ({"y_imputed": "__svy_x"}, "INVALID_TYPE", "name for the new column"),
    "cells without donors": (
        {"cells": "id"},
        "IMPUTATION_NO_DONORS",
        "id=3; id=4; id=7; id=8",
    ),
    "nobody observed": ({"y": "none"}, "IMPUTATION_NO_DONORS", "'none' is missing"),
    "respondents without weight": (
        {"where": svy.col("id").is_in([1, 3])},
        "IMPUTATION_NO_DONORS",
        "positive weight",
    ),
    "a level without donors": (
        {"method": "regression", "x": svy.Cat("id")},
        "IMPUTATION_NO_DONORS",
        "id=3",
    ),
    "a constant x": (
        {"method": "regression", "x": "one_observed"},
        "IMPUTATION_NO_DONORS",
        "constant",
    ),
    "a reference that is no level": (
        {"method": "regression", "x": svy.Cat("region", ref="E")},
        "INVALID_CHOICE",
        "region",
    ),
}


@pytest.mark.parametrize(("change", "code", "says"), INVALID.values(), ids=INVALID)
def test_invalid_requests(change, code, says):
    data = DATA.with_columns(
        minus=-pl.col("size"),
        none=pl.lit(None, pl.Float64),
        zero_observed=pl.when(pl.col("income").is_null()).then("size").otherwise(0.0),
        one_observed=pl.when(pl.col("income").is_null()).then("size").otherwise(1.0),
    )
    if "where" in change and code == "IMPUTATION_NO_DONORS":
        data = data.with_columns(w=pl.when(pl.col("id") == 1).then(0.0).otherwise("w"))
    s = svy.Sample(data, svy.Design(wgt="w"))
    with pytest.raises(SvyError, match=says) as err:
        s.imputation.impute(**{"y": "income", "method": "mean", **change})
    assert err.value.code == code
    assert err.value.where == "Sample.imputation.impute"


def test_a_reference_may_be_a_label(sample):
    s = sample.wrangling.mutate({"r": pl.Series([1, 1, 1, 1, 2, 2, 2, 2])})
    s.meta.set_value_labels({"r": {1: "North", 2: "South"}})
    crossed = svy.Cross("size", svy.Cat("r", ref="South"))
    out = s.imputation.impute("income", method="regression", x=["size", crossed])
    assert out.imputation.records[0].x == ("size", svy.Cross("size", svy.Cat("r", ref=2)))


# ── From an imputed variable ─────────────────────────────────────────────────


def test_a_missing_auxiliary_can_be_imputed_first(sample):
    s = sample.imputation.impute("sex", method="hotdeck", rng=1)
    out = s.imputation.impute("income", method="mean", cells="sex").data
    for level in ("f", "m"):
        cell = out.filter(pl.col("sex_imp") == level)
        seen = cell.filter(~pl.col("income_flag"))
        mean = (seen["income"] * seen["w"]).sum() / seen["w"].sum()
        assert cell.filter("income_flag")["income_imp"].to_list() == pytest.approx(
            [mean] * cell["income_flag"].sum()
        )


def test_dependencies_svy_cannot_repeat_are_refused(sample):
    s = sample.wrangling.mutate(
        {"a": pl.col("sex").fill_null("f"), "b": pl.col("sex").fill_null("m")}
    )
    declared = s.imputation.declare("sex", y_imputed=["a", "b"])
    with pytest.raises(DataError, match="(?s)'sex' was declared with 2 imputations.*'a'"):
        declared.imputation.impute("income", method="mean", cells="sex")
    drawn = s.imputation.impute("sex", method="hotdeck", rng=1)
    with pytest.raises(DataError, match="where= names 'sex'"):
        drawn.imputation.impute("income", method="mean", where=svy.col("sex") == "f")
    chain = drawn.imputation.impute("income", method="hotdeck", cells="sex", rng=1)
    with pytest.raises(DataError, match="'sex' would be imputed from itself"):
        chain.imputation.impute("sex", method="hotdeck", cells="income")
    averaged = s.imputation.impute("income", method="mean")
    with pytest.raises(DataError, match="does not give categories"):
        averaged.imputation.impute("sex", method="hotdeck", cells="income")


# ── Following the data ───────────────────────────────────────────────────────


@pytest.fixture
def replicated():
    data = DATA.with_columns(
        psu=pl.col("id"), code=pl.Series([1, 2, None, 1, 2, None, 1, 2]), Extra=pl.col("size") ** 2
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w")).weighting.create_bs_wgts(30, rng=2)
    s = s.imputation.impute("code", method="hotdeck", rng=1)
    x = ["size", svy.Cat("code", ref=2), svy.Cross("Extra", svy.Cat("region"))]
    return s.imputation.impute("income", method="regression", x=x[:2])


def _se(sample, y="income"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", svy.errors.EstimationWarning)
        return sample.estimation.mean(y, **REP).estimates[0].se


def test_renamed_variables_are_followed(replicated):
    new = {"income": "earnings", "size": "acres", "code": "sex2", "income_imp": "earnings_full"}
    out = replicated.wrangling.rename_columns(new)
    code, income = out.imputation.records
    assert (code.y, income.y, income.y_imputed) == ("sex2", "earnings", ("earnings_full",))
    assert income.x == ("acres", svy.Cat("sex2", ref=2))
    assert _se(out, "earnings") == pytest.approx(_se(replicated), rel=1e-12)


def test_cleaned_names_are_followed_and_the_draws_stay_hidden(replicated):
    out = replicated.wrangling.clean_names(letter_case="upper")
    income = out.imputation.records[1]
    assert (income.y, income.y_imputed, income.draw) == (
        "INCOME",
        ("INCOME_IMP",),
        "__svy_draw_income",
    )
    assert out._internal_columns == ["__svy_draw_code", "__svy_draw_income"]
    assert _se(out, "INCOME") == pytest.approx(_se(replicated), rel=1e-12)


def test_a_new_variable_may_take_the_name_of_a_renamed_one(sample):
    s = sample.imputation.impute("income", method="hotdeck", rng=1)
    s = s.wrangling.rename_columns({"income": "old", "income_imp": "a", "income_flag": "b"})
    s = s.wrangling.mutate({"income": pl.col("old") * 2})
    out = s.imputation.impute("income", method="hotdeck", rng=2)
    old, new = out.imputation.records
    assert (old.y, new.y) == ("old", "income")
    assert out.data[old.draw].equals(s.data[old.draw])
    assert out.data[new.draw].to_list() != s.data[old.draw].to_list()


def test_the_columns_it_needs_are_protected(replicated):
    for column in ("income_imp", "income_flag", "__svy_draw_income", "size", "code_imp"):
        with pytest.raises(DataError, match="used to impute|imputation of|flag of"):
            replicated.wrangling.remove_columns(column)
    # The incomplete variables themselves are not needed.
    out = replicated.wrangling.remove_columns(["income", "code"])
    assert _se(out) == pytest.approx(_se(replicated), rel=1e-12)


@pytest.mark.parametrize("column", ["size", "income_flag", "__svy_draw_income"])
def test_forcing_one_out_forgets_the_imputation(replicated, column):
    with pytest.warns(svy.errors.DataWarning, match="'income'"):
        out = replicated.wrangling.remove_columns(column, force=True)
    assert [r.y for r in out.imputation.records] == ["code"]


def test_parquet_keeps_it(replicated, tmp_path):
    svy.io.write_parquet(replicated, tmp_path / "s.parquet")
    back = svy.io.read_parquet(tmp_path / "s.parquet")
    assert back.imputation.records == replicated.imputation.records
    assert _se(back) == pytest.approx(_se(replicated), rel=1e-12)


@pytest.mark.parametrize(
    "term",
    [
        lambda: svy.Cat("region", ref="S"),
        lambda: svy.Ord("region", levels=["S", "N"]),
        lambda: svy.Cross("size", svy.Cat("region")),
    ],
    ids=["Cat", "Ord", "Cross"],
)
def test_parquet_keeps_the_terms(sample, term, tmp_path):
    out = sample.imputation.impute("income", method="regression", x=["size", term()])
    svy.io.write_parquet(out, tmp_path / "s.parquet")
    back = svy.io.read_parquet(tmp_path / "s.parquet")
    assert back.imputation.records[0].x == ("size", term())


def test_to_code_says_what_it_leaves_out(replicated):
    code = replicated.to_code()
    assert "# 'income' was imputed by svy" in code
    compile(code, "script", "exec")
    assert "declare(" not in code


def test_compare_reports_another_method(sample):
    one = sample.imputation.impute("income", method="mean")
    two = sample.imputation.impute("income", method="mean", cells="region")
    assert [d.kind for d in one.compare(two).meta.differs if d.var == "income"] == [
        "imputation_changed"
    ]


def test_a_combined_sample_needs_a_new_imputation(sample):
    a = sample.update_design(psu="id").imputation.impute("income", method="mean", cells="region")
    other = svy.Sample(DATA.with_columns(pl.col("income") * 2), svy.Design(wgt="w", psu="id"))
    b = other.imputation.impute("income", method="mean", cells="region")
    both = svy.combine_samples([a, b]).weighting.create_bs_wgts(5, rng=1)
    with pytest.raises(SvyError, match="impute\\(\\) again"):
        both.estimation.mean("income", **REP)
