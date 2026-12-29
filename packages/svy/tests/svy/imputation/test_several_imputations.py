# tests/svy/imputation/test_several_imputations.py
"""``impute(n_imputations=...)``: several imputations by svy, which the analyses combine."""

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import DataError, DataWarning, ExperimentalWarning, SvyError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

IMPUTE = "Sample.imputation.impute"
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
HOTDECK = {"method": "hotdeck", "cells": "region", "rng": 1}


@pytest.fixture
def sample():
    return svy.Sample(DATA, svy.Design(wgt="w"))


@pytest.fixture(scope="module")
def survey():
    """20 strata of 2 PSUs of 15 rows, ``y`` missing on about a third."""
    g = np.random.default_rng(12)
    n = 600
    psu = np.repeat(np.arange(40), 15)
    x, group = g.normal(size=n), g.integers(0, 2, n)
    y = 5 + x + group + g.normal(0, 0.4, 40)[psu] + g.normal(size=n)
    data = pl.DataFrame(
        {
            "st": psu // 2,
            "psu": psu,
            "w": g.uniform(1, 3, n),
            "x": x,
            "group": group,
            "y": pl.Series(y).set(pl.Series(g.random(n) < 0.35), None),
            "sector": pl.Series(g.choice(["a", "b", "c"], n)).set(
                pl.Series(g.random(n) < 0.2), None
            ),
        }
    )
    return svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w"))


# ── What it writes ───────────────────────────────────────────────────────────


def test_each_imputation_is_a_column_of_completed_values(sample):
    s = sample.imputation.impute("income", n_imputations=5, **HOTDECK)
    names = [f"income_imp{i}" for i in range(1, 6)]
    assert s.data.columns == [*DATA.columns, *names, "income_flag"]
    assert s.data["income"].equals(DATA["income"])
    assert s.data["income_flag"].to_list() == DATA["income"].is_null().to_list()
    observed, imputed = s.data.filter(~pl.col("income_flag")), s.data.filter("income_flag")
    for name in names:
        assert observed[name].to_list() == [10, 30, 50, 90]
        assert set(imputed[name][:2]) <= {10, 30}
        assert set(imputed[name][2:]) <= {50, 90}
    assert len({tuple(imputed[name]) for name in names}) > 1


def test_the_record_lists_the_columns_and_the_model(sample):
    s = sample.imputation.impute(
        "income", method="regression", x="size", cells="region", n_imputations=2, rng=1
    )
    (record,) = s.imputation.records
    assert record.y_imputed == ("income_imp1", "income_imp2")
    assert (record.y, record.y_flag, record.method) == ("income", "income_flag", "regression")
    assert (record.x, record.cells, record.add_residual) == (("size",), ("region",), True)
    assert record.by_svy
    assert "income (2 imputations)" in str(s)


def test_a_pattern_names_the_columns(sample):
    s = sample.imputation.impute(
        "income", n_imputations=3, y_imputed="inc_{}_full", y_flag="was_missing", **HOTDECK
    )
    assert s.imputation.records[0].y_imputed == ("inc_1_full", "inc_2_full", "inc_3_full")
    assert s.data.columns[-1] == "was_missing"


def test_rows_out_of_scope_stay_missing_in_every_imputation(sample):
    s = sample.imputation.impute(
        "income", method="hotdeck", where=svy.col("region") == "S", n_imputations=2, rng=1
    )
    for name in ("income_imp1", "income_imp2"):
        assert s.data[name].is_null().to_list() == [False] * 2 + [True] * 2 + [False] * 4
    assert s.data["income_flag"].to_list() == [False] * 6 + [True] * 2


def test_the_seed_gives_the_imputations_and_more_keep_the_first(sample):
    def columns(n, rng):
        s = sample.imputation.impute(
            "income", method="hotdeck", cells="region", n_imputations=n, rng=rng
        )
        return [s.data[c].to_list() for c in s.imputation.records[0].y_imputed]

    ten = columns(10, 3)
    assert columns(10, 3) == ten
    assert columns(4, 3) == ten[:4]
    assert columns(10, 4) != ten


def test_the_labels_say_which_imputation(sample):
    sample.meta.set_var_labels({"sex": "Sex"})
    sample.meta.set_value_labels({"sex": {"f": "Female", "m": "Male"}})
    s = sample.imputation.impute("sex", method="hotdeck", n_imputations=2, rng=1)
    assert s.meta.var_labels["sex_imp1"] == "Sex (imputation 1)"
    assert s.meta.var_labels["sex_imp2"] == "Sex (imputation 2)"
    assert s.meta.var_labels["sex_flag"] == "Sex: imputed or not"
    assert s.meta.value_labels["sex_imp2"] == {"f": "Female", "m": "Male"}


# ── How far the imputations are apart ────────────────────────────────────────


@pytest.mark.parametrize("method", ["hotdeck", "regression"])
def test_the_imputations_differ_by_the_uncertainty_of_the_respondents(method):
    # Under the Bayesian bootstrap a mean of n values has variance sum (y - mean)^2 / n / (n + 1).
    # With this many rows to impute, their mean is the mean of the redrawn respondents.
    y = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 12.0, 15.0, 20.0])
    data = pl.DataFrame({"y": [*y, *[None] * 3000], "one": 1.0})
    model = {"method": method, **({"x": "one"} if method == "regression" else {})}
    n = 800
    s = svy.Sample(data, svy.Design()).imputation.impute("y", n_imputations=n, rng=8, **model)
    means = s.data.filter("y_flag").select(s.imputation.records[0].y_imputed).mean().row(0)
    expected = ((y - y.mean()) ** 2).mean() / (len(y) + 1)
    within = y.var() / 3000
    assert np.mean(means) == pytest.approx(y.mean(), abs=5 * np.sqrt(expected / n))
    assert np.var(means, ddof=1) == pytest.approx(expected + within, rel=5 * np.sqrt(2 / n))


def test_the_coefficients_of_a_regression_are_redrawn():
    # The heteroskedasticity-robust variance of the line at x = 3, which the bootstrap estimates.
    g = np.random.default_rng(3)
    x = g.uniform(0, 2, 200)
    y = 1 + 2 * x + g.normal(0, 0.5 + x / 2)
    design = np.column_stack([np.ones(200), x])
    bread = np.linalg.inv(design.T @ design)
    residual = y - design @ bread @ design.T @ y
    at = np.array([1.0, 3.0])
    line = at @ bread @ (design.T * residual**2) @ design @ bread @ at
    data = pl.DataFrame({"x": [*x, *[3.0] * 2000], "y": [*y, *[None] * 2000]})
    n = 600
    s = svy.Sample(data, svy.Design()).imputation.impute(
        "y", method="regression", x="x", n_imputations=n, rng=5
    )
    means = s.data.filter("y_flag").select(s.imputation.records[0].y_imputed).mean().row(0)
    # 5 simulation errors, and the bootstrap differs from the formula by terms of order 1 / 200.
    assert np.var(means, ddof=1) == pytest.approx(line, rel=5 * np.sqrt(2 / n) + 0.02)


def test_a_respondent_without_weight_is_never_drawn():
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0] + [None] * 500, "w": [1.0, 0.0, 3.0] + [1.0] * 500})
    s = svy.Sample(data, svy.Design(wgt="w")).imputation.impute(
        "y", method="hotdeck", n_imputations=20, rng=1
    )
    drawn = s.data.filter("y_flag").select(s.imputation.records[0].y_imputed)
    assert set(drawn.unpivot()["value"]) == {1.0, 3.0}


# ── The analyses ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def both(survey):
    """The survey imputed by svy, and the same columns declared as if they came from elsewhere."""
    s = survey.imputation.impute("sector", method="hotdeck", cells="group", n_imputations=4, rng=1)
    s = s.imputation.impute(
        "y", method="regression", x=["x", svy.Cat("sector")], n_imputations=4, rng=2
    )
    s = s.weighting.create_bs_wgts(40, rng=3)
    declared = svy.Sample(s.data, s.design)
    for y in ("sector", "y"):
        declared = declared.imputation.declare(y, y_imputed=f"{y}_imp{{}}", y_flag=f"{y}_flag")
    return s, declared


ANALYSES = {
    "mean": lambda s: s.estimation.mean("y", by="sector"),
    "mean, replicates": lambda s: s.estimation.mean("y", method="replication"),
    "prop": lambda s: s.estimation.prop("sector"),
    "median": lambda s: s.estimation.median("y"),
    "glm": lambda s: s.glm.continuous("y", x=["x", svy.Cat("sector")]),
    "glm, replicates": lambda s: s.glm.continuous("y", x=["x"], method="replication"),
    "ttest": lambda s: s.categorical.ttest("y", group="group"),
    "tabulate": lambda s: s.categorical.tabulate("sector", "group"),
}


@pytest.mark.parametrize("analysis", ANALYSES.values(), ids=ANALYSES)
def test_an_analysis_combines_them_as_it_does_declared_ones(both, analysis):
    mine, declared = (analysis(s).to_polars() for s in both)
    assert mine.equals(declared)
    assert (mine["fmi"].drop_nulls() > 0).any()


def test_the_standard_error_follows_rubins_rules(both):
    sample = both[0]
    runs = [sample.estimation.mean(f"y_imp{i}").estimates[0] for i in range(1, 5)]
    est = np.array([r.est for r in runs])
    total = np.mean([r.se**2 for r in runs]) + (1 + 1 / 4) * est.var(ddof=1)
    combined = sample.estimation.mean("y").estimates[0]
    assert combined.est == pytest.approx(est.mean(), rel=1e-12)
    assert combined.se == pytest.approx(np.sqrt(total), rel=1e-12)


def test_with_nothing_missing_the_imputations_change_nothing(survey):
    s = survey.imputation.impute("x", method="hotdeck", n_imputations=3, rng=1)
    plain, imputed = survey.estimation.mean("x"), s.estimation.mean("x")
    assert imputed.estimates[0].est == pytest.approx(plain.estimates[0].est, rel=1e-12)
    assert imputed.estimates[0].se == pytest.approx(plain.estimates[0].se, rel=1e-12)


def test_one_and_several_imputations_do_not_mix(survey):
    s = survey.imputation.impute("sector", method="hotdeck", n_imputations=3, rng=1)
    s = s.imputation.impute("y", method="mean")
    with pytest.raises(DataError, match="'sector' was imputed with 3 imputations") as err:
        s.estimation.mean("y", by="sector")
    assert err.value.code == "IMPUTATION_COUNT_MISMATCH"
    assert "Impute 'y' with n_imputations=3" in err.value.hint
    s = s.imputation.impute("y", method="hotdeck", n_imputations=2, rng=1, on_existing="ignore")
    with pytest.raises(DataError, match="'sector' has 3, 'y' has 2"):
        s.estimation.mean("y", by="sector")


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.glm.ordinal("group", x=["y"]),
        lambda s: s.categorical.ranktest("y", group="group"),
    ],
    ids=["ordinal", "ranktest"],
)
def test_an_analysis_that_needs_several_says_so(survey, call):
    s = survey.imputation.impute("y", method="mean")
    with pytest.raises(DataError) as err:
        call(s)
    assert "n_imputations=5" in err.value.hint


def test_taylor_with_one_imputation_points_to_several(survey):
    s = survey.wrangling.mutate({"z": pl.when(pl.col("x") > 0).then("x")})
    s = s.imputation.impute("y", method="hotdeck", rng=1)
    s = s.imputation.impute("z", method="regression", x="y")
    with pytest.raises(
        SvyError, match="'z' was imputed by svy from another imputed variable"
    ) as err:
        s.estimation.mean("z")
    assert "n_imputations=5" in err.value.hint


# ── From an imputed variable ─────────────────────────────────────────────────


def test_each_imputation_uses_the_matching_one_of_an_auxiliary():
    # The cell gives the value, so each imputation of y shows which cells it was drawn from.
    cell = ["a", "b"] * 20
    data = pl.DataFrame(
        {"cell": cell + [None] * 60, "y": [1.0 if c == "a" else 2.0 for c in cell] + [None] * 60}
    )
    s = svy.Sample(data, svy.Design())
    s = s.imputation.impute("cell", method="hotdeck", n_imputations=4, rng=1)
    s = s.imputation.impute("y", method="hotdeck", cells="cell", n_imputations=4, rng=2)
    given = [s.data[f"cell_imp{i}"].to_list() for i in range(1, 5)]
    assert len(set(map(tuple, given))) == 4
    for i, cells in enumerate(given, 1):
        assert s.data[f"y_imp{i}"].to_list() == [1.0 if c == "a" else 2.0 for c in cells]


def test_declared_imputations_can_be_an_auxiliary(sample):
    s = sample.wrangling.mutate(
        {"a": pl.col("sex").fill_null("f"), "b": pl.col("sex").fill_null("m")}
    ).imputation.declare("sex", y_imputed=["a", "b"])
    out = s.imputation.impute("income", method="hotdeck", cells="sex", n_imputations=2, rng=1)
    # Row 3 is a woman in the first imputation and a man in the second, and so is row 6, who
    # earns 90. In the second the only woman with an income earns 10.
    assert out.data["income_imp1"][2] in (10, 90)
    assert out.data["income_imp1"][7] in (30, 50)
    assert out.data["income_imp2"].gather([3, 6]).to_list() == [10, 10]
    assert out.data["income_imp2"][2] in (30, 50, 90)
    with pytest.raises(DataError, match="declared with 2 imputations") as err:
        s.imputation.impute("income", method="hotdeck", cells="sex", n_imputations=3, rng=1)
    assert "n_imputations=2" in err.value.hint


@pytest.fixture
def scored():
    """``inc`` is 10 where the score is 1 and the group "a", 20 where they are 2 and "b"."""
    data = pl.DataFrame(
        {
            "w": [1.0, 3.0, 2.0, 1.0, 2.0, 4.0, 1.0, 2.0],
            "inc": [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, None, None],
            "PV1": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "PV2": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0],
            "G1": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "G2": ["a", "b", "a", "b", "a", "b", "b", "a"],
        }
    )
    s = svy.Sample(data, svy.Design(wgt="w"))
    s = s.imputation.declare("score", y_imputed="PV{}")
    return s.imputation.declare("group", y_imputed="G{}")


@pytest.mark.parametrize(
    "how",
    [
        {"method": "pmm", "x": ["score"], "n_donors": 1},
        {"method": "regression", "x": "score"},
        {"method": "regression", "x": svy.Cat("group", ref="b")},
        {"method": "knn", "x": "score", "n_donors": 1},
        {"method": "hotdeck", "cells": "group"},
        {"method": "knn", "x": "score", "cells": ["group"]},
    ],
    ids=["pmm", "regression", "Cat", "knn", "cells", "x and cells"],
)
def test_a_declared_name_need_not_be_a_column(scored, how):
    out = scored.imputation.impute("inc", n_imputations=2, rng=1, **how)
    assert out.data["inc_imp1"][6:].to_list() == pytest.approx([10, 20], rel=1e-12)
    assert out.data["inc_imp2"][6:].to_list() == pytest.approx([20, 10], rel=1e-12)
    assert not {"score", "group"} & {*out.data.columns}


@pytest.mark.parametrize(
    "how", [{"method": "pmm", "x": "score"}, {"method": "hotdeck", "cells": "group"}]
)
def test_a_declared_name_that_is_no_column_needs_as_many_imputations(scored, how):
    with pytest.raises(DataError, match="declared with 2 imputations") as err:
        scored.imputation.impute("inc", n_imputations=3, rng=1, **how)
    assert err.value.code == "METHOD_NOT_APPLICABLE"
    assert "n_imputations=2" in err.value.hint


@pytest.mark.parametrize(
    "param, how",
    [
        ("x", {"method": "pmm", "x": ["score", "nope"]}),
        ("cells", {"method": "hotdeck", "cells": ["group", "nope"]}),
    ],
)
def test_a_name_neither_declared_nor_a_column_is_refused(scored, param, how):
    with pytest.raises(DataError, match="Missing: 'nope'") as err:
        scored.imputation.impute("inc", n_imputations=2, rng=1, **how)
    assert (err.value.code, err.value.param) == ("MISSING_COLUMNS", param)


def test_an_auxiliary_needs_as_many_imputations(sample):
    once = sample.imputation.impute("sex", method="hotdeck", rng=1)
    with pytest.raises(DataError, match="'sex' was imputed with 1 imputation,") as err:
        once.imputation.impute("income", method="hotdeck", cells="sex", n_imputations=5, rng=1)
    assert "Impute 'sex' with n_imputations=5" in err.value.hint
    twice = sample.imputation.impute("sex", method="hotdeck", n_imputations=2, rng=1)
    with pytest.raises(DataError, match="'sex' was imputed with 2 imputations") as err:
        twice.imputation.impute("income", method="mean", cells="sex")
    assert "'sex_imp1'" in err.value.hint


def test_a_variable_is_not_imputed_from_itself(sample):
    s = sample.imputation.impute("sex", method="hotdeck", n_imputations=2, rng=1)
    s = s.imputation.impute("income", method="hotdeck", cells="sex", n_imputations=2, rng=1)
    with pytest.raises(DataError, match="'sex' would be imputed from itself"):
        s.imputation.impute("sex", method="hotdeck", cells="income", n_imputations=2)


@pytest.mark.parametrize("how", ["impute", "declare"])
def test_replacing_an_auxiliary_forgets_what_was_imputed_from_it(sample, how):
    twice = {"method": "hotdeck", "n_imputations": 2, "rng": 1}
    s = sample.imputation.impute("sex", **twice)
    s = s.imputation.impute("income", cells="sex", **twice)
    with pytest.warns(DataWarning, match="'income' was imputed from the earlier") as caught:
        if how == "impute":
            out = s.imputation.impute("sex", **twice | {"rng": 2, "on_existing": "ignore"})
        else:
            out = s.imputation.declare("sex", y_imputed=["sex_imp2", "sex_imp1"])
    codes = [w.message.code for w in caught if not isinstance(w.message, ExperimentalWarning)]
    assert codes[0] == "IMPUTATION_FORGOTTEN"
    assert [r.y for r in out.imputation.records] == ["sex"]
    assert [r.y for r in s.imputation.records] == ["sex", "income"]


def test_an_imputation_the_analysis_repeats_is_kept_and_checked_there(survey):
    s = survey.imputation.impute("sector", method="hotdeck", rng=1)
    s = s.imputation.impute("y", method="mean", cells="sector").weighting.create_bs_wgts(20, rng=1)
    s = s.imputation.impute("sector", method="hotdeck", rng=2, on_existing="ignore")
    assert [r.y for r in s.imputation.records] == ["y", "sector"]
    with pytest.raises(DataError) as err:
        s.estimation.mean("y", method="replication")
    assert err.value.code == "IMPUTATION_OUTDATED"


def test_forgetting_follows_a_chain_and_spares_the_rest(sample):
    twice = {"method": "hotdeck", "n_imputations": 2, "rng": 1}
    data = DATA.with_columns(
        grade=pl.Series(["x", None, "y", "x", "y", "x", None, "y"]),
        code=pl.Series([1, 2, None, 1, 2, None, 1, 2]),
    )
    s = svy.Sample(data, svy.Design(wgt="w")).imputation.impute("sex", **twice)
    s = s.imputation.impute("grade", cells="sex", **twice)
    s = s.imputation.impute("code", cells="region", **twice)
    s = s.imputation.impute("income", method="regression", x=svy.Cat("grade"), n_imputations=2)
    with pytest.warns(DataWarning, match="'grade', 'income' were imputed"):
        out = s.imputation.impute("sex", **twice | {"on_existing": "ignore"})
    assert [r.y for r in out.imputation.records] == ["code", "sex"]


# ── What it refuses ──────────────────────────────────────────────────────────

INVALID = {
    "not a number": ({"n_imputations": "5"}, "INVALID_TYPE", "integer"),
    "a boolean": ({"n_imputations": True}, "INVALID_TYPE", "integer"),
    "not whole": ({"n_imputations": 2.0}, "INVALID_TYPE", "integer"),
    "none": ({"n_imputations": 0}, "INVALID_RANGE", "n_imputations"),
    "of a mean": ({"method": "mean"}, "METHOD_NOT_APPLICABLE", "draws nothing at random"),
    "of a ratio": (
        {"method": "ratio", "x": "size"},
        "METHOD_NOT_APPLICABLE",
        "draws nothing at random",
    ),
    "without a residual": (
        {"method": "regression", "x": "size", "add_residual": False},
        "METHOD_NOT_APPLICABLE",
        "without a residual",
    ),
    "one name for all": ({"y_imputed": "full"}, "INVALID_TYPE", "'income_{}'"),
    "two numbers in a name": ({"y_imputed": "a{}b{}"}, "INVALID_TYPE", "'income_{}'"),
    "a list of names": ({"y_imputed": ["a", "b"]}, "INVALID_TYPE", "'income_{}'"),
    "a pattern for one": ({"n_imputations": 1, "y_imputed": "a{}"}, "INVALID_TYPE", "without {}"),
    "a name is taken": ({"y_imputed": "taken_{}"}, "OUTPUT_COLUMN_EXISTS", "'taken_2' is taken"),
    "the flag is one of them": (
        {"y_imputed": "a{}", "y_flag": "a2"},
        "OUTPUT_COLUMN_EXISTS",
        "'a2' is taken",
    ),
    "cells without donors": ({"cells": "id"}, "IMPUTATION_NO_DONORS", "id=3"),
}


@pytest.mark.parametrize(("change", "code", "says"), INVALID.values(), ids=INVALID)
def test_invalid_requests(change, code, says):
    s = svy.Sample(DATA.with_columns(taken_2=1), svy.Design(wgt="w"))
    with pytest.raises(SvyError) as err:
        s.imputation.impute(
            **{"y": "income", "method": "hotdeck", "n_imputations": 3, "rng": 1, **change}
        )
    assert err.value.code == code
    assert err.value.where == IMPUTE
    assert says in str(err.value)


# ── Following the data ───────────────────────────────────────────────────────


def test_imputing_again_replaces_the_columns(sample):
    five = sample.imputation.impute("income", n_imputations=5, **HOTDECK)
    with pytest.warns(DataWarning, match="already imputed") as caught:
        two = five.imputation.impute("income", n_imputations=2, **HOTDECK)
    assert [w.message.code for w in caught] == ["IMPUTATION_REPLACED"]
    assert [c for c in two.data.columns if "imp" in c] == ["income_imp1", "income_imp2"]
    one = two.imputation.impute("income", **HOTDECK | {"on_existing": "ignore"})
    assert [c for c in one.data.columns if "imp" in c] == ["income_imp"]
    again = one.imputation.impute("income", n_imputations=2, **HOTDECK | {"on_existing": "ignore"})
    assert set(again.data.columns) == set(two.data.columns)
    assert again._internal_columns == []
    assert len(again.imputation.records) == 1


def test_renamed_columns_are_followed(sample):
    s = sample.imputation.impute("income", n_imputations=2, **HOTDECK)
    out = s.wrangling.rename_columns({"income": "pay", "income_imp2": "second", "region": "area"})
    (record,) = out.imputation.records
    assert (record.y, record.y_imputed, record.cells) == (
        "pay",
        ("income_imp1", "second"),
        ("area",),
    )
    assert (
        out.estimation.mean("pay").estimates[0].se == s.estimation.mean("income").estimates[0].se
    )


def test_rows_and_weights_may_change_afterwards(survey):
    s = survey.imputation.impute("y", method="hotdeck", n_imputations=3, rng=1)
    s = s.wrangling.mutate({"trimmed": svy.col("w").clip(1.2, 2.5)}).update_design(wgt="trimmed")
    kept = s.wrangling.filter_records(svy.col("group") == 1, on_singletons="ignore")
    runs = [kept.estimation.mean(f"y_imp{i}").estimates[0].est for i in (1, 2, 3)]
    assert kept.estimation.mean("y").estimates[0].est == pytest.approx(np.mean(runs), rel=1e-12)


@pytest.mark.parametrize(
    "change",
    [
        {"income": svy.col("income") + 1},
        {"income": svy.lit("none")},
        {"income_imp2": svy.col("income_imp2") + 1},
        {"income_flag": ~svy.col("income_flag")},
        {"income_flag": svy.when(svy.col("income_flag")).then(True).otherwise(None)},
        {"income_flag": svy.col("income_flag").cast(pl.String)},
    ],
    ids=["observed values", "type", "imputed values", "flag", "flag with nulls", "flag type"],
)
def test_changed_values_are_out_of_date(sample, change):
    s = sample.imputation.impute("income", n_imputations=2, **HOTDECK)
    with pytest.raises(DataError) as err:
        s.wrangling.mutate(change).estimation.mean("income")
    assert err.value.code == "IMPUTATION_OUTDATED"
    assert err.value.where == IMPUTE


def test_a_file_keeps_them(survey, tmp_path):
    s = survey.imputation.impute(
        "y", method="regression", x=["x", svy.Cat("group")], n_imputations=3, rng=1
    )
    svy.io.write_parquet(s, tmp_path / "s.parquet")
    back = svy.io.read_parquet(tmp_path / "s.parquet")
    assert back.imputation.records == s.imputation.records
    assert back.estimation.mean("y").to_polars().equals(s.estimation.mean("y").to_polars())


def test_code_that_rebuilds_the_sample_declares_them(sample):
    s = sample.imputation.impute("income", n_imputations=2, **HOTDECK)
    space = {"data": s.data}
    exec(s.to_code(), space)
    rebuilt = space["sample"]
    assert rebuilt.imputation.records[0].y_imputed == ("income_imp1", "income_imp2")
    assert (
        rebuilt.estimation.mean("income")
        .to_polars()
        .equals(s.estimation.mean("income").to_polars())
    )
