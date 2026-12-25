# tests/svy/imputation/test_pmm.py
"""``impute(method="pmm")``: the value of a respondent whose prediction is close."""

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import SvyError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

# On a line, so every set of weights gives the same predictions: twice x.
LINE = pl.DataFrame(
    {
        "x": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 2.9, 0.0, 50.0],
        "y": [2.0, 4.0, 8.0, 14.0, 22.0, 32.0, None, None, None],
    }
)


def drawn(data, *, n=60, design=None, rng=1, **kwargs):
    """For each row to impute, its values over the imputations."""
    s = svy.Sample(data, design or svy.Design())
    s = s.imputation.impute(
        "y", **{"method": "pmm", "x": "x", "n_imputations": n, "rng": rng, **kwargs}
    )
    return s.data.filter("y_flag").select(s.imputation.records[0].y_imputed).rows()


@pytest.mark.parametrize(
    ("n_donors", "expected"),
    [
        (1, [{4}, {2}, {32}]),
        (2, [{4, 8}, {2, 4}, {32, 22}]),
        (3, [{2, 4, 8}, {2, 4, 8}, {32, 22, 14}]),
        (6, [{2, 4, 8, 14, 22, 32}] * 3),
        (99, [{2, 4, 8, 14, 22, 32}] * 3),
    ],
)
def test_values_come_from_the_closest_respondents(n_donors, expected):
    assert [set(row) for row in drawn(LINE, n=200, n_donors=n_donors)] == expected


def test_five_respondents_are_the_default():
    assert [len(set(row)) for row in drawn(LINE, n=200)] == [5, 5, 5]
    s = svy.Sample(LINE, svy.Design()).imputation.impute("y", method="pmm", x="x", n_imputations=2)
    assert s.imputation.records[0].n_donors == 5
    s = s.imputation.impute("y", method="hotdeck", n_imputations=2, on_existing="ignore")
    assert s.imputation.records[0].n_donors is None


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_equally_close_respondents_all_count(scale):
    # 2 is halfway between 1 and 3, so its prediction is halfway between theirs.
    data = pl.DataFrame(
        {
            "x": [1.0, 1.0, 3.0, 3.0, 9.0] + [2.0] * 300,
            "y": [1.0, 2.0, 5.0, 6.0, 19.0] + [None] * 300,
        }
    ).with_columns(pl.col("y") * scale)
    imputations = [
        {round(v / scale, 6) for v in column} for column in zip(*drawn(data, n=5, n_donors=1))
    ]
    assert set().union(*imputations) == {1, 2, 5, 6}
    assert all(values & {1, 2} and values & {5, 6} for values in imputations)


def test_closeness_is_in_the_prediction_not_in_x():
    # y = x + 10 z, so the row to impute, with x = 5 and z = 1, is expected to have 15.
    data = pl.DataFrame(
        {
            "x": [5.0, 6.0, 16.0, 1.0, 4.0, 5.0],
            "z": [0.0, 0.0, 0.0, 1.0, 3.0, 1.0],
            "y": [5.0, 6.0, 16.0, 11.0, 34.0, None],
        }
    )
    assert [set(r) for r in drawn(data, x=["x", "z"], n_donors=1)] == [{16}]
    assert [set(r) for r in drawn(data, x=["x", "z"], n_donors=2)] == [{16, 11}]


def test_respondents_alike_in_x_are_one_hot_deck_cell():
    data = pl.DataFrame(
        {"g": ["a"] * 6 + ["b"] * 3, "y": [1, 2, 3, 4, None, None, 100, 101, None]}
    )
    rows = drawn(data, x=svy.Cat("g"), n=300, n_donors=1)
    assert [set(r) for r in rows] == [{1, 2, 3, 4}, {1, 2, 3, 4}, {100, 101}]


def test_draws_follow_weights_that_vary_between_imputations():
    # With exponential multipliers, a respondent of weight r against one of weight 1 has the share
    # rU / (rU + 1 - U), U uniform: on average 1.5 (1 - ln 3 / 2) when r is 3; 1/2, with
    # variance 1/12, when r is 1.
    n, takers = 2000, 50
    data = pl.DataFrame(
        {"x": [1.0, 2.0, 9.0] + [1.5] * takers, "y": [2.0, 4.0, 18.0] + [None] * takers}
    )
    for r, mean in ((3.0, 1.5 * (1 - np.log(3) / 2)), (1.0, 0.5)):
        weighted = data.with_columns(w=pl.Series([r] + [1.0] * (takers + 2)))
        rows = np.array(drawn(weighted, n=n, n_donors=2, design=svy.Design(wgt="w")))
        share = (rows == 2.0).mean(axis=0)
        assert set(np.unique(rows)) == {2.0, 4.0}
        assert share.mean() == pytest.approx(mean, abs=5 * np.sqrt(1 / 12 / n))
    assert share.var(ddof=1) == pytest.approx(1 / 12 + 1 / 6 / takers, rel=5 * np.sqrt(2 / n))


def test_a_respondent_without_weight_is_never_drawn():
    data = LINE.with_columns(w=pl.Series([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    rows = drawn(data, n=200, n_donors=2, design=svy.Design(wgt="w"))
    assert [set(r) for r in rows] == [{2, 8}, {2, 8}, {32, 22}]


def test_with_one_predictor_the_closest_do_not_depend_on_the_weights():
    # Any line orders the respondents by x, however far their values are from it.
    g = np.random.default_rng(3)
    x, y = g.uniform(0, 6, 200), g.normal(0, 5, 200)
    want = [0.7, 3.0, 5.9]
    data = pl.DataFrame({"x": [*x, *want], "y": [*(y + 2 * x), None, None, None]})
    closest = [set((y + 2 * x)[np.argsort(np.abs(x - v))[:3]]) for v in want]
    assert [set(r) for r in drawn(data, n=100, n_donors=3)] == closest


def test_each_cell_has_its_own_line_and_respondents():
    data = pl.DataFrame(
        {
            "c": ["a"] * 4 + ["b"] * 4,
            "x": [1.0, 2.0, 3.0, 2.1, 1.0, 2.0, 3.0, 2.1],
            "y": [1.0, 2.0, 3.0, None, 30.0, 20.0, 10.0, None],
        }
    )
    assert [set(r) for r in drawn(data, cells="c", n_donors=1)] == [{2}, {20}]
    assert [set(r) for r in drawn(data, cells="c", n_donors=9)] == [{1, 2, 3}, {10, 20, 30}]


def test_rows_out_of_scope_neither_give_nor_take():
    rows = drawn(LINE, where=svy.col("x") < 12, n_donors=1)
    assert [set(r) for r in rows] == [{4}, {2}]
    rows = drawn(LINE, where=svy.col("x") > 3, n_donors=9, n=200)
    assert [set(r) for r in rows] == [{8, 14, 22, 32}]


def test_values_keep_their_type_and_labels():
    data = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0, 2.2], "y": pl.Series([1, 2, 2, 3, None], dtype=pl.Int8)}
    )
    s = svy.Sample(data, svy.Design())
    s.meta.set_value_labels({"y": {1: "Low", 2: "Mid", 3: "High"}})
    s = s.imputation.impute("y", method="pmm", x="x", n_imputations=3, rng=1)
    assert s.data["y_imp1"].dtype == pl.Int8
    assert s.data["y_imp1"].null_count() == 0
    assert s.meta.value_labels["y_imp1"] == {1: "Low", 2: "Mid", 3: "High"}


def test_where_everybody_reports_zero_the_values_are_zero():
    data = pl.concat(
        [LINE.with_columns(pl.col("y") * 0, c=pl.lit("a")), LINE.with_columns(c=pl.lit("b"))]
    )
    rows = drawn(data, cells="c", n_donors=1)
    assert [set(r) for r in rows] == [{0}, {0}, {0}, {4}, {2}, {32}]


def test_nothing_missing_changes_nothing():
    data = LINE.drop_nulls()
    s = svy.Sample(data, svy.Design()).imputation.impute("y", method="pmm", x="x", n_imputations=2)
    assert s.data["y_imp1"].to_list() == s.data["y_imp2"].to_list() == data["y"].to_list()


# ── The analyses ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def survey():
    g = np.random.default_rng(8)
    n = 600
    psu = np.repeat(np.arange(40), 15)
    x, group = g.normal(size=n), g.integers(0, 2, n)
    y = np.maximum(0, np.round(20 + 10 * x + 5 * group + g.normal(0, 8, n), -1))
    data = pl.DataFrame(
        {"st": psu // 2, "psu": psu, "w": g.uniform(1, 3, n), "x": x, "group": group}
    )
    data = data.with_columns(y=pl.Series(y).set(pl.Series(g.random(n) < 0.35), None))
    s = svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w"))
    return s.imputation.impute(
        "y", method="pmm", x=["x", svy.Cat("group")], n_donors=3, n_imputations=4, rng=2
    )


@pytest.mark.parametrize(
    "analysis",
    [
        lambda s: s.estimation.mean("y", by="group"),
        lambda s: s.glm.continuous("y", x=["x"]),
        lambda s: s.categorical.ttest("y", group="group"),
    ],
    ids=["mean", "glm", "ttest"],
)
def test_an_analysis_combines_them_as_it_does_declared_ones(survey, analysis):
    declared = svy.Sample(survey.data, survey.design).imputation.declare(
        "y", y_imputed="y_imp{}", method="pmm"
    )
    assert analysis(survey).to_polars().equals(analysis(declared).to_polars())


def test_every_value_was_reported(survey):
    reported = set(survey.data["y"].drop_nulls())
    for name in survey.imputation.records[0].y_imputed:
        assert set(survey.data[name]) <= reported


def test_a_file_and_the_code_keep_them(survey, tmp_path):
    svy.io.write_parquet(survey, tmp_path / "s.parquet")
    back = svy.io.read_parquet(tmp_path / "s.parquet")
    assert back.imputation.records == survey.imputation.records
    space = {"data": survey.data}
    exec(survey.to_code(), space)
    mean = survey.estimation.mean("y").to_polars()
    assert back.estimation.mean("y").to_polars().equals(mean)
    assert space["sample"].estimation.mean("y").to_polars().equals(mean)


def test_what_it_imputes_can_define_the_cells_of_another():
    data = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0] * 6,
            "y": ([1, 1, 2, 2] * 4 + [None] * 8),
            "z": ([10.0, 10.0, 20.0, 20.0] * 4 + [None] * 8),
        }
    )
    s = svy.Sample(data, svy.Design())
    s = s.imputation.impute("y", method="pmm", x="x", n_imputations=3, rng=1)
    s = s.imputation.impute("z", method="hotdeck", cells="y", n_imputations=3, rng=1)
    for i in (1, 2, 3):
        assert s.data[f"z_imp{i}"].to_list() == [10.0 * v for v in s.data[f"y_imp{i}"]]


# ── What it refuses ──────────────────────────────────────────────────────────

INVALID = {
    "one imputation": ({"n_imputations": 1}, "METHOD_NOT_APPLICABLE", "n_imputations=5"),
    "no predictor": ({"x": None}, "INVALID_TYPE", "the predictors"),
    "a residual": ({"add_residual": True}, "METHOD_NOT_APPLICABLE", "of a regression"),
    "no donors": ({"n_donors": 0}, "INVALID_RANGE", "n_donors"),
    "donors not whole": ({"n_donors": 2.5}, "INVALID_TYPE", "integer"),
    "donors a boolean": ({"n_donors": True}, "INVALID_TYPE", "integer"),
    "donors of a hot deck": (
        {"method": "hotdeck", "x": None, "n_donors": 5},
        "METHOD_NOT_APPLICABLE",
        'use method="pmm"',
    ),
    "a text": ({"y": "text"}, "COLUMN_NOT_NUMERIC", "text"),
    "a boolean variable": ({"y": "yes"}, "COLUMN_NOT_NUMERIC", "Boolean"),
    "an unknown level": ({"x": svy.Cat("text")}, "IMPUTATION_NO_DONORS", "text=c"),
    "nobody reported": ({"y": "empty"}, "IMPUTATION_NO_DONORS", "'empty'"),
    "a constant predictor": ({"cells": "text"}, "IMPUTATION_NO_DONORS", "text=c"),
}


@pytest.mark.parametrize(("change", "code", "says"), INVALID.values(), ids=INVALID)
def test_invalid_requests(change, code, says):
    data = LINE.with_columns(
        text=pl.Series(["a", "b", "a", "b", "a", "b", "a", "b", "c"]),
        yes=pl.Series([True, None] * 4 + [False]),
        empty=pl.lit(None, pl.Float64),
    )
    call = {"y": "y", "method": "pmm", "x": "x", "n_imputations": 3, "rng": 1, **change}
    with pytest.raises(SvyError) as err:
        svy.Sample(data, svy.Design()).imputation.impute(**call)
    assert err.value.code == code
    assert err.value.where == "Sample.imputation.impute"
    assert says in str(err.value)
