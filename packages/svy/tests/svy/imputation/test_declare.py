# tests/svy/imputation/test_declare.py
"""``sample.imputation.declare()``: what it records and refuses, and how the record follows the data."""

import copy
import sys

import polars as pl
import pytest

import svy

from svy.errors import DataError, DesignError
from svy.imputation import Imputed


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA = pl.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "w": [1.0, 2.0, 1.5, 1.0],
        "g": [1, 1, 2, 2],
        "income": [10.0, None, 30.0, None],
        "inc_1": [10.0, 21.0, 30.0, 44.0],
        "inc_2": [10.0, 25.0, 30.0, 41.0],
        "sex_1": ["f", "m", "f", "f"],
        "sex_2": ["f", "m", "f", "m"],
        "imputed": [False, True, False, True],
    }
)
INCOME = Imputed("income", ("inc_1", "inc_2"), "hotdeck", "imputed")
SEX = Imputed("sex", ("sex_1", "sex_2"))


@pytest.fixture
def plain():
    return svy.Sample(DATA, svy.Design(wgt="w", case_id="id"))


@pytest.fixture
def sample(plain):
    s = plain.imputation.declare(
        "income", y_imputed=["inc_1", "inc_2"], method="hotdeck", y_flag="imputed"
    )
    return s.imputation.declare("sex", y_imputed=["sex_1", "sex_2"])


# ── The record ───────────────────────────────────────────────────────────────


def test_records_come_in_the_order_declared(plain, sample):
    assert sample.imputation.records == (INCOME, SEX)
    assert plain.imputation.records == ()


def test_declaring_again_replaces_the_record(sample):
    again = sample.imputation.declare("income", y_imputed=["inc_2", "inc_1"])
    assert again.imputation.records == (SEX, Imputed("income", ("inc_2", "inc_1")))


def test_inplace(plain):
    assert plain.imputation.declare("sex", y_imputed=["sex_1", "sex_2"], inplace=True) is plain
    assert plain.imputation.records == (SEX,)


def test_columns_may_come_from_an_iterator(plain):
    s = plain.imputation.declare("sex", y_imputed=(f"sex_{i}" for i in (1, 2)))
    assert s.imputation.records == (SEX,)


@pytest.mark.parametrize(
    ("pattern", "names"),
    [
        ("PV{}MATH", [f"PV{i}MATH" for i in range(1, 12)]),
        ("inc_{}", ["inc_1", "inc_2"]),
        ("_{}_inc", ["_1_inc", "_2_inc"]),
        ("inc_{}", ["inc_01", "inc_02", "inc_03"]),
        ("inc.{}(k$)", ["inc.1(k$)", "inc.2(k$)"]),
        ("{}", ["1", "2"]),
    ],
    ids=["middle", "end", "start", "zero-padded", "regex characters", "alone"],
)
def test_a_pattern_finds_the_columns_in_number_order(pattern, names):
    others = ["PV1READ", "pv12math", "PV12MATHS", "inc_", "inc_x", "inc_1b", "incX1(k$)"]
    data = pl.DataFrame({c: [1.0, 2.0] for c in [*sorted(names, reverse=True), *others]})
    s = svy.Sample(data).imputation.declare("y", y_imputed=pattern)
    assert s.imputation.records == (Imputed("y", tuple(names)),)


@pytest.mark.parametrize(
    ("names", "says"),
    [
        (["inc_a", "INC_1", "INC_2"], "No column is named 'inc_{}' with a number"),
        (["inc_2", "inc_3"], "found inc_2, inc_3."),
        (["inc_0", "inc_1", "inc_2"], "found inc_0, inc_1, inc_2."),
        (["inc_1", "inc_2", "inc_4"], "found inc_1, inc_2, inc_4."),
        (["inc_2024", "inc_1", "inc_2"], "found inc_1, inc_2, inc_2024."),
        (["inc_1", "inc_01", "inc_2"], "found inc_01, inc_1, inc_2."),
        (["inc_1"], "has 1 column(s)"),
        ([f"inc_{i}" for i in range(2, 40)], "inc_12, inc_13, ...."),
    ],
    ids=["none", "no first", "zero", "gap", "a year", "same number twice", "one", "many"],
)
def test_a_pattern_that_is_not_a_set_of_imputations_is_refused(names, says):
    s = svy.Sample(pl.DataFrame({c: [1.0, 2.0] for c in names}))
    with pytest.raises(DataError) as err:
        s.imputation.declare("y", y_imputed="inc_{}")
    assert err.value.code == "IMPUTATION_COLUMNS_INVALID"
    assert says in err.value.detail


@pytest.mark.parametrize(
    "method",
    ["plausible_values", "regression", "hotdeck", "knn", "pmm", "chained_equations", "other"],
)
def test_methods(plain, method):
    s = plain.imputation.declare("sex", y_imputed="sex_{}", method=method)
    assert s.imputation.records[0].method == method


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("pv", "plausible_values"),
        ("PVS", "plausible_values"),
        ("Plausible-Values", "plausible_values"),
        ("plausible values", "plausible_values"),
        ("mice", "chained_equations"),
        ("FCS", "chained_equations"),
        ("chained-equations", "chained_equations"),
        ("hot_deck", "hotdeck"),
        ("Hot-Deck", "hotdeck"),
        ("k_nn", "knn"),
        ("K-NN", "knn"),
        ("k nearest neighbor", "knn"),
        ("k-nearest-neighbours", "knn"),
        ("predictive_mean_matching", "pmm"),
        ("Predictive Mean Matching", "pmm"),
    ],
)
def test_method_aliases_normalize_to_canonical(plain, given, expected):
    s = plain.imputation.declare("sex", y_imputed="sex_{}", method=given)
    assert s.imputation.records[0].method == expected


@pytest.mark.parametrize("bad", ["nn", "nearest_neighbor", "mean", "ratio"])
def test_unclaimed_or_non_mi_methods_refused(plain, bad):
    with pytest.raises(DataError) as err:
        plain.imputation.declare("sex", y_imputed="sex_{}", method=bad)
    assert err.value.code == "INVALID_CHOICE"


def test_the_design_does_not_change(plain, sample):
    assert sample.design == plain.design


def test_declare_is_experimental(plain, monkeypatch):
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    with pytest.warns(svy.errors.ExperimentalWarning, match=r"declare\(\) is experimental"):
        plain.imputation.declare("sex", y_imputed=["sex_1", "sex_2"])


def test_the_sample_prints_its_imputed_variables(plain, sample):
    assert "Imputed  : income, sex (2 imputations)" in str(sample)
    assert "Imputed  : income, sex (2 imputations)" in sample.__plain_str__()
    assert "Imputed" not in str(plain)


# ── Refusals ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "code", "says"),
    [
        ({"y_imputed": "inc_1"}, "INVALID_TYPE", "a list of column names"),
        ({"y_imputed": "inc_{i}"}, "INVALID_TYPE", "{} stands for the imputation number"),
        ({"y_imputed": "inc_{}_{}"}, "IMPUTATION_COLUMNS_INVALID", "more than once"),
        ({"y_imputed": ["inc_{}"]}, "IMPUTATION_COLUMNS_INVALID", "has 1 column"),
        ({"y_imputed": 3}, "INVALID_TYPE", "a list of column names"),
        ({"y_imputed": ["inc_1", 2]}, "INVALID_TYPE", "a list of column names"),
        ({"y_imputed": []}, "IMPUTATION_COLUMNS_INVALID", "has 0 column"),
        ({"y_imputed": ["inc_1"]}, "IMPUTATION_COLUMNS_INVALID", "at least two"),
        ({"y_imputed": ["inc_1", "inc_1"]}, "IMPUTATION_COLUMNS_INVALID", "twice"),
        ({"y_imputed": ["y", "inc_1"]}, "IMPUTATION_COLUMNS_INVALID", "one of its imputations"),
        ({"y_imputed": ["inc_1", "inc_9"]}, "MISSING_COLUMNS", "inc_9"),
        ({"y_imputed": ["inc_1", "sex_1"]}, "IMPUTATION_COLUMNS_INVALID", "sex_1 is String"),
        ({"y": 3}, "INVALID_TYPE", "a variable name"),
        ({"y": ""}, "IMPUTATION_COLUMNS_INVALID", "needs a name"),
        ({"method": 1}, "INVALID_TYPE", "text"),
        ({"method": "bogus"}, "INVALID_CHOICE", "'hotdeck'"),
        ({"y_flag": ""}, "INVALID_TYPE", "text"),
        ({"y_flag": "nope"}, "MISSING_COLUMNS", "nope"),
        ({"y_flag": "inc_1"}, "IMPUTATION_COLUMNS_INVALID", "both the flag"),
        ({"y_flag": "id"}, "IMPUTATION_COLUMNS_INVALID", "true or false"),
        ({"y_flag": "income"}, "IMPUTATION_COLUMNS_INVALID", "true or false"),
        ({"y_flag": "sex_1"}, "IMPUTATION_COLUMNS_INVALID", "true or false"),
    ],
)
def test_invalid_declarations(plain, kwargs, code, says):
    args = {"y": "y", "y_imputed": ["inc_1", "inc_2"]} | kwargs
    with pytest.raises(DataError) as err:
        plain.imputation.declare(args.pop("y"), **args)
    assert err.value.code == code
    assert says in str(err.value)
    assert plain.imputation.records == ()


@pytest.mark.parametrize("dtype", [pl.Boolean, pl.Int8, pl.Float64])
def test_a_flag_may_be_boolean_or_0_1(dtype):
    s = svy.Sample(DATA.with_columns(pl.col("imputed").cast(dtype)), svy.Design(wgt="w"))
    s = s.imputation.declare("income", y_imputed=["inc_1", "inc_2"], y_flag="imputed")
    assert s.imputation.records[0].y_flag == "imputed"


def test_a_flag_with_a_null_is_refused():
    d = DATA.with_columns(imputed=pl.Series([False, True, None, True]))
    with pytest.raises(DataError, match="on every row"):
        svy.Sample(d).imputation.declare("income", y_imputed=["inc_1", "inc_2"], y_flag="imputed")


def test_a_flag_that_misses_an_imputed_row_is_refused():
    d = DATA.with_columns(imputed=pl.Series([False, True, False, False]))
    with pytest.raises(DataError, match=r"says 1 row\(s\) were not imputed"):
        svy.Sample(d).imputation.declare("income", y_imputed=["inc_1", "inc_2"], y_flag="imputed")


@pytest.mark.parametrize(
    "income",
    [
        [10.0, None, 31.0, None],  # not equal to the imputations where observed
        [1.0, 2.0, 3.0, 4.0],
    ],
    ids=["one value differs", "another variable"],
)
def test_a_name_taken_by_another_column_is_refused(income):
    s = svy.Sample(DATA.with_columns(income=pl.Series(income)), svy.Design(wgt="w"))
    with pytest.raises(DataError, match="not completed versions") as err:
        s.imputation.declare("income", y_imputed=["inc_1", "inc_2"])
    assert err.value.code == "IMPUTATION_NAME_TAKEN"


def test_an_unknown_method_points_to_the_accessor(plain):
    with pytest.raises(AttributeError, match="sample.imputation"):
        plain.imputation.combine


# ── Following the data ───────────────────────────────────────────────────────


def test_copies_and_filters_keep_the_records(sample):
    for s in (
        sample.clone(),
        copy.deepcopy(sample),
        sample.wrangling.filter_records(svy.col("g") == 1),
        sample.wrangling.mutate({"twice": svy.col("inc_1") * 2}),
        sample.update_design(wgt=None),
    ):
        assert s.imputation.records == (INCOME, SEX)


@pytest.mark.parametrize("inplace", [False, True])
def test_renaming_columns_renames_the_record(sample, inplace):
    renames = {"inc_1": "a", "imputed": "f", "income": "y"}
    s = sample.wrangling.rename_columns(renames, inplace=inplace)
    assert s.imputation.records == (Imputed("y", ("a", "inc_2"), "hotdeck", "f"), SEX)


def test_clean_names_renames_the_record():
    d = DATA.rename({"sex_1": "Sex 1", "sex_2": "Sex 2"})
    s = svy.Sample(d).imputation.declare("sex", y_imputed=["Sex 1", "Sex 2"])
    assert s.wrangling.clean_names().imputation.records == (SEX,)


def test_a_rename_onto_an_imputed_variable_is_refused(sample):
    with pytest.raises(DataError, match="not completed versions") as err:
        sample.wrangling.rename_columns({"g": "sex", "sex_1": "s1"}, inplace=True)
    assert err.value.code == "IMPUTATION_NAME_TAKEN"
    assert "g" in sample.data.columns and sample.imputation.records == (INCOME, SEX)


def test_a_column_written_over_the_name_is_caught_by_the_estimate(plain):
    s = plain.imputation.declare("score", y_imputed=["inc_1", "inc_2"])
    s = s.wrangling.mutate({"score": svy.col("w")})
    with pytest.raises(DataError) as err:
        s.estimation.mean("score")
    assert err.value.code == "IMPUTATION_NAME_TAKEN"


def test_columns_in_use_are_protected(sample):
    with pytest.raises(DataError, match=r"inc_1 \(imputation of 'income'\)") as err:
        sample.wrangling.remove_columns(["g", "inc_1"])
    assert err.value.code == "DROP_PROTECTED_COLUMNS"
    with pytest.raises(DataError, match=r"imputed \(flag of 'income'\)") as err:
        sample.wrangling.keep_columns(["id", "w", "inc_1", "inc_2", "sex_1", "sex_2"])
    assert err.value.code == "KEEP_DROPS_PROTECTED"


@pytest.mark.parametrize(
    "drop",
    [
        lambda w: w.remove_columns("inc_1", force=True),
        lambda w: w.keep_columns(["id", "w", "sex_1", "sex_2"], force=True),
    ],
    ids=["remove", "keep"],
)
def test_forcing_a_column_out_forgets_its_variable(sample, drop):
    with pytest.warns(svy.errors.DataWarning, match="'income'") as caught:
        s = drop(sample.wrangling)
    assert [w.message.code for w in caught] == ["IMPUTATION_FORGOTTEN"]
    assert s.imputation.records == (SEX,)
    assert sample.imputation.records == (INCOME, SEX)


def test_forcing_the_flag_out_keeps_the_variable(sample):
    s = sample.wrangling.remove_columns("imputed", force=True)
    assert s.imputation.records == (Imputed("income", ("inc_1", "inc_2"), "hotdeck"), SEX)


def test_new_data_must_hold_the_imputations(sample):
    with pytest.raises(DataError, match="inc_2"):
        sample.update_data(DATA.drop("inc_2"), inplace=True)
    assert "inc_2" in sample.data.columns
    new = sample.update_data(DATA.with_columns(g=pl.lit(5)))
    assert new.imputation.records == (INCOME, SEX)


# ── Saving, code, comparing and combining ────────────────────────────────────


def test_to_code_declares_them_again(sample):
    names = {"data": DATA}
    exec(sample.to_code(), names)
    assert names["sample"].imputation.records == (INCOME, SEX)


def test_parquet_keeps_them(sample, tmp_path):
    svy.io.write_parquet(sample, tmp_path / "s.parquet")
    back = svy.io.read_parquet(tmp_path / "s.parquet")
    assert back.imputation.records == (INCOME, SEX)
    assert sample.compare(back).equal


def test_parquet_keeps_a_method_this_version_does_not_know(sample, tmp_path):
    svy.io.write_parquet(sample, tmp_path / "s.parquet")
    saved = pl.read_parquet_metadata(tmp_path / "s.parquet")
    saved.pop("ARROW:schema", None)
    saved["svy-imputation"] = saved["svy-imputation"].replace("hotdeck", "later")
    DATA.write_parquet(tmp_path / "later.parquet", metadata=saved)
    back = svy.io.read_parquet(tmp_path / "later.parquet")
    assert [r.method for r in back.imputation.records] == ["later", None]


def test_parquet_read_without_a_column_says_what_is_lost(sample, tmp_path):
    svy.io.write_parquet(sample, tmp_path / "s.parquet")
    with pytest.warns(svy.errors.IoWarning, match="'income'") as caught:
        back = svy.io.read_parquet(tmp_path / "s.parquet", cols=["id", "w", "sex_1", "sex_2"])
    assert [w.message.code for w in caught] == ["IO_IMPUTATION_NOT_READ"]
    assert back.imputation.records == (SEX,)


def test_compare_reports_them(plain, sample):
    result = plain.compare(sample)
    assert not result.equal
    rows = result.to_polars("meta").select("var", "field", "kind", "base", "other").rows()
    assert rows == [
        (
            "income",
            "imputation",
            "imputation_only_other",
            None,
            "inc_1, inc_2, method=hotdeck, y_flag=imputed",
        ),
        ("sex", "imputation", "imputation_only_other", None, "sex_1, sex_2"),
    ]
    assert plain.compare(sample, cols=["g"]).equal


def test_combined_samples_keep_shared_records(sample):
    assert svy.combine_samples([sample, sample.clone()]).imputation.records == (INCOME, SEX)


def test_combining_different_records_is_refused(plain, sample):
    with pytest.raises(DesignError, match="sample 1: income, sex; sample 2: none") as err:
        svy.combine_samples([sample, plain])
    assert "sample.imputation.declare" in str(err.value)
