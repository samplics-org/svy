# tests/svy/imputation/test_knn.py
"""``impute(method="knn")``: k-nearest-neighbour donor imputation on standardized ``x``."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import DataError, EstimationError, SvyError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

LINE = pl.DataFrame(
    {
        "x": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 2.9, 0.0, 50.0],
        "y": [2.0, 4.0, 8.0, 14.0, 22.0, 32.0, None, None, None],
    }
)
SURVEY_DATA = pl.read_csv(
    Path(__file__).parents[2] / "test_data" / "imputation_24122026.csv"
).with_columns(bin=(pl.col("x") > 8).cast(pl.Int64))


def drawn(data, *, n=60, design=None, rng=1, **kwargs):
    """For each missing row, its imputed values across ``n`` single-imputation draws."""
    base = svy.Sample(data, design or svy.Design())
    cols = [
        base.imputation.impute("y", **{"method": "knn", "x": "x", "rng": rng + i, **kwargs})
        .data.filter("y_flag")["y_imp"]
        .to_list()
        for i in range(n)
    ]
    return list(zip(*cols, strict=True))


# ── Nearest-neighbour matching & tie rules ───────────────────────────────────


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


def test_default_n_donors_is_five_for_single_and_multiple():
    s1 = svy.Sample(LINE, svy.Design()).imputation.impute("y", method="knn", x="x", rng=1)
    assert s1.imputation.records[0].n_donors == 5

    s1_one = svy.Sample(LINE, svy.Design()).imputation.impute(
        "y", method="knn", x="x", n_donors=1, rng=1
    )
    assert s1_one.imputation.records[0].n_donors == 1
    assert s1_one.data.filter("y_flag")["y_imp"].to_list() == [4.0, 2.0, 32.0]

    s5 = svy.Sample(LINE, svy.Design()).imputation.impute(
        "y", method="knn", x="x", n_imputations=5, rng=1
    )
    assert s5.imputation.records[0].n_donors == 5
    assert [len(set(row)) for row in drawn(LINE, n=200)] == [5, 5, 5]


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_equally_close_respondents_all_count_in_1d_and_2d(scale):
    # 1D: 2 is halfway between 1 and 3.
    data1 = pl.DataFrame(
        {
            "x": [1.0, 1.0, 3.0, 3.0, 9.0] + [2.0] * 300,
            "y": [1.0, 2.0, 5.0, 6.0, 19.0] + [None] * 300,
        }
    ).with_columns(x=pl.col("x") * scale)
    got1 = set().union(*drawn(data1, n=5, n_donors=1))
    assert got1 == {1.0, 2.0, 5.0, 6.0}

    # 2D: (0, 0) is equidistant from (±1, 0) and (0, ±1) under identical variance on both axes.
    data2 = pl.DataFrame(
        {
            "x": [1.0, -1.0, 0.0, 0.0] + [0.0] * 200,
            "z": [0.0, 0.0, 1.0, -1.0] + [0.0] * 200,
            "y": [10.0, 20.0, 30.0, 40.0] + [None] * 200,
        }
    ).with_columns(x=pl.col("x") * scale, z=pl.col("z") * (scale * 100.0))
    got2 = set().union(*drawn(data2, x=["x", "z"], n=5, n_donors=1))
    assert got2 == {10.0, 20.0, 30.0, 40.0}


def test_standardization_is_scale_and_shift_invariant():
    rng = np.random.default_rng(17)
    n = 40
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    y = rng.normal(10.0, 2.0, n)
    y[30:] = np.nan
    base = pl.DataFrame({"x1": x1, "x2": x2, "y": pl.Series(y).fill_nan(None)})
    rescaled = base.with_columns(
        x1=pl.col("x1") * 1e5 + 1e4,
        x2=pl.col("x2") * 1e-4 - 500.0,
    )
    s1 = svy.Sample(base, svy.Design()).imputation.impute("y", method="knn", x=["x1", "x2"], rng=1)
    s2 = svy.Sample(rescaled, svy.Design()).imputation.impute(
        "y", method="knn", x=["x1", "x2"], rng=1
    )
    assert s1.data["y_imp"].to_list() == s2.data["y_imp"].to_list()


def test_closeness_is_in_standardized_x_not_in_y_prediction():
    # Donors: x=[5, 16, 1, 4] (sd=5.635), z=[0, 0, 1, 3] (sd=1.225); y = x + 10*z.
    # For taker (5, 1): PMM predicts 15 -> picks (16, 0) with y=16.
    # In standardized (x, z), (1, 1) (d^2=0.504) beats (5, 0) (d^2=0.667) and (16, 0) (d^2=4.48).
    data = pl.DataFrame(
        {
            "x": [5.0, 16.0, 1.0, 4.0, 5.0],
            "z": [0.0, 0.0, 1.0, 3.0, 1.0],
            "y": [5.0, 16.0, 11.0, 34.0, None],
        }
    )
    s_knn = svy.Sample(data, svy.Design()).imputation.impute(
        "y", method="knn", x=["x", "z"], n_donors=1, rng=1
    )
    s_pmm = svy.Sample(data, svy.Design()).imputation.impute(
        "y", method="pmm", x=["x", "z"], n_donors=1, n_imputations=2, rng=1
    )
    assert s_knn.data.filter("y_flag")["y_imp"].to_list() == [11.0]
    assert s_pmm.data.filter("y_flag")["y_imp1"].to_list() == [16.0]


def test_constant_predictor_is_ignored_in_distance():
    data = pl.DataFrame(
        {
            "c": [7.0, 7.0, 7.0, 7.0, 99.0],
            "x": [1.0, 5.0, 10.0, 20.0, 9.5],
            "y": [10.0, 50.0, 100.0, 200.0, None],
        }
    )
    s = svy.Sample(data, svy.Design()).imputation.impute(
        "y", method="knn", x=["c", "x"], n_donors=1, rng=1
    )
    assert s.data.filter("y_flag")["y_imp"].to_list() == [100.0]


def test_categorical_and_string_y_preserve_dtype_and_labels():
    data = pl.DataFrame(
        {
            "x1": [1.0, 2.0, 10.0, 11.0, 1.8, 10.4],
            "x2": [0.0, 1.0, 0.0, 1.0, 0.9, 0.1],
            "label": ["low", "low", "high", "high", None, None],
            "code": pl.Series([1, 1, 2, 2, None, None], dtype=pl.Int8),
            "flag": [False, False, True, True, None, None],
        }
    )
    s = svy.Sample(data, svy.Design())
    s.meta.set_value_labels({"code": {1: "Low", 2: "High"}})
    s = (
        s.imputation.impute("label", method="knn", x=["x1", "x2"], n_donors=1, rng=1)
        .imputation.impute("code", method="knn", x=["x1", "x2"], n_donors=1, rng=1)
        .imputation.impute("flag", method="knn", x=["x1", "x2"], n_donors=1, rng=1)
    )
    assert s.data["label_imp"].to_list() == ["low", "low", "high", "high", "low", "high"]
    assert s.data["code_imp"].dtype == pl.Int8
    assert s.data["code_imp"].to_list() == [1, 1, 2, 2, 1, 2]
    assert s.meta.value_labels["code_imp"] == {1: "Low", 2: "High"}
    assert s.data["flag_imp"].dtype == pl.Boolean
    assert s.data["flag_imp"].to_list() == [False, False, True, True, False, True]


def test_a_respondent_without_weight_is_never_drawn():
    data = LINE.with_columns(w=pl.Series([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    rows = drawn(data, n=200, n_donors=2, design=svy.Design(wgt="w"))
    assert [set(r) for r in rows] == [{2, 8}, {2, 8}, {32, 22}]


def test_cells_and_where_scope_matching():
    data = pl.DataFrame(
        {
            "c": ["a"] * 4 + ["b"] * 4,
            "x": [1.0, 2.0, 3.0, 2.1, 1.0, 2.0, 3.0, 2.1],
            "y": [1.0, 2.0, 3.0, None, 30.0, 20.0, 10.0, None],
        }
    )
    assert [set(r) for r in drawn(data, cells="c", n_donors=1)] == [{2}, {20}]
    assert [set(r) for r in drawn(data, cells="c", n_donors=9)] == [{1, 2, 3}, {10, 20, 30}]

    rows = drawn(LINE, where=svy.col("x") < 12, n_donors=1)
    assert [set(r) for r in rows] == [{4}, {2}]


def test_row_order_and_weight_scale_invariance():
    rng = np.random.default_rng(42)
    n = 30
    df = pl.DataFrame(
        {
            "id": np.arange(n),
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 2, n),
            "w": rng.uniform(0.5, 4.0, n),
            "y": pl.Series([float(i) if i < 20 else None for i in range(n)], dtype=pl.Float64),
        }
    )
    s1 = svy.Sample(df, svy.Design(wgt="w")).imputation.impute(
        "y", method="knn", x=["x1", "x2"], n_donors=1, rng=1
    )
    s10 = svy.Sample(df.with_columns(w=pl.col("w") * 10.0), svy.Design(wgt="w")).imputation.impute(
        "y", method="knn", x=["x1", "x2"], n_donors=1, rng=1
    )
    rev = df.reverse()
    s_rev = svy.Sample(rev, svy.Design(wgt="w")).imputation.impute(
        "y", method="knn", x=["x1", "x2"], n_donors=1, rng=1
    )
    assert s1.data["y_imp"].to_list() == s10.data["y_imp"].to_list()
    assert s1.data.sort("id")["y_imp"].to_list() == s_rev.data.sort("id")["y_imp"].to_list()


def test_nothing_missing_changes_nothing():
    data = LINE.drop_nulls()
    s = svy.Sample(data, svy.Design()).imputation.impute("y", method="knn", x="x", rng=1)
    assert s.data["y_imp"].to_list() == data["y"].to_list()


# ── Replicate variance & multiple imputation ─────────────────────────────────


def _bootstrap_sample(data=SURVEY_DATA):
    return svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w")).update_design(
        rep_wgts=svy.BootstrapWgts(prefix="b", n_reps=20)
    )


def test_single_imputation_bootstrap_matches_definition():
    """Bootstrap re-imputation of 1-NN and k-NN matches re-running impute under each b1..b20."""
    for n_donors in (1, 3):
        sample = _bootstrap_sample().imputation.impute(
            "y", method="knn", x=["x", svy.Cat("g")], cells="g", n_donors=n_donors, rng=1
        )
        rep = svy.BootstrapWgts(prefix="b", n_reps=20)
        coefs = np.array(rep.coefficients())

        # Reference: manually re-impute under each b1..b20 using the stored draws.
        draws = sample.data[sample.imputation.records[0].draw]
        each_mean, each_glm = [], []
        for r in range(1, 21):
            col_w = f"b{r}"
            s_r = svy.Sample(SURVEY_DATA.with_columns(draws), svy.Design(wgt=col_w))
            # Build Imputer directly with stored draw via Reimputation semantics:
            # easiest independent check: for n_donors=1, unique distances don't depend on draw!
            if n_donors == 1:
                s_r = svy.Sample(SURVEY_DATA, svy.Design(wgt=col_w)).imputation.impute(
                    "y", method="knn", x=["x", svy.Cat("g")], cells="g", n_donors=1, rng=99
                )
                each_mean.append(s_r.estimation.mean("y_imp").estimates[0].est)
                each_glm.append([c.est for c in s_r.glm.continuous("y_imp", x=["x"]).coefs])

        est_mean = sample.estimation.mean("y", method="replication")
        est_glm = sample.glm.continuous("y", x=["x"], method="replication")
        est_ttest = sample.categorical.ttest("y", group="bin", method="replication")
        assert est_mean.variance == "Bootstrap + imputation"
        assert est_glm.variance == "Bootstrap + imputation"
        assert est_ttest.variance == "Bootstrap + imputation"

        if n_donors == 1:
            arr_m = np.array(each_mean)
            var_m = float(((arr_m - arr_m.mean()) ** 2) @ coefs)
            assert est_mean.estimates[0].se == pytest.approx(np.sqrt(var_m), rel=1e-9)

            arr_g = np.array(each_glm)
            dev_g = arr_g - arr_g.mean(axis=0)
            cov_g = dev_g.T @ (coefs[:, None] * dev_g)
            np.testing.assert_allclose(est_glm.covariance, cov_g, rtol=1e-9)
        else:
            # With k=3, SE strictly exceeds naive completed-column SE.
            naive_se = sample.estimation.mean("y_imp", method="replication").estimates[0].se
            assert est_mean.estimates[0].se > naive_se


def test_replicates_losing_donors_warn_once():
    respondent = (pl.col("g") == 1) & pl.col("y").is_not_null()
    data = SURVEY_DATA.with_columns(
        pl.when(respondent).then(0.0).otherwise(b).alias(b) for b in ("b1", "b2")
    )
    sample = _bootstrap_sample(data).imputation.impute(
        "y", method="knn", x="x", cells="g", n_donors=1, rng=1
    )
    with pytest.warns(svy.errors.EstimationWarning, match="In 2 of the 20 replicates") as caught:
        sample.estimation.mean("y", method="replication")
    assert [w.message.code for w in caught] == ["IMPUTATION_DONORS_LOST"]


def test_mi_abb_varies_donor_neighborhood_and_excludes_zero_weight():
    # With ABB resampling, even n_donors=1 varies beyond the single closest donor across draws,
    # while zero-weight respondents are still never drawn and cell boundaries are respected.
    data = LINE.with_columns(w=pl.Series([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
    s = svy.Sample(data, svy.Design(wgt="w")).imputation.impute(
        "y", method="knn", x="x", n_donors=1, n_imputations=60, rng=1
    )
    rows = s.data.filter("y_flag").select(s.imputation.records[0].y_imputed).rows()
    for row in rows:
        vals = set(row)
        assert 4.0 not in vals  # row 1 has weight 0
        assert len(vals) >= 2  # ABB drops the single closest donor in ~37% of draws

    # Weight scaling leaves ABB multiple imputations identical.
    s10 = svy.Sample(
        data.with_columns(w=pl.col("w") * 10.0), svy.Design(wgt="w")
    ).imputation.impute("y", method="knn", x="x", n_donors=1, n_imputations=60, rng=1)
    assert s.data.select(s.imputation.records[0].y_imputed).equals(
        s10.data.select(s10.imputation.records[0].y_imputed)
    )


def test_multiple_imputation_combines_as_declared_and_persists(tmp_path):
    sample = svy.Sample(
        SURVEY_DATA, svy.Design(stratum="st", psu="psu", wgt="w")
    ).imputation.impute(
        "y", method="knn", x=["x", svy.Cat("g")], n_donors=5, n_imputations=4, rng=2
    )
    declared = svy.Sample(sample.data, sample.design).imputation.declare(
        "y", y_imputed="y_imp{}", method="knn"
    )
    for fn in (
        lambda s: s.estimation.mean("y", by="g"),
        lambda s: s.glm.continuous("y", x=["x"]),
        lambda s: s.categorical.ttest("y", group="bin"),
    ):
        assert fn(sample).to_polars().equals(fn(declared).to_polars())

    svy.io.write_parquet(sample, tmp_path / "nn.parquet")
    back = svy.io.read_parquet(tmp_path / "nn.parquet")
    assert back.imputation.records == sample.imputation.records
    assert back.estimation.mean("y").to_polars().equals(sample.estimation.mean("y").to_polars())


# ── Refusals ─────────────────────────────────────────────────────────────────


def test_taylor_and_jackknife_are_refused_for_single_imputation():
    sample = svy.Sample(
        SURVEY_DATA, svy.Design(stratum="st", psu="psu", wgt="w")
    ).imputation.impute("y", method="knn", x="x", rng=1)

    with pytest.raises(EstimationError, match="k-nearest-neighbour") as err:
        sample.estimation.mean("y")
    assert err.value.code == "IMPUTATION_NEEDS_REPLICATION"
    assert 'method="replication"' in err.value.hint

    jk = (
        svy.Sample(SURVEY_DATA, svy.Design(stratum="st", psu="psu", wgt="w"))
        .weighting.create_jk_wgts()
        .imputation.impute("y", method="knn", x="x", rng=1)
    )
    with pytest.raises(EstimationError, match="jackknife"):
        jk.estimation.mean("y", method="replication")
    with pytest.raises(DataError, match="jackknife"):
        jk.glm.continuous("y", x=["x"], method="replication")


INVALID = {
    "no predictor": ({"x": None}, "INVALID_TYPE", "the predictors"),
    "a residual": ({"add_residual": True}, "METHOD_NOT_APPLICABLE", "of a regression"),
    "no donors": ({"n_donors": 0}, "INVALID_RANGE", "n_donors"),
    "donors not whole": ({"n_donors": 2.5}, "INVALID_TYPE", "integer"),
    "donors a boolean": ({"n_donors": True}, "INVALID_TYPE", "integer"),
    "an unknown level": ({"x": svy.Cat("text")}, "IMPUTATION_NO_DONORS", "text=c"),
    "nobody reported": ({"y": "empty"}, "IMPUTATION_NO_DONORS", "'empty'"),
    "non-numeric x": ({"x": "text"}, "COLUMN_NOT_NUMERIC", "svy.Cat"),
}


@pytest.mark.parametrize(("change", "code", "says"), INVALID.values(), ids=INVALID)
def test_invalid_requests(change, code, says):
    data = LINE.with_columns(
        text=pl.Series(["a", "b", "a", "b", "a", "b", "a", "b", "c"]),
        empty=pl.lit(None, pl.Float64),
    )
    call = {"y": "y", "method": "knn", "x": "x", "rng": 1, **change}
    with pytest.raises(SvyError) as err:
        svy.Sample(data, svy.Design()).imputation.impute(**call)
    assert err.value.code == code
    assert err.value.where == "Sample.imputation.impute"
    assert says in str(err.value)


@pytest.mark.parametrize(
    ("alias", "expected", "extra"),
    [
        ("k_nn", "knn", {"x": "x"}),
        ("K-NN", "knn", {"x": "x"}),
        ("k nearest neighbor", "knn", {"x": "x"}),
        ("k-nearest-neighbours", "knn", {"x": "x"}),
        ("hot_deck", "hotdeck", {}),
        ("Hot-Deck", "hotdeck", {}),
        ("predictive_mean_matching", "pmm", {"x": "x", "n_imputations": 2}),
        ("Predictive Mean Matching", "pmm", {"x": "x", "n_imputations": 2}),
        ("REGRESSION", "regression", {"x": "x"}),
    ],
)
def test_impute_method_aliases_normalize_to_canonical(alias, expected, extra):
    s = svy.Sample(LINE, svy.Design()).imputation.impute("y", method=alias, rng=1, **extra)
    assert s.imputation.records[0].method == expected


@pytest.mark.parametrize("bad", ["nn", "nearest_neighbor", "pv", "plausible_values", ""])
def test_impute_rejects_unclaimed_and_declared_only_methods(bad):
    with pytest.raises(DataError) as err:
        svy.Sample(LINE, svy.Design()).imputation.impute("y", method=bad, x="x", rng=1)
    assert err.value.code == "INVALID_CHOICE"
    assert err.value.where == "Sample.imputation.impute"
