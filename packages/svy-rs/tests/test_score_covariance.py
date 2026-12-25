"""Covariances of estimates given as columns of scores."""

import polars as pl
import pytest
import svy_rs as ps

DESIGN = {"strata_col": "st", "psu_col": "psu"}


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "st": ["1"] * 4 + ["2"] * 4,
            "psu": ["1", "1", "2", "2", "3", "3", "4", "4"],
            "w": [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 3.0, 1.0],
            "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 1.0, 2.0],
            "a": [1.0, 2.0, 0.0, 1.0, 4.0, 0.0, 1.0, 1.0],
            "b": [0.0, 1.0, 2.0, 3.0, 1.0, 1.0, 0.0, 5.0],
            "inside": [True] * 4 + [False] * 4,
        }
    )


def test_by_hand(df):
    # PSU totals of a are 3, 1 | 4, 2, those of b are 1, 5 | 2, 5: two PSUs a stratum, so each adds
    # the product of its differences.
    var, cov = ps.taylor_score_covariance(df, ["a", "b"], "w", **DESIGN)
    assert var == pytest.approx([2**2 + 2**2, 4**2 + 3**2], rel=1e-14)
    assert cov == pytest.approx([8, 2 * -4 + 2 * -3, 2 * -4 + 2 * -3, 25], rel=1e-14)


def test_the_finite_population_correction_is_by_stratum(df):
    df = df.with_columns(f=pl.when(pl.col("st") == "1").then(0.5).otherwise(0.0))
    var, _ = ps.taylor_score_covariance(df, ["a", "b"], "w", fpc_col="f", **DESIGN)
    assert var == pytest.approx([0.5 * 2**2, 0.5 * 4**2], rel=1e-14)


def test_the_scores_of_a_total_have_its_variance(df):
    df = df.with_columns(score=pl.col("w") * pl.col("y"))
    total = ps.taylor_total(df, "y", "w", **DESIGN)
    frame = total[0] if isinstance(total, tuple) else total
    var, _ = ps.taylor_score_covariance(df, ["score"], "w", **DESIGN)
    assert var == pytest.approx(frame["var"].to_list(), rel=1e-14)


def test_poststratified_scores_count_by_their_distance_to_the_cell(df):
    df = df.with_columns(c=pl.Series([0, 1] * 4), score=pl.col("w") * pl.col("y"))
    calib = {"calib_kind": "poststratification", "calib_cells": ["c"], "calib_prev_wgt": "w"}
    var, _ = ps.taylor_score_covariance(
        df, ["score"], "w", calib_pins_total=True, **DESIGN, **calib
    )
    mean = (pl.col("w") * pl.col("y")).sum().over("c") / pl.col("w").sum().over("c")
    by_hand = df.with_columns(score=pl.col("w") * (pl.col("y") - mean))
    expected, _ = ps.taylor_score_covariance(by_hand, ["score"], "w", **DESIGN)
    assert var == pytest.approx(expected, rel=1e-13)


def test_one_set_of_domain_rows_a_column(df):
    with pytest.raises(ValueError, match="must be equal length, got 2 and 1") as err:
        ps.taylor_score_covariance(df, ["a", "b"], "w", domain_rows_cols=["inside"], **DESIGN)
    assert err.value.code == "SHAPE_MISMATCH"


def test_strata_with_two_psus_stand_for_one_with_a_single_psu(df):
    df = df.with_columns(psu=pl.when(pl.col("st") == "1").then(pl.lit("1")).otherwise("psu"))
    var, _ = ps.taylor_score_covariance(df, ["a", "b"], "w", singleton_method="scale", **DESIGN)
    assert var == pytest.approx([2 * 2**2, 2 * 3**2], rel=1e-14)
