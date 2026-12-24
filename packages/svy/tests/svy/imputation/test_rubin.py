# tests/svy/imputation/test_rubin.py
"""The combining rules, against published numbers and values worked by hand."""

import numpy as np
import pytest

from svy.imputation._rubin import pool, pooled_df


def test_df_and_fmi_match_a_published_table():
    # van Buuren (2018), Flexible Imputation of Missing Data, 2nd ed., section 2.4: the pooled
    # nhanes regression with 10 imputations. Inputs are printed to 3-4 digits.
    within, between = np.array([3.408, 0.906]), np.array([1.454, 0.238])
    df, fmi = pooled_df(within, between, 10, np.array([23.0, 23.0]))
    assert df == pytest.approx([12.4, 15.1], abs=0.05)
    assert fmi == pytest.approx([0.408, 0.310], abs=0.0011)


def test_pool_by_hand():
    # Estimates 1, 2, 6 with variances 4, 5, 6: mean 3, W = 5, B = (4 + 1 + 9) / 2 = 7.
    pooled = pool(np.array([[1.0], [2.0], [6.0]]), np.array([[[4.0]], [[5.0]], [[6.0]]]))
    assert pooled.est == pytest.approx([3.0])
    assert pooled.within == pytest.approx(np.array([[5.0]]))
    assert pooled.between == pytest.approx(np.array([[7.0]]))
    assert pooled.total == pytest.approx(np.array([[5 + 4 / 3 * 7]]))


def test_pool_keeps_the_covariances():
    # Deviations from the means (1, 20): (-1, 10) and (1, -10), so B = [[2, -20], [-20, 200]].
    est = np.array([[0.0, 30.0], [2.0, 10.0]])
    cov = np.array([[[1.0, 0.5], [0.5, 4.0]], [[3.0, 1.5], [1.5, 8.0]]])
    pooled = pool(est, cov)
    assert pooled.within == pytest.approx(np.array([[2.0, 1.0], [1.0, 6.0]]))
    assert pooled.between == pytest.approx(np.array([[2.0, -20.0], [-20.0, 200.0]]))


def test_identical_imputations_change_nothing():
    # 0.1 added three times and divided by 3 is not 0.1: the mean must not round.
    est, cov = np.full((3, 1), 0.1), np.full((3, 1, 1), 0.7)
    pooled = pool(est, cov)
    assert (pooled.est[0], pooled.within[0, 0], pooled.between[0, 0]) == (0.1, 0.7, 0.0)
    df, fmi = pooled_df(np.array([0.7]), np.array([0.0]), 3, np.array([15.0]))
    assert (df[0], fmi[0]) == (15.0, 0.0)


def test_an_infinite_complete_df_gives_rubins_original_df():
    # B = 3, W = 1, M = 4: lambda = 3.75 / 4.75, df = 3 / lambda^2.
    df, fmi = pooled_df(np.array([1.0]), np.array([3.0]), 4, np.array([np.inf]))
    lam = 3.75 / 4.75
    assert df[0] == pytest.approx(3 / lam**2)
    assert fmi[0] == pytest.approx(lam + (1 - lam) * 2 / (df[0] + 3))


@pytest.mark.parametrize(
    ("within", "complete"), [(1.0, 0.0), (0.0, 15.0)], ids=["no complete df", "no within"]
)
def test_no_df_left(within, complete):
    df, _ = pooled_df(np.array([within]), np.array([2.0]), 5, np.array([complete]))
    assert df[0] == 0.0
