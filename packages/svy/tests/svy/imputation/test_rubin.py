# tests/svy/imputation/test_rubin.py
"""The combining rules, against published numbers and values worked by hand."""

import numpy as np
import pytest

from svy.imputation._rubin import Pooled, joint_df, joint_wald, pool, pool_rows, pooled_df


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


# ── Joint tests ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("r", "rounding", "k", "m", "complete", "printed"),
    [
        # mitml's vignette "Analysis": two coefficients, without and with df.com = 46.
        (0.275, 5e-4, 2, 20, np.inf, 674.475),
        (0.275, 5e-4, 2, 20, 46, 39.812),
        # Stata's [MI] mi estimate and mi test: F(2, 105.6), F(1, 92.1) and F(1, 95.3).
        (0.0748, 5e-5, 2, 30, 109, 105.6),
        (0.1200, 5e-5, 1, 30, 109, 92.1),
        (0.0951, 5e-5, 1, 30, 109, 95.3),
    ],
)
def test_joint_df_match_published_output(r, rounding, k, m, complete, printed):
    # r is printed rounded, so the df it gives are a range.
    high, low = (joint_df(r + s * rounding, k, m, complete) for s in (-1, 1))
    digit = 10.0 ** -len(str(printed).split(".")[1]) / 2
    assert low - digit <= printed <= high + digit


def test_joint_df_of_few_imputations():
    # k (M - 1) = 4: Li, Raghunathan and Rubin (1991) give t (1 + 1/k) (1 + 1/r)^2 / 2.
    assert joint_df(0.5, 2, 3, np.inf) == pytest.approx(4 * 1.5 * 9 / 2)


def test_joint_wald_by_hand():
    # W = I, B = diag(0.5, 0.1), M = 5: r = 1.2 * 0.6 / 2 = 0.36, F = (4 + 1) / 2 / 1.36.
    pooled = Pooled(np.array([2.0, 1.0]), np.eye(2), np.diag([0.5, 0.1]), 5)
    f, df = joint_wald(pooled, [0, 1], np.inf)
    assert f == pytest.approx(2.5 / 1.36)
    assert df == pytest.approx(4 + 4 * (1 + 0.75 / 0.36) ** 2)


def test_joint_wald_does_not_depend_on_the_scale_or_the_order():
    rng = np.random.default_rng(2)
    est, a = rng.normal(size=(4, 3)), rng.normal(size=(4, 3, 9))
    cov = a @ a.transpose(0, 2, 1)
    scale = np.array([1.0, 100.0, 0.01])
    expected = joint_wald(pool(est, cov), [0, 1, 2], 20)
    scaled = pool(est * scale, cov * np.outer(scale, scale))
    assert joint_wald(scaled, [0, 1, 2], 20) == pytest.approx(expected)
    assert joint_wald(pool(est, cov), [2, 0, 1], 20) == pytest.approx(expected)


@pytest.mark.parametrize("k", [1, 2, 3, 8])
@pytest.mark.parametrize("m", [2, 3, 5, 20])
@pytest.mark.parametrize("complete", [1.0, 3.0, 8.0, 30.0, 500.0])
def test_joint_df_are_positive_and_fall_as_more_is_missing(k, m, complete):
    df = [joint_df(r, k, m, complete) for r in (0.0, 0.01, 0.1, 0.5, 2.0, 20.0)]
    assert df[0] == complete
    assert np.isfinite(df).all() and min(df) > 0
    if k * (m - 1) > 4:
        assert max(df) == complete


def test_no_joint_test_without_a_covariance():
    singular = Pooled(np.ones(2), np.ones((2, 2)), np.eye(2), 3)
    unidentified = Pooled(np.ones(2), np.full((2, 2), np.nan), np.eye(2), 3)
    for pooled in (singular, unidentified):
        assert np.isnan(joint_wald(pooled, [0, 1], 10)).all()


def test_pool_rows_by_hand():
    # Estimates 1, 2, 6 with SEs 2, sqrt(5), sqrt(6): as test_pool_by_hand.
    est, se, df, fmi = pool_rows(np.array([[1.0], [2.0], [6.0]]), np.sqrt([[4.0], [5], [6]]), 15)
    expected = pooled_df(np.array([5.0]), np.array([7.0]), 3, 15)
    assert (est[0], se[0]) == pytest.approx((3, np.sqrt(5 + 4 / 3 * 7)))
    assert (df[0], fmi[0]) == pytest.approx((expected[0][0], expected[1][0]))
