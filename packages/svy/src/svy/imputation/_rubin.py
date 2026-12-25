# src/svy/imputation/_rubin.py
"""Rubin's rules (Rubin 1987) with the degrees of freedom of Barnard and Rubin (1999)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Pooled(NamedTuple):
    est: np.ndarray
    within: np.ndarray
    between: np.ndarray
    n_imputations: int

    @property
    def total(self) -> np.ndarray:
        return self.within + (1 + 1 / self.n_imputations) * self.between


def pool(est: np.ndarray, cov: np.ndarray) -> Pooled:
    """Combine M estimates of k quantities, ``est`` (M, k) and ``cov`` (M, k, k)."""
    # Averaging the differences from the first keeps identical imputations exact: B is then 0.
    mean = est[0] + (est - est[0]).mean(axis=0)
    dev = est - mean
    return Pooled(
        est=mean,
        within=cov[0] + (cov - cov[0]).mean(axis=0),
        between=dev.T @ dev / (len(est) - 1),
        n_imputations=len(est),
    )


def pool_rows(
    est: np.ndarray, se: np.ndarray, df: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine each column of ``est`` and ``se`` (M, n) by itself: estimate, SE, df and FMI."""
    var = se**2
    mean = est[0] + (est - est[0]).mean(axis=0)
    within = var[0] + (var - var[0]).mean(axis=0)
    between = ((est - mean) ** 2).sum(axis=0) / (len(est) - 1)
    nu, fmi = pooled_df(within, between, len(est), np.broadcast_to(df, mean.shape))
    return mean, np.sqrt(within + (1 + 1 / len(est)) * between), nu, fmi


def pooled_df(
    within: np.ndarray, between: np.ndarray, n_imputations: int, df: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Degrees of freedom and fraction of missing information of variances ``within + between``.

    ``df`` are those of the complete data. Without between-imputation variance
    nothing is missing, and they stand.
    """
    b = (1 + 1 / n_imputations) * between
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = b / (within + b)
        old = (n_imputations - 1) / lam**2
        observed = (1 - 2 / (df + 3)) * df * (1 - lam)
        nu = 1 / (1 / old + 1 / observed)
        fmi = lam + (1 - lam) * 2 / (nu + 3)
    imputed = between > 0
    return np.where(imputed, nu, df), np.where(imputed, fmi, 0.0)


def joint_wald(pooled: Pooled, at: Sequence[int], df: float) -> tuple[float, float]:
    """The F that the estimates ``at`` are all zero, and its denominator df.

    Li, Raghunathan and Rubin (1991): the between-imputation covariance is taken
    proportional to the within one, since M imputations cannot estimate it whole.
    ``df`` are those of the complete data.
    """
    k = len(at)
    est, within = pooled.est[at], pooled.within[np.ix_(at, at)]
    if not np.isfinite(within).all():
        return np.nan, np.nan
    try:
        ratio = np.linalg.solve(within, pooled.between[np.ix_(at, at)])
        f = est @ np.linalg.solve(within, est) / k
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    r = (1 + 1 / pooled.n_imputations) * np.trace(ratio) / k
    return float(f / (1 + r)), joint_df(float(r), k, pooled.n_imputations, df)


def joint_df(r: float, k: int, n_imputations: int, df: float) -> float:
    """Denominator df of the joint test of k estimates whose variance imputation raised by ``r``."""
    if r <= 0:
        return df
    nu = pooled_df(np.ones(1), np.array([r / (1 + 1 / n_imputations)]), n_imputations, df)[0][0]
    t = k * (n_imputations - 1)
    if k == 1:
        return float(nu)
    if t <= 4:
        return float(nu * (k + 1) / 2)
    # Reiter (2007); needs v > 4 (1 + a).
    a = r * t / (t - 2)
    v = (1 - 2 / (df + 3)) * df
    c1, c2 = v - 2 * (1 + a), v - 4 * (1 + a)
    if 0 < c2 < np.inf:
        z = 1 / c2 + (
            a**2 * c1 / ((1 + a) ** 2 * c2)
            + 8 * a**2 * c1 / ((1 + a) * c2**2)
            + 4 * a**2 / ((1 + a) * c2)
            + 4 * a**2 / (c1 * c2)
            + 16 * a**2 * c1 / c2**3
            + 8 * a**2 / c2**2
        ) / (t - 4)
        return 4 + 1 / z
    # Elsewhere, the large-sample df combined with the observed-data df as for one estimate.
    large = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2
    return 1 / (1 / large + (1 + r) / v)
