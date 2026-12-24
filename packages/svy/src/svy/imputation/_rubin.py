# src/svy/imputation/_rubin.py
"""Rubin's rules (Rubin 1987) with the degrees of freedom of Barnard and Rubin (1999)."""

from __future__ import annotations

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


def pooled_df(
    within: np.ndarray, between: np.ndarray, n_imputations: int, df: np.ndarray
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
