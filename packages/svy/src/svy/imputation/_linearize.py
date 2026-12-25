# src/svy/imputation/_linearize.py
"""Descriptors for Taylor variance addition of variables imputed once."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np


#: From the rows of takers and donors of a cell, one block of takers at a time: their positions, a
#: number for each, and the group that the takers with each number (rows) are in with the value of
#: each donor (columns), -1 for none.
Members = Callable[[np.ndarray, np.ndarray], Iterator[tuple[np.ndarray, ...]]]

AT_ONCE = 4_000_000  # numbers in the arrays that pair takers with the donors' values


class Statistic(NamedTuple):
    """Estimates whose scores are ``weight * terms @ coef`` on the rows of their group.

    The terms are 1 and y, and with an x also x, xy, y² and x², each less its origin. With
    ``levels``, y holds codes and the terms are the indicators of each.
    """

    y: np.ndarray
    x: np.ndarray | None
    coef: np.ndarray  # estimates by terms
    group: np.ndarray  # of each estimate
    levels: int = 0
    origin: tuple[float, float] = (0.0, 0.0)
