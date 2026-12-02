"""Padded sizes, so kernels compile once per size bucket rather than per dataset."""

import numpy as np


def bucket(n: int, floor: int) -> int:
    """Smallest power of two that holds `n`, at least `floor`; 0 stays 0."""
    if n == 0:
        return 0
    return max(floor, 1 << (int(n) - 1).bit_length())


def pad(a, shape, fill=0.0) -> np.ndarray:
    """`a` in the leading corner of an array of `shape` filled with `fill`."""
    a = np.asarray(a)
    out = np.full(shape, fill, dtype=a.dtype)
    out[tuple(slice(0, s) for s in a.shape)] = a
    return out
