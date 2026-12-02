"""warmup() runs every estimator path and reports a timing for each.

This doubles as a smoke test that all paths fit end-to-end on synthetic data.
"""

import pytest

import svy_sae

from svy.errors import UsageError


def test_warmup_synthetic_covers_every_path():
    timings = svy_sae.warmup(verbose=False)
    assert set(timings) == {"fh", "eblup", "eblup/bootstrap", "ebp/boxcox"}
    assert all(t > 0 for t in timings.values())


def test_warmup_transformations_add_paths():
    timings = svy_sae.warmup(verbose=False, transformations=("log", "none"), n_mc=10)
    assert "ebp/log" in timings and "ebp/none" in timings


def test_warmup_partial_arguments_rejected():
    import polars as pl

    smp = pl.DataFrame({"area": [1, 2], "x1": [1.0, 2.0], "y": [1.0, 2.0]})
    with pytest.raises(UsageError, match="requires"):
        svy_sae.warmup(smp)
    with pytest.raises(UsageError, match="pass `data`"):
        svy_sae.warmup(y="y")
