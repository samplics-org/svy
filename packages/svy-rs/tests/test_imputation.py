"""Tests for the svy_rs imputation kernels."""

from __future__ import annotations

import numpy as np
import pytest
import svy_rs as rs


def _base_inputs():
    x = np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]], dtype=np.float64)
    y = np.array([10.0, 30.0, np.nan, 50.0, 90.0, np.nan], dtype=np.float64)
    order = np.array([1, 2, 0, 3, 4, 0], dtype=np.int64)
    cell = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    taker = np.array([False, False, True, False, False, True], dtype=bool)
    w = np.array([1.0, 3.0, 2.0, 2.0, 2.0, 4.0], dtype=np.float64)
    draw = np.zeros(6, dtype=np.float64)
    return x, y, order, cell, taker, w, draw


def test_mean_and_reimpute_batch():
    x, y, order, cell, taker, w, draw = _base_inputs()
    k = rs.ImputerKernel("mean", False, 0, True, x, y, order, cell, 2, taker, w, draw)
    assert k.value[2] == pytest.approx(25.0, rel=1e-12)
    assert k.value[5] == pytest.approx(70.0, rel=1e-12)

    reps = np.array(
        [
            [0.0, 4.0, 2.0, 2.0, 2.0, 4.0],
            [0.0, 0.0, 2.0, 2.0, 2.0, 4.0],
        ],
        dtype=np.float64,
    )
    vals, src, as_donors, lost = k.reimpute_batch(reps, False)
    assert not as_donors
    assert src is None
    assert vals is not None
    # Batch outputs are taker-only: rows 2 and 5 are columns 0 and 1.
    assert vals[0, 0] == pytest.approx(30.0, rel=1e-12)
    assert vals[0, 1] == pytest.approx(70.0, rel=1e-12)
    assert vals[1, 0] == pytest.approx(25.0, rel=1e-12)
    assert lost == [False, True]


def test_from_seed_deterministic_and_advances():
    x, y, order, cell, taker, w, _ = _base_inputs()
    a = rs.ImputerKernel.from_seed("hotdeck", False, 0, True, x, y, order, cell, 2, taker, w, 42)
    b = rs.ImputerKernel.from_seed("hotdeck", False, 0, True, x, y, order, cell, 2, taker, w, 42)
    c = rs.ImputerKernel.from_seed("hotdeck", False, 0, True, x, y, order, cell, 2, taker, w, 43)
    assert np.array_equal(a.draw, b.draw)
    assert np.array_equal(a.source, b.source)
    assert not np.array_equal(a.draw, c.draw)


def test_impute_batch_pmm_and_hotdeck():
    x = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 5.0], [1.0, 10.0], [1.0, 4.8]], dtype=np.float64)
    y = np.array([10.0, 20.0, 50.0, 100.0, np.nan], dtype=np.float64)
    order = np.array([1, 2, 3, 4, 0], dtype=np.int64)
    cell = np.zeros(5, dtype=np.int64)
    taker = np.array([False, False, False, False, True], dtype=bool)
    w = np.ones(5, dtype=np.float64)
    vals, src, as_donors = rs.impute_batch_rs(
        "pmm", False, 1, True, x, y, order, cell, 1, taker, w, 4, 7
    )
    assert as_donors and vals is None and src is not None
    assert src.shape == (4, 1)
    assert np.all(src[:, 0] == 2)


def test_undetermined_error_carries_code_cell_and_takers():
    x = np.array([[0.0], [0.0], [3.0]], dtype=np.float64)
    y = np.array([10.0, 30.0, np.nan], dtype=np.float64)
    order = np.array([1, 2, 0], dtype=np.int64)
    cell = np.zeros(3, dtype=np.int64)
    taker = np.array([False, False, True], dtype=bool)
    w = np.ones(3, dtype=np.float64)
    draw = np.zeros(3, dtype=np.float64)
    with pytest.raises(rs.KernelValueError) as exc_info:
        rs.ImputerKernel("ratio", False, 0, True, x, y, order, cell, 1, taker, w, draw)
    assert exc_info.value.code == "IMPUTATION_NO_DONORS"
    assert exc_info.value.cell == 0
    assert exc_info.value.takers == 1


def test_empty_scope_and_invalid_method():
    x = np.empty((0, 1), dtype=np.float64)
    empty_f = np.empty(0, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.int64)
    empty_b = np.empty(0, dtype=bool)
    k = rs.ImputerKernel(
        "mean", False, 0, True, x, empty_f, empty_i, empty_i, 0, empty_b, empty_f, empty_f
    )
    assert len(k.value) == 0

    with pytest.raises(rs.KernelValueError) as exc_info:
        rs.ImputerKernel(
            "bogus", False, 0, True, x, empty_f, empty_i, empty_i, 0, empty_b, empty_f, empty_f
        )
    assert exc_info.value.code == "INVALID_VALUE"


def test_linearized_variance_matches_mean_imputation():
    import polars as pl

    # 2 strata x 2 PSUs, 1 taker imputed by cell mean; verify variance > naive complete-case variance.
    n = 8
    x = np.ones((n, 1), dtype=np.float64)
    y_obs = np.array([10.0, 20.0, 30.0, np.nan, 40.0, 50.0, 60.0, 70.0], dtype=np.float64)
    order = np.array([1, 2, 3, 0, 4, 5, 6, 7], dtype=np.int64)
    cell = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    taker = np.array([False, False, False, True, False, False, False, False], dtype=bool)
    w = np.ones(n, dtype=np.float64)
    draw = np.zeros(n, dtype=np.float64)
    kernel = rs.ImputerKernel("mean", False, 0, True, x, y_obs, order, cell, 2, taker, w, draw)
    y_comp = np.where(taker, kernel.value, y_obs)
    mean = float(np.mean(y_comp))
    coef = np.array([[-mean / n, 1.0 / n]], dtype=np.float64)
    group = np.zeros(n, dtype=np.int64)
    df = pl.DataFrame(
        {
            "st": [0, 0, 0, 0, 1, 1, 1, 1],
            "psu": [0, 0, 1, 1, 2, 2, 3, 3],
            "w": w,
        }
    )

    acc = rs.LinearizedVariance(n, 1, w)
    acc.add_base_scores(
        np.array([0], dtype=np.int64),
        y_comp,
        None,
        None,
        coef,
        np.array([0], dtype=np.int64),
        group,
    )
    acc.add_donor_contribution(
        kernel,
        np.arange(n, dtype=np.int64),
        np.array([0], dtype=np.int64),
        y_comp,
        None,
        None,
        coef,
        np.array([0], dtype=np.int64),
        group,
        True,
        False,
    )
    var, cov = acc.finalize(df, "w", group, strata_col="st", psu_col="psu")
    # Without donor score addition, variance on y_comp directly:
    naive = rs.LinearizedVariance(n, 1, w)
    naive.add_base_scores(
        np.array([0], dtype=np.int64),
        y_comp,
        None,
        None,
        coef,
        np.array([0], dtype=np.int64),
        group,
    )
    var_naive, _ = naive.finalize(df, "w", group, strata_col="st", psu_col="psu")
    assert var[0] > var_naive[0]
    assert cov[0] == pytest.approx(var[0], rel=1e-12)


def test_taylor_batch_matches_single_calls():
    import polars as pl

    rng = np.random.default_rng(7)
    n = 40
    df = pl.DataFrame(
        {
            "st": np.repeat([0, 1], n // 2),
            "psu": np.repeat(np.arange(8), n // 8),
            "by": np.tile(["a", "b"], n // 2),
            "w": rng.uniform(1.0, 3.0, n),
            "y1": rng.normal(10.0, 2.0, n),
            "y2": rng.normal(12.0, 2.0, n),
            "x": rng.uniform(2.0, 5.0, n),
            "c1": rng.choice(["u", "v", "w"], size=n),
            "c2": rng.choice(["u", "v", "w"], size=n),
        }
    )

    mean_batch = rs.taylor_mean_batch(
        df, ["y1", "y2"], "w", strata_col="st", psu_col="psu", by_col="by"
    )
    for col, (frame, cov) in zip(["y1", "y2"], mean_batch, strict=True):
        ref_frame, ref_cov = rs.taylor_mean(
            df, col, "w", strata_col="st", psu_col="psu", by_col="by"
        )
        assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
        assert frame["var"].to_list() == pytest.approx(ref_frame["var"].to_list(), rel=1e-12)
        assert cov == pytest.approx(ref_cov, rel=1e-12)

    prop_batch = rs.taylor_prop_batch(
        df, ["c1", "c2"], "w", strata_col="st", psu_col="psu", by_col="by"
    )
    for col, (frame, cov) in zip(["c1", "c2"], prop_batch, strict=True):
        ref_frame, ref_cov = rs.taylor_prop(
            df, col, "w", strata_col="st", psu_col="psu", by_col="by"
        )
        assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
        assert cov == pytest.approx(ref_cov, rel=1e-12)

    q_batch = rs.taylor_quantile_batch(
        df, ["y1", "y2"], "w", [0.25, 0.75], strata_col="st", psu_col="psu", by_col="by"
    )
    for col, (frame, _) in zip(["y1", "y2"], q_batch, strict=True):
        ref_frame = rs.taylor_quantile(
            df, col, "w", [0.25, 0.75], strata_col="st", psu_col="psu", by_col="by"
        )
        assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
        assert frame["var"].to_list() == pytest.approx(ref_frame["var"].to_list(), rel=1e-12)
