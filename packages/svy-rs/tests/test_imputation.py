"""Tests for the svy_rs imputation kernels."""

from __future__ import annotations

import numpy as np
import polars as pl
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


def test_reimpute_estimate_matches_hand_calculations():
    # Donors 0 (y=10, w=1) and 1 (y=30, w=3); taker 2 (w=2).
    x = np.ones((3, 1), dtype=np.float64)
    y_obs = np.array([10.0, 30.0, 0.0], dtype=np.float64)
    order = np.zeros(3, dtype=np.int64)
    cell = np.zeros(3, dtype=np.int64)
    taker = np.array([False, False, True], dtype=bool)
    w = np.array([1.0, 3.0, 2.0], dtype=np.float64)
    kernel = rs.ImputerKernel.from_seed(
        "mean", False, 0, True, x, y_obs, order, cell, 1, taker, w, 0, False
    )

    y_base = np.array([10.0, 30.0, 25.0], dtype=np.float64)
    x_base = np.array([2.0, 4.0, 6.0], dtype=np.float64)
    grp = np.zeros(3, dtype=np.int64)
    dom = np.ones(3, dtype=bool)
    scope = np.array([0, 1, 2], dtype=np.int64)
    # Rep 0: donor mean = (2*10 + 2*30)/4 = 20 -> total = 2*10 + 2*30 + 1*20 = 100.
    # Rep 1: no donors with positive weight -> lost=True, taker keeps 25.
    rep_w = np.array([[2.0, 2.0, 1.0], [0.0, 0.0, 2.0]], dtype=np.float64)

    theta_mean, lost_y, _, _ = rs.reimpute_estimate_rs(
        "mean",
        1,
        grp,
        dom,
        rep_w,
        True,
        y_f64=y_base,
        y_kernel=kernel,
        y_scope=scope,
    )
    np.testing.assert_allclose(theta_mean, [[20.0], [25.0]], rtol=1e-12)
    assert lost_y == [False, True]

    theta_tot, _, _, _ = rs.reimpute_estimate_rs(
        "total",
        1,
        grp,
        dom,
        rep_w,
        True,
        y_f64=y_base,
        y_kernel=kernel,
        y_scope=scope,
    )
    np.testing.assert_allclose(theta_tot, [[100.0], [50.0]], rtol=1e-12)

    theta_ratio, _, _, _ = rs.reimpute_estimate_rs(
        "ratio",
        1,
        grp,
        dom,
        rep_w,
        True,
        y_f64=y_base,
        x_f64=x_base,
        y_kernel=kernel,
        y_scope=scope,
    )
    # Rep 0: sum(w*y) = 100, sum(w*x) = 2*2 + 2*4 + 1*6 = 18.
    np.testing.assert_allclose(theta_ratio, [[100.0 / 18.0], [50.0 / 12.0]], rtol=1e-12)

    with pytest.raises(rs.KernelValueError) as exc_info:
        rs.reimpute_estimate_rs("unknown", 1, grp, dom, rep_w, True, y_f64=y_base)
    assert exc_info.value.code == "INVALID_VALUE"


def test_fit_glm_reps_imputed_matches_per_replicate_fit():
    # Six rows: last two takers imputed by cell mean; fit y ~ 1 + x1 across 2 replicates.
    x_imp = np.ones((6, 1), dtype=np.float64)
    y_obs = np.array([2.0, 4.0, 6.0, 8.0, 0.0, 0.0], dtype=np.float64)
    order = np.zeros(6, dtype=np.int64)
    cell = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    taker = np.array([False, False, False, False, True, True], dtype=bool)
    w = np.ones(6, dtype=np.float64)
    kernel = rs.ImputerKernel.from_seed(
        "mean", False, 0, True, x_imp, y_obs, order, cell, 2, taker, w, 0, False
    )

    y_base = np.array([2.0, 4.0, 6.0, 8.0, 3.0, 7.0], dtype=np.float64)
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 1.5, 3.5], dtype=np.float64)
    x_mat = np.column_stack([np.ones(6), x1])
    offset = np.zeros(6, dtype=np.float64)
    valid = np.ones(6, dtype=bool)
    scope = np.arange(6, dtype=np.int64)
    rep_w = np.array(
        [
            [2.0, 1.0, 1.0, 2.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 3.0, 1.0, 1.0],  # cell 0 loses donors -> taker 4 keeps 3.0
        ],
        dtype=np.float64,
    )

    fits, lost_y, _, _ = rs.fit_glm_reps_imputed_rs(
        y_base=y_base,
        y_name="y",
        x_base=x_mat,
        x_names=["_intercept_", "x1"],
        offset_base=offset,
        base_valid=valid,
        rep_weights=rep_w,
        redraw=True,
        y_kernel=kernel,
        y_scope=scope,
        family="gaussian",
        link="identity",
    )
    assert lost_y == [False, True]

    frames = []
    for r in range(2):
        vals, _, _, _ = kernel.reimpute_one(rep_w[r], True)
        y_r = y_base.copy()
        y_r[taker] = vals[taker]
        frame = pl.DataFrame({"y": y_r, "_intercept_": np.ones(6), "x1": x1, "w": rep_w[r]})
        frames.append(frame)
        ref = rs.fit_glm_rs("y", ["_intercept_", "x1"], "w", data=frame)[0][1]
        assert fits[r][2] is None
        assert fits[r][0] == pytest.approx(ref, rel=1e-12)

    frame_fits = rs.fit_glm_reps_frames_rs("y", ["_intercept_", "x1"], "w", frames)
    for r in range(2):
        assert frame_fits[r][2] is None
        assert frame_fits[r][0] == pytest.approx(fits[r][0], rel=1e-12)


def test_parallel_mi_batch_kernels_match_single_calls():
    rng = np.random.default_rng(7)
    n = 120
    df = pl.DataFrame(
        {
            "st": [str(i % 4) for i in range(n)],
            "psu": [str(i % 12) for i in range(n)],
            "by": [str(i % 2) for i in range(n)],
            "g": ["A" if i % 2 == 0 else "B" for i in range(n)],
            "c1": ["r0" if i % 3 == 0 else "r1" for i in range(n)],
            "c2": ["r0" if (i + 1) % 3 == 0 else "r1" for i in range(n)],
            "col": ["k0" if i % 2 == 0 else "k1" for i in range(n)],
            "w": rng.uniform(0.5, 2.5, size=n),
            "r1": rng.uniform(0.2, 3.0, size=n),
            "r2": rng.uniform(0.2, 3.0, size=n),
            "r3": rng.uniform(0.2, 3.0, size=n),
            "r4": rng.uniform(0.2, 3.0, size=n),
            "_intercept_": np.ones(n),
            "x": rng.normal(5.0, 1.5, size=n),
            "y1": rng.normal(10.0, 2.0, size=n),
            "y2": rng.normal(12.0, 2.0, size=n),
        }
    )
    rep_cols = ["r1", "r2", "r3", "r4"]
    rep_coefs = [0.25] * 4

    # Replicate estimation batch matches single calls.
    for batch_fn, single_fn, cols_arg in [
        (rs.replicate_mean_batch, rs.replicate_mean, ["y1", "y2"]),
        (rs.replicate_total_batch, rs.replicate_total, ["y1", "y2"]),
        (rs.replicate_prop_batch, rs.replicate_prop, ["c1", "c2"]),
        (rs.replicate_factor_total_batch, rs.replicate_factor_total, ["c1", "c2"]),
    ]:
        batch = batch_fn(df, cols_arg, "w", rep_cols, rep_coefs, by_col="by")
        for col, (frame, cov) in zip(cols_arg, batch, strict=True):
            ref_frame, ref_cov = single_fn(df, col, "w", rep_cols, rep_coefs, by_col="by")
            assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
            assert cov == pytest.approx(ref_cov, rel=1e-12)

    ratio_batch = rs.replicate_ratio_batch(
        df, ["y1", "y2"], ["x", "x"], "w", rep_cols, rep_coefs, by_col="by"
    )
    for col, (frame, cov) in zip(["y1", "y2"], ratio_batch, strict=True):
        ref_frame, ref_cov = rs.replicate_ratio(
            df, col, "x", "w", rep_cols, rep_coefs, by_col="by"
        )
        assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
        assert cov == pytest.approx(ref_cov, rel=1e-12)

    q_batch = rs.replicate_quantile_batch(
        df, ["y1", "y2"], "w", rep_cols, rep_coefs, [0.25, 0.75], by_col="by"
    )
    for col, frame in zip(["y1", "y2"], q_batch, strict=True):
        ref_frame = rs.replicate_quantile(
            df, col, "w", rep_cols, rep_coefs, [0.25, 0.75], by_col="by"
        )
        assert frame["est"].to_list() == pytest.approx(ref_frame["est"].to_list(), rel=1e-12)
        assert frame["var"].to_list() == pytest.approx(ref_frame["var"].to_list(), rel=1e-12)

    # GLM batch matches single calls (Taylor + replication).
    glm_batch = rs.fit_glm_batch_rs(
        ["y1", "y2"],
        [["_intercept_", "x"], ["_intercept_", "x"]],
        "w",
        df,
        stratum_name="st",
        psu_name="psu",
        rep_weight_names=rep_cols,
    )
    for col, (chosen, rep_fits) in zip(["y1", "y2"], glm_batch, strict=True):
        ref = rs.fit_glm_rs(col, ["_intercept_", "x"], "w", "st", "psu", data=df)[0]
        assert chosen[1] == pytest.approx(ref[1], rel=1e-12)
        assert chosen[2] == pytest.approx(ref[2], rel=1e-12)
        assert rep_fits is not None and len(rep_fits) == 4

    # Categorical batch matches single calls.
    tab_batch = rs.tabulate_batch_rs(
        df,
        ["c1", "c2"],
        "w",
        colvar_cols=["col", "col"],
        strata_col="st",
        psu_col="psu",
        return_cov=True,
    )
    for col, (pair, err) in zip(["c1", "c2"], tab_batch, strict=True):
        assert err is None and pair is not None
        ref_c, ref_s = rs.tabulate_rs(
            df, col, "w", colvar_col="col", strata_col="st", psu_col="psu", return_cov=True
        )
        assert pair[0]["est"].to_list() == pytest.approx(ref_c["est"].to_list(), rel=1e-12)
        assert pair[1]["value"].to_list() == pytest.approx(ref_s["value"].to_list(), rel=1e-12)

    tt_batch = rs.ttest_batch_rs(
        df, ["y1", "y2"], "w", group_cols=["g", "g"], strata_col="st", psu_col="psu"
    )
    for col, (frame, err) in zip(["y1", "y2"], tt_batch, strict=True):
        assert err is None and frame is not None
        ref_t = rs.ttest_rs(df, col, "w", group_col="g", strata_col="st", psu_col="psu")
        assert frame["diff"].to_list() == pytest.approx(ref_t["diff"].to_list(), rel=1e-12)

    rt_batch = rs.ranktest_batch_rs(
        df, ["y1", "y2"], ["g", "g"], "w", strata_col="st", psu_col="psu", return_cov=True
    )
    for col, (frame, err) in zip(["y1", "y2"], rt_batch, strict=True):
        assert err is None and frame is not None
        ref_r = rs.ranktest_rs(df, col, "g", "w", strata_col="st", psu_col="psu", return_cov=True)
        assert frame["delta"].to_list() == pytest.approx(ref_r["delta"].to_list(), rel=1e-12)


def test_linearized_variance_glm_methods():
    rng = np.random.default_rng(11)
    n = 24
    st = np.repeat(["s0", "s1"], n // 2)
    psu = np.repeat([f"p{i}" for i in range(6)], n // 6)
    w = rng.uniform(1.0, 3.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    taker = np.zeros(n, dtype=bool)
    taker[[2, 7, 15, 21]] = True
    y_obs = 2.0 + 1.5 * x1 + rng.normal(0.0, 0.5, n)
    y_in = np.where(taker, 0.0, y_obs)

    kernel = rs.ImputerKernel.from_seed(
        "mean",
        False,
        0,
        True,
        np.ones((n, 1), dtype=np.float64),
        y_in,
        np.zeros(n, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        1,
        taker,
        w,
        0,
        False,
    )
    y_comp = kernel.value.copy()
    x_mat = np.column_stack([np.ones(n), x1])
    beta = np.linalg.solve((x_mat * w[:, None]).T @ x_mat, (x_mat * w[:, None]).T @ y_comp)
    off = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    scope = np.arange(n, dtype=np.int64)
    df = pl.DataFrame({"st": st, "psu": psu, "w": w})
    group = np.zeros(n, dtype=np.int64)

    acc = rs.LinearizedVariance(n, 2, w)
    acc.add_glm_base_scores("gaussian", "identity", beta, y_comp, x_mat, off, active)
    acc.add_glm_outcome_contribution(
        kernel, scope, "gaussian", "identity", beta, y_comp, x_mat, off, active
    )
    var_imp, cov_imp = acc.finalize(df, "w", group, strata_col="st", psu_col="psu")

    naive = rs.LinearizedVariance(n, 2, w)
    naive.add_glm_base_scores("gaussian", "identity", beta, y_comp, x_mat, off, active)
    var_naive, _ = naive.finalize(df, "w", group, strata_col="st", psu_col="psu")

    assert var_imp[0] > var_naive[0]
    assert np.all(np.isfinite(cov_imp))

    unit = naive.glm_unit_scores("gaussian", "identity", beta, y_comp, x_mat, off, active)
    np.testing.assert_allclose(unit, (y_comp - x_mat @ beta)[:, None] * x_mat, rtol=1e-12)
