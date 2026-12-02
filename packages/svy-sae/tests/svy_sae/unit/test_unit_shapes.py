import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize

from svy_sae import UnitLevel
from svy_sae.kernels.unit.lmm import _fit_jit


def _data(m, p, seed):
    rng = np.random.default_rng(seed)
    n_i = rng.integers(2, 9, m)
    area = np.repeat(np.arange(m), n_i)
    X = np.column_stack([np.ones(area.size), rng.normal(size=(area.size, p - 1))])
    y = X @ rng.normal(size=p) + rng.normal(size=m)[area] * 0.8 + rng.normal(size=area.size)
    names = [f"x{j}" for j in range(1, p)]
    smp = pl.DataFrame({"area": area, "y": y} | {n: X[:, j] for j, n in enumerate(names, 1)})
    pop = smp.group_by("area").agg(pl.col(names).mean(), N=pl.len() * 10)
    return smp, pop, names, X, y, area


def _dense_reml(X, y, area):
    same = (area[:, None] == area[None, :]) * 1.0

    def nll(log_s2):
        V = np.exp(log_s2[0]) * same + np.exp(log_s2[1]) * np.eye(y.size)
        Vi = np.linalg.inv(V)
        A = X.T @ Vi @ X
        r = y - X @ np.linalg.solve(A, X.T @ Vi @ y)
        return 0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ Vi @ r)

    fit = minimize(nll, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13})
    s2_u, s2_e = np.exp(fit.x)
    Vi = np.linalg.inv(s2_u * same + s2_e * np.eye(y.size))
    beta = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    return s2_u, s2_e, beta


def _eblup(smp, pop, names, **kw):
    return UnitLevel(smp).eblup(y="y", x=names, area="area", pop_data=pop, pop_size="N", **kw)


# Below, at and just past the padded buckets (16 areas, 4 covariates and their doublings).
@pytest.mark.parametrize("m, p", [(3, 2), (16, 4), (17, 5), (33, 3), (40, 9)])
def test_padded_fit_matches_dense_reml(m, p):
    smp, pop, names, X, y, area = _data(m, p, seed=m * 10 + p)
    s2_u, s2_e, beta = _dense_reml(X, y, area)
    res = _eblup(smp, pop, names, tol=1e-8, max_iter=1000)
    # Near the optimum the REML objective is flat to rounding at about 1e-6 relative.
    got = [res.component("area").est, res.component("residual").est]
    np.testing.assert_allclose(got, [s2_u, s2_e], rtol=1e-6)
    np.testing.assert_allclose([f.est for f in res.fixed_effects], beta, rtol=1e-6, atol=1e-8)


def test_sizes_within_a_bucket_share_one_compilation():
    _eblup(*_data(20, 3, seed=1)[:3])
    compiled = _fit_jit._cache_size()
    for m, p, seed in [(25, 3, 2), (31, 4, 3), (17, 2, 4)]:
        _eblup(*_data(m, p, seed)[:3])
    _eblup(*_data(20, 3, seed=1)[:3], tol=1e-8, max_iter=1000)
    assert _fit_jit._cache_size() == compiled


def _ebp_inputs(p, seed=0):
    rng = np.random.default_rng(seed)
    N = rng.integers(15, 25, 6)
    X_pop = np.zeros((6, N.max(), p))
    mask_pop = np.zeros((6, N.max()))
    for i, n in enumerate(N):
        X_pop[i, :n] = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
        mask_pop[i, :n] = 1.0
    smp_areas = np.array([0, 2, 3, 5])
    n_s = np.array([3, 5, 4, 2])
    X_smp = np.zeros((4, 5, p))
    mask_smp = np.zeros((4, 5))
    for row, (a, n) in enumerate(zip(smp_areas, n_s)):
        X_smp[row, :n] = X_pop[a, :n]
        mask_smp[row, :n] = 1.0
    return X_smp, mask_smp, X_pop, mask_pop, smp_areas


def _ebp_mse(X_smp, mask_smp, X_pop, mask_pop, smp_areas, beta):
    import jax

    from svy_sae.kernels.unit.bootstrap import mse_bootstrap_ebp
    from svy_sae.kernels.unit.ebp import calc_headcount, calc_mean

    mse = mse_bootstrap_ebp(
        jax.random.PRNGKey(3),
        6,
        8,
        X_smp,
        mask_smp,
        X_pop,
        mask_pop,
        smp_areas,
        beta,
        0.7,
        1.1,
        0.0,
        0.0,
        1.5,
        indicators=[("Mean", calc_mean), ("Headcount", calc_headcount)],
        progress_bar=False,
        transformation="none",
    )
    return np.concatenate([np.asarray(v) for v in mse.values()])


def test_padding_the_sample_leaves_the_ebp_bootstrap_unchanged():
    X_smp, mask_smp, X_pop, mask_pop, smp_areas = _ebp_inputs(p=3)
    beta = np.array([1.0, 0.5, -0.3])
    exact = _ebp_mse(X_smp, mask_smp, X_pop, mask_pop, smp_areas, beta)
    # Areas padded to 16 (indexed past the population) and the width to 8.
    padded = _ebp_mse(
        np.pad(X_smp, ((0, 12), (0, 3), (0, 0))),
        np.pad(mask_smp, ((0, 12), (0, 3))),
        X_pop,
        mask_pop,
        np.pad(smp_areas, (0, 12), constant_values=6),
        beta,
    )
    np.testing.assert_allclose(padded, exact, rtol=1e-12)
    # A zero covariate column with beta 0: the float32 simulation sums in another order.
    cols = _ebp_mse(
        np.pad(X_smp, ((0, 0), (0, 0), (0, 1))),
        mask_smp,
        np.pad(X_pop, ((0, 0), (0, 0), (0, 1))),
        mask_pop,
        smp_areas,
        np.r_[beta, 0.0],
    )
    np.testing.assert_allclose(cols, exact, rtol=1e-5)


def test_ebp_refits_within_a_bucket_reuse_the_compiled_bootstrap(sample_df, census_df):
    from svy_sae.kernels.unit.bootstrap import _run_bootstrap_ebp_batch

    def fit(smp, x):
        UnitLevel(smp).ebp(
            y="income",
            x=x,
            area="county_id",
            pop_data=census_df,
            threshold=30000.0,
            transformation="none",
            n_mc=5,
            n_reps=4,
            rstate=1,
        )

    fit(sample_df, ["age", "education"])
    compiled = _run_bootstrap_ebp_batch._cache_size()
    fit(sample_df.filter(pl.col("county_id") != 1), ["age", "education"])
    fit(sample_df, ["age", "education", "sex"])
    assert _run_bootstrap_ebp_batch._cache_size() == compiled
