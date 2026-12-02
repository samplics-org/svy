import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize_scalar

from svy_sae import AreaLevel
from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh
from svy_sae.kernels.area.fit import _fit_jit


def _data(m, p, seed):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(m), rng.normal(size=(m, p - 1))])
    D = rng.uniform(0.5, 2.0, m)
    y = X @ rng.normal(size=p) + rng.normal(size=m) + rng.normal(size=m) * np.sqrt(D)
    df = pl.DataFrame({"area": range(m), "y": y, "D": D} | {f"x{j}": X[:, j] for j in range(1, p)})
    return df, X, y, D


def _reml(X, y, D):
    def neg_loglik(s2):
        V = s2 + D
        A = (X.T / V) @ X
        r = y - X @ np.linalg.solve(A, (X.T / V) @ y)
        return 0.5 * (np.log(V).sum() + np.linalg.slogdet(A)[1] + (r * r / V).sum())

    s2 = minimize_scalar(
        neg_loglik, bounds=(1e-8, 50.0), method="bounded", options={"xatol": 1e-10}
    ).x
    V = s2 + D
    beta = np.linalg.solve((X.T / V) @ X, (X.T / V) @ y)
    return s2, beta


def _fh(df, p, **kw):
    x = [f"x{j}" for j in range(1, p)]
    return AreaLevel(df).fh(y="y", x=x, area="area", variance="D", **kw)


# Sizes below, at and just past the padded buckets (16 areas, 4 covariates and their doublings).
@pytest.mark.parametrize("m, p", [(5, 2), (16, 4), (17, 5), (32, 3), (33, 8), (40, 9)])
def test_padded_fit_matches_direct_reml(m, p):
    df, X, y, D = _data(m, p, seed=m * 10 + p)
    s2, beta = _reml(X, y, D)
    res = _fh(df, p)
    # BFGS stops on the per-area gradient (1e-5), which leaves sigma_u^2 good to about 1e-4.
    assert res.component("area").est == pytest.approx(s2, rel=1e-4, abs=1e-6)
    np.testing.assert_allclose([f.est for f in res.fixed_effects], beta, rtol=1e-4, atol=1e-6)


def test_sizes_within_a_bucket_share_one_compilation():
    _fh(_data(20, 3, seed=1)[0], 3)
    compiled = _fit_jit._cache_size()
    for m, p, seed in [(25, 3, 2), (31, 4, 3), (17, 2, 4)]:
        _fh(_data(m, p, seed)[0], p)
    _fh(_data(20, 3, seed=1)[0], 3, tol=1e-10, max_iter=1000)
    assert _fit_jit._cache_size() == compiled


@pytest.mark.parametrize("batch_size", [7, 50, 73])
def test_bootstrap_mse_does_not_depend_on_the_batch_size(batch_size):
    import jax

    _, X, y, D = _data(23, 3, seed=7)
    X_out = np.random.default_rng(8).normal(size=(5, 3))
    args = dict(
        X=X,
        D=D,
        beta_hat=np.array([0.5, 1.0, -1.0]),
        sigma_u=0.9,
        method="REML",
        B=73,
        rng_key=jax.random.PRNGKey(0),
        progress_bar=False,
        X_out=X_out,
    )
    default, _ = mse_bootstrap_area_fh(**args)
    assert default.shape == (28,)
    np.testing.assert_allclose(
        mse_bootstrap_area_fh(**args, batch_size=batch_size)[0], default, rtol=1e-12
    )
