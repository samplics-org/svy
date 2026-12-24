"""The analytical MSE of SAR fits whose sigma_u^2 or rho is estimated at or near its limit."""

import warnings

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning
from svy_sae import SAR, AreaLevel, LogTransform, PairsProx
from svy_sae.kernels.area.spatial import mse_sar_at_limits


SIDE = 5
M = SIDE**2
ROW, COL = np.divmod(np.arange(M), SIDE)
LINK = np.abs(ROW[:, None] - ROW) + np.abs(COL[:, None] - COL) == 1
W = LINK / LINK.sum(axis=1, keepdims=True)
WARNING = "estimated near their limits"


def _lattice():
    i, j = np.nonzero(LINK)
    return SAR(PairsProx(neighbors=pl.DataFrame({"from": i, "to": j}), area="from", neighbor="to"))


def _sample(seed, sigma_u2, rho, trend=0.0):
    rng = np.random.default_rng(seed)
    x, D = rng.normal(size=M), rng.permutation(np.resize([4, 1.2, 1, 0.8, 0.4], M))
    u = np.linalg.solve(np.eye(M) - rho * W, np.sqrt(sigma_u2) * rng.normal(size=M))
    y = 10 + x + u + trend * (ROW + COL) + np.sqrt(D) * rng.normal(size=M)
    return pl.DataFrame({"area": np.arange(M), "y": y, "x": x, "D": D})


def _no_effects():
    """Direct estimates closer to the regression line than their sampling errors allow."""
    data = _sample(0, 0, 0)
    noise = 0.1 * (data["y"] - 10 - data["x"])
    return data.with_columns(y=10 + data["x"] + noise)


def _fit(data, method="reml", **kw):
    return AreaLevel(data).fh(
        y="y", x="x", area="area", variance="D", random=_lattice(), method=method, **kw
    )


def _mse(res):
    return res.to_polars("predictions").sort("area")["mse"].to_numpy()


def _reference(data, sigma_u2, rho):
    """Kackar and Harville (1984) from the definition, by numerical derivatives.

    Var(BLUP error) + 2 Var(change of the BLUP with (sigma_u^2, rho) estimated).
    """
    X = np.column_stack([np.ones(M), data["x"]])
    D = np.diag(data["D"])

    def pieces(s2, r):
        B_inv = np.linalg.inv(np.eye(M) - r * W)
        G = s2 * B_inv @ B_inv.T
        Vi = np.linalg.inv(G + D)
        gls = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi)
        return G, Vi - Vi @ X @ gls, X @ gls + G @ Vi @ (np.eye(M) - X @ gls)

    G, P, L = pieces(sigma_u2, rho)
    L0 = L - np.eye(M)
    mse = np.diag(L0 @ G @ L0.T + L @ D @ L.T)
    steps = [np.array([1e-4 * sigma_u2, 0]), np.array([0, 1e-3 * (1 - abs(rho))])]
    dV, dL = [], []
    for h in steps:
        up, down = pieces(sigma_u2 + h[0], rho + h[1]), pieces(sigma_u2 - h[0], rho - h[1])
        dV.append((up[0] - down[0]) / (2 * h.sum()))
        dL.append((up[2] - down[2]) / (2 * h.sum()))
    info = 0.5 * np.array([[np.trace(P @ a @ P @ b) for b in dV] for a in dV])
    cov = np.linalg.inv(info)
    V = G + D
    return mse + 2 * sum(
        cov[a, b] * np.diag(dL[a] @ V @ dL[b].T) for a in range(2) for b in range(2)
    )


# Each condition of the fallback: sigma_u^2 at zero, rho at its limit, rho unidentified
# because sigma_u^2 is small, and a second-order MSE below zero.
CASES = {
    "zero-reml": (_no_effects, "reml"),
    "zero-ml": (_no_effects, "ml"),
    "rho-reml": (lambda: _sample(0, 0, 0, trend=2), "reml"),
    "rho-ml": (lambda: _sample(0, 0, 0, trend=2), "ml"),
    "weak-reml": (lambda: _sample(1, 0.25, 0.5), "reml"),
    "weak-ml": (lambda: _sample(2, 0.25, 0.5), "ml"),
    "negative-ml": (lambda: _sample(1397, 0.25, 0.95), "ml"),
}


@pytest.mark.parametrize("case", CASES)
def test_mse_near_the_limits_is_finite_and_warns_at_the_caller(case):
    make, method = CASES[case]
    data = make()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = _fit(data, method)
        mse = _mse(res)
    assert [(w.category, w.filename) for w in rec] == [(ModelWarning, __file__)]
    assert WARNING in str(rec[0].message)
    assert "bootstrap" not in rec[0].message.hint  # it is too small here as well

    ratio = res.component("area").est / data["D"].median()
    rho = res.component("rho_spatial").est
    assert {
        "zero": ratio < 1e-3,
        "rho": abs(rho) > (0.99 if method == "reml" else 0.95),
        "weak": 1e-3 < ratio < 0.1 and abs(rho) < 0.9,
        "negative": ratio > 0.1 and abs(rho) < 0.95,
    }[case.split("-")[0]]

    # The MSE is within order 1 - |rho| of its limit; closer in, the reference runs out of digits.
    at = np.clip(rho, -0.999, 0.999)
    expected = _reference(data, res.component("area").est, at)
    np.testing.assert_allclose(mse, expected, rtol=1e-3)
    assert (mse > 0).all()
    assert "(MSE: Kackar-Harville)" in res.model_type


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_away_from_the_limits_nothing_changes(method):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _fit(_sample(0, 4, 0.5), method)
    assert "(MSE: Singh-Shukla-Kundu)" in res.model_type


def test_crude_estimates_do_not_diverge_with_the_mse():
    data = _no_effects().with_columns(y=pl.col("y") / 10, D=pl.col("D") / 100)
    on_log = data.with_columns(y=pl.col("y").exp(), D=pl.col("D") * (2 * pl.col("y")).exp())
    with pytest.warns(ModelWarning, match=WARNING):
        log = _fit(data).to_polars("predictions").sort("area")
        res = _fit(on_log, transformation=LogTransform(backtransform="crude"))
    got = res.to_polars("predictions").sort("area")
    np.testing.assert_allclose(got["pred"], np.exp(log["pred"] + log["mse"] / 2), rtol=1e-6)
    np.testing.assert_allclose(got["mse"], got["pred"] ** 2 * log["mse"], rtol=1e-6)
    # Half of an MSE on the log scale of at most max(D) = 0.04.
    assert np.abs(np.log(got["pred"]) - log["pred"]).max() < 0.02


@pytest.mark.parametrize("sigma_u2", [1e-20, 1.0])
def test_rho_rounded_to_its_limit_is_the_limit(sigma_u2):
    data = _sample(0, 1, 0.5)
    X, D = np.column_stack([np.ones(M), data["x"]]), data["D"].to_numpy()
    # I - W is singular; the MSE is continuous there, with an error of order 1 - rho.
    at_one, near = (mse_sar_at_limits(X, D, W, sigma_u2, r) for r in (1.0, 1 - 1e-4))
    np.testing.assert_allclose(at_one, near, rtol=1e-3)


def test_one_residual_degree_of_freedom_counts_sigma_u2_alone():
    # Three equal areas in a ring, no area effects, intercept and x fitted: with V = D I, g1 = 0,
    # g2 = D h with h the leverage, and Var(sigma_u^2) = 2 D^2 / (m - p) gives g3 = 2 D (1 - h).
    x, D = np.array([-1.0, 0.0, 1.0]), np.full(3, 2.0)
    ring = (1 - np.eye(3)) / 2
    leverage = 1 / 3 + x**2 / 2
    got = mse_sar_at_limits(np.column_stack([np.ones(3), x]), D, ring, 0.0, 0.0)
    np.testing.assert_allclose(got, D * leverage + 2 * 2 * D * (1 - leverage), rtol=1e-12)
