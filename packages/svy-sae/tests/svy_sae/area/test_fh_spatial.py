from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

from svy.errors import UsageError
from svy_sae import (
    SAR,
    ArcsinTransform,
    AreaLevel,
    Benchmark,
    LogitTransform,
    LogTransform,
    NearestProx,
    PairsProx,
)
from svy_sae.kernels.area.spatial import _fit_jit


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="grapehect", x=["area", "workdays"], area="area_id", variance="var")
# Proportions simulated on the grapes proximity; spatial_transformation_reference.R.
SIM = dict(y="y", x=["x1", "x2"], area="area_id", variance="v")
TRANSFORMS = {"arcsin": ArcsinTransform(), "logit": LogitTransform(), "log": LogTransform()}


@pytest.fixture(scope="module")
def grapes():
    return pl.read_csv(DATA_DIR / "grapes.csv")


@pytest.fixture(scope="module")
def pairs():
    return pl.read_csv(DATA_DIR / "grapes_W.csv")


@pytest.fixture(scope="module")
def sar(pairs):
    return SAR(PairsProx(neighbors=pairs, area="from", neighbor="to", value="weight"))


def _fit(grapes, sar, **kw):
    return AreaLevel(grapes).fh(**MODEL, random=sar, **kw)


# Rook contiguity on a grid: areas have 2 to 4 neighbours, so row standardising matters.
def _grid(rows, cols):
    m = rows * cols
    r, c = np.divmod(np.arange(m), cols)
    link = np.abs(r[:, None] - r) + np.abs(c[:, None] - c) == 1
    W = link / link.sum(axis=1, keepdims=True)
    src, dst = np.nonzero(link)
    pairs = pl.DataFrame({"from": src + 1, "to": dst + 1, "weight": W[src, dst]})
    rng = np.random.default_rng(5)
    x1, x2, v = rng.normal(size=m), rng.normal(size=m), rng.uniform(0.3, 1.0, m)
    u = np.linalg.solve(np.eye(m) - 0.6 * W, rng.normal(size=m))
    y = 1 + x1 - x2 + u + rng.normal(size=m) * np.sqrt(v)
    frame = pl.DataFrame({"area_id": np.arange(1, m + 1), "y": y, "x1": x1, "x2": x2, "v": v})
    return frame, pairs, W


@pytest.fixture(scope="module")
def grid():
    return _grid(5, 8)


def _fit_grid(frame, pairs, **kw):
    sar = SAR(PairsProx(neighbors=pairs, area="from", neighbor="to", value="weight"))
    return AreaLevel(frame).fh(**SIM, random=sar, **kw)


@pytest.mark.parametrize("method", ["REML", pytest.param("ML", marks=pytest.mark.slow)])
def test_matches_sae(grapes, sar, method):
    ref = pl.read_csv(DATA_DIR / "grapes_sfh_reference.csv").filter(pl.col("method") == method)
    res = _fit(grapes, sar, method=method.lower(), tol=1e-9, max_iter=1000)
    preds = res.to_polars("predictions").sort("area")
    # Both sides converge to ~1e-9; 1e-6 leaves room for platform linear algebra.
    rtol = 1e-6
    assert res.component("area").est == pytest.approx(ref["sigma2u"][0], rel=rtol)
    assert res.component("rho_spatial").est == pytest.approx(ref["rho"][0], rel=rtol)
    np.testing.assert_allclose(
        [f.est for f in res.fixed_effects], ref.select("b0", "b1", "b2").row(0), rtol=rtol
    )
    np.testing.assert_allclose(
        [f.se for f in res.fixed_effects], ref.select("se0", "se1", "se2").row(0), rtol=rtol
    )
    np.testing.assert_allclose(preds["pred"], ref["eblup"], rtol=rtol)
    np.testing.assert_allclose(preds["mse"], ref["mse"], rtol=rtol)
    assert res.stats.log_likelihood == pytest.approx(ref["loglike"][0], rel=rtol)


@pytest.mark.slow
def test_bootstrap_mse_matches_sae_pbmse(grapes, sar):
    ref = pl.read_csv(DATA_DIR / "grapes_sfh_pbmse_reference.csv").sort("area_id")["mse"]
    res = _fit(grapes, sar, mse="bootstrap", n_reps=400, rng=7)
    ratio = res.to_polars("predictions").sort("area")["mse"].to_numpy() / ref.to_numpy()
    # Independent B=400 and B=2000 estimates differ per area by ~sqrt(2/400 + 2/2000) = 7.7%.
    assert ratio.mean() == pytest.approx(1.0, abs=0.02)
    assert np.abs(ratio - 1).max() < 5 * 0.077


def _reml_loglik(s2, rho, X, y, D, W):
    B = np.eye(len(y)) - rho * W
    V = s2 * np.linalg.inv(B.T @ B) + np.diag(D)
    Vi = np.linalg.inv(V)
    A = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(A, X.T @ Vi @ y)
    return -0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ Vi @ r)


def test_component_ses_are_the_inverse_observed_information(grid):
    frame, pairs, W = grid
    res = _fit_grid(frame, pairs, tol=1e-9, max_iter=1000)
    s2, rho = res.component("area").est, res.component("rho_spatial").est
    X = np.column_stack([np.ones(frame.height), frame["x1"], frame["x2"]])
    args = (X, frame["y"].to_numpy(), frame["v"].to_numpy(), W)

    theta, h = np.array([s2, rho]), np.array([1e-3 * s2, 1e-4])
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            H[i, j] = (
                _reml_loglik(*(theta + ei + ej), *args)
                - _reml_loglik(*(theta + ei - ej), *args)
                - _reml_loglik(*(theta - ei + ej), *args)
                + _reml_loglik(*(theta - ei - ej), *args)
            ) / (4 * h[i] * h[j])
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    got = [res.component("area").se, res.component("rho_spatial").se]
    # Central differences of a smooth likelihood: truncation error ~h^2, well under 1e-3.
    np.testing.assert_allclose(got, se, rtol=1e-3)


def test_contiguity_pairs_are_row_standardised(grid):
    frame, pairs, _ = grid
    a = _fit_grid(frame, pairs)
    b = AreaLevel(frame).fh(
        **SIM, random=SAR(PairsProx(neighbors=pairs.drop("weight"), area="from", neighbor="to"))
    )
    np.testing.assert_allclose(
        b.to_polars("predictions")["pred"], a.to_polars("predictions")["pred"], rtol=1e-12
    )


def test_neighbour_rows_can_come_in_any_order(grid):
    frame, pairs, _ = grid
    a = _fit_grid(frame, pairs).to_polars("predictions")["pred"]
    b = _fit_grid(
        frame.sample(fraction=1.0, shuffle=True, seed=4),
        pairs.sample(fraction=1.0, shuffle=True, seed=3),
    )
    np.testing.assert_allclose(b.to_polars("predictions").sort("area")["pred"], a, rtol=1e-10)


def _dense_loglik(params, X, y, D, W, reml):
    sigma_u2, rho = np.exp(2 * params[0]), np.tanh(params[1])
    B = np.eye(len(y)) - rho * W
    V = sigma_u2 * np.linalg.inv(B.T @ B) + np.diag(D)
    Vi = np.linalg.inv(V)
    A = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(A, X.T @ Vi @ y)
    n, p = X.shape
    ll = -0.5 * (np.linalg.slogdet(V)[1] + r @ Vi @ r)
    if reml:
        return ll - 0.5 * ((n - p) * np.log(2 * np.pi) + np.linalg.slogdet(A)[1])
    return ll - 0.5 * n * np.log(2 * np.pi)


# k-nearest W is not symmetric, so its eigenvalues are complex; grapes' are real.
@pytest.mark.parametrize("method", ["REML", "ML"])
def test_non_symmetric_w_matches_a_dense_likelihood(method):
    from scipy.optimize import minimize

    rng = np.random.default_rng(11)
    m = 61  # not a multiple of the 32-area padding step
    data = pl.DataFrame({"a": range(m), "e": rng.uniform(size=m), "n": rng.uniform(size=m)})
    prox = NearestProx(x="e", y="n", k=4)
    pairs = prox.pairs(data, area="a")
    W = np.zeros((m, m))
    W[pairs["area"].to_numpy(), pairs["neighbor"].to_numpy()] = 1.0
    W /= W.sum(axis=1, keepdims=True)
    assert np.abs(np.linalg.eigvals(W).imag).max() > 0.05
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.3, 1.5, m)
    y = X @ [1.0, 2.0] + np.linalg.solve(np.eye(m) - 0.6 * W, rng.normal(size=m))
    y = y + rng.normal(size=m) * np.sqrt(D)

    res = AreaLevel(data.with_columns(y=y, z=X[:, 1], D=D)).fh(
        y="y",
        x="z",
        area="a",
        variance="D",
        random=SAR(prox),
        method=method.lower(),
        tol=1e-9,
        max_iter=1000,
    )
    ref = minimize(
        lambda q: -_dense_loglik(q, X, y, D, W, method == "REML"),
        x0=[0.0, 0.0],
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-12, maxiter=5000),
    )
    # Both optimise the same smooth likelihood; 1e-6 is well above either optimizer's tolerance.
    assert res.component("area").est == pytest.approx(np.exp(2 * ref.x[0]), rel=1e-6)
    assert res.component("rho_spatial").est == pytest.approx(np.tanh(ref.x[1]), rel=1e-6)


def test_fit_reaches_the_global_reml_maximum_past_a_local_one():
    from scipy.optimize import minimize

    m = 30
    rng = np.random.default_rng(39)
    x, D = rng.normal(size=m), rng.uniform(0.3, 8.0, m)
    W = np.zeros((m, m))
    W[np.arange(m), (np.arange(m) + 1) % m] = W[np.arange(m), (np.arange(m) - 1) % m] = 0.5
    u = np.linalg.solve(np.eye(m) - 0.8 * W, rng.normal(size=m) * 0.3)
    y = 1 + x + u + rng.normal(size=m) * np.sqrt(D)
    X = np.column_stack([np.ones(m), x])
    ring = pl.DataFrame({"a": np.arange(m), "b": (np.arange(m) + 1) % m})
    ring = pl.concat([ring, ring.select(a="b", b="a")])

    res = AreaLevel(pl.DataFrame({"a": np.arange(m), "y": y, "x": x, "D": D})).fh(
        y="y",
        x="x",
        area="a",
        variance="D",
        random=SAR(PairsProx(neighbors=ring, area="a", neighbor="b")),
        tol=1e-9,
        max_iter=1000,
    )

    def neg_loglik(q):
        # Far out, tanh rounds rho to exactly 1 and I - rho W is singular.
        try:
            return -_dense_loglik(q, X, y, D, W, True)
        except np.linalg.LinAlgError:
            return np.inf

    # This sample has a local maximum near rho = 0.66 and the global one near rho = -0.96.
    refs = [
        minimize(
            neg_loglik,
            x0=[log_s, z],
            method="Nelder-Mead",
            options=dict(xatol=1e-10, fatol=1e-12, maxiter=5000),
        )
        for log_s in (-1.0, 0.0, 1.0)
        for z in (-2.0, -1.0, 0.0, 1.0, 2.0)
    ]
    ref = min(refs, key=lambda r: r.fun)
    assert res.component("area").est == pytest.approx(np.exp(2 * ref.x[0]), rel=1e-6)
    assert res.component("rho_spatial").est == pytest.approx(np.tanh(ref.x[1]), rel=1e-6)


def test_rho_is_a_correlation_component(grid):
    res = _fit_grid(*grid[:2])
    comps = res.to_polars("variance_components")
    assert comps["name"].to_list() == ["area", "rho_spatial"]
    assert comps["kind"].to_list() == ["variance", "correlation"]
    assert "Spatial Fay-Herriot" in res.model_type


def test_sizes_within_a_bucket_share_one_compilation():
    _fit_grid(*_grid(5, 8)[:2])
    compiled = _fit_jit._cache_size()
    _fit_grid(*_grid(5, 7)[:2])  # 40 and 35 areas both pad to 64
    assert _fit_jit._cache_size() == compiled


@pytest.mark.parametrize(
    "frame, kw, message",
    [
        (pl.DataFrame({"a": [1, 1], "b": [1, 2]}), {}, "own neighbour"),
        (pl.DataFrame({"a": [1, 1], "b": [2, 2]}), {}, "Duplicate"),
        (pl.DataFrame({"a": [1], "b": [2], "w": [0.0]}), {"value": "w"}, "proximity values"),
        (pl.DataFrame({"a": [1], "c": [2]}), {}, "Missing columns"),
        (pl.DataFrame({"a": [1], "b": ["2"]}), {}, "'a' is Int64 but 'b' is String"),
        (pl.DataFrame({"a": ["1"], "b": [2]}), {}, "'a' is String but 'b' is Int64"),
        (pl.DataFrame({"a": [date(2026, 1, 1)], "b": ["x"]}), {}, "'a' is Date but 'b' is String"),
        (
            pl.DataFrame({"a": ["x"], "b": ["y"]}).cast(
                {"a": pl.Categorical, "b": pl.Enum(["x", "y"])}
            ),
            {},
            "'a' is Categorical but 'b' is Enum",
        ),
    ],
)
def test_invalid_neighbours_are_rejected(frame, kw, message):
    with pytest.raises(UsageError, match=message):
        PairsProx(neighbors=frame, area="a", neighbor="b", **kw)


def test_neighbour_keys_can_be_integers_of_different_sizes(grid):
    frame, pairs, _ = grid
    got = _fit_grid(frame, pairs.cast({"from": pl.Int16, "to": pl.UInt32}))
    assert_frame_equal(
        got.to_polars("predictions"), _fit_grid(frame, pairs).to_polars("predictions")
    )


def test_neighbours_must_match_the_fitted_areas(grapes, pairs):
    extra = pairs.vstack(pl.DataFrame({"from": [1], "to": [999], "weight": [0.1]}))
    with pytest.raises(UsageError, match="outside the fitted areas"):
        _fit(grapes, SAR(PairsProx(neighbors=extra, area="from", neighbor="to")))
    no_links = pairs.filter(pl.col("from") != 5)
    with pytest.raises(UsageError, match="without neighbours"):
        _fit(grapes, SAR(PairsProx(neighbors=no_links, area="from", neighbor="to")))


def test_out_of_sample_areas_are_refused(grapes, sar):
    extra = grapes.select("area_id", "area", "workdays").with_columns(pl.col("area_id") + 1000)
    with pytest.raises(UsageError, match="out-of-sample"):
        _fit(grapes, sar, pop_data=pl.concat([grapes.select(extra.columns), extra]))


@pytest.fixture(scope="module")
def sim():
    return pl.read_csv(DATA_DIR / "spatial_sim.csv")


def _direct_benchmark(sim):
    targets = sim.group_by("group").agg(target=(pl.col("a") * pl.col("y")).sum())
    return Benchmark(targets=targets, pop_size="a", by="group", est_size="a")


def _fit_sim(sim, sar, kind, **kw):
    return AreaLevel(sim).fh(**SIM, random=sar, transformation=TRANSFORMS[kind], **kw)


@pytest.mark.parametrize(
    "kind", ["arcsin", *(pytest.param(k, marks=pytest.mark.slow) for k in ("logit", "log"))]
)
def test_transformed_estimates_match_sae_with_the_posterior_back_transform(sim, sar, kind):
    ref = pl.read_csv(DATA_DIR / "spatial_transformation_reference.csv").filter(
        pl.col("transformation") == kind
    )
    res = _fit_sim(sim, sar, kind, mse="bootstrap", n_reps=2, rng=1, tol=1e-9, max_iter=1000)
    # As test_matches_sae: both fits converge to ~1e-9.
    assert res.component("area").est == pytest.approx(ref["sigma2u"][0], rel=1e-6)
    assert res.component("rho_spatial").est == pytest.approx(ref["rho"][0], rel=1e-6)
    preds = res.to_polars("predictions").sort("area")
    np.testing.assert_allclose(preds["pred"], ref["pred"], rtol=1e-6)


def test_benchmarked_estimates_match_and_meet_the_targets(sim, sar):
    ref = pl.read_csv(DATA_DIR / "spatial_transformation_reference.csv").filter(
        pl.col("transformation") == "arcsin"
    )
    bm = _direct_benchmark(sim)
    res = _fit_sim(
        sim, sar, "arcsin", benchmark=bm, mse="bootstrap", n_reps=2, rng=1,
        tol=1e-9, max_iter=1000,
    )  # fmt: skip
    preds = res.to_polars("predictions").sort("area")
    np.testing.assert_allclose(preds["pred"], ref["pred_bm"], rtol=1e-6)
    means = (
        sim.with_columns(pred=preds["pred"])
        .group_by("group")
        .agg(mean=(pl.col("a") * pl.col("pred")).sum())
        .join(bm.targets, on="group")
    )
    np.testing.assert_allclose(means["mean"], means["target"], rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("benchmarked, column", [(False, "mse"), (True, "mse_bm")])
def test_transformed_bootstrap_mse_matches_an_r_bootstrap(sim, sar, benchmarked, column):
    ref = pl.read_csv(DATA_DIR / "spatial_transformation_pbmse_reference.csv").sort("area_id")
    n_reps = 1000
    res = _fit_sim(
        sim, sar, "arcsin", mse="bootstrap", n_reps=n_reps, rng=11,
        benchmark=_direct_benchmark(sim) if benchmarked else None,
    )  # fmt: skip
    got = res.to_polars("predictions").sort("area")["mse"].to_numpy()
    # Two independent Monte Carlo means: R's standard error, and ours scaled to n_reps.
    se = ref[f"{column}_se"].to_numpy() * np.sqrt(1 + ref["reps"][0] / n_reps)
    z = (got - ref[column].to_numpy()) / se
    assert np.abs(z).max() < 5


def test_crude_has_no_bootstrap_with_sar(sim, sar):
    with pytest.raises(UsageError, match="no upper bound") as e:
        AreaLevel(sim).fh(
            **SIM, random=sar, transformation=LogTransform(backtransform="crude"), mse="bootstrap"
        )
    assert (e.value.param, e.value.got, e.value.expected) == ("mse", "bootstrap", "analytical")


@pytest.mark.parametrize("transformation", ["log", "arcsin", "logit"])
def test_bias_corrected_back_transform_has_no_analytical_mse_with_sar(sim, sar, transformation):
    with pytest.raises(UsageError, match="independent area effects") as e:
        _fit_sim(sim, sar, transformation, mse="analytical")
    assert (e.value.param, e.value.expected) == ("mse", "bootstrap")
    assert ("crude" in e.value.hint) == (transformation == "log")
