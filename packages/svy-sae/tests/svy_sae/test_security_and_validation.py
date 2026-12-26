"""Tests for cache hardening, input validation, OOM guards, RNG hygiene and Rich escaping."""

import os
import stat
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import SAR, AreaLevel, DistanceProx, Indicator, UnitLevel
from svy_sae.kernels.area.mse_transformed import estimate_mse_transformed


def _import_probe(env: dict[str, str]) -> subprocess.CompletedProcess:
    code = "import os, svy_sae; print(os.environ.get('JAX_COMPILATION_CACHE_DIR', '<UNSET>'))"
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_import_respects_disabled_cache_env(tmp_path):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "JAX_COMPILATION_CACHE_DIR": ""}
    proc = _import_probe(env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert not (tmp_path / ".cache" / "svy_sae" / "jax_cache").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_import_survives_readonly_home(tmp_path):
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir(mode=0o500)
    try:
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(ro_home)}
        proc = _import_probe(env)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "<UNSET>"
    finally:
        ro_home.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_import_uses_xdg_cache_with_0700_and_rejects_symlink(tmp_path):
    xdg = tmp_path / "xdg"
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "XDG_CACHE_HOME": str(xdg)}
    proc = _import_probe(env)
    assert proc.returncode == 0, proc.stderr
    cache = xdg / "svy_sae" / "jax_cache"
    assert proc.stdout.strip() == str(cache)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700

    # Replace cache path with a symlink and verify import refuses to use it.
    target = tmp_path / "other"
    target.mkdir()
    cache.rmdir()
    cache.symlink_to(target)
    proc2 = _import_probe(env)
    assert proc2.returncode == 0, proc2.stderr
    assert proc2.stdout.strip() == "<UNSET>"


def test_logit_mse_bounded_memory_at_extreme_variance():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(10), rng.normal(size=10)])
    D = np.full(10, 0.25)
    beta = np.array([-0.5, 0.2])
    beta_cov = np.eye(2) * 0.05
    mse, _ = estimate_mse_transformed("logit", X, D, beta, sigma_u2=1e6, beta_cov=beta_cov)
    assert mse.shape == (10,)
    assert np.all(np.isfinite(mse)) and np.all(mse > 0)


def _fh_frame():
    return pl.DataFrame(
        {
            "area": [f"a{i}" for i in range(10)],
            "y": np.linspace(1.0, 10.0, 10),
            "x": np.linspace(0.0, 9.0, 10),
            "v": np.full(10, 0.5),
            "lon": np.linspace(0.0, 9.0, 10),
            "lat": np.zeros(10),
        }
    )


def test_fh_rejects_nulls_inf_and_negative_variance():
    df = _fh_frame()

    with pytest.raises(ModelError, match="Null"):
        AreaLevel(df.with_columns(pl.when(pl.col("area") == "a0").then(None).otherwise(pl.col("y")).alias("y"))).fh(
            y="y", x="x", area="area", variance="v", drop_nulls=False
        )

    with pytest.raises(ModelError, match="finite"):
        AreaLevel(df.with_columns(pl.when(pl.col("area") == "a0").then(float("inf")).otherwise(pl.col("y")).alias("y"))).fh(
            y="y", x="x", area="area", variance="v"
        )

    with pytest.raises(ModelError, match="non-negative"):
        AreaLevel(df.with_columns(pl.when(pl.col("area") == "a0").then(-0.1).otherwise(pl.col("v")).alias("v"))).fh(
            y="y", x="x", area="area", variance="v"
        )

    with pytest.raises(ModelError, match="positive"):
        AreaLevel(df.with_columns(pl.when(pl.col("area") == "a0").then(0.0).otherwise(pl.col("v")).alias("v"))).fh(
            y="y",
            x="x",
            area="area",
            variance="v",
            random=SAR(DistanceProx(x="lon", y="lat", distance=5.0)),
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tol": 0.0}, "tol"),
        ({"tol": float("nan")}, "tol"),
        ({"max_iter": -1}, "max_iter"),
        ({"mse": "bootstrap", "n_reps": 0}, "n_reps"),
        ({"mse": "bootstrap", "n_reps": 2, "rng": -1}, "rng"),
        ({"mse": "bootstrap", "n_reps": 2, "rng": True}, "rng"),
    ],
)
def test_fh_rejects_invalid_control_params(kwargs, match):
    with pytest.raises(UsageError, match=match):
        AreaLevel(_fh_frame()).fh(y="y", x="x", area="area", variance="v", **kwargs)


def _unit_frames():
    rng = np.random.default_rng(1)
    smp = pl.DataFrame(
        {"area": np.repeat(np.arange(5), 6), "x": rng.normal(size=30), "y": np.exp(rng.normal(size=30))}
    )
    pop = pl.DataFrame({"area": np.repeat(np.arange(5), 20), "x": rng.normal(size=100)})
    return smp, pop


def test_unit_rejects_inf_pop_nulls_and_bad_controls():
    smp, pop = _unit_frames()

    smp_inf = smp.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(float("inf")).otherwise(pl.col("y")).alias("y"))
    with pytest.raises(ModelError, match="non-finite"):
        UnitLevel(smp_inf).eblup(y="y", x="x", area="area", pop_data=pop)

    pop_null = pop.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("x")).alias("x"))
    with pytest.raises(ModelError, match="Null"):
        UnitLevel(smp).eblup(y="y", x="x", area="area", pop_data=pop_null, drop_nulls=False)

    with pytest.raises(UsageError, match="n_mc"):
        UnitLevel(smp).ebp(y="y", x="x", area="area", pop_data=pop, indicators=Indicator.FGT(line=1.0), n_mc=0, n_reps=0)

    with pytest.raises(UsageError, match="n_reps"):
        UnitLevel(smp).ebp(y="y", x="x", area="area", pop_data=pop, indicators=Indicator.FGT(line=1.0), n_mc=5, n_reps=-1)


def test_distance_prox_lonlat_beyond_half_circumference_links_antipodes():
    df = pl.DataFrame({"area": ["a", "b"], "lon": [0.0, 180.0], "lat": [0.0, 0.0]})
    pairs = DistanceProx(x="lon", y="lat", distance=25_000.0, lonlat=True).pairs(df, area="area")
    assert pairs.height == 2


def test_rich_console_escapes_markup_in_term_names():
    from rich.console import Console

    df = _fh_frame().rename({"x": "[bold red]x[/bold]"})
    res = AreaLevel(df).fh(y="y", x="[bold red]x[/bold]", area="area", variance="v")
    console = Console(record=True, width=120)
    console.print(res)
    rendered = console.export_text()
    assert "[bold red]x[/bold]" in rendered


def test_ebp_combined_rank_indicators_match_individual_calls():
    smp, pop = _unit_frames()
    m = UnitLevel(smp)
    kw = dict(y="y", x="x", area="area", pop_data=pop, transformation="log", n_mc=20, n_reps=0, rng=7)
    combined = m.ebp(**kw, indicators=["median", "gini", "qsr"]).to_polars("predictions")
    for ind, label in [("median", "Median"), ("gini", "Gini Coefficient"), ("qsr", "Quintile Share Ratio")]:
        single = m.ebp(**kw, indicators=[ind]).to_polars("predictions")
        got = combined.filter(pl.col("indicator") == label).sort("area")["pred"].to_numpy()
        exp = single.sort("area")["pred"].to_numpy()
        np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-7)


def test_kernels_init_preserves_user_cache_env_overrides(tmp_path):
    cache = tmp_path / "custom_cache"
    cache.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "JAX_COMPILATION_CACHE_DIR": str(cache),
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "2.5",
        "JAX_COMPILATION_CACHE_MAX_SIZE": "12345678",
    }
    code = (
        "import jax, svy_sae.kernels; "
        "print(jax.config.jax_persistent_cache_min_compile_time_secs, "
        "jax.config.jax_compilation_cache_max_size)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    min_secs, max_size = proc.stdout.strip().split()
    assert float(min_secs) == pytest.approx(2.5)
    assert int(max_size) == 12345678


def test_stepwise_and_influence_reject_nonfinite_and_negative_variance():
    df = _fh_frame()
    bad_inf = df.with_columns(pl.when(pl.col("area") == "a0").then(float("inf")).otherwise(pl.col("y")).alias("y"))
    bad_neg = df.with_columns(pl.when(pl.col("area") == "a0").then(-0.2).otherwise(pl.col("v")).alias("v"))

    with pytest.raises(ModelError, match="finite"):
        AreaLevel(bad_inf).stepwise(y="y", x=["x"], area="area", variance="v")
    with pytest.raises(ModelError, match="non-negative"):
        AreaLevel(bad_neg).stepwise(y="y", x=["x"], area="area", variance="v")
    with pytest.raises(ModelError, match="finite"):
        AreaLevel(bad_inf).influence(y="y", x=["x"], area="area", variance="v")
    with pytest.raises(ModelError, match="non-negative"):
        AreaLevel(bad_neg).influence(y="y", x=["x"], area="area", variance="v")


def test_unit_pop_inf_and_eblup_bad_controls():
    smp, pop = _unit_frames()
    pop_inf = pop.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(float("-inf")).otherwise(pl.col("x")).alias("x"))
    with pytest.raises(ModelError, match="finite"):
        UnitLevel(smp).eblup(y="y", x="x", area="area", pop_data=pop_inf)
    with pytest.raises(ModelError, match="finite"):
        UnitLevel(smp).ebp(y="y", x="x", area="area", pop_data=pop_inf, indicators=Indicator.FGT(line=1.0), n_mc=5, n_reps=0)
    with pytest.raises(UsageError, match="n_reps"):
        UnitLevel(smp).eblup(y="y", x="x", area="area", pop_data=pop, mse="bootstrap", n_reps=0)
    with pytest.raises(UsageError, match="tol"):
        UnitLevel(smp).eblup(y="y", x="x", area="area", pop_data=pop, tol=-1e-5)


def test_sar_woodbury_ml_loglik_matches_dense_formula():
    from svy_sae.kernels.area.spatial import fit_sar, prepare_sar_W

    rng = np.random.default_rng(12)
    m = 12
    W = np.zeros((m, m))
    for i in range(m):
        W[i, (i - 1) % m] = 0.5
        W[i, (i + 1) % m] = 0.5
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = np.full(m, 0.4)
    B_true = np.eye(m) - 0.4 * W
    y = X @ np.array([2.0, 0.7]) + np.linalg.solve(B_true, rng.normal(0, 0.8, m)) + rng.normal(0, np.sqrt(D))

    prepared = prepare_sar_W(W)
    fit = fit_sar(X, y, D, W, method="ML", prepared_W=prepared)
    fit_plain = fit_sar(X, y, D, W, method="ML")
    assert fit["ml_loglik"] == pytest.approx(fit_plain["ml_loglik"], rel=1e-12)

    B = np.eye(m) - fit["rho"] * W
    V = fit["sigma_u2"] * np.linalg.inv(B.T @ B) + np.diag(D)
    r = y - X @ fit["beta"]
    dense_ll = -0.5 * (m * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r))
    assert fit["ml_loglik"] == pytest.approx(dense_ll, rel=1e-10)


def test_vif_matches_ols_and_handles_collinear_and_constant_columns():
    from svy_sae.area._diagnostics import _vif

    rng = np.random.default_rng(5)
    n = 40
    x1 = rng.normal(size=n)
    x2 = 0.6 * x1 + 0.8 * rng.normal(size=n)
    x_const = np.ones(n)
    X = np.column_stack([np.ones(n), x1, x2, x_const])

    got = {t.name: t.statistic for t in _vif(X, [(1, "x1"), (2, "x2"), (3, "c")])}
    r2 = np.corrcoef(x1, x2)[0, 1] ** 2
    expected_vif = 1.0 / (1.0 - r2)
    assert got["vif_x1"] == pytest.approx(expected_vif, rel=1e-10)
    assert got["vif_x2"] == pytest.approx(expected_vif, rel=1e-10)
    assert got["vif_c"] is None

    # Exact collinearity exercises the near-singular lstsq fallback.
    X_col = np.column_stack([np.ones(n), x1, 2.0 * x1])
    got_col = {t.name: t.statistic for t in _vif(X_col, [(1, "x1"), (2, "x2")])}
    assert np.isinf(got_col["vif_x1"]) and np.isinf(got_col["vif_x2"])


def test_bucketed_ebp_bootstrap_matches_unbucketed():
    import jax
    import jax.numpy as jnp

    from svy_sae.kernels.unit.bootstrap import mse_bootstrap_ebp
    from svy_sae.kernels.unit.ebp import calc_gini, calc_mean

    rng = np.random.default_rng(3)
    n_pop, p = 6, 2
    counts = [4, 4, 5, 10, 10, 12]
    max_N = max(counts)
    X_pop = np.zeros((n_pop, max_N, p))
    mask_pop = np.zeros((n_pop, max_N))
    for i, c in enumerate(counts):
        X_pop[i, :c, 0] = 1.0
        X_pop[i, :c, 1] = rng.normal(size=c)
        mask_pop[i, :c] = 1.0

    X_smp = X_pop[:4, :3, :].copy()
    mask_smp = np.ones((4, 3))
    smp_idx = np.arange(4)
    beta = jnp.array([1.0, 0.3])
    inds = [("Mean", calc_mean, None), ("Gini Coefficient", calc_gini, None)]

    unbucketed, *_ = mse_bootstrap_ebp(
        jax.random.PRNGKey(9),
        4,
        6,
        jnp.array(X_smp),
        jnp.array(mask_smp),
        jnp.array(X_pop),
        jnp.array(mask_pop),
        jnp.array(smp_idx),
        beta,
        0.5,
        0.8,
        0.0,
        0.0,
        indicators=inds,
        batch_size=2,
        progress_bar=False,
        transformation="none",
    )

    b0 = np.array([0, 1, 2])
    b1 = np.array([3, 4, 5])
    buckets = (
        (jnp.array(b0), jnp.array(X_pop[b0, :5, :]), jnp.array(mask_pop[b0, :5])),
        (jnp.array(b1), jnp.array(X_pop[b1, :12, :]), jnp.array(mask_pop[b1, :12])),
    )
    bucketed, *_ = mse_bootstrap_ebp(
        jax.random.PRNGKey(9),
        4,
        6,
        jnp.array(X_smp),
        jnp.array(mask_smp),
        None,
        None,
        jnp.array(smp_idx),
        beta,
        0.5,
        0.8,
        0.0,
        0.0,
        indicators=inds,
        batch_size=2,
        progress_bar=False,
        transformation="none",
        pop_buckets=buckets,
        N_i=jnp.array(counts, dtype=jnp.float64),
    )

    for name in ("Mean", "Gini Coefficient"):
        np.testing.assert_allclose(np.asarray(bucketed[name]), np.asarray(unbucketed[name]), rtol=1e-6, atol=1e-7)

