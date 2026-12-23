"""Dynamic Fay-Herriot panels. Reference: tests/svy_sae/data/dynamic_reference.R (sae2 1.2-2)."""

import sys
import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import Code, ExperimentalWarning, ModelError, UsageError
from svy_sae import AR1, AreaLevel, Benchmark, Dynamic


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="y", x=["x1", "x2"], area="area", time="time", variance="vardir")


def _fit(df, random, **kw):
    return AreaLevel(df).fh(**MODEL, random=random, **kw)


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "dynamic_reference.csv")


@pytest.fixture(scope="module")
def walk():
    return pl.read_csv(DATA_DIR / "random_walk_panel.csv")


@pytest.mark.parametrize("name", ["rao_yu_panel", "random_walk_panel"])
@pytest.mark.parametrize("method", ["REML", "ML"])
@pytest.mark.parametrize("rho", [None, 1], ids=["estimated", "fixed"])
def test_matches_sae2(reference, name, method, rho):
    ref = reference.filter(
        pl.col("dataset") == name, pl.col("method") == method, pl.col("rho_fixed") == (rho == 1)
    )
    res = _fit(
        pl.read_csv(DATA_DIR / f"{name}.csv"),
        Dynamic(rho=rho), method=method.lower(), tol=1e-9, max_iter=1000,
    )  # fmt: skip
    # As for Rao-Yu: both fits are converged to ~1e-8.
    close = dict(rtol=1e-6)
    preds = res.to_polars("predictions")  # area, then period, as the reference rows
    np.testing.assert_allclose(preds["pred"], ref["eblup"], **close)
    np.testing.assert_allclose(preds["mse"], ref["mse"], **close)
    for part, columns in (("est", ("b0", "b1", "b2")), ("se", ("se0", "se1", "se2"))):
        got = [getattr(f, part) for f in res.fixed_effects]
        np.testing.assert_allclose(got, ref.select(columns).row(0), **close)
    components = {"area_time": "sig_u", "area": "sig_v"} | ({} if rho else {"rho_time": "rho"})
    for component, column in components.items():
        got = res.component(component)
        assert got.est == pytest.approx(ref[column][0], rel=1e-6)
        assert got.se == pytest.approx(ref[f"se_{column}"][0], rel=1e-6)
    assert res.stats.log_likelihood == pytest.approx(ref["loglike"][0], rel=1e-6)


def test_fixing_rho_at_its_estimate_changes_only_the_uncertainty(walk):
    kw = dict(tol=1e-9, max_iter=1000)
    free = _fit(walk, Dynamic(), **kw)
    fixed = _fit(walk, Dynamic(rho=free.component("rho_time").est), **kw)
    a, b = (r.to_polars("predictions") for r in (free, fixed))
    np.testing.assert_allclose(b["pred"], a["pred"], rtol=1e-6)
    assert (b["mse"] < a["mse"]).all()
    assert fixed.stats.log_likelihood == pytest.approx(free.stats.log_likelihood, rel=1e-9)
    # One parameter fewer.
    assert free.stats.aic - fixed.stats.aic == pytest.approx(2, abs=1e-6)


def test_components_and_model_type_say_whether_rho_is_fixed(walk):
    free, fixed = _fit(walk, Dynamic()), _fit(walk, Dynamic(rho=1))
    assert [c.name for c in free.variance_components] == ["area", "area_time", "rho_time"]
    assert [c.name for c in fixed.variance_components] == ["area", "area_time"]
    assert free.model_type == "Dynamic Fay-Herriot (MSE: Prasad-Rao)"
    assert fixed.model_type == "Dynamic Fay-Herriot, rho=1 (MSE: Prasad-Rao)"


def test_rho_above_one_can_be_estimated():
    rng = np.random.default_rng(12)
    m, T, rho = 60, 8, 1.15
    theta = np.empty((m, T))
    theta[:, 0] = rng.normal(size=m)
    for t in range(1, T):
        theta[:, t] = rho * theta[:, t - 1] + rng.normal(0, 0.5, m)
    x = rng.normal(size=(2, m * T))
    df = pl.DataFrame(
        dict(
            area=np.repeat(np.arange(m), T), time=np.tile(np.arange(T), m), x1=x[0], x2=x[1],
            y=2 + x[0] - x[1] + theta.ravel() + rng.normal(0, 0.5, m * T), vardir=0.25,
        )
    )  # fmt: skip
    got = _fit(df, Dynamic()).component("rho_time")
    assert got.est > 1
    assert abs(got.est - rho) < 4 * got.se


def test_row_order_and_labels_do_not_matter(walk):
    base = _fit(walk, Dynamic()).to_polars("predictions").select("area", "time", "pred", "mse")
    relabelled = walk.sample(fraction=1.0, shuffle=True, seed=2).with_columns(
        pl.format("a{}", "area").alias("area"), (pl.col("time") + 2020).cast(pl.Utf8)
    )
    got = _fit(relabelled, Dynamic()).to_polars("predictions")
    got = got.with_columns(
        pl.col("area").str.slice(1).cast(pl.Int64), pl.col("time").cast(pl.Int64) - 2020
    )
    joined = base.join(got, on=["area", "time"], suffix="_got")
    assert joined.height == base.height
    np.testing.assert_allclose(joined["pred_got"], joined["pred"], rtol=1e-9)
    np.testing.assert_allclose(joined["mse_got"], joined["mse"], rtol=1e-9)


# Two periods have three distinct moments, V11, V12 and V22, for three parameters.
def test_two_periods_are_enough_and_one_is_not(walk):
    res = _fit(walk.filter(pl.col("time") <= 2), Dynamic())
    assert res.to_polars("predictions").height == 2 * res.stats.n_areas
    assert all(np.isfinite(c.est) and np.isfinite(c.se) for c in res.variance_components)
    with pytest.raises(ModelError, match="has 1 period;.*dynamic model needs at least 2"):
        _fit(walk.filter(pl.col("time") == 1), Dynamic())


@pytest.mark.parametrize("rho", ["1", True, float("nan"), float("inf")])
def test_rho_must_be_a_finite_number(rho):
    with pytest.raises(UsageError, match="rho must be a finite number") as e:
        Dynamic(rho=rho)
    assert e.value.param == "rho"


def test_options_not_built_for_dynamic_are_refused(walk):
    with pytest.raises(UsageError, match=r"random=Dynamic\(\) needs time="):
        AreaLevel(walk).fh(**{k: v for k, v in MODEL.items() if k != "time"}, random=Dynamic())
    with pytest.raises(UsageError, match=r"No bootstrap MSE with random=Dynamic\(\)"):
        _fit(walk, Dynamic(), mse="bootstrap")
    with pytest.raises(UsageError, match="transformation is not available"):
        _fit(walk, Dynamic(), transformation="log", method="ml")
    sizes = walk.select("area", size=pl.lit(1.0)).unique()
    benchmark = Benchmark(method="ratio", targets=1.0, sizes=sizes, area="area", size="size")
    with pytest.raises(UsageError, match="benchmark"):
        _fit(walk, Dynamic(), benchmark=benchmark, mse="bootstrap")
    extra = walk.filter(pl.col("area") == 1).with_columns(area=pl.lit(999, dtype=pl.Int64))
    with pytest.raises(UsageError, match=r"out-of-sample areas with random=Dynamic\(\)"):
        _fit(walk, Dynamic(), pop_data=pl.concat([walk, extra]).select("area", "time", "x1", "x2"))


def test_is_experimental(monkeypatch):
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    assert "**Experimental.**" in Dynamic.__doc__
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        AR1()
        Dynamic()
        Dynamic(rho=1)
    (only,) = [r for r in rec if isinstance(r.message, ExperimentalWarning)]
    assert only.message.code == Code.EXPERIMENTAL
    assert "Dynamic() is experimental" in only.message.detail
