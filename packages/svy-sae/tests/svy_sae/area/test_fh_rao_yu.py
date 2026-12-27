from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import AR1, AreaLevel
from svy_sae.kernels.area.temporal import _fit_jit


DATA_DIR = Path(__file__).parents[1] / "data"
DATASETS = {
    "panel": (
        "rao_yu_panel.csv",
        dict(y="y", x=["x1", "x2"], area="area", time="time", variance="vardir"),
    ),
    "spacetime": (
        "spacetime.csv",
        dict(y="Y", x=["X1", "X2"], area="Area", time="Time", variance="Var"),
    ),
}


def _data(name):
    return pl.read_csv(DATA_DIR / DATASETS[name][0])


def _fit(df, name, **kw):
    return AreaLevel(df).fh(**DATASETS[name][1], random=AR1(), **kw)


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "rao_yu_reference.csv")


# On spacetime sigma_v^2 sits at sae2's lower bound (3.3e-9, ~5e-6 of sigma_u^2) and here
# goes to ~0, which moves the other estimates by up to that ratio; the simulated panel
# has an interior optimum.
@pytest.mark.parametrize(
    "name, rtol", [("panel", 1e-6), ("spacetime", 5e-5)], ids=["panel", "spacetime"]
)
@pytest.mark.parametrize("method", ["REML", "ML"])
def test_matches_sae2(reference, name, rtol, method):
    ref = reference.filter((pl.col("dataset") == name) & (pl.col("method") == method))
    res = _fit(_data(name), name, method=method.lower(), tol=1e-9, max_iter=1000)
    preds = res.to_polars("predictions")  # area, then period, as the reference rows
    np.testing.assert_allclose(preds["pred"], ref["eblup"], rtol=rtol)
    np.testing.assert_allclose(preds["mse"], ref["mse"], rtol=rtol)
    np.testing.assert_allclose(
        [f.est for f in res.fixed_effects], ref.select("b0", "b1", "b2").row(0), rtol=rtol
    )
    np.testing.assert_allclose(
        [f.se for f in res.fixed_effects], ref.select("se0", "se1", "se2").row(0), rtol=rtol
    )
    assert res.component("area_time").est == pytest.approx(ref["sig_u"][0], rel=rtol)
    assert res.component("rho_time").est == pytest.approx(ref["rho"][0], rel=rtol)
    se = [res.component(c).se for c in ("area_time", "area", "rho_time")]
    np.testing.assert_allclose(
        se, ref.select("se_sig_u", "se_sig_v", "se_rho").row(0), rtol=10 * rtol
    )
    assert res.stats.log_likelihood == pytest.approx(ref["loglike"][0], rel=rtol)
    if name == "panel":
        assert res.component("area").est == pytest.approx(ref["sig_v"][0], rel=rtol)


def test_row_order_and_labels_do_not_matter():
    df = _data("panel")
    base = _fit(df, "panel").to_polars("predictions").select("area", "time", "pred")
    relabelled = df.sample(fraction=1.0, shuffle=True, seed=2).with_columns(
        pl.format("a{}", "area").alias("area"), (pl.col("time") + 2020).cast(pl.Utf8)
    )
    got = _fit(relabelled, "panel").to_polars("predictions")
    got = got.with_columns(
        pl.col("area").str.slice(1).cast(pl.Int64), pl.col("time").cast(pl.Int64) - 2020
    ).select("area", "time", "pred")
    joined = base.join(got, on=["area", "time"], suffix="_got")
    assert joined.height == base.height
    np.testing.assert_allclose(joined["pred_got"], joined["pred"], rtol=1e-9)


def test_components_and_keys():
    res = _fit(_data("panel"), "panel")
    comps = res.to_polars("variance_components")
    assert comps["name"].to_list() == ["area", "area_time", "rho_time"]
    assert comps["kind"].to_list() == ["variance", "variance", "correlation"]
    preds = res.to_polars("predictions")
    assert preds.select("area", "time").is_unique().all()
    assert preds.height == 300 and res.stats.n_areas == 60


def test_areas_within_a_bucket_share_one_compilation():
    df = _data("panel")
    _fit(df.filter(pl.col("area") <= 40), "panel")
    compiled = _fit_jit._cache_size()
    _fit(df.filter(pl.col("area") <= 50), "panel")
    _fit(df.filter(pl.col("area") <= 33), "panel")
    assert _fit_jit._cache_size() == compiled


def test_unbalanced_and_repeated_panels_are_refused():
    df = _data("panel")
    with pytest.raises(ModelError, match="Unbalanced panel"):
        _fit(df.filter(~((pl.col("area") == 3) & (pl.col("time") == 2))), "panel")
    with pytest.raises(ModelError, match="Repeated area and period"):
        _fit(pl.concat([df, df.head(1)]), "panel")


# With T periods each area's covariance has T distinct values (lags 0..T-1), and the
# model has three parameters: fewer than 3 periods cannot identify them.
@pytest.mark.parametrize("n_periods", [1, 2])
def test_fewer_than_three_periods_are_refused(n_periods):
    df = _data("panel")
    kept = sorted(df["time"].unique())[:n_periods]
    with pytest.raises(ModelError, match=f"has {n_periods} period.*at least 3"):
        _fit(df.filter(pl.col("time").is_in(kept)), "panel")


def test_three_periods_are_enough():
    df = _data("panel")
    kept = sorted(df["time"].unique())[:3]
    res = _fit(df.filter(pl.col("time").is_in(kept)), "panel")
    assert res.to_polars("predictions").height == 3 * res.stats.n_areas
    assert all(np.isfinite(res.component(c).se) for c in ("area", "area_time", "rho_time"))


def test_options_not_built_for_ar1_are_refused():
    df = _data("panel")
    spec = DATASETS["panel"][1]
    with pytest.raises(UsageError, match="needs time="):
        AreaLevel(df).fh(**{k: v for k, v in spec.items() if k != "time"}, random=AR1())
    with pytest.raises(UsageError, match="time= needs a temporal model"):
        AreaLevel(df).fh(**spec)
    with pytest.raises(UsageError, match="bootstrap"):
        _fit(df, "panel", mse="bootstrap")
    with pytest.raises(UsageError, match="transformation"):
        _fit(df, "panel", transformation="log")
    extra = df.filter(pl.col("area") == 1).with_columns(area=pl.lit(999, dtype=pl.Int64))
    with pytest.raises(UsageError, match="out-of-sample"):
        _fit(df, "panel", pop_data=pl.concat([df, extra]).select("area", "time", "x1", "x2"))
