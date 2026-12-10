"""variance_center and fay_coef live on the replicate weights; every analysis reads them there."""

import inspect
import json

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import DesignError


R = 12
RNG = np.random.default_rng(20261201)
N = 60
_W = RNG.uniform(1.0, 3.0, N)
DF = pl.DataFrame(
    {
        "w": _W,
        "y": RNG.normal(10.0, 2.0, N),
        "x": RNG.normal(0.0, 1.0, N),
        "g": RNG.integers(0, 2, N),
    }
).with_columns([pl.Series(f"bs{r}", _W * RNG.gamma(4.0, 0.25, N)) for r in range(1, R + 1)])
REPS = [f"bs{r}" for r in range(1, R + 1)]


def _sample(center: str) -> svy.Sample:
    rw = svy.BootstrapWgts(prefix="bs", n_reps=R, kind="poisson", variance_center=center)
    return svy.Sample(DF, svy.Design(wgt="w", rep_wgts=rw))


def _se(full: float, reps: np.ndarray, center: str) -> float:
    # Bootstrap coefficient 1/R; the centre is the only difference between the two.
    c = reps.mean() if center == "rep_mean" else full
    return float(np.sqrt(np.sum((reps - c) ** 2) / R))


def _by_weight(stat) -> tuple[float, np.ndarray]:
    return stat(DF["w"].to_numpy()), np.array([stat(DF[c].to_numpy()) for c in REPS])


def _mean(w):
    return np.sum(w * DF["y"].to_numpy()) / np.sum(w)


def _diff(w):
    y, g = DF["y"].to_numpy(), DF["g"].to_numpy()
    return np.sum((w * y)[g == 1]) / np.sum(w[g == 1]) - np.sum((w * y)[g == 0]) / np.sum(
        w[g == 0]
    )


def _share(w):
    return np.sum(w[DF["g"].to_numpy() == 1]) / np.sum(w)


def _slope(w):
    X = np.column_stack([np.ones(N), DF["x"].to_numpy()])
    return np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * DF["y"].to_numpy()))[1]


ANALYSES = {
    "mean": (_mean, lambda s: s.estimation.mean("y", method="replication").estimates[0].se),
    "ttest": (
        _diff,
        lambda s: s.categorical.ttest("y", group="g", method="replication").to_polars()["se"][0],
    ),
    "tabulate": (
        _share,
        lambda s: (
            s.categorical.tabulate("g", method="replication")
            .to_polars()
            .filter(pl.col("g") == 1)["se"][0]
        ),
    ),
    "glm": (
        _slope,
        lambda s: (
            s.glm.continuous("y", x=["x"], method="replication")
            .to_polars()
            .filter(pl.col("term") == "x")["se"][0]
        ),
    ),
}


@pytest.mark.parametrize("center", ["rep_mean", "estimate"])
@pytest.mark.parametrize("analysis", list(ANALYSES))
def test_every_analysis_uses_the_design_center(analysis, center):
    stat, run = ANALYSES[analysis]
    full, reps = _by_weight(stat)
    assert run(_sample(center)) == pytest.approx(_se(full, reps, center), rel=1e-9)


def test_the_two_centers_differ_here():
    full, reps = _by_weight(_mean)
    assert _se(full, reps, "estimate") > _se(full, reps, "rep_mean")


@pytest.mark.parametrize(
    "variant",
    [
        svy.BootstrapWgts(prefix="r", n_reps=4),
        svy.JackknifeWgts(prefix="r", n_reps=4),
        svy.BrrWgts(prefix="r", n_reps=4),
        svy.SdrWgts(prefix="r", n_reps=4),
    ],
    ids=lambda v: v.method,
)
def test_every_kind_defaults_to_the_replicate_mean(variant):
    assert variant.variance_center == "rep_mean"
    assert "variance_center" not in repr(variant)


def test_an_unknown_center_is_refused():
    with pytest.raises(DesignError) as e:
        svy.BrrWgts(prefix="r", n_reps=4, variance_center="mse")
    assert e.value.code == "INVALID_CHOICE" and e.value.param == "variance_center"


def test_the_center_is_shown_saved_and_rebuilt():
    s = _sample("estimate")
    rw = s.design.rep_wgts
    assert "variance_center='estimate'" in repr(rw) and "Center   : estimate" in rw.__plain_str__()
    assert "variance_center='estimate'" in rw.to_code()
    back = svy.serialize.from_json(svy.serialize.to_json(s.design))
    assert back.rep_wgts.variance_center == "estimate"
    payload = json.loads(svy.serialize.to_json(s.design))
    assert payload["rep_wgts"]["variance_center"] == "estimate"


def test_update_rep_weights_sets_it_and_a_method_change_keeps_it():
    d = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=4))
    mse = d.update_rep_weights(variance_center="estimate")
    assert mse.rep_wgts.variance_center == "estimate"
    assert mse.update_rep_weights(method="jackknife").rep_wgts.variance_center == "estimate"


@pytest.mark.parametrize(
    "owner, name",
    [
        (svy.estimation.Estimation, n)
        for n in ["mean", "total", "prop", "ratio", "median", "quantile", "corr", "cov"]
    ],
)
def test_estimation_calls_no_longer_take_them(owner, name):
    params = inspect.signature(getattr(owner, name)).parameters
    assert "fay_coef" not in params and "variance_center" not in params
