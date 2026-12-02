"""EBP under each transformation it accepts: boxcox, log and none.

- A mismatched inverse is off by orders of magnitude, so the area-level bands are wide on purpose.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.unit.boxcox import (
    TRANSFORMS,
    boxcox_transform,
    inverse_transform,
)


DATA_DIR = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def synth_frames():
    sample = sorted(DATA_DIR.glob("sae_sample_*.csv"))[-1]
    census = sample.parent / sample.name.replace("sample", "census")
    return pl.read_csv(sample), pl.read_csv(census)


@pytest.fixture(scope="module")
def true_area_means(synth_frames):
    _, census = synth_frames
    truth = census.group_by("county_id").agg(pl.col("income").mean().alias("t"))
    return dict(zip(truth["county_id"].cast(pl.Utf8), truth["t"]))


# ---------------------------------------------------------------------------
# The inverse in isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_inverse_undoes_forward(kind):
    """Each inverse round-trips its own forward transform."""
    y = np.array([0.5, 1.0, 2.0, 10.0, 100.0])
    lmbda = 0.3

    if kind == "boxcox":
        forward = np.asarray(boxcox_transform(y, lmbda))
    elif kind == "log":
        forward = np.log(y)
    else:
        forward = y

    back = np.asarray(inverse_transform(forward, lmbda, kind))
    np.testing.assert_allclose(back, y, rtol=1e-5)


def test_negative_lambda_pole_is_not_finite():
    """For lambda < 0 the inverse has a pole at y = -1/lambda; past it there is no value."""
    lmbda = -0.167602
    pole = -1.0 / lmbda

    below = np.asarray(inverse_transform(np.array([pole - 0.1]), lmbda, "boxcox"))
    assert np.all(np.isfinite(below)), "values below the pole are well defined"

    beyond = np.asarray(inverse_transform(np.array([pole + 0.05, pole + 2.0]), lmbda, "boxcox"))
    assert not np.any(np.isfinite(beyond)), f"past the pole must be non-finite, got {beyond}"


@pytest.mark.parametrize("lmbda", [-0.5, 0.5, 1.0, 2.0])
def test_inverse_is_finite_exactly_on_its_domain(lmbda):
    """Box-Cox inverts wherever lambda*y + 1 > 0, and nowhere else.

    The pole is not peculiar to negative lambda — it sits at y = -1/lambda for
    either sign, below it when lambda > 0 and above it when lambda < 0. What
    matters is that the boundary is respected in both directions rather than
    papered over with a clip.
    """
    pole = -1.0 / lmbda
    inside = pole + np.array([0.1, 1.0, 10.0]) * np.sign(lmbda)
    outside = pole - np.array([0.1, 1.0, 10.0]) * np.sign(lmbda)

    assert np.all(np.isfinite(np.asarray(inverse_transform(inside, lmbda, "boxcox"))))
    assert not np.any(np.isfinite(np.asarray(inverse_transform(outside, lmbda, "boxcox"))))


def test_lambda_zero_has_no_pole():
    """At lambda 0 the inverse is exp(), which is finite everywhere."""
    y = np.linspace(-5.0, 5.0, 21)
    assert np.all(np.isfinite(np.asarray(inverse_transform(y, 0.0, "boxcox"))))


def test_inverse_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown transformation"):
        inverse_transform(np.array([1.0]), 0.0, "sqrt")


def test_log_inverse_ignores_lambda():
    """A Box-Cox inverse on the log scale would return plausible, wrong numbers."""
    y_trans = np.log(np.array([2.0, 5.0, 20.0]))
    for lmbda in (0.0, 0.5, 1.7):
        back = np.asarray(inverse_transform(y_trans, lmbda, "log"))
        np.testing.assert_allclose(back, np.exp(y_trans), rtol=1e-6)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transformation", TRANSFORMS)
def test_ebp_runs_and_inverts_correctly(transformation, synth_frames, true_area_means):
    sample, census = synth_frames

    result = UnitLevel(sample).ebp(
        y="income",
        x=["age", "education"],
        area="county_id",
        pop_data=census,
        transformation=transformation,
        indicators=[Indicator.MEAN],
        threshold=0.0,
        n_mc=20,
        n_reps=0,
        rstate=7,
        max_iter=200,
        tol=1e-4,
    )

    preds = [p.pred for p in result.prediction]
    assert preds, "no predictions returned"
    assert np.all(np.isfinite(preds)), "non-finite predictions"
    assert np.all(np.asarray(preds) > 0), "income predictions must be positive"

    ratios = [
        p.pred / true_area_means[str(p.area)]
        for p in result.prediction
        if str(p.area) in true_area_means
    ]
    assert ratios, "no predicted area matched the census"
    assert min(ratios) > 0.5, f"{transformation}: estimates far below truth ({min(ratios):.3f})"
    assert max(ratios) < 2.0, f"{transformation}: estimates far above truth ({max(ratios):.3f})"
    assert 0.75 < float(np.median(ratios)) < 1.3, (
        f"{transformation}: median ratio {np.median(ratios):.3f} — the inverse "
        "transform likely does not match the forward"
    )


@pytest.mark.parametrize(
    "options, model_type",
    [
        (
            dict(transformation="boxcox", boxcox_param=0.25),
            "EBP (boxcox, lambda=0.25) - MSE: None",
        ),
        (dict(transformation="log", n_reps=2), "EBP (log) - MSE: Bootstrap"),
        (dict(transformation="none"), "EBP (none) - MSE: None"),
    ],
)
def test_ebp_model_type_names_lambda_and_mse(synth_frames, options, model_type):
    sample, census = synth_frames
    args = dict(
        y="income",
        x=["age", "education"],
        area="county_id",
        pop_data=census,
        indicators=[Indicator.MEAN],
        threshold=0.0,
        n_mc=5,
        n_reps=0,
        rstate=7,
    )
    assert UnitLevel(sample).ebp(**(args | options)).model_type == model_type
