"""Every random step takes rng=, as Scientific Python SPEC 7 names it, accepting what numpy.random.default_rng does."""

import inspect
import json

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import UnknownNameError
from svy.serialize import to_json


RANDOM_STEPS = [
    (svy.sampling.Sampling, "srs"),
    (svy.sampling.Sampling, "pps_sys"),
    (svy.sampling.Sampling, "pps_wr"),
    (svy.sampling.Sampling, "pps_brewer"),
    (svy.sampling.Sampling, "pps_murphy"),
    (svy.sampling.Sampling, "pps_rs"),
    (svy.sampling.Sampling, "multistage"),
    (svy.weighting.Weighting, "create_bs_wgts"),
    (svy.weighting.Weighting, "create_brr_wgts"),
    (svy.weighting.Weighting, "create_jk_wgts"),
    (svy.Sample, "show_data"),
    (svy.Singleton, None),
]


@pytest.mark.parametrize(
    "owner, name", RANDOM_STEPS, ids=[f"{o.__name__}.{n or ''}" for o, n in RANDOM_STEPS]
)
def test_every_random_step_takes_rng(owner, name):
    params = inspect.signature(owner if name is None else getattr(owner, name)).parameters
    assert "rng" in params and "rstate" not in params
    assert params["rng"].kind is inspect.Parameter.KEYWORD_ONLY


def test_rstate_is_refused(frame):
    with pytest.raises(TypeError, match="rstate"):
        frame.sampling.srs(n=3, rstate=1)


@pytest.fixture
def frame():
    return svy.Sample(pl.DataFrame({"x": list(range(200)), "m": list(range(1, 201))}))


@pytest.mark.parametrize(
    "make",
    [
        lambda: 7,
        lambda: np.int64(7),
        lambda: np.random.SeedSequence(7),
        lambda: np.random.default_rng(7),
        lambda: np.random.RandomState(7),
    ],
    ids=["int", "numpy int", "SeedSequence", "Generator", "legacy RandomState"],
)
def test_what_default_rng_takes_draws_reproducibly(frame, make):
    a = frame.sampling.srs(n=5, rng=make()).data["x"].to_list()
    b = frame.sampling.srs(n=5, rng=make()).data["x"].to_list()
    assert a == b and len(set(a)) == 5


def test_one_generator_gives_independent_draws(frame):
    gen = np.random.default_rng(7)
    first = frame.sampling.srs(n=5, rng=gen).data["x"].to_list()
    second = frame.sampling.srs(n=5, rng=gen).data["x"].to_list()
    assert first != second


def test_a_saved_singleton_rule_records_rng():
    df = pl.DataFrame({"st": [1, 1, 2, 3, 3], "psu": [1, 2, 3, 4, 5], "w": [1.0] * 5})
    design = svy.Design(
        stratum="st", psu="psu", wgt="w", singleton=svy.Singleton("collapse", rng=3)
    )
    singleton = json.loads(to_json(design))["singleton"]
    assert singleton["rng"] == 3 and "rstate" not in singleton
    assert svy.Sample(df, design).design.singleton.rng == 3


@pytest.mark.parametrize(
    "get, says",
    [
        (lambda: svy.RandomState, "Use svy.typing.RNGLike."),
        (lambda: svy.typing.RandomState, "Use svy.typing.RNGLike, which takes"),
        (lambda: svy.utils.RandomState, "Use svy.typing.RNGLike."),
        (lambda: svy.seed_from_random_state, "Use svy.utils.seed_from_rng."),
        (lambda: svy.utils.seed_from_random_state, "Use svy.utils.seed_from_rng."),
    ],
    ids=["svy", "typing", "utils", "svy seed", "utils seed"],
)
def test_old_names_point_to_the_new(get, says):
    with pytest.raises(UnknownNameError) as e:
        get()
    assert e.value.detail.startswith(says)


def test_an_rng_alias_is_not_called_moved():
    with pytest.raises(UnknownNameError) as e:
        svy.RNGLike
    assert "moved" not in e.value.detail
