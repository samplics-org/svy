"""A draw returns a new Sample and leaves the frame as it was; `inplace=True` draws into it."""

import typing

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, SelectionError, UnknownNameError
from svy.sampling import Sampling, Stage


def _frame() -> svy.Sample:
    rng = np.random.default_rng(20261130)
    df = pl.DataFrame(
        {
            "st": np.repeat([1, 2], 20),
            "id": np.arange(40),
            "mos": rng.integers(5, 50, 40).astype(float),
            "y": rng.normal(size=40),
        }
    )
    return svy.Sample(df, svy.Design(stratum="st", mos="mos"))


DRAWS = {
    "srs": lambda s, **k: s.sampling.srs(3, rstate=1, **k),
    "pps_sys": lambda s, **k: s.sampling.pps_sys(3, rstate=1, **k),
    "pps_wr": lambda s, **k: s.sampling.pps_wr(3, rstate=1, **k),
    "pps_brewer": lambda s, **k: s.sampling.pps_brewer(3, rstate=1, **k),
    "pps_murphy": lambda s, **k: s.sampling.pps_murphy(2, rstate=1, **k),
    "pps_rs": lambda s, **k: s.sampling.pps_rs(3, rstate=1, **k),
    "multistage": lambda s, **k: s.sampling.multistage(
        [Stage("id", n=3), Stage(None, n=1)], rstate=1, **k
    ),
}
WITH_N_DRAWS = [m for m in DRAWS if m != "multistage"]


@pytest.mark.parametrize("method", list(DRAWS))
class TestInplace:
    def test_default_leaves_the_frame(self, method):
        frame = _frame()
        data, design = frame.data.clone(), frame.design
        out = DRAWS[method](frame)
        assert out is not frame
        assert frame.data.equals(data) and frame.design == design
        assert out.data.height < frame.data.height
        assert out.design.wgt is not None and frame.design.wgt is None

    def test_inplace_draws_into_the_frame(self, method):
        frame = _frame()
        expected = DRAWS[method](_frame())
        out = DRAWS[method](frame, inplace=True)
        assert out is frame
        assert frame.data.equals(expected.data)
        assert frame.design == expected.design


@pytest.mark.parametrize("method", WITH_N_DRAWS)
def test_inplace_refused_with_n_draws(method):
    frame = _frame()
    data = frame.data.clone()
    with pytest.raises(SelectionError) as ei:
        DRAWS[method](frame, n_draws=2, inplace=True)
    err = ei.value
    assert err.code == Code.METHOD_NOT_APPLICABLE
    assert err.param == "inplace" and err.where == f"Sample.sampling.{method}"
    assert "n_draws" in err.detail
    assert frame.data.equals(data)


def test_failed_inplace_draw_leaves_the_frame():
    frame = _frame()
    data, design = frame.data.clone(), frame.design
    with pytest.raises(SelectionError):
        frame.sampling.srs(3, prob_name="y", rstate=1, inplace=True)
    assert frame.data.equals(data) and frame.design == design


@pytest.mark.parametrize("method", WITH_N_DRAWS)
def test_overloads_follow_n_draws(method):
    overloads = typing.get_overloads(getattr(Sampling, method))
    returns = [f.__annotations__["return"].strip("'\"") for f in overloads]
    assert returns == ["Sample", "list[Sample]"]


class TestNames:
    def test_accessor_is_the_sampling_class(self):
        assert type(_frame().sampling) is Sampling is svy.sampling.Sampling

    @pytest.mark.parametrize(
        "name, new", [("selection", "svy.sampling"), ("Selection", "svy.sampling.Sampling")]
    )
    def test_old_name_guides(self, name, new):
        with pytest.raises(UnknownNameError) as ei:
            getattr(svy, name)
        assert new in ei.value.detail
