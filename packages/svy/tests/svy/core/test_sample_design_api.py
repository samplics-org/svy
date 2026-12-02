"""Sample updaters return a new sample; removed Sample, Design and svy.core names guide."""

import polars as pl
import pytest

import svy
import svy.core

from svy.errors import DataError, UnknownNameError


@pytest.fixture
def sample():
    df = pl.DataFrame(
        {
            "st": ["a", "a", "b", "b"],
            "w": [1.0, 2.0, 3.0, 4.0],
            "w2": [2.0, 2.0, 2.0, 2.0],
            "y": [1.0, 2.0, 3.0, 4.0],
            "txt": ["p", "q", "r", "s"],
        }
    )
    return svy.Sample(df, svy.Design(stratum="st", wgt="w"))


UPDATES = {
    "update_data": lambda s, **kw: s.update_data(s.data.with_columns(z=pl.lit(1)), **kw),
    "set_design": lambda s, **kw: s.set_design(svy.Design(wgt="w2"), **kw),
    "update_design": lambda s, **kw: s.update_design(wgt="w2", **kw),
}


@pytest.mark.parametrize("update", list(UPDATES))
def test_an_update_returns_a_new_sample_and_leaves_the_caller(sample, update):
    before_data, before_design = sample.data, sample.design
    out = UPDATES[update](sample)
    assert out is not sample
    assert sample.data.equals(before_data) and sample.design == before_design
    assert not (out.data.equals(before_data) and out.design == before_design)


@pytest.mark.parametrize("update", list(UPDATES))
def test_inplace_changes_the_caller_and_returns_it(sample, update):
    before_data, before_design = sample.data, sample.design
    out = UPDATES[update](sample, inplace=True)
    assert out is sample
    assert not (sample.data.equals(before_data) and sample.design == before_design)


def test_update_design_estimates_with_the_new_weight(sample):
    # w2 is constant, so the weighted mean is the plain mean of y: 2.5.
    out = sample.update_design(wgt="w2")
    assert out.design.wgt == "w2" and sample.design.wgt == "w"
    assert out.estimation.mean("y").estimates[0].est == pytest.approx(2.5, rel=1e-12)
    # Under w: (1*1 + 2*2 + 3*3 + 4*4) / 10 = 3.0.
    assert sample.estimation.mean("y").estimates[0].est == pytest.approx(3.0, rel=1e-12)


def test_update_design_refuses_a_text_weight(sample):
    with pytest.raises(DataError) as e:
        sample.update_design(wgt="txt")
    err = e.value
    assert err.code == "WEIGHT_NOT_NUMERIC" and err.param == "wgt"
    assert "'txt'" in err.detail and sample.design.wgt == "w"


def test_update_design_refuses_a_missing_weight(sample):
    with pytest.raises(DataError) as e:
        sample.update_design(wgt="nope")
    assert e.value.code == "MISSING_COLUMNS" and e.value.param == "wgt"
    assert sample.design.wgt == "w"


def test_clone_is_independent(sample):
    c = sample.clone()
    assert c is not sample and c.data.equals(sample.data) and c.design == sample.design
    c.update_design(wgt="w2", inplace=True)
    assert sample.design.wgt == "w"


def test_clone_takes_no_arguments(sample):
    with pytest.raises(TypeError):
        sample.clone(data=sample.data)


@pytest.mark.parametrize(
    "name, use",
    [
        ("set_data", "sample.update_data(data)"),
        ("use_weight", "sample.update_design(wgt=...)"),
        ("rep_wgts", "sample.design.rep_wgts"),
        ("n_reps", "sample.design.n_reps"),
        ("dtypes", "sample.data.schema"),
        ("n_columns", "sample.data.width"),
        ("internal_columns", "sample.design.wgt_adjustment"),
    ],
)
def test_removed_sample_names_point_to_their_replacement(sample, name, use):
    with pytest.raises(UnknownNameError) as e:
        getattr(sample, name)
    assert e.value.code == "UNKNOWN_NAME" and use in e.value.detail


@pytest.mark.parametrize(
    "name, use",
    [
        ("specified_fields", "design.columns()"),
        ("fill_missing", "design.update("),
        ("method", "design.variance"),
        ("show", "print(design)"),
    ],
)
def test_removed_design_names_point_to_their_replacement(name, use):
    with pytest.raises(UnknownNameError) as e:
        getattr(svy.Design(wgt="w"), name)
    assert use in e.value.detail


def test_variance_names_the_method():
    assert svy.Design(wgt="w").variance == "Taylor"
    rw = svy.JackknifeWgts(prefix="r", n_reps=3)
    assert svy.Design(wgt="w", rep_wgts=rw).variance == "Jackknife"


@pytest.mark.parametrize(
    "name, home",
    [
        ("Sample", "svy.Sample"),
        ("Design", "svy.Design"),
        ("combine_samples", "svy.combine_samples"),
        ("SingletonMethod", "svy.enums.SingletonMethod"),
        ("DF", "svy.typing.DF"),
    ],
)
def test_core_reexports_name_their_home(name, home):
    with pytest.raises(UnknownNameError) as e:
        getattr(svy.core, name)
    assert e.value.code == "NAME_MOVED" and home in e.value.detail


def test_core_keeps_the_types_without_another_home():
    assert sorted(svy.core.__all__) == [
        "ChiSquare", "DescribeResult", "Expr", "FDist", "SingletonInfo", "StratumInfo", "WgtAdjustment",
    ]  # fmt: skip
    assert all(getattr(svy.core, n) is not None for n in svy.core.__all__)
