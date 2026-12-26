import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import Code, ModelError
from svy_sae import AreaLevel, Indicator, UnitLevel


@pytest.fixture(scope="module")
def units():
    rng = np.random.default_rng(3)
    n = 240
    g = rng.integers(1, 4, n)
    area = np.repeat(np.arange(12), 20)
    y = 10 + 0.5 * g + rng.normal(size=12)[area] + rng.normal(size=n)
    return pl.DataFrame({"area": area, "g": g, "y": y})


@pytest.fixture(scope="module")
def areas():
    rng = np.random.default_rng(4)
    g = np.tile([1, 2, 3], 10)
    y = 10 + 0.5 * g + rng.normal(size=30)
    return pl.DataFrame({"area": np.arange(30), "g": g, "y": y, "v": np.full(30, 0.5)})


def _eblup(units, areas, x):
    return UnitLevel(units).eblup(y="y", x=x, area="area", pop_data=units)


def _ebp(units, areas, x):
    return UnitLevel(units).ebp(
        y="y",
        x=x,
        area="area",
        pop_data=units,
        transformation="none",
        indicators=Indicator.MEAN,
        threshold=1.0,
        n_reps=0,
        n_mc=5,
        rng=1,
    )


def _fh(units, areas, x):
    return AreaLevel(areas).fh(y="y", x=x, variance="v", area="area")


def _stepwise(units, areas, x):
    return AreaLevel(areas).stepwise(y="y", x=x, variance="v", area="area")


def _influence(units, areas, x):
    return AreaLevel(areas).influence(y="y", x=x, variance="v", area="area")


@pytest.mark.parametrize("fit", [_eblup, _ebp, _fh, _stepwise, _influence])
def test_unknown_reference_level_raises(fit, units, areas):
    with pytest.raises(ModelError, match=r"Cat\('g', ref=9\).*\[1, 2, 3\]") as err:
        fit(units, areas, [svy.Cat("g", ref=9)])
    assert isinstance(err.value, ValueError)
    assert err.value.code == Code.CAT_REF_NOT_FOUND
    assert (err.value.param, err.value.got, err.value.expected) == ("g", 9, [1, 2, 3])


def test_reference_level_of_another_type_raises(units, areas):
    with pytest.raises(ModelError, match="Reference level not found") as err:
        _eblup(units, areas, [svy.Cat("g", ref="1")])
    assert "dtype" in err.value.hint


def test_reference_level_only_in_the_population_raises(units):
    smp = units.filter(pl.col("g") != 3)
    with pytest.raises(ModelError, match=r"observed levels \[1, 2\]"):
        UnitLevel(smp).eblup(y="y", x=[svy.Cat("g", ref=3)], area="area", pop_data=units)


def test_long_list_of_levels_is_shortened(units):
    d = units.with_columns(g=pl.int_range(pl.len()) % 8)
    with pytest.raises(ModelError, match=r"\[0, 1, 2, 3, 4\] and 3 more\."):
        _eblup(d, None, [svy.Cat("g", ref=9)])


@pytest.mark.parametrize("ref, dummies", [(None, [2, 3]), (1, [2, 3]), (2, [1, 3]), (3, [1, 2])])
def test_observed_reference_level_is_the_one_left_out(ref, dummies, units, areas):
    for fit in (_eblup, _fh):
        res = fit(units, areas, [svy.Cat("g", ref=ref)])
        assert [fe.term for fe in res.fixed_effects] == ["Intercept"] + [f"g_{v}" for v in dummies]


def test_falsy_reference_level_is_checked_and_used(units, areas):
    d = units.with_columns(pl.col("g") - 1)
    res = _eblup(d, areas, [svy.Cat("g", ref=0)])
    assert [fe.term for fe in res.fixed_effects] == ["Intercept", "g_1", "g_2"]
    with pytest.raises(ModelError, match="Reference level not found"):
        _eblup(units, areas, [svy.Cat("g", ref=0)])
