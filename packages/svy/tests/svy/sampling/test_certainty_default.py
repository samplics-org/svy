"""certainty_threshold defaults to None: no unit is set aside unless asked."""

from __future__ import annotations

import polars as pl
import pytest

import svy

from svy.errors import SelectionError


# Shares 0.6, 0.3, 0.1 per stratum: with n=2 the first unit's n·p is 1.2.
DOMINANT = pl.DataFrame(
    {"id": [1, 2, 3, 4, 5, 6], "s": ["a"] * 3 + ["b"] * 3, "m": [60.0, 30.0, 10.0] * 2}
)
BALANCED = pl.DataFrame(
    {"id": list(range(12)), "s": ["a"] * 6 + ["b"] * 6, "m": [5.0, 6.0, 7.0] * 4}
)


def _sample(frame):
    return svy.Sample(frame, svy.Design(stratum="s", mos="m"))


@pytest.mark.parametrize("method", ["pps_sys", "pps_brewer", "pps_rs"])
def test_a_unit_at_one_raises_by_default(method):
    with pytest.raises(SelectionError) as exc:
        getattr(_sample(DOMINANT).sampling, method)(2, rng=1)
    assert "certainty_threshold=1.0" in str(exc.value)


@pytest.mark.parametrize("method", ["pps_sys", "pps_brewer", "pps_rs"])
def test_threshold_one_sets_the_unit_aside(method):
    drawn = getattr(_sample(DOMINANT).sampling, method)(2, certainty_threshold=1.0, rng=1)
    big = drawn.data.filter(pl.col("m") == 60.0)
    assert big.height == 2
    assert big["svy_prob_selection"].to_list() == [1.0, 1.0]


@pytest.mark.parametrize("method", ["pps_sys", "pps_brewer", "pps_rs"])
def test_without_a_unit_at_one_the_default_draws_as_before(method):
    a = getattr(_sample(BALANCED).sampling, method)(2, rng=3)
    b = getattr(_sample(BALANCED).sampling, method)(2, certainty_threshold=1.0, rng=3)
    assert a.data.equals(b.data)


@pytest.mark.parametrize("method", ["pps_wr", "pps_murphy"])
def test_wr_and_murphy_draw_a_dominant_unit_at_random(method):
    drawn = getattr(_sample(DOMINANT).sampling, method)(2, rng=1)
    probs = drawn.data.filter(pl.col("m") == 60.0)["svy_prob_selection"]
    assert probs.len() > 0 and (probs < 1.0).all()


def test_n_draws_raises_the_same_way():
    with pytest.raises(SelectionError):
        _sample(DOMINANT).sampling.pps_sys(2, n_draws=3, rng=1)


def _take_all(size):
    # Stratum "a" holds 3 units, so n=3 takes all of it; "b" is drawn from.
    return pl.DataFrame(
        {"s": ["a"] * 3 + ["b"] * 6, "m": [10.0, 20.0, size] + [5.0, 6.0, 7.0] * 2}
    )


@pytest.mark.parametrize(
    "size, says", [(0.0, "positive measure of size"), (-5.0, "finite and non-negative")]
)
@pytest.mark.parametrize("n", [3, {"a": 4, "b": 2}], ids=["all", "more_than_all"])
@pytest.mark.parametrize("n_draws", [None, 2])
@pytest.mark.parametrize("method", ["pps_sys", "pps_brewer", "pps_rs"])
def test_taking_a_whole_stratum_raises_on_a_size_that_is_not_positive(
    method, n_draws, n, size, says
):
    sampling = _sample(_take_all(size)).sampling
    with (
        pytest.warns(svy.SvyWarning, match="SELECTION_MOS_NONPOSITIVE"),
        pytest.raises(SelectionError) as exc,
    ):
        getattr(sampling, method)(n, certainty_threshold=1.0, n_draws=n_draws, rng=1)
    assert says in str(exc.value)


@pytest.mark.parametrize("n", [3, {"a": 4, "b": 3}], ids=["all", "more_than_all"])
@pytest.mark.parametrize("method", ["pps_sys", "pps_brewer", "pps_rs"])
def test_taking_a_whole_stratum_keeps_every_unit_with_a_positive_size(method, n):
    drawn = getattr(_sample(_take_all(0.5)).sampling, method)(n, certainty_threshold=1.0, rng=1)
    a = drawn.data.filter(pl.col("s") == "a").sort("m")
    assert a["m"].to_list() == [0.5, 10.0, 20.0]
    assert a["svy_prob_selection"].to_list() == [1.0, 1.0, 1.0]
    assert drawn.data.filter(pl.col("s") == "b").height == 3
