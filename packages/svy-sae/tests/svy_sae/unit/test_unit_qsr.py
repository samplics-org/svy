"""Quintile share ratio of each area's units, against emdi's (qsr_reference.R)."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy_sae.kernels.unit.ebp import calc_qsr


DATA_DIR = Path(__file__).parents[1] / "data"


def _qsr(areas: list[np.ndarray]) -> np.ndarray:
    max_n = max(len(a) for a in areas)
    y = np.zeros((len(areas), max_n))
    mask = np.zeros_like(y)
    for i, a in enumerate(areas):
        y[i, : len(a)] = a
        mask[i, : len(a)] = 1.0
    sizes = jnp.array([float(len(a)) for a in areas])
    return np.asarray(calc_qsr(jnp.array(y), jnp.array(mask), sizes))


@pytest.fixture(scope="module")
def emdi():
    units = pl.read_csv(DATA_DIR / "qsr_units.csv")
    areas = pl.read_csv(DATA_DIR / "qsr_areas.csv", null_values="NA").sort("area")
    ys = [units.filter(pl.col("area") == a)["y"].to_numpy() for a in areas["area"]]
    return ys, areas


def test_qsr_matches_emdi(emdi):
    ys, areas = emdi
    has_top = areas["qsr"].is_not_null().to_numpy()
    got = _qsr(ys)[has_top]
    np.testing.assert_allclose(got, areas["qsr"].drop_nulls().to_numpy(), rtol=1e-12)


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (np.arange(1.0, 8.0), 7.0 / 1.5),  # N=7: bottom {1, 2}, top {7}
        (np.arange(1.0, 11.0), 9.5 / 1.5),  # N=10, quintiles on a rank: {1, 2} and {9, 10}
    ],
)
def test_qsr_by_hand(y, expected):
    assert _qsr([y])[0] == pytest.approx(expected, rel=1e-12)


def test_area_without_a_top_quintile_gives_zero():
    assert _qsr([np.array([3.0, 8.0])])[0] == 0.0


def test_qsr_ignores_unit_order_and_scale(emdi):
    ys, _ = emdi
    rng = np.random.default_rng(20261222)
    base = _qsr(ys)
    np.testing.assert_allclose(_qsr([rng.permutation(y) for y in ys]), base, rtol=1e-12)
    np.testing.assert_allclose(_qsr([1000.0 * y for y in ys]), base, rtol=1e-12)
