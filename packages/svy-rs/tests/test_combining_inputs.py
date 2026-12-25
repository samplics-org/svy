# tests/test_combining_inputs.py
"""What svy reads from the kernels to combine tests over imputations."""

import numpy as np
import polars as pl
import pytest

import svy_rs


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    n = 60
    return pl.DataFrame(
        {
            "r": np.resize(["a", "b"], n),
            "c": rng.choice(["x", "y", "z"], n),
            "y": rng.normal(size=n),
            "w": rng.uniform(1, 3, n) / 100,
            "s": np.repeat(["1", "2"], n // 2),
            "p": np.repeat([str(i) for i in range(12)], n // 12),
        }
    )


def test_a_tables_test_follows_from_its_proportions_and_covariance(data):
    cells, stats = svy_rs.tabulate_rs(
        data, "r", "w", colvar_col="c", strata_col="s", psu_col="p", return_cov=True
    )
    n_obs, nu = stats["n_obs"][0], stats["nu"][0]
    assert (n_obs, nu) == (60, 10)
    got, trace = svy_rs.rao_scott_rs(
        cells["prop"].to_list(), np.array(cells["prop_cov"].to_list()), 2, 3, n_obs, nu
    )
    chisq, f = stats.iter_rows(named=True)
    assert got[:3] == (chisq["value"], chisq["df"], chisq["p_value"])
    assert got[3:] == (f["value"], f["df"], f["df2"], f["p_value"])
    assert trace == pytest.approx(got[0] / got[3], rel=1e-12)


@pytest.mark.parametrize("shape", [(2, 2), (3, 3)])
def test_a_covariance_of_another_size_raises(shape):
    with pytest.raises(svy_rs.KernelValueError, match="n_rows \\* n_cols proportions") as err:
        svy_rs.rao_scott_rs([0.25] * 4, np.eye(3), *shape, 10, 5.0)
    assert err.value.code == "INVALID_VALUE"


def test_a_rank_tests_effects_give_its_f(data):
    frame = svy_rs.ranktest_rs(
        data, "y", "c", "w", strata_col="s", psu_col="p", by_col="r", return_cov=True
    )
    for row in frame.iter_rows(named=True):
        beta, cov = np.array(row["beta"]), np.array(row["cov"]).reshape(2, 2)
        assert beta @ np.linalg.solve(cov, beta) / 2 == pytest.approx(row["f_stat"], rel=1e-10)


def test_the_frames_are_unchanged_unless_asked(data):
    assert "beta" not in svy_rs.ranktest_rs(data, "y", "c", "w").columns
    cells, stats = svy_rs.tabulate_rs(data, "r", "w", colvar_col="c")
    assert "prop_cov" not in cells.columns and "nu" not in stats.columns
