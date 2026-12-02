import pytest

from svy_sae.kernels.unit.ebp import _SIM_BYTES_BUDGET, _mc_batch_size


def budget_cap(cells, n_mc):
    return min(n_mc, max(1, _SIM_BYTES_BUDGET // (cells * 4)))


def test_draws_split_evenly_instead_of_padding_the_last_batch():
    # The budget fits 41 draws; 2 x 41 would simulate 32 draws only to discard them.
    assert budget_cap(20 * 20_450, 50) == 41
    assert _mc_batch_size(20, 20_450, 50) == 25


@pytest.mark.parametrize(
    ("n_areas", "max_N", "n_mc", "expected"),
    [
        (5, 100, 200, 200),  # fits in one pass
        (1, 20_000_000, 50, 1),  # one draw over budget still runs, one at a time
        (16, 45_069, 200, 23),  # 9 batches of 23: already as even as 200 allows
        (16, 45_069, 1, 1),
    ],
)
def test_batch_size_at_the_extremes(n_areas, max_N, n_mc, expected):
    assert _mc_batch_size(n_areas, max_N, n_mc) == expected


@pytest.mark.parametrize("n_mc", [1, 7, 50, 99, 200, 1000])
@pytest.mark.parametrize("cells", [10, 120_000, 409_000, 721_104, 2_000_000, 20_000_000])
def test_batches_stay_within_budget_and_waste_under_one_draw_per_batch(n_mc, cells):
    cap = budget_cap(cells, n_mc)
    batch = _mc_batch_size(1, cells, n_mc)
    n_batches = -(-n_mc // batch)

    assert 1 <= batch <= cap
    assert n_batches == -(-n_mc // cap)
    assert n_batches * batch - n_mc < n_batches
