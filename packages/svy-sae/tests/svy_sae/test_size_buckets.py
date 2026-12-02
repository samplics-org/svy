from itertools import combinations

import numpy as np
import pytest

from svy_sae._common.utils import size_buckets


def cells(counts, buckets):
    counts = np.asarray(counts)
    return sum(len(b) * int(counts[b].max()) for b in buckets)


def brute_force_cells(counts, n_buckets):
    s = sorted(counts, reverse=True)
    n = len(s)
    best = None
    for m in range(1, min(n_buckets, n) + 1):
        for cuts in combinations(range(1, n), m - 1):
            edges = (0, *cuts, n)
            total = sum((j - i) * s[i] for i, j in zip(edges, edges[1:]))
            best = total if best is None else min(best, total)
    return best


def test_few_large_areas_among_many_small_get_their_own_bucket():
    # Equal-count groups would pair the two large areas with two small ones: 4004 cells.
    counts = [1000, 1000, 1, 1, 1, 1, 1, 1]
    buckets = size_buckets(counts, 2)
    assert [b.tolist() for b in buckets] == [[0, 1], [2, 3, 4, 5, 6, 7]]
    assert cells(counts, buckets) == 2006


def test_indices_refer_to_original_order():
    buckets = size_buckets([1, 1000, 1, 1000, 1, 1], 2)
    assert [b.tolist() for b in buckets] == [[1, 3], [0, 2, 4, 5]]


def test_equal_sizes_use_one_bucket():
    # Splitting saves no cells, and every extra bucket is another compilation.
    buckets = size_buckets([5, 5, 5, 5], 4)
    assert [b.tolist() for b in buckets] == [[0, 1, 2, 3]]


def test_split_only_where_it_saves_cells():
    buckets = size_buckets([9, 9, 4, 4, 4], 4)
    assert [b.tolist() for b in buckets] == [[0, 1], [2, 3, 4]]


@pytest.mark.parametrize(
    ("counts", "n_buckets", "expected"),
    [
        ([], 4, []),
        ([7], 4, [[0]]),
        ([3, 1], 4, [[0], [1]]),
        ([2, 8, 5], 1, [[1, 2, 0]]),
        ([5, 0, 0], 2, [[0], [1, 2]]),
        ([4, 2], 0, [[0, 1]]),
    ],
)
def test_degenerate_inputs(counts, n_buckets, expected):
    assert [b.tolist() for b in size_buckets(counts, n_buckets)] == expected


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("n_buckets", [1, 2, 3, 4])
def test_fewest_cells_matches_exhaustive_search(seed, n_buckets):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 11))
    # Lognormal sizes with ties, like areas of a real census.
    counts = np.round(rng.lognormal(4.0, 1.5, n)).astype(int) // 5 * 5 + 1
    buckets = size_buckets(counts, n_buckets)

    assert len(buckets) <= n_buckets
    assert sorted(np.concatenate(buckets).tolist()) == list(range(n))
    assert cells(counts, buckets) == brute_force_cells(counts.tolist(), n_buckets)
    maxima = [counts[b].max() for b in buckets]
    assert maxima == sorted(maxima, reverse=True)
    for lower, upper in zip(buckets[1:], buckets):
        assert counts[lower].max() <= counts[upper].min()
