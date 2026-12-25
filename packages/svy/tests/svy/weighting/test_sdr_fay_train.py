# tests/svy/weighting/test_sdr_fay_train.py
"""
Fay-Train correctness of SDR weight creation (round 8 validation phase).

For a single stratum in systematic order with unit weights, replicate
factors f = 1 + 2^{-3/2}(h_a - h_b) over cyclic Hadamard rows 1..R-1 make
the SDR variance of a total (coefficient 4/R, all R replicates) equal the
successive-difference form exactly:

    v(total) = 1/2 * ( z_1^2 + z_n^2 + sum_k (z_{k+1} - z_k)^2 )

for z_i = w_i * y_i, provided n <= R-1 (no Hadamard row reuse). This is
the algebraic identity from the Hadamard orthogonality relations
(Fay & Train 1995; Ash 2014).
"""

import numpy as np
import polars as pl
import pytest

from svy.core.sample import Design, Sample


@pytest.fixture
def sdr_sample():
    y = [3.0, 7.0, 2.0, 9.0, 4.0]
    df = pl.DataFrame(
        {
            "y": y,
            "w": [1.0] * len(y),
            "sort_order": list(range(len(y))),
        }
    )
    return Sample(df, Design(wgt="w")), np.array(y)


def test_sdr_total_matches_successive_difference_identity(sdr_sample):
    sample, z = sdr_sample
    out = sample.weighting.create_sdr_wgts(n_reps=8, order_by="sort_order")

    est = out.estimation.total(y="y", method="replication")
    v_hat = est.estimates[0].se ** 2

    diffs = np.diff(z)
    v_expected = 0.5 * (z[0] ** 2 + z[-1] ** 2 + np.sum(diffs**2))
    np.testing.assert_allclose(v_hat, v_expected, rtol=1e-10)


def test_sdr_replicate_means_preserve_totals(sdr_sample):
    """Mean replicate weight over all R replicates equals the full-sample
    weight, so the replicate totals average to the full-sample total."""
    sample, z = sdr_sample
    out = sample.weighting.create_sdr_wgts(n_reps=8, order_by="sort_order")
    rep_cols = out.design.rep_wgts.columns
    reps = out.data.select(rep_cols).to_numpy()
    np.testing.assert_allclose(reps.mean(axis=1), np.ones(len(z)), rtol=1e-12)

    rep_totals = (reps * z[:, None]).sum(axis=0)
    np.testing.assert_allclose(rep_totals.mean(), z.sum(), rtol=1e-12)


def test_sdr_factors_in_fay_train_set(sdr_sample):
    sample, _ = sdr_sample
    out = sample.weighting.create_sdr_wgts(n_reps=8, order_by="sort_order")
    reps = out.data.select(out.design.rep_wgts.columns).to_numpy()
    allowed = np.array([1.0, 1.0 + 2**-0.5, 1.0 - 2**-0.5])
    for f in np.unique(np.round(reps, 12)):
        assert np.min(np.abs(allowed - f)) < 1e-10


def test_sdr_unstratified_matches_census_example():
    """ACS Design and Methodology (2009), Table 12.1: five units, a Hadamard matrix of order 4."""
    df = pl.DataFrame({"w": [1.0] * 5})
    out = Sample(df, Design(wgt="w")).weighting.create_sdr_wgts(n_reps=4)
    reps = out.data.select(out.design.rep_wgts.columns).to_numpy()
    expected = [
        [1.0, 0.3, 1.7, 1.0],
        [1.0, 1.7, 1.0, 0.3],
        [1.0, 1.0, 0.3, 1.7],
        [1.0, 0.3, 1.7, 1.0],
        [1.0, 1.7, 1.0, 0.3],
    ]
    np.testing.assert_array_equal(np.round(reps, 1), expected)


# Strata a: 10 | b: 3, 7 | c: 2, 9, 4. Each stratum adds half its squared differences, last back
# to first: a 0, b (16 + 16)/2 = 16, c (49 + 25 + 4)/2 = 39.
STRATIFIED = pl.DataFrame(
    {
        "s": ["a", "b", "b", "c", "c", "c"],
        "y": [10.0, 3.0, 7.0, 2.0, 9.0, 4.0],
        "w": [1.0] * 6,
        "pos": [0, 0, 1, 0, 1, 2],
    }
)


def _sdr(df, n_reps, **kwargs):
    return Sample(df, Design(stratum="s", wgt="w")).weighting.create_sdr_wgts(n_reps, **kwargs)


def _factors(out):
    reps = out.data.select(out.design.rep_wgts.columns).to_numpy()
    return reps / out.data["w"].to_numpy()[:, None]


def test_sdr_stratified_total_adds_the_strata_variances():
    est = _sdr(STRATIFIED, 8).estimation.total("y", method="replication").estimates[0]
    np.testing.assert_allclose(est.se**2, 55.0, rtol=1e-10)


def test_sdr_stratified_mean_is_the_total_over_n():
    est = _sdr(STRATIFIED, 8).estimation.mean("y", method="replication").estimates[0]
    np.testing.assert_allclose(est.se**2, 55.0 / 6**2, rtol=1e-10)


def test_sdr_stratified_total_does_not_depend_on_the_order_of_the_strata():
    relabelled = STRATIFIED.with_columns(pl.col("s").replace({"a": "z", "c": "a"}))
    est = _sdr(relabelled, 8).estimation.total("y", method="replication").estimates[0]
    np.testing.assert_allclose(est.se**2, 55.0, rtol=1e-10)


def test_sdr_stratified_weights_do_not_depend_on_the_row_order():
    # Six units on the three usable rows of n_reps=4: row reuse makes the order of the strata count.
    out = _sdr(STRATIFIED, 4, order_by="pos").data
    shuffled = _sdr(STRATIFIED[[4, 2, 0, 5, 1, 3]], 4, order_by="pos").data
    assert shuffled.sort("s", "pos").equals(out)


@pytest.mark.parametrize(
    "sizes, n_reps",
    [
        pytest.param([2, 3], 8, id="fits"),
        pytest.param([24] * 24, 48, id="rows-reused-across-strata"),
        pytest.param([1, 7, 1, 2], 8, id="single-unit-strata"),
        pytest.param([8, 3], 8, id="one-unit-more-than-rows"),
        pytest.param([48, 95, 47, 200], 48, id="long-strata"),
        pytest.param([2, 3, 4, 5, 10], 4, id="default-n_reps"),
        pytest.param([5] * 12, 28, id="28-replicates"),
        pytest.param([3, 200, 41], 160, id="160-replicates"),
    ],
)
def test_sdr_stratified_variance_of_a_total_is_unbiased(sizes, n_reps):
    """v = z'Qz has mean sigma^2 tr(Q) + mu'Q mu, so with constant stratum means Q must have a
    diagonal of 1 (0 for a unit alone in its stratum) and add up to 0 within every stratum."""
    s = np.repeat(np.arange(len(sizes)), sizes)
    df = pl.DataFrame({"s": s, "w": np.random.default_rng(7).uniform(1, 9, len(sizes))[s]})
    d = _factors(_sdr(df, n_reps)) - 1
    q = 4 / n_reps * d @ d.T

    np.testing.assert_allclose(np.diag(q), np.repeat(np.array(sizes) > 1, sizes), atol=1e-12)
    in_stratum = s[:, None] == np.arange(len(sizes))
    np.testing.assert_allclose(q @ in_stratum, 0.0, atol=1e-10)


@pytest.mark.parametrize("n_reps", [8, 36, 40, 52, 56, 72, 76, 92, 100])
def test_sdr_total_is_exact_when_every_row_is_used(n_reps):
    z = np.random.default_rng(3).normal(50, 5, n_reps - 1)
    df = pl.DataFrame({"s": np.ones(n_reps - 1), "w": np.ones(n_reps - 1), "y": z})
    out = _sdr(df, n_reps)
    np.testing.assert_allclose(_factors(out).mean(axis=1), 1.0)
    for center in ("rep_mean", "estimate"):
        design = out.design.update_rep_weights(variance_center=center)
        est = Sample(out.data, design).estimation.total("y", method="replication").estimates[0]
        np.testing.assert_allclose(est.se**2, 0.5 * np.sum((z - np.roll(z, 1)) ** 2), rtol=1e-10)
