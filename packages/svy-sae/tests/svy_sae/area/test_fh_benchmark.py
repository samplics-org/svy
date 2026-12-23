"""Benchmarked Fay-Herriot estimates. Reference: tests/svy_sae/data/benchmark_reference.R."""

import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy.optimize import minimize_scalar

from svy.errors import ModelWarning, UsageError
from svy_sae import ArcsinTransform, AreaLevel, Benchmark, LogTransform


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")
BOOT = dict(mse="bootstrap", n_reps=20, rng=1)


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "eusilcA_benchmark_reference.csv").sort("Domain")


@pytest.fixture(scope="module")
def targets():
    return pl.read_csv(DATA_DIR / "eusilcA_benchmark_targets.csv")


@pytest.fixture(scope="module")
def sizes(pop):
    return pop.select("Domain", "ratio_n").with_columns(group=pl.col("Domain").str.slice(0, 1))


def _bm(method, targets, sizes, **kw):
    return Benchmark(
        method=method, targets=targets, sizes=sizes, area="Domain", size="ratio_n", **kw
    )


def _fit(smp, pop, bm=None, **kw):
    return AreaLevel(smp).fh(pop_data=pop, benchmark=bm, **MODEL, **(BOOT | kw))


def _preds(res):
    return res.to_polars("predictions").sort("area")


def _group_means(preds, sizes):
    d = preds.join(sizes, left_on="area", right_on="Domain")
    return d.group_by("group").agg(
        ((pl.col("pred") * pl.col("ratio_n")).sum() / pl.col("ratio_n").sum()).alias("mean")
    )


@pytest.mark.parametrize("method", ["ratio", "raking"])
@pytest.mark.parametrize("scope", ["national", "grouped"])
def test_matches_reference(smp, pop, reference, targets, sizes, method, scope):
    if scope == "national":
        bm = _bm(method, reference["national_target"][0], sizes)
    else:
        bm = _bm(method, targets, sizes, group="group")
    got = _preds(_fit(smp, pop, bm))
    # emdi's REML fit and ours agree to ~2e-6 here; benchmarking adds no error.
    np.testing.assert_allclose(got["pred"], reference[f"{scope}_{method}"], rtol=1e-5)


@pytest.mark.parametrize("method", ["ratio", "raking"])
def test_each_group_meets_its_target(smp, pop, targets, sizes, method):
    got = _preds(_fit(smp, pop, _bm(method, targets, sizes, group="group")))
    met = _group_means(got, sizes).join(targets, on="group")
    np.testing.assert_allclose(met["mean"], met["target"], rtol=1e-12)


@pytest.mark.parametrize("method", ["ratio", "raking"])
def test_a_met_target_changes_nothing(smp, pop, sizes, method):
    plain = _preds(_fit(smp, pop))
    current = _group_means(plain, sizes).rename({"mean": "target"})
    got = _preds(_fit(smp, pop, _bm(method, current, sizes, group="group")))
    np.testing.assert_allclose(got["pred"], plain["pred"], rtol=1e-12)


def test_size_scale_does_not_matter(smp, pop, targets, sizes):
    base = _preds(_fit(smp, pop, _bm("ratio", targets, sizes, group="group")))
    scaled = sizes.with_columns(pl.col("ratio_n") * 1e6)
    got = _preds(_fit(smp, pop, _bm("ratio", targets, scaled, group="group")))
    np.testing.assert_allclose(got["pred"], base["pred"], rtol=1e-12)


def test_report(smp, pop, targets, sizes):
    res = _fit(smp, pop, _bm("ratio", targets, sizes, group="group"))
    rep = res.benchmark
    before = _group_means(_preds(_fit(smp, pop)), sizes)
    got = pl.DataFrame({"group": rep.groups, "before": rep.before, "target": rep.targets})
    joined = got.join(before, on="group").join(targets, on="group", suffix="_ref")
    assert rep.method == "ratio" and len(rep.groups) == targets.height
    np.testing.assert_allclose(joined["before"], joined["mean"], rtol=1e-12)
    np.testing.assert_allclose(joined["target"], joined["target_ref"], rtol=1e-15)
    assert "Benchmarked (ratio) to 22 group targets" in str(res)
    assert res.model_type == "Fay-Herriot, benchmarked (ratio) (MSE: Bootstrap)"


def test_no_report_without_a_benchmark(smp, pop):
    assert _fit(smp, pop).benchmark is None


def test_bootstrap_mse_is_for_the_benchmarked_estimator(smp, pop, reference, sizes):
    s = smp.sort("Domain")
    d = s.join(pop, on="Domain").sort("Domain")
    X = np.column_stack([np.ones(d.height), d["cash"].to_numpy(), d["self_empl"].to_numpy()])
    D = d["Var_Mean"].to_numpy()
    w = d["ratio_n"].to_numpy() / d["ratio_n"].sum()
    target = reference["national_target"][0]  # 5% above the fitted mean

    res = _fit(s, pop, _bm("ratio", target, sizes), n_reps=2000, rng=4)
    beta = np.array([fe.est for fe in res.fixed_effects])
    s2 = res.component("area").est

    def reml(y):
        def nll(t):
            Vi = 1 / (np.exp(t) + D)
            A = (X.T * Vi) @ X
            r = y - X @ np.linalg.solve(A, (X.T * Vi) @ y)
            return 0.5 * (-np.log(Vi).sum() + np.linalg.slogdet(A)[1] + (r * r * Vi).sum())

        v = np.exp(minimize_scalar(nll, bounds=(0, 25), method="bounded").x)
        Vi = 1 / (v + D)
        A = (X.T * Vi) @ X
        return np.linalg.solve(A, (X.T * Vi) @ y), v

    # Independent Monte Carlo of the benchmarked estimator at the fitted parameters.
    rng = np.random.default_rng(11)
    sq = np.zeros(d.height)
    for _ in range(2000):
        theta = X @ beta + rng.normal(0, np.sqrt(s2), d.height)
        y = theta + rng.normal(0, np.sqrt(D))
        b, v = reml(y)
        g = v / (v + D)
        eblup = g * y + (1 - g) * (X @ b)
        sq += (eblup * target / np.sum(w * eblup) - theta) ** 2
    ratio = _preds(res)["mse"].to_numpy() / (sq / 2000)
    # Two runs of 2000 differ by ~4% per area; the mean over 94 areas has sd ~0.6%.
    # Without benchmarking in the replicates the ratio is ~0.6 here.
    assert abs(ratio.mean() - 1) < 0.05


@pytest.mark.slow
def test_direct_targets_of_single_areas_give_the_direct_mse(smp, pop):
    # One area per group, targeting its own direct estimate: the benchmarked estimate is
    # that direct estimate, so its MSE is the sampling variance D.
    s = smp.sort("Domain")
    sizes = s.select("Domain", group="Domain", one=pl.lit(1.0))
    targets = s.select(group="Domain", target="Mean")
    bm = Benchmark(
        method="ratio",
        targets=targets,
        sizes=sizes,
        area="Domain",
        size="one",
        group="group",
        direct_weight="one",
    )
    got = _preds(_fit(s, pop, bm, n_reps=2000, rng=5))
    np.testing.assert_allclose(got["pred"], s["Mean"], rtol=1e-12)
    ratio = got["mse"].to_numpy() / s["Var_Mean"].to_numpy()
    # Each MSE averages 2000 squared normal errors: relative sd sqrt(2/2000) = 3.2%.
    # With the targets held fixed instead, ratio.mean() is far from 1.
    assert abs(ratio.mean() - 1) < 0.02
    assert np.abs(ratio - 1).max() < 6 * np.sqrt(2 / 2000)


@pytest.mark.slow
def test_direct_targets_match_an_independent_monte_carlo(smp, pop, sizes):
    s = smp.sort("Domain")
    d = s.join(pop, on="Domain").sort("Domain")
    X = np.column_stack([np.ones(d.height), d["cash"].to_numpy(), d["self_empl"].to_numpy()])
    D = d["Var_Mean"].to_numpy()
    w = d["ratio_n"].to_numpy() / d["ratio_n"].sum()
    target = float(w @ d["Mean"].to_numpy())  # the size-weighted direct mean

    bm = _bm("ratio", target, sizes, direct_weight="ratio_n")
    res = _fit(s, pop, bm, n_reps=2000, rng=4)
    beta = np.array([fe.est for fe in res.fixed_effects])
    s2 = res.component("area").est

    def reml(y):
        def nll(t):
            Vi = 1 / (np.exp(t) + D)
            A = (X.T * Vi) @ X
            r = y - X @ np.linalg.solve(A, (X.T * Vi) @ y)
            return 0.5 * (-np.log(Vi).sum() + np.linalg.slogdet(A)[1] + (r * r * Vi).sum())

        v = np.exp(minimize_scalar(nll, bounds=(0, 25), method="bounded").x)
        Vi = 1 / (v + D)
        A = (X.T * Vi) @ X
        return np.linalg.solve(A, (X.T * Vi) @ y), v

    # Independent Monte Carlo: each replicate's target is its own size-weighted direct mean.
    rng = np.random.default_rng(11)
    sq = np.zeros(d.height)
    for _ in range(2000):
        theta = X @ beta + rng.normal(0, np.sqrt(s2), d.height)
        y = theta + rng.normal(0, np.sqrt(D))
        b, v = reml(y)
        g = v / (v + D)
        eblup = g * y + (1 - g) * (X @ b)
        sq += (eblup * (w @ y) / np.sum(w * eblup) - theta) ** 2
    ratio = _preds(res)["mse"].to_numpy() / (sq / 2000)
    # As in the fixed-target test: two runs of 2000 differ by ~4% per area.
    assert abs(ratio.mean() - 1) < 0.05


def test_direct_weights_do_not_change_the_estimates(smp, pop, targets, sizes):
    fixed = _fit(smp, pop, _bm("ratio", targets, sizes, group="group"))
    direct = _fit(smp, pop, _bm("ratio", targets, sizes, group="group", direct_weight="ratio_n"))
    np.testing.assert_allclose(_preds(direct)["pred"], _preds(fixed)["pred"], rtol=1e-12)


def test_transformed_estimates_are_benchmarked_on_the_original_scale(pop, sizes):
    rate = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    target = 0.95 * (rate["MTMED"] * pop.sort("Domain")["ratio_n"]).sum()
    res = AreaLevel(rate).fh(
        y="MTMED",
        x=["age_ben", "self_empl"],
        area="Domain",
        variance="Var_MTMED",
        pop_data=pop,
        transformation=ArcsinTransform(eff_size="n"),
        benchmark=_bm("ratio", target, sizes),
        **BOOT,
    )
    got = _preds(res).join(sizes, left_on="area", right_on="Domain")
    mean = (got["pred"] * got["ratio_n"]).sum() / got["ratio_n"].sum()
    np.testing.assert_allclose(mean, target, rtol=1e-12)


@pytest.mark.parametrize("method", ["ratio", "raking"])
def test_crude_log_estimates_meet_the_targets(smp, pop, targets, sizes, method):
    bm = _bm(method, targets, sizes, group="group")
    preds = _preds(_fit(smp, pop, bm, transformation=LogTransform(backtransform="crude")))
    got = _group_means(preds, sizes).join(targets, on="group")
    np.testing.assert_allclose(got["mean"], got["target"], rtol=1e-12)
    assert (preds["mse"] > 0).all()


def test_raking_proportions_below_zero_warns(pop, sizes):
    rate = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    with pytest.warns(ModelWarning, match="left \\[0, 1\\] after benchmarking"):
        AreaLevel(rate).fh(
            y="MTMED",
            x=["age_ben", "self_empl"],
            area="Domain",
            variance="Var_MTMED",
            pop_data=pop,
            transformation=ArcsinTransform(eff_size="n"),
            benchmark=_bm("raking", 0.02, sizes),
            **BOOT,
        )


def test_within_bounds_does_not_warn(pop, sizes):
    rate = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        AreaLevel(rate).fh(
            y="MTMED",
            x=["age_ben", "self_empl"],
            area="Domain",
            variance="Var_MTMED",
            pop_data=pop,
            transformation=ArcsinTransform(eff_size="n"),
            benchmark=_bm("ratio", 0.2, sizes),
            **BOOT,
        )


def test_out_of_sample_areas_count_toward_the_target(smp, pop, targets, sizes):
    res = _fit(
        smp.filter(~pl.col("Domain").is_in(["Baden", "Bludenz"])),
        pop,
        _bm("ratio", targets, sizes, group="group"),
    )
    got = _preds(res)
    assert not got.filter(pl.col("area") == "Baden")["in_sample"][0]
    met = _group_means(got, sizes).join(targets, on="group")
    np.testing.assert_allclose(met["mean"], met["target"], rtol=1e-12)


# --- Guards ---------------------------------------------------------------------------


def test_analytical_mse_raises(smp, pop, targets, sizes):
    with pytest.raises(UsageError, match="No analytical MSE for benchmarked") as e:
        _fit(smp, pop, _bm("ratio", targets, sizes, group="group"), mse="analytical")
    assert (e.value.param, e.value.got, e.value.expected) == ("mse", "analytical", "bootstrap")


def test_direct_weight_column_must_exist(targets, sizes):
    with pytest.raises(UsageError, match="Missing columns"):
        _bm("ratio", targets, sizes, group="group", direct_weight="survey_weight")


@pytest.mark.parametrize(
    "value, message",
    [(-1.0, "Invalid direct weights"), (0.0, "Groups without direct weight")],
)
def test_invalid_direct_weights_raise(smp, pop, targets, sizes, value, message):
    first = sizes["group"].sort()[0]
    bad = sizes.with_columns(a=pl.when(pl.col("group") == first).then(value).otherwise(1.0))
    with pytest.raises(UsageError, match=message):
        _fit(smp, pop, _bm("ratio", targets, bad, group="group", direct_weight="a"))


def test_unknown_method_raises(targets, sizes):
    with pytest.raises(ValueError, match="'ratio', 'raking'"):
        _bm("mse", targets, sizes, group="group")


def test_frame_targets_need_a_group(targets, sizes):
    with pytest.raises(UsageError, match="needs group="):
        _bm("ratio", targets, sizes)


def test_a_number_takes_no_group(sizes):
    with pytest.raises(UsageError, match="takes no group"):
        _bm("ratio", 1.0, sizes, group="group")


def test_missing_columns_raise(targets, sizes):
    with pytest.raises(UsageError, match="sizes has no column \\['N'\\]"):
        Benchmark(method="ratio", targets=1.0, sizes=sizes, area="Domain", size="N")
    with pytest.raises(UsageError, match="targets has no column \\['value'\\]"):
        _bm("ratio", targets, sizes, group="group", target="value")


def test_duplicate_groups_in_targets_raise(smp, pop, targets, sizes):
    dup = pl.concat([targets, targets.head(1)])
    with pytest.raises(UsageError, match="one row per group"):
        _fit(smp, pop, _bm("ratio", dup, sizes, group="group"))


def test_group_without_target_raises(smp, pop, targets, sizes):
    with pytest.raises(UsageError, match="Groups \\['A'\\] have areas but no target"):
        _fit(smp, pop, _bm("ratio", targets.filter(pl.col("group") != "A"), sizes, group="group"))


def test_duplicate_areas_in_sizes_raise(smp, pop, targets, sizes):
    with pytest.raises(UsageError, match="one row per area"):
        _fit(smp, pop, _bm("ratio", targets, pl.concat([sizes, sizes.head(1)]), group="group"))


def test_non_positive_size_raises(smp, pop, targets, sizes):
    bad = sizes.with_columns(
        ratio_n=pl.when(pl.col("Domain") == "Baden").then(0.0).otherwise(pl.col("ratio_n"))
    )
    with pytest.raises(UsageError, match="\\['Baden'\\].*not positive"):
        _fit(smp, pop, _bm("ratio", targets, bad, group="group"))


def test_predicted_area_missing_from_sizes_raises(smp, pop, targets, sizes):
    with pytest.raises(UsageError, match="\\['Baden'\\] have estimates but no size"):
        _fit(
            smp,
            pop,
            _bm("ratio", targets, sizes.filter(pl.col("Domain") != "Baden"), group="group"),
        )


def test_area_without_estimate_raises(smp, pop, targets, sizes):
    extra = pl.concat(
        [sizes, pl.DataFrame({"Domain": ["Atlantis"], "ratio_n": [0.01], "group": ["A"]})]
    )
    with pytest.raises(UsageError, match="\\['Atlantis'\\] are in sizes but were not predicted"):
        _fit(smp, pop, _bm("ratio", targets, extra, group="group"))


def test_key_type_mismatch_raises(smp, pop, targets, sizes):
    codes = {d: i for i, d in enumerate(sizes["Domain"].sort().to_list())}
    coded = sizes.with_columns(pl.col("Domain").replace_strict(codes))
    with pytest.raises(UsageError, match="Area key types differ"):
        _fit(smp, pop, _bm("ratio", targets, coded, group="group"))
