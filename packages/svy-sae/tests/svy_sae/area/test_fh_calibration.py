from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import AreaLevel, Benchmark
from svy_sae.results import Diagnostics


DATA_DIR = Path(__file__).parents[1] / "data"
MODEL = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def sizes(pop):
    return pop.select("Domain", "ratio_n").with_columns(group=pl.col("Domain").str.slice(0, 1))


@pytest.fixture(scope="module")
def targets():
    return pl.read_csv(DATA_DIR / "eusilcA_benchmark_targets.csv")


@pytest.fixture(scope="module")
def res(smp, pop):
    return AreaLevel(smp.filter(pl.col("Domain") != "Baden")).fh(pop_data=pop, **MODEL)


def _calibrate(res, targets, sizes, **kw):
    return res.diagnostics.calibration(
        targets=targets, sizes=sizes, area="Domain", size="ratio_n", **kw
    )


def test_aggregates_are_size_weighted_means_of_the_estimates(res, targets, sizes):
    got = _calibrate(res, targets, sizes, group="group").sort("group")
    expected = (
        res.to_polars("predictions")
        .join(sizes, left_on="area", right_on="Domain")
        .group_by("group")
        .agg(((pl.col("pred") * pl.col("ratio_n")).sum() / pl.col("ratio_n").sum()).alias("agg"))
        .join(targets, on="group")
        .sort("group")
    )
    assert got.columns == ["group", "target", "aggregate", "difference"]
    np.testing.assert_allclose(got["aggregate"], expected["agg"], rtol=1e-12)
    np.testing.assert_allclose(got["target"], expected["target"], rtol=1e-15)
    np.testing.assert_allclose(
        got["difference"], expected["agg"] / expected["target"] - 1, rtol=1e-12
    )


def test_a_single_target_compares_all_areas(res, pop, sizes):
    got = _calibrate(res, 20000.0, sizes)
    pred = res.to_polars("predictions").join(sizes, left_on="area", right_on="Domain")
    mean = (pred["pred"] * pred["ratio_n"]).sum() / pred["ratio_n"].sum()
    assert got.height == 1 and got["group"][0] == "all"
    assert got["aggregate"][0] == pytest.approx(mean, rel=1e-12)


def test_out_of_sample_areas_count(res, targets, sizes):
    assert not res.to_polars("predictions").filter(pl.col("area") == "Baden")["in_sample"][0]
    got = _calibrate(res, targets, sizes, group="group")
    assert got.height == targets.height


def test_a_fit_benchmarked_to_the_targets_is_calibrated(smp, pop, targets, sizes):
    bm = Benchmark(
        method="ratio", targets=targets, sizes=sizes, area="Domain", size="ratio_n", group="group"
    )
    bench = AreaLevel(smp).fh(pop_data=pop, benchmark=bm, mse="bootstrap", n_reps=10, **MODEL)
    got = _calibrate(bench, targets, sizes, group="group")
    np.testing.assert_allclose(got["difference"], 0, atol=1e-12)


def test_nothing_is_adjusted(res, targets, sizes):
    before = res.to_polars("predictions")
    _calibrate(res, targets, sizes, group="group")
    assert res.to_polars("predictions").equals(before)


def test_works_from_stored_diagnostics_alone(res, targets, sizes):
    decoded = msgspec.json.decode(msgspec.json.encode(res.diagnostics), type=Diagnostics)
    got = decoded.calibration(
        targets=targets, sizes=sizes, area="Domain", size="ratio_n", group="group"
    )
    assert got.equals(_calibrate(res, targets, sizes, group="group"))


def test_integer_keys_of_another_width(smp, pop):
    codes = {d: i for i, d in enumerate(pop["Domain"].sort().to_list(), start=1)}
    enc = pl.col("Domain").replace_strict(codes)
    fit = AreaLevel(smp.with_columns(enc)).fh(pop_data=pop.with_columns(enc), **MODEL)
    sizes = pop.with_columns(enc.cast(pl.Int32)).select("Domain", "ratio_n")
    got = _calibrate(fit, 20000.0, sizes)
    assert got.height == 1


def test_area_without_a_size_raises(res, targets, sizes):
    with pytest.raises(UsageError, match="have estimates but no size"):
        _calibrate(res, targets, sizes.filter(pl.col("Domain") != "Amstetten"), group="group")


def test_group_without_a_target_raises(res, targets, sizes):
    with pytest.raises(UsageError, match="have areas but no target"):
        _calibrate(res, targets.filter(pl.col("group") != "A"), sizes, group="group")


def test_frame_targets_need_a_group(res, targets, sizes):
    with pytest.raises(UsageError, match="needs group="):
        _calibrate(res, targets, sizes)
