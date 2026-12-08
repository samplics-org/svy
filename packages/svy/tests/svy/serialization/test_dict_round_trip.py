"""to_dict gives the JSON to_json writes, as a dict: from_dict reads it back as from_json does."""

import datetime as dt
import json
import math

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.serialize import from_dict, from_json, to_design, to_dict, to_json, to_polars


DAYS = [dt.date(2020, 1, 1), dt.date(2020, 1, 2)]


@pytest.fixture(scope="module")
def sample() -> svy.Sample:
    rng = np.random.default_rng(11)
    n = 60
    df = pl.DataFrame(
        {
            "y": rng.normal(10.0, 2.0, n),
            "x": rng.normal(0.0, 1.0, n),
            "w": rng.uniform(1.0, 2.0, n),
            "s": np.repeat([1, 2, 3], n // 3),
            "p": np.repeat(np.arange(n // 4), 4),
            "d": [DAYS[i % 2] for i in range(n)],
        }
    )
    return svy.Sample(df, svy.Design(stratum="s", psu="p", wgt="w"))


CASES = {
    "mean_by_date": lambda s: s.estimation.mean("y", by="d"),
    "prop_of_date": lambda s: s.estimation.prop("d"),
    "list_by_date": lambda s: s.estimation.mean(["y", "x"], by="d"),
    "table_date": lambda s: s.categorical.tabulate("d"),
    "ttest_by_date": lambda s: s.categorical.ttest("y", mean_h0=10, by="d"),
    # A PSU per stratum-domain pair leaves NaN intervals.
    "mean_by_psu": lambda s: s.estimation.mean("y", by="p"),
}


@pytest.mark.parametrize("build", CASES.values(), ids=CASES.keys())
def test_dict_reads_back_as_the_live_table(sample, build):
    result = build(sample)
    assert_frame_equal(to_polars(from_dict(to_dict(result))), result.to_polars())


@pytest.mark.parametrize("build", CASES.values(), ids=CASES.keys())
def test_dict_is_the_json(sample, build):
    result = build(sample)
    assert to_dict(result) == json.loads(to_json(result))


def test_dict_is_strict_json_with_nan(sample):
    result = sample.estimation.mean("y", by="p")
    assert any(math.isnan(p.lci) for p in result.estimates)
    d = to_dict(result)
    json.dumps(d, allow_nan=False)
    assert d["nonfinite"]


def test_dict_keeps_date_levels(sample):
    data = from_dict(to_dict(sample.estimation.mean("y", by="d")))
    assert [p.by_level for p in data.estimates] == [[DAYS[0]], [DAYS[1]]]


def test_dict_and_json_read_back_alike(sample):
    result = sample.estimation.mean("y", by="d")
    assert from_dict(to_dict(result)) == from_json(to_json(result))


def test_design_with_date_strata_reads_back_from_dict():
    design = svy.Design(
        stratum="d",
        psu="p",
        wgt="w",
        singleton=svy.Singleton("collapse", using={DAYS[0]: DAYS[1]}),
    )
    back = to_design(from_dict(to_dict(design)))
    assert back == design
    assert back.singleton.using == ((DAYS[0], DAYS[1]),)
