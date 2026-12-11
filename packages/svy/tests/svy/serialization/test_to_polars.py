# tests/svy/serialization/test_to_polars.py
"""
svy.serialize.to_polars: the table of a payload equals the live result's
``to_polars()``, after a JSON round trip, and ``row_index`` maps every table
row to exactly one payload row.
"""

from __future__ import annotations

import datetime as dt
import json
import warnings

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.errors import EstimationError, ExperimentalWarning, SerializationError
from svy.serialize import from_json, serialize, to_json, to_polars


@pytest.fixture(scope="module")
def sample() -> svy.Sample:
    rng = np.random.default_rng(2026)
    n = 240
    stratum = np.repeat(["s1", "s2", "s3", "s4"], n // 4)
    psu = np.repeat(np.arange(n // 6), 6)
    region = rng.choice(["North", "South", "East", "West"], n)
    df = pl.DataFrame(
        {
            "stratum": stratum,
            "psu": psu,
            "w": rng.uniform(1, 5, n),
            "region": region,
            "zone": rng.integers(1, 4, n),
            "sex": rng.choice(["f", "m"], n),
            "y": rng.normal(50, 10, n),
            "z": rng.normal(0, 1, n),
            "d": rng.integers(0, 2, n),
        }
    )
    return svy.Sample(df, svy.Design(stratum="stratum", psu="psu", wgt="w"))


@pytest.fixture(scope="module")
def labelled(sample) -> svy.Sample:
    s = svy.Sample(sample.data, sample.design)
    s.meta.set_var_labels({"zone": "Zone of residence"})
    s.meta.set_value_labels({"zone": {1: "Urban", 2: "Rural", 3: "Peri-urban"}})
    s.meta.set_value_labels({"sex": {"f": "Female", "m": "Male"}})
    return s


def _ordinal(s: svy.Sample):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return s.glm.ordinal("zone", x=["z", svy.Cat("sex")])


def _parallel_test(s: svy.Sample):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return _ordinal(s).parallel_test()


def _multinomial(s: svy.Sample):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return s.glm.multinomial("zone", x=["z", svy.Cat("sex")])


# Each case: (id, result builder, to_polars options)
CASES = [
    ("mean", lambda s: s.estimation.mean("y"), {}),
    ("mean_by", lambda s: s.estimation.mean("y", by="region"), {}),
    ("mean_by2", lambda s: s.estimation.mean("y", by=["region", "sex"]), {}),
    ("mean_by2_raw", lambda s: s.estimation.mean("y", by=["region", "sex"]), {"tidy": False}),
    ("mean_where", lambda s: s.estimation.mean("y", by="sex", where={"region": "North"}), {}),
    ("prop", lambda s: s.estimation.prop("zone"), {}),
    ("mean_deff", lambda s: s.estimation.mean("y", by="zone", deff="wr"), {}),
    ("total_by_int", lambda s: s.estimation.total("y", by="zone"), {}),
    ("prop_by", lambda s: s.estimation.prop("sex", by="region"), {}),
    ("median_by", lambda s: s.estimation.median("y", by="region"), {}),
    ("quantiles", lambda s: s.estimation.quantile("y", p=(0.25, 0.75), by="sex"), {}),
    ("mean_list", lambda s: s.estimation.mean(["y", "z"], by="sex"), {}),
    ("prop_list", lambda s: s.estimation.prop(["sex", "region"]), {}),
    ("ratio_by", lambda s: s.estimation.ratio("y", "w", by="sex"), {}),
    ("ratios_x", lambda s: s.estimation.ratio("y", ["w", "psu"]), {}),
    ("ttest_one", lambda s: s.categorical.ttest("y", mean_h0=50), {}),
    (
        "ttest_one_est",
        lambda s: s.categorical.ttest("y", mean_h0=50),
        {"component": "estimates"},
    ),
    ("ttest_two", lambda s: s.categorical.ttest("y", group="sex"), {}),
    (
        "ttest_two_est",
        lambda s: s.categorical.ttest("y", group="sex"),
        {"component": "estimates"},
    ),
    (
        "ttest_two_est_raw",
        lambda s: s.categorical.ttest("y", group="sex"),
        {"component": "estimates", "tidy": False},
    ),
    (
        "ttest_two_where",
        lambda s: s.categorical.ttest("y", group="sex", where={"region": "North"}),
        {},
    ),
    ("ttest_two_by", lambda s: s.categorical.ttest("y", group="sex", by="zone"), {}),
    ("ttest_one_by_all", lambda s: s.categorical.ttest("y", mean_h0=50, by="region"), {}),
    (
        "ttest_one_by_all_est",
        lambda s: s.categorical.ttest("y", mean_h0=50, by="region"),
        {"component": "estimates"},
    ),
    ("ttest_two_by_all", lambda s: s.categorical.ttest("y", group="sex", by="zone"), {}),
    (
        "ttest_two_by_all_est",
        lambda s: s.categorical.ttest("y", group="sex", by="zone"),
        {"component": "estimates"},
    ),
    ("rank_two", lambda s: s.categorical.ranktest("y", group="sex"), {}),
    ("rank_k_by", lambda s: s.categorical.ranktest("y", group="region", by="sex"), {}),
    (
        "rank_k_by_raw",
        lambda s: s.categorical.ranktest("y", group="region", by="sex"),
        {"tidy": False},
    ),
    ("margins", lambda s: s.glm.continuous("y", x=["z"]).margins(variables="z"), {}),
    (
        "margins_list",
        lambda s: s.glm.continuous("y", x=["z", svy.Cat("region")]).margins(
            variables=["z", "region"]
        ),
        {},
    ),
    (
        "sample_size",
        lambda s: svy.size.SampleSize().estimate_prop(p={"a": 0.3, "b": 0.5}, moe=0.05),
        {},
    ),
    (
        "allocation",
        lambda s: (
            svy.size.SampleSize()
            .estimate_prop(p=0.3, moe=0.05)
            .allocate(pop_size={"a": 100, "b": 300}, method="neyman", sigma={"a": 1, "b": 2})
        ),
        {},
    ),
    ("power", lambda s: svy.size.Power().compare_means(mu1=1, mu2=1.5, sigma1=1, n=100), {}),
    ("table_one", lambda s: s.categorical.tabulate("region"), {}),
    ("table_two", lambda s: s.categorical.tabulate("region", "sex"), {}),
    ("table_two_raw", lambda s: s.categorical.tabulate("region", "sex"), {"tidy": False}),
    (
        "table_two_where",
        lambda s: s.categorical.tabulate("region", "sex", where={"zone": [1, 2]}),
        {},
    ),
    ("chi_square", lambda s: s.categorical.tabulate("region", "sex").stats.chisq, {}),
    ("describe", lambda s: s.describe(["y", "region", "zone", "d"]), {}),
    (
        "contrast",
        lambda s: s.estimation.mean("y", by="region").contrast(
            {
                "n_s": svy.estd("North") - svy.estd("South"),
                "ratio": svy.estd("East") / svy.estd("West"),
            }
        ),
        {},
    ),
    ("glm", lambda s: s.glm.continuous("y", x=["z", svy.Cat("region")]), {}),
    (
        "glm_logit_exp",
        lambda s: s.glm.binary("d", x=["z"]),
        {"exponentiate": True},
    ),
    (
        "glm_pred",
        lambda s: s.glm.continuous("y", x=["z"]).predict(pl.DataFrame({"z": [-1.0, 0.0, 1.0]})),
        {},
    ),
    ("ordinal", _ordinal, {"exponentiate": True}),
    ("ordinal_cuts", _ordinal, {"component": "cuts"}),
    ("ordinal_stats", _ordinal, {"component": "stats"}),
    (
        "ordinal_pred",
        lambda s: _ordinal(s).predict(pl.DataFrame({"z": [-1.0, 1.0], "sex": ["f", "m"]})),
        {},
    ),
    ("ordinal_margins", lambda s: _ordinal(s).margins(at={"sex": None}, outcome=[1, 3]), {}),
    ("ordinal_ame", lambda s: _ordinal(s).margins(variables=["z", "sex"]), {}),
    ("parallel_test", _parallel_test, {}),
    ("multinomial", _multinomial, {"exponentiate": True}),
    ("multinomial_stats", _multinomial, {"component": "stats"}),
    (
        "multinomial_pred",
        lambda s: _multinomial(s).predict(pl.DataFrame({"z": [-1.0, 1.0], "sex": ["f", "m"]})),
        {},
    ),
    (
        "multinomial_margins",
        lambda s: _multinomial(s).margins(at={"sex": None}, outcome=[1, 3]),
        {},
    ),
    ("multinomial_ame", lambda s: _multinomial(s).margins(variables=["z", "sex"]), {}),
]


def _payload(result):
    return from_json(to_json(result))


@pytest.mark.parametrize("build,opts", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_matches_live_table(sample, build, opts):
    result = build(sample)
    assert_frame_equal(to_polars(_payload(result), **opts), result.to_polars(**opts))


def _payload_rows(data, opts) -> list:
    kind = data.kind
    if kind == "result_list":
        return [p for m in data.members for p in _payload_rows(m, opts)]
    if kind == "glm_margins":
        return list(range(len(data.est)))
    if kind == "sample_size":
        return data.sizes if data.allocation is None else data.allocation
    if kind == "power":
        return data.rows
    if kind == "ttest":
        return data.estimates if opts.get("component") == "estimates" else data.tests
    if kind in ("ranktest", "parallel_test"):
        return data.tests
    if kind == "glm_fit":
        return data.coefs
    if kind == "glm_pred":
        return list(range(len(data.est)))
    if kind == "ordinal_fit":
        component = opts.get("component", "coefs")
        return [data.stats] if component == "stats" else getattr(data, component)
    if kind == "multinomial_fit":
        if opts.get("component") == "stats":
            return [data.stats]
        return [c for eq in data.coefs for c in eq.coefs]
    if kind == "chi_square":
        return [data]
    if kind == "describe":
        return data.items
    return data.estimates


@pytest.mark.parametrize("build,opts", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_row_index_maps_each_row_to_one_payload_row(sample, build, opts):
    data = _payload(build(sample))
    plain = to_polars(data, **opts)
    indexed = to_polars(data, row_index="i", **opts)

    assert indexed.columns[0] == "i"
    assert indexed["i"].dtype == pl.UInt32
    assert_frame_equal(indexed.drop("i"), plain)
    rows = _payload_rows(data, opts)
    assert sorted(indexed["i"].to_list()) == list(range(len(rows)))


def test_row_index_follows_the_display_sort(sample):
    """Estimate tables are sorted for display; the index points at the payload row."""
    data = _payload(sample.estimation.mean("y", by=["region", "sex"]))
    table = to_polars(data, row_index="row")
    for rec in table.iter_rows(named=True):
        p = data.estimates[rec["row"]]
        assert [str(v) for v in p.by_level] == [rec["region"], rec["sex"]]
        assert p.est == rec["est"]


def test_estimate_list_row_index_counts_through_members(sample):
    data = _payload(sample.estimation.mean(["y", "z"], by="sex"))
    table = to_polars(data, row_index="row")
    flat = [p for m in data.members for p in m.estimates]
    assert [flat[i].est for i in table["row"]] == table["est"].to_list()


def test_nan_interval_survives(sample):
    """A domain with one PSU has a NaN interval; the table still round-trips."""
    result = sample.estimation.mean("y", by="psu")
    table = to_polars(_payload(result))
    assert table["lci"].is_nan().any()
    assert_frame_equal(table, result.to_polars())


def test_every_serializable_kind_has_a_table(sample):
    from svy.serialize.serializers import _SERIALIZERS
    from svy.serialize.tables import _TABLES

    covered = {type(serialize(c[1](sample))) for c in CASES}
    assert covered == set(_TABLES)
    assert len(_TABLES) == len(_SERIALIZERS)


def test_stacked_list_names_each_member(sample):
    """Each row names its variable, and its denominator for a ratio."""
    means = sample.estimation.mean(["y", "z"], by="sex").to_polars()
    assert means.columns[0] == "y_var" and set(means["y_var"]) == {"y", "z"}
    ratios = sample.estimation.ratio("y", ["w", "psu"]).to_polars()
    assert ratios.columns[:2] == ["y_var", "x_var"] and set(ratios["x_var"]) == {"w", "psu"}
    assert set(sample.estimation.quantile("y", p=(0.25, 0.75)).to_polars()["y_var"]) == {"y"}


def test_empty_estimate():
    from svy.enums import PopParam
    from svy.estimation import Estimate

    assert to_polars(serialize(Estimate(PopParam.MEAN))).is_empty()


def test_unknown_payload_raises():
    with pytest.raises(SerializationError) as exc:
        to_polars("not a payload")  # type: ignore[arg-type]
    assert exc.value.code == "PAYLOAD_NO_TABLE"
    assert "EstimateData" in (exc.value.expected or [])


LABELLED_CASES = [
    ("mean_by", lambda s: s.estimation.mean("y", by=["zone", "sex"]), {}),
    ("mean_by_raw", lambda s: s.estimation.mean("y", by=["zone", "sex"]), {"tidy": False}),
    ("mean_by_off", lambda s: s.estimation.mean("y", by="zone"), {"use_labels": False}),
    ("prop", lambda s: s.estimation.prop("zone", by="sex"), {}),
    ("prop_no_by", lambda s: s.estimation.prop("zone"), {}),
    ("unlabelled_by", lambda s: s.estimation.mean("y", by="region"), {}),
    ("mean_list", lambda s: s.estimation.mean(["y", "z"], by="zone"), {}),
    ("table_one", lambda s: s.categorical.tabulate("zone"), {}),
    ("table_two", lambda s: s.categorical.tabulate("zone", "sex"), {}),
    ("table_two_off", lambda s: s.categorical.tabulate("zone", "sex"), {"use_labels": False}),
    ("table_two_raw", lambda s: s.categorical.tabulate("zone", "sex"), {"tidy": False}),
    ("ttest_two_by", lambda s: s.categorical.ttest("y", group="sex", by="zone"), {}),
    (
        "ttest_one_by_raw",
        lambda s: s.categorical.ttest("y", mean_h0=50, by="zone"),
        {"tidy": False},
    ),
    (
        "ttest_two_by_est",
        lambda s: s.categorical.ttest("y", group="sex", by="zone"),
        {"component": "estimates"},
    ),
    (
        "ttest_two_by_off",
        lambda s: s.categorical.ttest("y", group="sex", by="zone"),
        {"component": "estimates", "use_labels": False},
    ),
    ("ttest_two_by2", lambda s: s.categorical.ttest("y", group="d", by=["zone", "sex"]), {}),
]


@pytest.mark.parametrize(
    "build,opts", [c[1:] for c in LABELLED_CASES], ids=[c[0] for c in LABELLED_CASES]
)
def test_labels_match_live_table(labelled, build, opts):
    result = build(labelled)
    assert_frame_equal(to_polars(_payload(result), **opts), result.to_polars(**opts))


def test_label_columns_follow_codes(labelled):
    table = labelled.estimation.mean("y", by=["zone", "sex"]).to_polars()
    assert table.columns[1:5] == ["zone", "zone_label", "sex", "sex_label"]
    pairs = dict(zip(table["zone"], table["zone_label"]))
    assert pairs == {1: "Urban", 2: "Rural", 3: "Peri-urban"}
    assert table["zone"].to_list() == sorted(table["zone"].to_list())


def test_no_label_column_without_value_labels(labelled):
    table = labelled.estimation.mean("y", by="region").to_polars()
    assert "region_label" not in table.columns


def test_labels_off_gives_codes_only(labelled):
    table = labelled.estimation.mean("y", by="zone").to_polars(use_labels=False)
    assert table.columns[1] == "zone" and "zone_label" not in table.columns


def test_raw_rows_carry_label_lists(labelled):
    table = labelled.estimation.mean("y", by=["zone", "sex"]).to_polars(tidy=False)
    assert table.schema["by_level"] == pl.Struct({"zone": pl.Int64, "sex": pl.String})
    by_label = table["by_label"].to_list()
    assert {v["sex"] for v in by_label} == {"Female", "Male"}
    assert {v["zone"] for v in by_label} == {"Urban", "Rural", "Peri-urban"}


def test_printing_still_shows_labels_in_place(labelled):
    printable = labelled.estimation.mean("y", by="zone")._to_polars_printable()
    assert printable.columns[0] == "Zone of residence"
    assert set(printable[printable.columns[0]]) == {"Urban", "Rural", "Peri-urban"}


def test_payload_stores_only_present_levels(labelled):
    data = serialize(labelled.estimation.mean("y", by="zone", where={"zone": [1, 2]}))
    (zone,) = [v for v in data.labels if v.var == "zone"]
    assert zone.var_label == "Zone of residence"
    assert {lv.label for lv in zone.values} == {"Urban", "Rural"}


def test_label_column_clash_raises(sample):

    s = svy.Sample(sample.data.with_columns(zone_label=pl.col("sex")), sample.design)
    s.meta.set_value_labels({"zone": {1: "Urban", 2: "Rural", 3: "Peri-urban"}})
    with pytest.raises(EstimationError) as exc:
        s.estimation.mean("y", by=["zone", "zone_label"]).to_polars()
    assert exc.value.code == "LABEL_COLUMN_CLASH"


def test_nan_deff_survives(sample):
    """A requested deff that is NaN comes back NaN; an unrequested one stays absent."""
    s = svy.Sample(
        sample.data.with_columns(c=(pl.col("stratum") > "s2").cast(pl.Float64)), sample.design
    )
    result = s.estimation.mean("c", by="stratum", deff="wr")
    assert any(np.isnan(p.deff) for p in result.estimates)
    data = _payload(result)
    assert all(p.deff is not None for p in data.estimates)
    assert_frame_equal(to_polars(data), result.to_polars())
    assert all(p.deff is None for p in _payload(s.estimation.mean("c", by="stratum")).estimates)


@pytest.mark.parametrize(
    "values",
    [
        [dt.date(2020, 1, 1), dt.date(2021, 6, 30)],
        [dt.datetime(2020, 1, 1, 8), dt.datetime(2020, 1, 1, 17, 30)],
        [
            dt.datetime(2020, 1, 1, 8, tzinfo=dt.timezone.utc),
            dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc),
        ],
        [dt.time(8, 0), dt.time(17, 30, 15)],
    ],
    ids=["date", "datetime", "datetime_tz", "time"],
)
def test_temporal_levels_round_trip(sample, values):
    n = sample.data.height
    s = svy.Sample(
        sample.data.with_columns(t=pl.Series([values[i % 2] for i in range(n)])), sample.design
    )
    result = s.estimation.mean("y", by="t")
    js = to_json(result)
    assert set(json.loads(js)["temporal"].values()) == {type(values[0]).__name__}
    data = from_json(js)
    assert [p.by_level for p in data.estimates] == [list(p.by_level) for p in result.estimates]
    assert_frame_equal(to_polars(data), result.to_polars())


def test_temporal_level_in_labels_and_prop(sample):
    days = [dt.date(2020, 1, 1), dt.date(2020, 1, 2)]
    s = svy.Sample(
        sample.data.with_columns(t=pl.Series([days[i % 2] for i in range(sample.data.height)])),
        sample.design,
    )
    s.meta.set_value_labels({"t": {days[0]: "New year", days[1]: "Day after"}})
    result = s.estimation.prop("t")
    data = from_json(to_json(result))
    assert {p.y_level for p in data.estimates} == set(days)
    assert {lv.code for v in data.labels for lv in v.values} == set(days)
    assert_frame_equal(to_polars(data), result.to_polars())


def test_duration_level_round_trip():
    """Durations cannot be a by variable yet; the payload still carries one exactly."""
    from svy.enums import PopParam
    from svy.estimation import Estimate, ParamEst

    est = Estimate(PopParam.MEAN, alpha=0.05)
    est.variance, est.n_strata, est.n_psus = "Taylor", 1, 2
    span = dt.timedelta(hours=36, microseconds=5)
    est.estimates = [
        ParamEst(y="y", est=1.0, se=0.1, cv=0.1, lci=0.8, uci=1.2, by=("d",), by_level=(span,))
    ]
    js = to_json(est)
    assert json.loads(js)["temporal"] == {"/estimates/0/by_level/0": "duration"}
    assert from_json(js).estimates[0].by_level == [span]
