import numpy as np
import polars as pl
import pytest

import svy


@pytest.fixture
def sample():
    rng = np.random.default_rng(1)
    n = 400
    df = pl.DataFrame(
        {
            "str": rng.integers(1, 5, n),
            "psu": np.arange(n) // 10,
            "w": rng.uniform(1, 3, n),
            "area": rng.integers(1, 3, n).astype(float),
            "reg": rng.integers(1, 3, n),
            "sex": rng.integers(1, 3, n),
            "y": rng.uniform(0, 1, n),
        }
    )
    s = svy.Sample(df, svy.Design(stratum="str", psu="psu", wgt="w"))
    s.meta.set_value_labels({"area": {1: "URBANA", 2: "RURAL"}})
    return s


def test_labelled_group_prints_its_labels(sample):
    out = sample.categorical.ttest("y", group="area").__plain_str__()
    assert "Groups: area = [RURAL - URBANA]" in out
    assert "\n  URBANA " in out and "\n  RURAL " in out


def test_rich_print_uses_labels(sample):
    out = str(sample.categorical.ttest("y", group="area"))
    assert "RURAL - URBANA" in out


def test_result_keeps_the_codes(sample):
    t = sample.categorical.ttest("y", group="area")
    assert t.groups.levels == (1.0, 2.0)
    assert {e.group_level for e in t.estimates} == {1.0, 2.0}


def test_unlabelled_group_unchanged(sample):
    t = sample.categorical.ttest("y", group="reg")
    assert t.groups.labels is None
    assert "Groups: reg = [2 - 1]" in t.__plain_str__()


def test_to_polars_carries_a_label_column(sample):
    t = sample.categorical.ttest("y", group="area")
    tidy = t.to_polars("estimates")
    assert tidy["area"].to_list() == [1.0, 2.0]
    assert tidy["area_label"].to_list() == ["URBANA", "RURAL"]
    raw = t.to_polars("estimates", tidy=False)
    assert raw["group_level_label"].to_list() == ["URBANA", "RURAL"]


def test_no_label_column_without_labels(sample):
    t = sample.categorical.ttest("y", group="area")
    assert "area_label" not in t.to_polars("estimates", use_labels=False).columns


def test_unlabelled_code_falls_back_to_the_code(sample):
    sample.meta.set_value_labels({"area": {1: "URBANA"}})
    t = sample.categorical.ttest("y", group="area")
    assert t.groups.labels == ("URBANA", "2.0")


def test_by_result_header_and_frames_use_labels(sample):
    r = sample.categorical.ttest("y", group="area", by="reg")
    out = r.__plain_str__()
    assert "Groups: area = [RURAL - URBANA]" in out
    assert out.count("\n  RURAL ") == 2
    assert set(r.to_polars("estimates")["area_label"].to_list()) == {"URBANA", "RURAL"}


def test_saved_result_still_round_trips(sample):
    t = sample.categorical.ttest("y", group="area")
    back = svy.serialize.from_json(svy.serialize.to_json(t))
    assert back.groups.levels == [1.0, 2.0]


def test_by_headers_use_labels(sample):
    sample.meta.set_value_labels({"reg": {1: "Norte", 2: "Sul"}})
    out = sample.categorical.ttest("y", group="area", by="reg").__plain_str__()
    assert "── reg = Norte " in out and "── reg = Sul " in out


def test_multi_by_headers_use_each_variables_labels(sample):
    sample.meta.set_value_labels({"reg": {1: "Norte", 2: "Sul"}})
    sample.meta.set_value_labels({"sex": {1: "M", 2: "F"}})
    out = sample.categorical.ttest("y", group="area", by=["reg", "sex"]).__plain_str__()
    assert "── reg = Sul, sex = F " in out


def test_header_names_the_levels_in_the_order_diff_subtracts(sample):
    t = sample.categorical.ttest("y", group="area")
    df = sample.data
    means = {
        a: (d["w"] * d["y"]).sum() / d["w"].sum()
        for a, d in ((a, df.filter(pl.col("area") == a)) for a in (1.0, 2.0))
    }
    assert t.tests[0].diff == pytest.approx(means[2.0] - means[1.0], rel=1e-12)
    assert "Groups: area = [RURAL - URBANA]" in t.__plain_str__()
