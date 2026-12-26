# tests/svy/weighting/test_sdr_psu_warning.py
"""create_sdr_wgts warns when a PSU holds several rows, which SDR treats as separate units."""

import warnings

import polars as pl
import pytest

from svy import Design, Sample
from svy.errors import Code, WeightingWarning


MATCH = r"\[PSU_IGNORED_IN_REPLICATES\]"

CLUSTERED = pl.DataFrame(
    {
        "id": [1, 2, 3, 4, 5, 6],
        "s": ["a", "a", "a", "a", "b", "b"],
        "c": [1, 1, 2, 2, 1, 1],
        "seg": ["x", "x", "x", "y", "x", "y"],
        "w": [2.0, 2.0, 3.0, 3.0, 1.0, 1.0],
        "y": [1.0, 2.0, 5.0, 6.0, 3.0, 9.0],
    }
)


def _found(out):
    return out.warnings.list(code=Code.PSU_IGNORED_IN_REPLICATES)


@pytest.mark.parametrize(
    "design, kwargs, n_rows, n_psus",
    [
        # Code 1 is in both strata: three PSUs, not two.
        pytest.param({"stratum": "s", "psu": "c"}, {}, 6, 3, id="codes-repeat-across-strata"),
        pytest.param({"psu": "c"}, {}, 6, 2, id="no-stratum"),
        pytest.param({"stratum": "s", "psu": ("c", "seg")}, {}, 6, 5, id="tuple-psu"),
        pytest.param({"stratum": "s"}, {"psu": "c"}, 6, 3, id="psu-argument"),
        pytest.param({"stratum": "c", "psu": "c"}, {}, 6, 2, id="psu-is-the-stratum"),
    ],
)
def test_clustered_rows_warn_with_their_counts(design, kwargs, n_rows, n_psus):
    sample = Sample(CLUSTERED, Design(wgt="w", **design))
    with pytest.warns(WeightingWarning, match=MATCH) as caught:
        out = sample.weighting.create_sdr_wgts(4, **kwargs)
    assert len(caught) == 1
    (rec,) = _found(out)
    assert rec.extra == {"n_rows": n_rows, "n_psus": n_psus}
    assert f"{n_rows} rows fall in {n_psus} PSU(s)" in rec.detail
    assert rec.param == "psu"
    assert rec.where == "Sample.weighting.create_sdr_wgts"
    assert "create_bs_wgts()" in rec.hint
    assert not _found(sample)


@pytest.mark.parametrize(
    "data, design, kwargs",
    [
        pytest.param(CLUSTERED, {"stratum": "s"}, {}, id="no-psu"),
        pytest.param(CLUSTERED, {"stratum": "s", "psu": "id"}, {}, id="one-row-per-psu"),
        pytest.param(CLUSTERED[[0, 2, 4]], {"stratum": "s", "psu": "c"}, {}, id="codes-repeat"),
        pytest.param(CLUSTERED, {"psu": "c"}, {"psu": "id"}, id="psu-argument-wins"),
        pytest.param(CLUSTERED[:1], {"psu": "c"}, {}, id="single-row"),
    ],
)
def test_one_row_per_psu_does_not_warn(data, design, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = Sample(data, Design(wgt="w", **design)).weighting.create_sdr_wgts(4, **kwargs)
    assert not _found(out)


def test_repeated_waves_of_a_case_warn():
    df = pl.DataFrame({"case": [1, 1, 2, 2], "t": [1, 2, 1, 2], "w": [1.0] * 4})
    with pytest.warns(WeightingWarning, match=MATCH):
        out = Sample(df, Design(wgt="w", case_id="case", wave="t")).weighting.create_sdr_wgts(4)
    (rec,) = _found(out)
    assert rec.extra == {"n_rows": 4, "n_psus": 2}


@pytest.mark.parametrize("psu", [[1, None, None, 2], [None] * 4], ids=["some", "all"])
def test_rows_without_a_psu_are_not_one_psu(psu):
    df = pl.DataFrame({"c": psu, "w": [1.0] * 4}, schema_overrides={"c": pl.Int64})
    assert not _found(Sample(df, Design(wgt="w", psu="c")).weighting.create_sdr_wgts(4))


def test_only_the_rows_kept_by_drop_nulls_count():
    df = pl.DataFrame({"c": [1, 1, 2, 2], "w": [1.0, None, 1.0, 1.0]})
    with pytest.warns(WeightingWarning, match=MATCH):
        out = Sample(df, Design(wgt="w", psu="c")).weighting.create_sdr_wgts(4, drop_nulls=True)
    (rec,) = _found(out)
    assert rec.extra == {"n_rows": 3, "n_psus": 2}


def test_the_psu_does_not_change_the_weights():
    without = Sample(CLUSTERED, Design(wgt="w", stratum="s")).weighting.create_sdr_wgts(4)
    clustered = Sample(CLUSTERED, Design(wgt="w", stratum="s", psu="c"))
    with pytest.warns(WeightingWarning, match=MATCH):
        out = clustered.weighting.create_sdr_wgts(4)
    assert out.data.select(out.rep_columns).equals(without.data.select(without.rep_columns))


def test_inplace_records_the_warning_on_the_sample():
    sample = Sample(CLUSTERED, Design(wgt="w", stratum="s", psu="c"))
    with pytest.warns(WeightingWarning, match=MATCH):
        sample.weighting.create_sdr_wgts(4, inplace=True)
    assert len(_found(sample)) == 1
