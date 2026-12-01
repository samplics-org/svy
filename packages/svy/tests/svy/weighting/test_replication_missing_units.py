# tests/svy/weighting/test_replication_missing_units.py
"""Replicate weights from a frame with a missing stratum, PSU or weight.

Without drop_nulls these raise MISSING_VALUES; with it, the result must equal
building from the frame with those rows filtered out beforehand.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from svy import Design, Sample
from svy.errors import DataError, WeightingError


BUILDERS = {
    "brr": lambda s, **kw: s.weighting.create_brr_wgts(rstate=3, **kw),
    "jk2": lambda s, **kw: s.weighting.create_jk_wgts(paired=True, rstate=3, **kw),
    "jk1": lambda s, **kw: s.weighting.create_jk_wgts(**kw),
    "bootstrap": lambda s, **kw: s.weighting.create_bs_wgts(n_reps=6, rstate=3, **kw),
}


def _frame() -> pl.DataFrame:
    """2 strata x 4 PSUs x 3 rows: BRR and JK2 must pair, so pairing sees the nulls."""
    rows = []
    for h in ("A", "B"):
        for p in range(1, 5):
            for i in range(3):
                rows.append(
                    {
                        "reg": h,
                        "urb": "U" if p <= 2 else "R",
                        "stratum": h,
                        "psu": f"{h}{p}",
                        "w": 1.0 + p + i,
                        "y": float(10 * p + i),
                    }
                )
    return pl.DataFrame(rows)


def _null_first_row(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col(col)).alias(col)
    )


def _reps(s: Sample) -> np.ndarray:
    return s.data.select(s.design.rep_wgts.columns).to_numpy()


@pytest.mark.parametrize("method", list(BUILDERS))
@pytest.mark.parametrize("col", ["stratum", "psu"])
def test_missing_unit_raises_naming_the_column(method, col):
    s = Sample(_null_first_row(_frame(), col), Design(stratum="stratum", psu="psu", wgt="w"))

    with pytest.raises(DataError) as exc:
        BUILDERS[method](s)

    assert exc.value.code == "MISSING_VALUES"
    assert exc.value.got == [f"{col} (NULL)"]
    assert "drop_nulls=True" in exc.value.hint


@pytest.mark.parametrize("method", list(BUILDERS))
@pytest.mark.parametrize("col", ["stratum", "psu", "w"])
def test_drop_nulls_equals_building_on_the_filtered_frame(method, col):
    df = _null_first_row(_frame(), col)
    design = Design(stratum="stratum", psu="psu", wgt="w")

    out = BUILDERS[method](Sample(df, design), drop_nulls=True)
    ref = BUILDERS[method](Sample(df.filter(pl.col(col).is_not_null()), design))

    assert out.data.height == df.height - 1
    assert out.design.rep_wgts.n_reps == ref.design.rep_wgts.n_reps
    assert out.design.rep_wgts.df == ref.design.rep_wgts.df
    np.testing.assert_array_equal(_reps(out), _reps(ref))


@pytest.mark.parametrize("method", list(BUILDERS))
def test_missing_in_one_column_of_a_tuple_stratum(method):
    df = _null_first_row(_frame(), "urb")
    design = Design(stratum=("reg", "urb"), psu="psu", wgt="w")

    with pytest.raises(DataError) as exc:
        BUILDERS[method](Sample(df, design))
    assert exc.value.got == ["urb (NULL)"]

    out = BUILDERS[method](Sample(df, design), drop_nulls=True)
    ref = BUILDERS[method](Sample(df.filter(pl.col("urb").is_not_null()), design))
    np.testing.assert_array_equal(_reps(out), _reps(ref))


def test_only_the_units_built_from_are_checked():
    df = _null_first_row(_frame(), "psu").with_columns(ea=pl.col("y").cast(pl.Int64) // 10)
    s = Sample(df, Design(stratum="stratum", psu="psu", wgt="w"))

    out = s.weighting.create_jk_wgts(psu="ea")

    assert out.data.height == df.height
    assert out.design.rep_wgts.psu == "ea"


def test_poisson_bootstrap_ignores_missing_units():
    df = _null_first_row(_null_first_row(_frame(), "stratum"), "psu")
    s = Sample(df, Design(stratum="stratum", psu="psu", wgt="w"))

    out = s.weighting.create_bs_wgts(n_reps=6, kind="poisson", rstate=3)

    assert out.data.height == df.height


def test_misspelled_unit_column_is_reported_as_missing():
    s = Sample(_frame(), Design(stratum="stratum", psu="psu", wgt="w"))

    with pytest.raises(WeightingError) as exc:
        s.weighting.create_jk_wgts(psu="nope")
    assert exc.value.code == "MISSING_COLUMNS"
