# tests/svy/imputation/test_detach.py
"""``sample.imputation.detach()`` removes imputation records without deleting user columns."""

import sys

import polars as pl
import pytest

import svy

from svy.core.constants import SVY_OWN_PREFIX
from svy.errors import DataError, DataWarning, ExperimentalWarning


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")


@pytest.fixture
def base_sample():
    data = pl.DataFrame(
        {
            "region": ["N", "N", "N", "N", "S", "S", "S", "S"],
            "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            "income": [10.0, 20.0, None, 40.0, 50.0, None, 70.0, 80.0],
            "spend": [5.0, None, 15.0, 20.0, 25.0, 30.0, None, 40.0],
            "pv1": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            "pv2": [102.0, 108.0, 122.0, 128.0, 142.0, 148.0, 162.0, 168.0],
        }
    )
    return svy.Sample(data, svy.Design())


def test_detach_declared_removes_record_and_keeps_columns(base_sample):
    declared = base_sample.imputation.declare("score", y_imputed="pv{}", method="pv")
    detached = declared.imputation.detach("score")

    assert detached.imputation.records == ()
    assert len(declared.imputation.records) == 1
    assert {"pv1", "pv2"} <= set(detached.data.columns)


def test_detach_imputed_restores_complete_case_and_cleans_draw_column(base_sample):
    imp = base_sample.imputation.impute("income", method="hotdeck", cells="region", rng=1)
    draw_col = imp.imputation.records[0].draw
    assert draw_col is not None and draw_col.startswith(SVY_OWN_PREFIX)
    assert draw_col in imp._data.columns

    detached = imp.imputation.detach("income")
    assert detached.imputation.records == ()
    assert {"income", "income_imp", "income_flag"} <= set(detached.data.columns)
    assert draw_col not in detached._data.columns

    # Analyzing "income" now sees the raw incomplete column (nulls require drop_nulls=True).
    with pytest.raises(DataError) as err:
        detached.estimation.mean("income")
    assert err.value.code == "MISSING_VALUES"

    expected = base_sample.estimation.mean("income", drop_nulls=True).to_polars()
    got = detached.estimation.mean("income", drop_nulls=True).to_polars()
    assert got.equals(expected)


def test_detach_multiple_and_detach_all(base_sample):
    s = (
        base_sample.imputation.declare("score", y_imputed="pv{}")
        .imputation.impute("income", method="mean", cells="region")
        .imputation.impute("spend", method="mean", cells="region")
    )

    partial = s.imputation.detach(["score", "spend"])
    assert [r.y for r in partial.imputation.records] == ["income"]
    assert {"pv1", "pv2", "spend_imp", "spend_flag"} <= set(partial.data.columns)

    cleared = s.imputation.detach()
    assert cleared.imputation.records == ()
    assert not any(c.startswith(f"{SVY_OWN_PREFIX}draw_") for c in cleared._data.columns)
    assert {"income_imp", "spend_imp", "pv1", "pv2"} <= set(cleared.data.columns)

    # Detaching everything from a sample with no imputed variables is a clean no-op.
    noop = base_sample.imputation.detach()
    assert noop.imputation.records == ()
    assert noop.data.equals(base_sample.data)


def test_detach_inplace(base_sample):
    s = base_sample.imputation.impute("income", method="mean")
    ret = s.imputation.detach("income", inplace=True)
    assert ret is s
    assert s.imputation.records == ()
    assert "income_imp" in s.data.columns


def test_detach_forgets_dependents_with_warning(base_sample):
    # Single-imputation chain: spend imputed from income.
    chained = base_sample.imputation.impute(
        "income", method="mean", cells="region"
    ).imputation.impute("spend", method="regression", x="income")
    with pytest.warns(DataWarning, match="spend") as caught:
        detached = chained.imputation.detach("income")
    codes = [w.message.code for w in caught if not isinstance(w.message, ExperimentalWarning)]
    assert codes == ["IMPUTATION_FORGOTTEN"]
    assert detached.imputation.records == ()
    assert {"income_imp", "spend_imp"} <= set(detached.data.columns)
    assert not any(c.startswith(f"{SVY_OWN_PREFIX}draw_") for c in detached._data.columns)

    # MI chain: spend imputed from income with 3 imputations.
    chained_mi = base_sample.imputation.impute(
        "income", method="hotdeck", cells="region", n_imputations=3, rng=1
    ).imputation.impute("spend", method="regression", x="income", n_imputations=3, rng=2)
    with pytest.warns(DataWarning, match="spend"):
        detached_mi = chained_mi.imputation.detach("income")
    assert detached_mi.imputation.records == ()


def test_detach_errors(base_sample):
    with pytest.raises(DataError, match="no imputed variables") as err:
        base_sample.imputation.detach("income")
    assert err.value.code == "INVALID_CHOICE"
    assert err.value.where == "Sample.imputation.detach"

    s = base_sample.imputation.declare("score", y_imputed="pv{}")
    with pytest.raises(DataError, match="score") as err:
        s.imputation.detach("missing_var")
    assert err.value.code == "INVALID_CHOICE"
    assert err.value.where == "Sample.imputation.detach"

    for bad in (123, "", ["score", 5], b"score"):
        with pytest.raises(DataError) as err:
            s.imputation.detach(bad)  # type: ignore[arg-type]
        assert err.value.code == "INVALID_TYPE"
        assert err.value.where == "Sample.imputation.detach"


def test_detach_is_experimental(base_sample, monkeypatch):
    s = base_sample.imputation.declare("score", y_imputed="pv{}")
    monkeypatch.setattr(sys.modules["svy.utils.experimental"], "_WARNED", set())
    with pytest.warns(ExperimentalWarning, match=r"detach\(\) is experimental"):
        s.imputation.detach("score")
