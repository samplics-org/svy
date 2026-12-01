# src/svy/serialize/tables.py
"""
The table of a serialized result: the frame its live result's ``to_polars()``
returns, built by the same code from the payload's fields.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import polars as pl

from svy.categorical.table import table_frame
from svy.categorical.ttest import ttest_one_group_frame, ttest_two_groups_frame, with_by_labels
from svy.core.containers import _chisq_frame
from svy.core.describe import _describe_frame, _flatten_by
from svy.errors._serialization import SerializationError
from svy.estimation.contrast import contrast_frame
from svy.estimation.estimate import (
    VarLabels,
    estimate_frame,
    stack_estimate_frames,
)
from svy.glm.glm import glm_frame
from svy.glm.prediction import glm_pred_frame
from svy.serialize.structs import (
    ChiSquareData,
    ContrastData,
    DescribeResultData,
    EstimateData,
    EstimateListData,
    GLMFitData,
    GLMPredData,
    ResultData,
    TableData,
    TTestOneGroupByData,
    TTestOneGroupData,
    TTestTwoGroupsByData,
    TTestTwoGroupsData,
)
from svy.ui.options import print_option


def _indexed(df: pl.DataFrame, row_index: str | None) -> pl.DataFrame:
    return df.with_row_index(row_index) if row_index else df


def _labels(
    d: EstimateData | TableData | TTestOneGroupByData | TTestTwoGroupsByData,
) -> dict[str, VarLabels]:
    return {
        v.var: VarLabels(v.var_label, {lv.code: lv.label for lv in v.values})
        for v in d.labels or []
    }


def _estimate(
    d: EstimateData,
    *,
    row_index: str | None = None,
    tidy: bool = True,
    use_labels: bool | None = None,
) -> pl.DataFrame:
    resolve = use_labels if use_labels is not None else print_option("use_labels")
    return estimate_frame(
        d.estimates,
        param=d.param,
        as_factor=d.as_factor,
        tidy=tidy,
        labels=_labels(d) if resolve else None,
        row_index=row_index,
        orders=d.level_orders,
        settings={"param": d.param, "variance": d.variance, "alpha": d.alpha},
    )


def _estimate_list(
    d: EstimateListData, *, row_index: str | None = None, use_labels: bool | None = None
) -> pl.DataFrame:
    members, offset = [], 0
    for m in d.estimates:
        f = _estimate(m, row_index=row_index, use_labels=use_labels)
        if row_index and not f.is_empty():
            f = f.with_columns(pl.col(row_index) + offset)
        members.append(f)
        offset += len(m.estimates)
    df = stack_estimate_frames(members)
    return df.select(row_index, pl.exclude(row_index)) if row_index and not df.is_empty() else df


def _ttest_one_group(
    d: TTestOneGroupData,
    *,
    row_index: str | None = None,
    component: Literal["test", "estimates"] = "test",
    tidy: bool = True,
) -> pl.DataFrame:
    return _indexed(ttest_one_group_frame(d, component, tidy=tidy), row_index)


def _ttest_two_groups(
    d: TTestTwoGroupsData,
    *,
    row_index: str | None = None,
    component: Literal["test", "estimates"] = "test",
    tidy: bool = True,
    use_labels: bool = True,
) -> pl.DataFrame:
    frame = ttest_two_groups_frame(d, component, tidy=tidy, use_labels=use_labels)
    return _indexed(frame, row_index)


def _ttest_by(
    d: TTestOneGroupByData | TTestTwoGroupsByData,
    *,
    row_index: str | None = None,
    component: Literal["test", "estimates"] = "test",
    tidy: bool = True,
    use_labels: bool = True,
) -> pl.DataFrame:
    two = isinstance(d, TTestTwoGroupsByData)
    frames, offset = [], 0
    for r in d.results:
        opts: dict[str, Any] = dict(row_index=row_index, component=component, tidy=tidy)
        f = (
            _ttest_two_groups(r, use_labels=use_labels, **opts)
            if two
            else _ttest_one_group(r, **opts)
        )
        if row_index and not f.is_empty():
            f = f.with_columns(pl.col(row_index) + offset)
        frames.append(f)
        offset += len(r.diff if component == "test" else r.estimates)
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal")
    if not use_labels:
        return df
    return with_by_labels(df, d.by, _labels(d), tidy=tidy, where="TTestByResult.to_polars")


def _table(
    d: TableData,
    *,
    row_index: str | None = None,
    tidy: bool = True,
    use_labels: bool | None = None,
) -> pl.DataFrame:
    resolve = use_labels if use_labels is not None else print_option("use_labels")
    return _indexed(table_frame(d, tidy=tidy, labels=_labels(d) if resolve else None), row_index)


def _glm_fit(
    d: GLMFitData,
    *,
    row_index: str | None = None,
    component: Literal["coefs", "stats"] = "coefs",
    exponentiate: bool = False,
) -> pl.DataFrame:
    return _indexed(glm_frame(d, component=component, exponentiate=exponentiate), row_index)


def _glm_pred(d: GLMPredData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(glm_pred_frame(d), row_index)


def _chi_square(d: ChiSquareData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(_chisq_frame(d), row_index)


def _describe(d: DescribeResultData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(_describe_frame([_flatten_by(it) for it in d.items]), row_index)


def _contrast(d: ContrastData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(contrast_frame(d), row_index)


_TABLES: dict[type, Callable[..., pl.DataFrame]] = {
    EstimateData: _estimate,
    EstimateListData: _estimate_list,
    TTestOneGroupData: _ttest_one_group,
    TTestTwoGroupsData: _ttest_two_groups,
    TTestOneGroupByData: _ttest_by,
    TTestTwoGroupsByData: _ttest_by,
    TableData: _table,
    GLMFitData: _glm_fit,
    GLMPredData: _glm_pred,
    ChiSquareData: _chi_square,
    DescribeResultData: _describe,
    ContrastData: _contrast,
}


def to_polars(data: ResultData, *, row_index: str | None = None, **options: Any) -> pl.DataFrame:
    """
    The table of a serialized result, as its live result's ``to_polars()`` returns it.

    Parameters
    ----------
    data
        A payload from ``serialize()`` or ``from_json()``.
    row_index
        Name of a first column (``UInt32``) holding each table row's position
        in the payload's rows: ``estimates`` for an estimate, a table and a
        t-test's ``component="estimates"``, ``diff`` for a t-test's
        ``component="test"`` (counted through the members of a t-test by
        domain), ``coefs`` for a GLM fit, the prediction arrays
        for a GLM prediction, and ``items`` for a describe result. For an estimate list it counts through
        the members' estimates in order. Estimate tables are sorted for
        display, so this column is the way back to a payload row.
    **options
        The live ``to_polars()`` options: ``tidy`` (estimate, table,
        t-tests), ``use_labels`` (estimate, estimate list, table, two-group
        and by-domain t-tests), ``component`` (t-tests, GLM fit) and ``exponentiate``
        (GLM fit). A payload stores the labels of the levels it holds, so its
        ``<var>_label`` columns come back as the live result gives them.

    Raises
    ------
    SerializationError
        If ``data`` is not a result payload (code ``PAYLOAD_NO_TABLE``).
    """
    builder = _TABLES.get(type(data))
    if builder is None:
        raise SerializationError.no_table(
            got_type=type(data).__name__, supported=[c.__name__ for c in _TABLES]
        )
    return builder(data, row_index=row_index, **options)
