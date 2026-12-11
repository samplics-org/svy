# src/svy/serialize/tables.py
"""
The table of a serialized result: the frame its live result's ``to_polars()``
returns, built by the same code from the payload's fields.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import polars as pl

from svy.categorical.ranktest import ranktest_frame
from svy.categorical.table import table_frame
from svy.categorical.ttest import ttest_frame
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
from svy.glm.margins import margins_frame, stack_margin_frames
from svy.glm.multinomial import multinomial_frame
from svy.glm.ordinal import ordinal_frame
from svy.glm.parallel import parallel_frame
from svy.glm.prediction import glm_pred_frame
from svy.serialize.structs import (
    ChiSquareData,
    ContrastData,
    DescribeResultData,
    EstimateData,
    GLMFitData,
    GLMMarginsData,
    GLMPredData,
    MultinomialFitData,
    OrdinalFitData,
    ParallelTestData,
    PowerData,
    RankTestData,
    ResultData,
    ResultListData,
    SampleSizeData,
    TableData,
    TTestData,
)
from svy.size._frames import frame, sample_size_frame
from svy.size.power import _COLUMNS as POWER_COLUMNS
from svy.ui.options import print_option


def _indexed(df: pl.DataFrame, row_index: str | None) -> pl.DataFrame:
    return df.with_row_index(row_index) if row_index else df


def _labels(
    d: EstimateData | TableData | TTestData | RankTestData,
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


def _result_list(
    d: ResultListData, *, row_index: str | None = None, **options: Any
) -> pl.DataFrame:
    """The members' frames stacked as the live list stacks them; ``row_index`` counts through them."""
    frames, offset = [], 0
    for m in d.members:
        f = to_polars(m, row_index=row_index, **options)
        if row_index and not f.is_empty():
            f = f.with_columns(pl.col(row_index) + offset)
        frames.append(f)
        offset += f.height
    if not frames:
        return pl.DataFrame()
    stack = _STACKS.get(type(d.members[0]))
    df = stack(frames) if stack else pl.concat(frames, how="diagonal_relaxed")
    return df.select(row_index, pl.exclude(row_index)) if row_index and not df.is_empty() else df


def _glm_margins(d: GLMMarginsData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(margins_frame(d), row_index)


def _sample_size(
    d: SampleSizeData,
    *,
    row_index: str | None = None,
    component: Literal["sizes", "allocation"] | None = None,
) -> pl.DataFrame:
    return _indexed(sample_size_frame(d.sizes, d.allocation, component), row_index)


def _power(d: PowerData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(frame(d.rows, list(POWER_COLUMNS)), row_index)


def _use_labels(use_labels: bool | None) -> bool:
    return use_labels if use_labels is not None else print_option("use_labels")


def _ttest(
    d: TTestData,
    *,
    row_index: str | None = None,
    component: Literal["tests", "estimates"] = "tests",
    tidy: bool = True,
    use_labels: bool | None = None,
) -> pl.DataFrame:
    labels = _labels(d) if _use_labels(use_labels) else None
    return _indexed(ttest_frame(d, component, tidy=tidy, labels=labels), row_index)


def _ranktest(
    d: RankTestData,
    *,
    row_index: str | None = None,
    tidy: bool = True,
    use_labels: bool | None = None,
) -> pl.DataFrame:
    labels = _labels(d) if _use_labels(use_labels) else None
    return _indexed(ranktest_frame(d, tidy=tidy, labels=labels), row_index)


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


def _ordinal_fit(
    d: OrdinalFitData,
    *,
    row_index: str | None = None,
    component: Literal["coefs", "cuts", "stats"] = "coefs",
    exponentiate: bool = False,
) -> pl.DataFrame:
    return _indexed(ordinal_frame(d, component=component, exponentiate=exponentiate), row_index)


def _multinomial_fit(
    d: MultinomialFitData,
    *,
    row_index: str | None = None,
    component: Literal["coefs", "stats"] = "coefs",
    exponentiate: bool = False,
) -> pl.DataFrame:
    return _indexed(
        multinomial_frame(d, component=component, exponentiate=exponentiate), row_index
    )


def _parallel_test(d: ParallelTestData, *, row_index: str | None = None) -> pl.DataFrame:
    return _indexed(parallel_frame(d), row_index)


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
    ResultListData: _result_list,
    TTestData: _ttest,
    RankTestData: _ranktest,
    TableData: _table,
    GLMFitData: _glm_fit,
    OrdinalFitData: _ordinal_fit,
    MultinomialFitData: _multinomial_fit,
    ParallelTestData: _parallel_test,
    GLMPredData: _glm_pred,
    ChiSquareData: _chi_square,
    DescribeResultData: _describe,
    ContrastData: _contrast,
    GLMMarginsData: _glm_margins,
    SampleSizeData: _sample_size,
    PowerData: _power,
}

# How a list stacks its members' frames, by member kind; others stack diagonally.
_STACKS: dict[type, Callable[[list[pl.DataFrame]], pl.DataFrame]] = {
    EstimateData: stack_estimate_frames,
    GLMMarginsData: stack_margin_frames,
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
        t-test's ``component="estimates"``, ``tests`` for a t-test's
        ``component="tests"``, a rank test and a parallel-lines test, ``coefs`` for a GLM fit, the prediction arrays
        for a GLM prediction, ``items`` for a describe result, and the frame's rows for
        margins, sizes and power. For a result list it counts through the members' rows in order. Estimate tables are sorted for
        display, so this column is the way back to a payload row.
    **options
        The live ``to_polars()`` options: ``tidy`` (estimate, table,
        t-test, rank test), ``use_labels`` (estimate, result list, table,
        t-test, rank test), ``component`` (t-test, GLM fit) and ``exponentiate``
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
