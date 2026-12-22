# src/svy/core/compare.py
"""Reports of ``Sample.compare()``."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Sequence

import msgspec
import polars as pl

from svy.core.check import _fmt, _key, _Report
from svy.metadata import CategoryScheme


__all__ = [
    "ColumnsCompare",
    "DataCompare",
    "DesignCompare",
    "DesignCounts",
    "DesignDiff",
    "MetaCompare",
    "MetaDiff",
    "RowsCompare",
    "SampleCompare",
    "ValuesCompare",
    "VarCompare",
]

Component = Literal["design", "meta", "data"]
COMPONENTS: tuple[str, ...] = ("design", "meta", "data")

OVERVIEW_SCHEMA = pl.Schema(
    {
        "component": pl.String,
        "var": pl.String,
        "field": pl.String,
        "kind": pl.String,
        "base": pl.String,
        "other": pl.String,
        "n": pl.UInt32,
    }
)
_DESIGN_SCHEMA = pl.Schema({"field": pl.String, "base": pl.String, "other": pl.String})
_META_SCHEMA = pl.Schema(
    {
        "var": pl.String,
        "field": pl.String,
        "kind": pl.String,
        "code": pl.String,
        "base": pl.String,
        "other": pl.String,
    }
)
_DATA_SCHEMA = pl.Schema(
    {
        "var": pl.String,
        "in_base": pl.Boolean,
        "in_other": pl.Boolean,
        "dtype_base": pl.String,
        "dtype_other": pl.String,
        "n_compared": pl.UInt32,
        "n_diff": pl.UInt32,
        "n_null_mismatch": pl.UInt32,
        "max_abs_diff": pl.Float64,
        "max_rel_diff": pl.Float64,
        "abs_tol": pl.Float64,
        "rel_tol": pl.Float64,
    }
)


def _text(x: Any) -> str | None:
    """A compared value as the text a report shows."""
    if x is None or isinstance(x, str) and not isinstance(x, Enum):
        return x
    if isinstance(x, Enum):
        return str(x.value)
    if isinstance(x, dict):
        return ", ".join(f"{k}={v}" for k, v in x.items())
    if isinstance(x, tuple):
        return ", ".join(str(_text(v)) for v in x)
    if isinstance(x, CategoryScheme):
        title = "" if x.title is None else f" ({x.title})"
        return f"{x.concept}{title}: {_text(x.labels)}"
    return str(x)


def _sides(base: Any, other: Any) -> str:
    return f"base: {_text(base) or '—'} | other: {_text(other) or '—'}"


def _short(x: Any, limit: int) -> Any:
    return _some(x, limit) if isinstance(x, tuple) else x


def _some(items: Sequence[Any], limit: int) -> str:
    shown = ", ".join(map(str, items[:limit]))
    more = len(items) - limit
    if more <= 0:
        return shown
    return f"{shown}, and {more:,} more" if shown else f"{more:,}"


class DesignDiff(msgspec.Struct, frozen=True, kw_only=True):
    """A design setting or part that differs."""

    field: str
    base: Any
    other: Any


class DesignCounts(msgspec.Struct, frozen=True, kw_only=True):
    """One sample's structure; None for what its design does not declare.

    ``wgt_sum`` and ``wgt_deff`` (Kish) are over the positive weights, as in
    ``Sample.check()``.
    """

    n_strata: int | None = None
    n_psus: int | None = None
    n_singletons: int | None = None
    wgt_sum: float | None = None
    wgt_deff: float | None = None


class DesignCompare(_Report, frozen=True, kw_only=True):
    """The designs, setting by setting and part by part.

    ``base`` and ``other`` count each sample's strata, PSUs and weights. They
    follow from the data and do not enter ``equal``.
    """

    differs: list[DesignDiff]
    base: DesignCounts
    other: DesignCounts

    @property
    def equal(self) -> bool:
        return not self.differs

    def _counts(self) -> list[tuple[str, Any, Any]]:
        return [
            (f, getattr(self.base, f), getattr(self.other, f))
            for f in DesignCounts.__struct_fields__
        ]

    def to_polars(self) -> pl.DataFrame:
        """The settings that differ, then the counts of both samples."""
        rows = [(d.field, _text(d.base), _text(d.other)) for d in self.differs]
        rows += [(f, _text(b), _text(o)) for f, b, o in self._counts()]
        return pl.DataFrame(rows, schema=_DESIGN_SCHEMA, orient="row")

    def _overview(self) -> list[tuple]:
        return [
            ("design", None, d.field, "changed", _text(d.base), _text(d.other), None)
            for d in self.differs
        ]

    def _title(self) -> str:
        return "Design"

    def _rows(self) -> list[tuple[str, str]]:
        rows = [(d.field, _sides(d.base, d.other)) for d in self.differs]
        rows += [
            (f, _fmt(b) if b == o else _sides(_fmt(b), _fmt(o)))
            for f, b, o in self._counts()
            if (b, o) != (None, None)
        ]
        return rows or [("Settings", "equal")]


class MetaDiff(msgspec.Struct, frozen=True, kw_only=True):
    """A difference in one metadata field of a variable, or in the catalog.

    ``var`` is None for a catalog scheme. For ``value_labels`` there is one
    difference per ``kind`` and ``base``/``other`` map the codes concerned to
    their labels.
    """

    var: str | None
    field: str
    kind: str
    base: Any
    other: Any

    def _codes(self) -> list[Any]:
        return list(self.base or self.other) if self.field == "value_labels" else []


class MetaCompare(_Report, frozen=True, kw_only=True):
    """The metadata of the variables both samples hold, and their catalogs."""

    differs: list[MetaDiff]
    limit: int = 10

    @property
    def equal(self) -> bool:
        return not self.differs

    def to_polars(self) -> pl.DataFrame:
        """One row per difference; value labels one row per code."""
        rows = []
        for d in self.differs:
            head = (d.var, d.field, d.kind)
            if d.field == "value_labels":
                base, other = d.base or {}, d.other or {}
                rows += [(*head, str(c), base.get(c), other.get(c)) for c in d._codes()]
            else:
                rows.append((*head, None, _text(d.base), _text(d.other)))
        return pl.DataFrame(rows, schema=_META_SCHEMA, orient="row")

    def _overview(self) -> list[tuple]:
        return [
            (
                "meta",
                d.var,
                d.field,
                d.kind,
                _text(d.base),
                _text(d.other),
                len(d._codes()) or None,
            )
            for d in self.differs
        ]

    def _title(self) -> str:
        return "Metadata"

    def _rows(self) -> list[tuple[str, str]]:
        rows = [
            (
                f"{d.var}: {d.field}" if d.var else d.field,
                _sides(_short(d.base, self.limit), _short(d.other, self.limit)),
            )
            for d in self.differs[: self.limit]
        ]
        if len(self.differs) > self.limit:
            rows.append(("More", f"{len(self.differs) - self.limit:,} differences"))
        return rows or [("Fields", "equal")]


class ColumnsCompare(_Report, frozen=True, kw_only=True):
    """Which variables each sample holds, and their types as (var, base, other).

    ``order_differs`` says the shared variables come in another order; it does
    not enter ``equal``.
    """

    only_base: list[str]
    only_other: list[str]
    dtype_differs: list[tuple[str, pl.DataType, pl.DataType]]
    order_differs: bool
    limit: int = 10

    @property
    def equal(self) -> bool:
        return not (self.only_base or self.only_other or self.dtype_differs)

    def _title(self) -> str:
        return "Columns"

    def _rows(self) -> list[tuple[str, str]]:
        types = [f"{v} ({b} | {o})" for v, b, o in self.dtype_differs]
        rows = [
            (label, _some(items, self.limit))
            for label, items in (
                ("Only in base", self.only_base),
                ("Only in other", self.only_other),
                ("Types differ (base | other)", types),
            )
            if items
        ]
        if self.order_differs:
            rows.append(("Order", "differs (not counted as a difference)"))
        return rows or [("Variables", "equal")]


class RowsCompare(_Report, frozen=True, kw_only=True):
    """How the rows of the two samples pair up.

    ``key`` is None when rows are paired by position. A row with a null in the
    key pairs with nothing: it is counted in ``n_null_key_base`` or
    ``n_null_key_other``, not among the rows only one sample holds. The
    examples are key values, or row positions without a key.
    """

    key: list[str] | None
    n_base: int
    n_other: int
    n_matched: int
    n_only_base: int
    n_only_other: int
    n_null_key_base: int
    n_null_key_other: int
    examples_only_base: list[Any]
    examples_only_other: list[Any]

    @property
    def equal(self) -> bool:
        return not (
            self.n_only_base or self.n_only_other or self.n_null_key_base or self.n_null_key_other
        )

    def _title(self) -> str:
        return "Rows"

    def _rows(self) -> list[tuple[str, str]]:
        rows = [
            ("Matched on", ", ".join(self.key) if self.key else "position"),
            ("Base", _fmt(self.n_base)),
            ("Other", _fmt(self.n_other)),
            ("Matched", _fmt(self.n_matched)),
        ]
        for label, n, examples in (
            ("Only in base", self.n_only_base, self.examples_only_base),
            ("Only in other", self.n_only_other, self.examples_only_other),
        ):
            if n:
                shown = f" (e.g. {', '.join(map(_key, examples))})" if examples else ""
                rows.append((label, f"{_fmt(n)}{shown}"))
        for label, n in (("base", self.n_null_key_base), ("other", self.n_null_key_other)):
            if n:
                rows.append((f"Null key in {label}", f"{_fmt(n)} (never matched)"))
        return rows


class VarCompare(msgspec.Struct, frozen=True, kw_only=True):
    """One variable's values over the matched rows.

    ``n_null_mismatch`` counts the rows where one side only is null, already in
    ``n_diff``. The largest differences are over every compared row, those
    within tolerance included; ``max_rel_diff`` is relative to the larger
    magnitude, the measure ``rel_tol`` uses. ``representation`` is
    ``("codes", "labels")`` or the reverse when the samples store the same
    variable differently; the values are then compared as labels.
    """

    var: str
    n_compared: int
    n_diff: int
    n_null_mismatch: int
    max_abs_diff: float | None = None
    max_rel_diff: float | None = None
    representation: tuple[str, str] | None = None


class ValuesCompare(_Report, frozen=True, kw_only=True):
    """The values of the variables both samples hold, over the matched rows.

    ``skipped`` lists the variables whose types cannot be compared.
    """

    n_matched: int
    n_rows_any_diff: int
    variables: list[VarCompare]
    skipped: list[str]
    abs_tol: float
    rel_tol: float
    limit: int = 10
    _pairs: Any = None

    @property
    def equal(self) -> bool:
        return not self.skipped and not self._differing()

    def _differing(self) -> list[VarCompare]:
        return [v for v in self.variables if v.n_diff or v.representation]

    def mismatches(self, col: str) -> pl.DataFrame:
        """The rows where ``col`` differs; see ``SampleCompare.mismatches``."""
        return self._pairs.mismatches(col)

    def _title(self) -> str:
        return "Values"

    def _rows(self) -> list[tuple[str, str]]:
        rows = [
            ("Matched rows", _fmt(self.n_matched)),
            ("Rows with a difference", _fmt(self.n_rows_any_diff)),
        ]
        differing = self._differing()
        for v in differing[: self.limit]:
            parts = []
            if v.representation:
                parts.append(f"base holds {v.representation[0]}, other {v.representation[1]}")
            if v.n_diff or not v.representation:
                largest = f", largest {v.max_abs_diff:.6g}" if v.max_abs_diff else ""
                parts.append(f"{_fmt(v.n_diff)} of {_fmt(v.n_compared)} rows{largest}")
            rows.append((v.var, "; ".join(parts)))
        if len(differing) > self.limit:
            rows.append(("More", f"{len(differing) - self.limit:,} variables differ"))
        if self.skipped:
            rows.append(("Not compared (types)", _some(self.skipped, self.limit)))
        return rows


class DataCompare(msgspec.Struct, frozen=True, kw_only=True):
    """The data: its columns, its rows and its values."""

    columns: ColumnsCompare
    rows: RowsCompare
    values: ValuesCompare
    # Every variable of either sample: (var, type in base, type in other).
    _dtypes: list[tuple[str, pl.DataType | None, pl.DataType | None]]

    @property
    def equal(self) -> bool:
        return self.columns.equal and self.rows.equal and self.values.equal

    def to_polars(self) -> pl.DataFrame:
        """One row per variable of either sample."""
        by_var = {v.var: v for v in self.values.variables}
        rows = []
        for var, base, other in self._dtypes:
            v = by_var.get(var)
            numbers = (
                (v.n_compared, v.n_diff, v.n_null_mismatch, v.max_abs_diff, v.max_rel_diff)
                if v
                else (None,) * 5
            )
            types = (None if base is None else str(base), None if other is None else str(other))
            settings = (self.values.abs_tol, self.values.rel_tol)
            rows.append((var, base is not None, other is not None, *types, *numbers, *settings))
        return pl.DataFrame(rows, schema=_DATA_SCHEMA, orient="row")

    def _overview(self) -> list[tuple]:
        by_var = {v.var: v for v in self.values.variables}
        skipped = set(self.values.skipped)
        out: list[tuple] = []
        for var, base, other in self._dtypes:
            if base is None or other is None:
                kind = "only_other" if base is None else "only_base"
                out.append(("data", var, None, kind, None, None, None))
                continue
            if base != other:
                out.append(("data", var, None, "dtype", str(base), str(other), None))
            if var in skipped:
                out.append(("data", var, None, "not_compared", None, None, None))
                continue
            v = by_var[var]
            if v.representation:
                out.append(("data", var, None, "codes_vs_labels", *v.representation, v.n_compared))
            if v.n_diff:
                out.append(("data", var, None, "values", None, None, v.n_diff))
        for kind, n in (
            ("rows_only_base", self.rows.n_only_base),
            ("rows_only_other", self.rows.n_only_other),
            ("null_key_base", self.rows.n_null_key_base),
            ("null_key_other", self.rows.n_null_key_other),
        ):
            if n:
                out.append(("data", None, "rows", kind, None, None, n))
        return out

    def _sections(self) -> list[_Report]:
        return [self.columns, self.rows, self.values]

    def __rich_console__(self, console, options):
        for section in self._sections():
            yield from section.__rich_console__(console, options)

    def __plain_str__(self) -> str:
        return "\n\n".join(s.__plain_str__() for s in self._sections())

    __str__ = _Report.__str__
    __repr__ = _Report.__repr__


class SampleCompare(msgspec.Struct, frozen=True, kw_only=True):
    """What differs between two samples: design, metadata and data.

    ``base`` is the sample ``compare()`` was called on and ``other`` its
    argument. ``cols`` lists the variables the comparison was limited to, None
    for all; ``equal`` covers what was compared.
    """

    design: DesignCompare
    meta: MetaCompare
    data: DataCompare
    cols: list[str] | None = None

    @property
    def equal(self) -> bool:
        """Whether the design, the metadata and the data all match."""
        return self.design.equal and self.meta.equal and self.data.equal

    def to_polars(self, component: Component | None = None) -> pl.DataFrame:
        """Every difference, one row each; empty when the samples are equal.

        ``base`` and ``other`` are text here, ``n`` how many rows or codes the
        difference concerns. ``component`` gives one part in detail instead:
        ``"design"`` its settings and both samples' counts, ``"meta"`` one row
        per field or code, ``"data"`` one row per variable.
        """
        if component is None:
            rows = [
                *self.design._overview(),
                *self.meta._overview(),
                *self.data._overview(),
            ]
            return pl.DataFrame(rows, schema=OVERVIEW_SCHEMA, orient="row")
        if component not in COMPONENTS:
            from svy.errors import DataError

            raise DataError.invalid_choice(
                where="SampleCompare.to_polars",
                param="component",
                got=component,
                allowed=COMPONENTS,
            )
        return getattr(self, component).to_polars()

    def mismatches(self, col: str) -> pl.DataFrame:
        """The matched rows where ``col`` differs, in the base's order.

        The key columns (``row``, the position, without a key), then ``base``
        and ``other`` in the variable's own types and, for numbers,
        ``diff = other - base``. A variable held as codes on one side and
        labels on the other also gets ``translated``, the codes' labels.
        """
        return self.data.values.mismatches(col)

    def _headline(self) -> str:
        verdict = "Samples are equal" if self.equal else "Samples differ"
        return verdict if self.cols is None else f"{verdict} (compared: {', '.join(self.cols)})"

    def _sections(self) -> list[_Report]:
        parts: list[Any] = [self.design, self.meta, *self.data._sections()]
        return [s for s in parts if not s.equal]

    def __rich_console__(self, console, options):
        from rich.text import Text

        yield Text(self._headline(), style="bold")
        for section in self._sections():
            yield from section.__rich_console__(console, options)

    def __plain_str__(self) -> str:
        return "\n\n".join([self._headline(), *(s.__plain_str__() for s in self._sections())])

    __str__ = _Report.__str__
    __repr__ = _Report.__repr__
