# src/svy/categorical/table.py
from __future__ import annotations

import logging

from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Self,
    Sequence,
)

import msgspec
import polars as pl

from svy.core.containers import ChiSquare, FDist
from svy.core.types import Category, Number
from svy.errors import Code, EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import merge_findings
from svy.estimation.estimate import (
    VarLabels,
    checked_print_width,
    with_label_columns,
    with_settings,
)

# Import central UI helpers (consistent with estimate.py and ttest.py)
from svy.ui.printing import (
    finding_notes,
    level_index_key,
    level_sort_key,
    make_panel,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
)
from svy.utils.formats import _fmt_fixed


if TYPE_CHECKING:
    from svy.errors._findings import SvyWarning
    from svy.metadata import MetadataStore


log = logging.getLogger(__name__)


# =============================================================================
# Public structs: table-level stats & cell estimates
# =============================================================================


class TableStats(msgspec.Struct):
    """Rao-Scott chi-square test statistics for two-way tables.

    chisq : First-order Rao-Scott correction. R: statistic="Chisq".
    f     : Second-order Rao-Scott correction. R: statistic="F".
    """

    chisq: ChiSquare
    f: FDist | None


_CELL_FIELDS = ("rowvar", "colvar", "est", "se", "cv", "lci", "uci", "n")


def _level_text(value: object) -> str:
    """A level as its cells spell it: polars' text cast, with whole floats as integers."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class CellEst(msgspec.Struct):
    rowvar: str
    colvar: str
    est: Number
    se: Number
    cv: Number
    lci: Number
    uci: Number
    #: Records in the table's domain with a nonzero weight and both variables present.
    n: int | None = None

    def _record(self) -> dict[str, Category | None]:
        return {f: getattr(self, f) for f in _CELL_FIELDS}


# =============================================================================
# Helpers
# =============================================================================


def _norm_label(x: object) -> str:
    # normalize labels to stripped strings for consistent matching/printing
    return str(x).strip()


# =============================================================================
# Table (immutable)
# =============================================================================

# numeric columns we format in the print views
_DECIMAL_KEYS: tuple[str, ...] = ("est", "se", "cv", "lci", "uci")

_TBL_SLOTS: tuple[str, ...] = (
    "type",
    "rowvar",
    "colvar",
    "estimates",
    "stats",
    "alpha",
    "rowvals",
    "colvals",
    "findings",
    "share_of",
    "units",
    "variance",
    "_frozen",
    # presentation-only fields (mutable through properties)
    "_decimals",
    "_print_width",
    "_use_labels",
    # metadata reference for label resolution
    "_metadata",
)


class Table:
    __getattr__ = guided_getattr("Table", "Table")
    __slots__ = _TBL_SLOTS

    # class-level width override (honored by resolve_width)
    PRINT_WIDTH: int | None = None
    # class-level decimals: None → module defaults; int → apply to all; dict → per column
    DECIMALS: int | dict[str, int] | None = None
    # class-level default for using labels
    USE_LABELS: bool = True

    rowvar: str
    colvar: str | None
    estimates: Sequence[CellEst] | None
    stats: TableStats | None
    alpha: float
    rowvals: Sequence[Category] | None
    colvals: Sequence[Category] | None
    share_of: Literal["total", "row", "col"]  # what each cell is a share of
    units: Literal["proportion", "percent", "count"]
    variance: str  # "Taylor", or the replicate method
    _frozen: bool
    _decimals: int | dict[str, int] | None
    _print_width: int | None
    _use_labels: bool | None
    _metadata: "MetadataStore | None"

    def __init__(
        self,
        *,
        rowvar: str,
        colvar: str | None = None,
        estimates: Sequence[CellEst] | None = None,
        stats: TableStats | None = None,
        rowvals: Sequence[Category] | None = None,
        colvals: Sequence[Category] | None = None,
        alpha: float = 0.05,
        metadata: "MetadataStore | None" = None,
        findings: Sequence[SvyWarning] = (),
        share_of: Literal["total", "row", "col"] = "total",
        units: Literal["proportion", "percent", "count"] = "proportion",
        variance: str = "Taylor",
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise EstimationError.invalid_range(
                where="Table.__init__",
                param="alpha",
                got=alpha,
                min_=0.0,
                max_=1.0,
                hint="Alpha is a probability; try something like 0.05.",
            )

        object.__setattr__(self, "_frozen", False)
        object.__setattr__(self, "rowvar", rowvar)
        object.__setattr__(self, "colvar", colvar)
        object.__setattr__(self, "estimates", list(estimates) if estimates is not None else [])
        object.__setattr__(self, "stats", stats)
        object.__setattr__(self, "alpha", float(alpha))
        object.__setattr__(self, "rowvals", list(rowvals) if rowvals is not None else None)
        object.__setattr__(self, "colvals", list(colvals) if colvals is not None else None)
        # What the call found that bears on the table (e.g. DOMAIN_SINGLETON_PSU).
        object.__setattr__(self, "findings", tuple(findings))
        object.__setattr__(self, "share_of", share_of)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "variance", variance)
        # presentation defaults (mutable through properties even when frozen)
        object.__setattr__(self, "_decimals", None)
        object.__setattr__(self, "_print_width", None)
        object.__setattr__(self, "_use_labels", None)
        # metadata for label resolution
        object.__setattr__(self, "_metadata", metadata)
        object.__setattr__(self, "_frozen", True)

    # =========================================================================
    # Label resolution helpers
    # =========================================================================

    def _resolve_use_labels(self) -> bool:
        """Resolve whether to use labels: instance -> class -> True."""
        if self._use_labels is not None:
            return self._use_labels
        return getattr(type(self), "USE_LABELS", True)

    def _get_var_label(self, var: str) -> str:
        """Get variable label or fall back to variable name."""
        if not self._resolve_use_labels() or self._metadata is None:
            return var
        resolved = self._metadata._resolve(var)
        return resolved.var_label if resolved.has_var_label else var

    def _source_value(self, var: str, text: str) -> Category:
        """The level a cell's text stands for, as the column holds it."""
        levels = self.rowvals if var == self.rowvar else self.colvals
        return {_level_text(v): v for v in levels or ()}.get(text, text)

    def _get_value_label(self, var: str, value: Category) -> str:
        """Get value label or fall back to string representation."""
        if isinstance(value, str):
            value = self._source_value(var, value)
        if not self._resolve_use_labels():
            return _level_text(value)
        label = self._value_label(var, value)
        return _level_text(value) if label is None else label

    def _value_label(self, var: str, value: Category) -> str | None:
        """`value`'s label in the metadata, or None."""
        if self._metadata is None:
            return None
        resolved = self._metadata._resolve(var)
        # Try the value as-is first
        label = resolved.display(value)
        # If we got back the string representation, try converting to int
        # (handles case where CellEst stores "1" but labels are keyed by 1)
        if label == str(value) and isinstance(value, str):
            try:
                int_value = int(value)
                label = resolved.display(int_value)
            except (ValueError, TypeError):
                pass
        return None if label == str(value) else label

    def _labels(self) -> dict[str, VarLabels]:
        """The label of the row and column variables, and of each of their levels present.

        Empty without metadata; what a serialized table stores.
        """
        if self._metadata is None:
            return {}
        out: dict[str, VarLabels] = {}
        for var, levels in ((self.rowvar, self.rowvals), (self.colvar, self.colvals)):
            if var is None:
                continue
            resolved = self._metadata._resolve(var)
            values = {
                v: lab for v in levels or () if (lab := self._value_label(var, v)) is not None
            }
            if resolved.has_var_label or values:
                out[var] = VarLabels(resolved.var_label if resolved.has_var_label else "", values)
        return out

    def _get_row_display(self, value: Category) -> str:
        """Get display string for a row value."""
        return self._get_value_label(self.rowvar, value)

    def _get_col_display(self, value: Category) -> str:
        """Get display string for a column value."""
        if self.colvar is None:
            return str(value)
        return self._get_value_label(self.colvar, value)

    # =========================================================================
    # Label configuration
    # =========================================================================

    @property
    def use_labels(self) -> bool:
        """Whether to display labels (True) or raw codes (False)."""
        return self._resolve_use_labels()

    @use_labels.setter
    def use_labels(self, value: bool | None) -> None:
        """Set per-instance label usage preference."""
        object.__setattr__(self, "_use_labels", value)

    @classmethod
    def set_default_use_labels(cls, use: bool) -> None:
        """Set the default label usage for all Table instances."""
        cls.USE_LABELS = bool(use)

    # ----- Width Configuration (consistent with estimate.py and ttest.py) ----

    @classmethod
    def set_default_print_width(cls, width: int | None) -> None:
        if width is None:
            cls.PRINT_WIDTH = None
            return
        w = checked_print_width(width, where="Table.set_default_print_width")
        cls.PRINT_WIDTH = w

    # ----- presentation properties & helpers ---------------------------------

    @staticmethod
    def _normalize_decimals(conf: int | dict[str, int] | None) -> dict[str, int] | None:
        if conf is None:
            return None
        if isinstance(conf, int):
            return {k: conf for k in _DECIMAL_KEYS}
        return {k: int(v) for k, v in conf.items() if k in _DECIMAL_KEYS}

    def _decimals_map(self, fallback_each: int) -> dict[str, int]:
        inst = self._normalize_decimals(self._decimals)
        if inst is not None:
            return {k: inst.get(k, fallback_each) for k in _DECIMAL_KEYS}
        cls = self._normalize_decimals(getattr(type(self), "DECIMALS", None))
        if cls is not None:
            return {k: cls.get(k, fallback_each) for k in _DECIMAL_KEYS}
        return {k: fallback_each for k in _DECIMAL_KEYS}

    @property
    def decimals(self) -> int | dict[str, int] | None:
        return self._decimals

    @decimals.setter
    def decimals(self, value: int | dict[str, int] | None) -> None:
        if value is None or isinstance(value, int) or isinstance(value, dict):
            object.__setattr__(self, "_decimals", value)
        else:
            raise EstimationError.invalid_type(
                where="Table.decimals",
                param="decimals",
                got=value,
                expected="int | dict[str, int] | None",
            )

    def set_decimals(self, every: int | None = None, /, **overrides: int) -> Self:
        if every is None and not overrides:
            object.__setattr__(self, "_decimals", None)
            return self
        base = {k: int(every) for k in _DECIMAL_KEYS} if every is not None else {}
        for k, v in overrides.items():
            if k not in _DECIMAL_KEYS:
                raise EstimationError.invalid_choice(
                    where="Table.set_decimals", param="decimals", got=k, allowed=_DECIMAL_KEYS
                )
            base[k] = int(v)
        object.__setattr__(self, "_decimals", base)
        return self

    @property
    def print_width(self) -> int | None:
        return self._print_width

    @print_width.setter
    def print_width(self, value: int | None) -> None:
        if value is None:
            object.__setattr__(self, "_print_width", None)
            return
        iv = checked_print_width(value, where="Table.print_width")
        object.__setattr__(self, "_print_width", iv)

    def style(
        self,
        *,
        decimals: int | dict[str, int] | None = None,
        print_width: int | None = None,
        use_labels: bool | None = None,
    ) -> Self:
        if decimals is not None:
            self.decimals = decimals
        if print_width is not None:
            self.print_width = print_width
        if use_labels is not None:
            self.use_labels = use_labels
        return self

    # -------------------------------------------------------------------------

    @property
    def _two_way(self) -> bool:
        return self.colvar is not None

    def __setattr__(self, name: str, value: object) -> None:
        if name in (
            "_decimals",
            "_print_width",
            "_use_labels",
            "decimals",
            "print_width",
            "use_labels",
        ):
            object.__setattr__(self, name, value)
            return
        if getattr(self, "_frozen", False):
            raise EstimationError.AttributeError(
                title="Table is frozen",
                detail=f"Table is frozen; cannot set {name!r}.",
                code=Code.TABLE_FROZEN,
                where="Table",
                param=name,
                hint="Results are read-only; call tabulate() again for another table.",
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_frozen", False):
            raise EstimationError.AttributeError(
                title="Table is frozen",
                detail=f"Table is frozen; cannot delete {name!r}.",
                code=Code.TABLE_FROZEN,
                where="Table",
                param=name,
            )
        object.__delattr__(self, name)

    # ---- Rich rendering ----

    def _build_table(self):
        from rich import box
        from rich.table import Table as RTable

        headers = _headers_for_display(self)
        n_keys = 2 if self._two_way else 1

        dec_map = self._decimals_map(fallback_each=4)

        t = RTable(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            highlight=False,
            expand=False,
        )

        for i, h in enumerate(headers):
            no_wrap = i < n_keys
            justify = "left" if no_wrap else "right"
            overflow = "ellipsis" if no_wrap else "fold"
            t.add_column(h, justify=justify, no_wrap=no_wrap, overflow=overflow)

        for row in _rows_for_display(self, dec_map=dec_map):
            t.add_row(*row)

        return t

    def __rich_console__(self, console: Any, options: Any) -> Iterable[Any]:
        t = self._build_table()

        row_label = self._get_var_label(self.rowvar)
        if self._two_way:
            col_label = self._get_var_label(self.colvar or "")
            title = (
                f"Table: [bold]{row_label}[/bold] × [bold]{col_label}[/bold]{self._share_note()}"
            )
        else:
            title = f"Table: [bold]{row_label}[/bold]"

        from rich.text import Text

        tests = [Text(f" {line}") for line in self._test_lines()]
        notes = [Text(n, style="dim") for n in finding_notes(self.findings)]
        yield make_panel([t, *tests, *notes], title=title, obj=self, kind="estimate")

    def _share_note(self) -> str:
        return {"row": " (row shares)", "col": " (column shares)"}.get(self.share_of, "")

    def _test_lines(self) -> list[str]:
        if self.stats is None:
            return []
        lines = [] if self.stats.f is None else [f"Rao-Scott {self.stats.f}"]
        return [*lines, f"Rao-Scott {self.stats.chisq}"]

    def __plain_str__(self) -> str:
        headers = _headers_for_display(self)
        rows = list(_rows_for_display(self, dec_map=self._decimals_map(fallback_each=5)))
        row_label = self._get_var_label(self.rowvar)
        if self._two_way:
            col_label = self._get_var_label(self.colvar or "")
            title = f"Table: {row_label} × {col_label}{self._share_note()}"
        else:
            title = f"Table: {row_label}"
        body = render_plain_table(headers, rows)
        return "\n".join(
            [f"{title}\n\n{body}", *self._test_lines(), *finding_notes(self.findings)]
        )

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        n = len(self.estimates or [])
        r = (
            len(self.rowvals)
            if self.rowvals is not None
            else len({c.rowvar for c in (self.estimates or [])})
        )
        c = (
            0
            if not self._two_way
            else (
                len(self.colvals)
                if self.colvals is not None
                else len({c.colvar for c in (self.estimates or [])})
            )
        )
        parts = [f"rowvar={self.rowvar!r}"]
        if self._two_way:
            parts.append(f"colvar={self.colvar!r}")
            parts.append(f"levels={r}x{c}")
        else:
            parts.append(f"levels={r}")
        parts.append(f"n={n}")
        parts.append(f"alpha={self.alpha:g}")
        return f"Table({', '.join(parts)})"

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        return type(self)(
            rowvar=self.rowvar,
            colvar=self.colvar,
            estimates=self.estimates,
            stats=self.stats,
            rowvals=self.rowvals,
            colvals=self.colvals,
            alpha=self.alpha,
            metadata=self._metadata,
            findings=merge_findings(self.findings, found),
            share_of=self.share_of,
            units=self.units,
            variance=self.variance,
        )

    # ------------------------------------------------------------------ #
    # Exports
    # ------------------------------------------------------------------ #

    def to_polars(self, *, tidy: bool = True, use_labels: bool | None = None) -> pl.DataFrame:
        """One row per cell, levels in their column's type; ``use_labels`` adds ``<var>_label`` columns."""
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        return table_frame(self, tidy=tidy, labels=self._labels() if resolve else None)

    # ------------------------------------------------------------------ #
    # Show and Crosstab view
    # ------------------------------------------------------------------ #

    def show(self, *, decimals: int = 5, use_rich: bool = True) -> None:
        show_table(self, dec=decimals, use_rich=use_rich)

    def crosstab(
        self,
        stats: str | tuple[str, ...] = "est",
        *,
        by: str | None = None,
        precision: int = 3,
        fill_missing: str | float | None = None,
        cellfmt: str | None = "auto",
        sort_rows: bool = True,
        sort_cols: bool = True,
        use_labels: bool | None = None,
    ) -> pl.DataFrame:
        stats = (stats,) if isinstance(stats, str) else tuple(stats)

        recs = [c._record() for c in (self.estimates or [])]
        if not recs:
            return pl.DataFrame({self.rowvar: pl.Series([], dtype=pl.Utf8)})

        df = pl.DataFrame(recs)

        resolve_labels = use_labels if use_labels is not None else self._resolve_use_labels()

        if resolve_labels and self._metadata is not None:
            row_resolved = self._metadata._resolve(self.rowvar)
            if row_resolved.has_value_labels:
                _row_label_map = {_level_text(k): str(v) for k, v in row_resolved.labels.items()}
                df = df.with_columns(
                    pl.col("rowvar").replace_strict(_row_label_map, default=pl.col("rowvar"))
                )

            if self.colvar is not None:
                col_resolved = self._metadata._resolve(self.colvar)
                if col_resolved.has_value_labels:
                    _col_label_map = {
                        _level_text(k): str(v) for k, v in col_resolved.labels.items()
                    }
                    df = df.with_columns(
                        pl.col("colvar").replace_strict(_col_label_map, default=pl.col("colvar"))
                    )

        row_levels = list(
            dict.fromkeys(
                self.rowvals or df.get_column("rowvar").unique(maintain_order=True).to_list()
            )
        )
        if resolve_labels and self._metadata is not None:
            row_resolved = self._metadata._resolve(self.rowvar)
            if row_resolved.has_value_labels:
                row_levels = [self._get_row_display(_level_text(v)) for v in row_levels]
            else:
                row_levels = [_level_text(v) for v in row_levels]
        else:
            row_levels = [_level_text(v) for v in row_levels]

        if sort_rows and (self.rowvals is None):
            row_levels = sorted([_norm_label(x) for x in row_levels], key=level_sort_key)

        # ONE-WAY
        if self.colvar is None:
            if len(stats) == 1:
                stat = stats[0]
                df = _ensure_numeric(df, stat)
                base = (
                    df.select(["rowvar", stat])
                    .group_by("rowvar")
                    .agg(pl.col(stat).last().alias(stat))
                )
                out = base.rename({"rowvar": self.rowvar})
                out = _reindex_rows_only(out, row_levels=row_levels, row_name=self.rowvar)
                if fill_missing is not None:
                    out = out.fill_null(fill_missing)
                return out

            dfm = df.select(["rowvar"] + list(stats))
            for s in stats:
                if s not in dfm.columns:
                    dfm = dfm.with_columns(pl.lit(None).alias(s))

            dfm = (
                dfm.group_by("rowvar")
                .agg([pl.col(s).last().alias(s) for s in stats])
                .sort("rowvar")
            )

            fmt_cols = [
                pl.col(s)
                .map_elements(
                    lambda x: _fmt_fixed(x, dec=precision) if x is not None else "NA",
                    return_dtype=pl.Utf8,
                )
                .alias(f"{s}__str")
                for s in stats
            ]
            dfm = dfm.with_columns(fmt_cols)
            dfm = dfm.with_columns(
                _compose_cell(dfm, stats=stats, mode=cellfmt or "auto").alias("value")
            )

            out = dfm.select(["rowvar", "value"]).rename({"rowvar": self.rowvar})
            out = _reindex_rows_only(out, row_levels=row_levels, row_name=self.rowvar)
            if fill_missing is not None:
                out = out.with_columns(pl.col("value").fill_null(fill_missing))
            return out

        # TWO-WAY
        col_levels_raw = list(
            dict.fromkeys(
                self.colvals or df.get_column("colvar").unique(maintain_order=True).to_list()
            )
        )
        if resolve_labels and self._metadata is not None:
            col_resolved = self._metadata._resolve(self.colvar)
            if col_resolved.has_value_labels:
                col_levels = [self._get_col_display(_level_text(v)) for v in col_levels_raw]
            else:
                col_levels = [_level_text(v) for v in col_levels_raw]
        else:
            col_levels = [_level_text(v) for v in col_levels_raw]

        if sort_cols and (self.colvals is None):
            col_levels = sorted([_norm_label(x) for x in col_levels], key=level_sort_key)

        if len(stats) == 1:
            stat = stats[0]
            df = _ensure_numeric(df, stat)
            base = df.select(["rowvar", "colvar", stat]).rename({stat: "value"})
            wide = base.pivot(
                values="value", index="rowvar", on="colvar", aggregate_function=None
            ).rename({"rowvar": self.rowvar})
            wide = _reindex_polars(
                wide, row_levels=row_levels, col_levels=col_levels, row_name=self.rowvar
            )
            if fill_missing is not None:
                non_row_cols = [c for c in wide.columns if c != self.rowvar]
                if non_row_cols:
                    wide = wide.with_columns([pl.col(c).cast(pl.Float64) for c in non_row_cols])
                wide = wide.fill_null(fill_missing)
            return wide

        dfm = df.select(["rowvar", "colvar"] + list(stats))
        for s in stats:
            if s not in dfm.columns:
                dfm = dfm.with_columns(pl.lit(None).alias(s))

        dfm = (
            dfm.group_by(["rowvar", "colvar"])
            .agg([pl.col(s).last().alias(s) for s in stats])
            .sort(["rowvar", "colvar"])
        )

        fmt_cols = [
            pl.col(s)
            .map_elements(
                lambda x: _fmt_fixed(x, dec=precision) if x is not None else "NA",
                return_dtype=pl.Utf8,
            )
            .alias(f"{s}__str")
            for s in stats
        ]
        dfm = dfm.with_columns(fmt_cols)
        dfm = dfm.with_columns(
            _compose_cell(dfm, stats=stats, mode=cellfmt or "auto").alias("__cell__")
        )

        wide = (
            dfm.select(["rowvar", "colvar", "__cell__"])
            .pivot(values="__cell__", index="rowvar", on="colvar", aggregate_function=None)
            .rename({"rowvar": self.rowvar})
        )
        wide = _reindex_polars(
            wide, row_levels=row_levels, col_levels=col_levels, row_name=self.rowvar
        )
        if fill_missing is not None:
            wide = wide.fill_null(fill_missing)
        return wide


# =============================================================================
# Printing helpers
# =============================================================================


def _headers_for_display(tbl: "Table") -> list[str]:
    base = [tbl._get_var_label(tbl.rowvar)]
    if tbl._two_way:
        base.append(tbl._get_var_label(tbl.colvar or ""))
    base += ["Estimate", "Std Err", "CV", "Lower", "Upper"]
    return base


def _rows_for_display(
    tbl: "Table",
    *,
    dec_map: dict[str, int] | None = None,
    default_dec: int = 5,
) -> Iterator[list[str]]:
    """Yield display rows, sorted on resolved display values (after label mapping).

    Sorting happens after label resolution so that labelled values like
    "1. Urban" / "2. Rural" sort on their display strings, not raw codes.
    Explicit rowvals/colvals ordering is respected via level_index_key when
    provided; otherwise level_sort_key handles numerics, intervals, and
    natural-sort strings uniformly.
    """
    include_col = tbl.colvar is not None
    ests = list(tbl.estimates or [])

    # Resolve explicit level orderings (display strings, for post-label sort)
    row_levels = (
        [tbl._get_row_display(v) for v in tbl.rowvals] if tbl.rowvals is not None else None
    )
    col_levels = (
        [tbl._get_col_display(v) for v in tbl.colvals] if tbl.colvals is not None else None
    )

    d = dec_map or {k: default_dec for k in _DECIMAL_KEYS}
    de = d.get("est", default_dec)
    ds = d.get("se", default_dec)
    dc = d.get("cv", default_dec)
    dl = d.get("lci", default_dec)
    du = d.get("uci", default_dec)

    # Build rows with resolved display values first, then sort on them.
    rows: list[list[str]] = []
    for c in ests:
        row_display = tbl._get_row_display(c.rowvar)
        row = [row_display]
        if include_col:
            col_display = tbl._get_col_display(c.colvar)
            row.append(col_display)
        row.extend(
            [
                _fmt_fixed(c.est, dec=de),
                _fmt_fixed(c.se, dec=ds),
                _fmt_fixed(c.cv, dec=dc),
                _fmt_fixed(c.lci, dec=dl),
                _fmt_fixed(c.uci, dec=du),
            ]
        )
        rows.append(row)

    # Sort on display values using level_index_key (respects explicit ordering,
    # falls back to level_sort_key for numerics / intervals / natural strings).
    if include_col:
        rows.sort(
            key=lambda r: (
                level_index_key(r[0], row_levels),
                level_index_key(r[1], col_levels),
            )
        )
    else:
        rows.sort(key=lambda r: level_index_key(r[0], row_levels))

    yield from rows


def show_table(tbl: Table, *, dec: int = 5, use_rich: bool = True) -> None:
    from svy.ui.printing import rich_available

    if use_rich and rich_available():
        from rich.console import Console

        Console(
            force_terminal=True,
            color_system="auto",
            emoji=False,
            width=resolve_width(tbl),
        ).print(tbl)
        return

    base_map = tbl._decimals_map(fallback_each=dec)
    headers = _headers_for_display(tbl)
    rows = list(_rows_for_display(tbl, dec_map=base_map, default_dec=dec))
    print(render_plain_table(headers, rows))


# =============================================================================
# Polars helpers
# =============================================================================


def _reindex_rows_only(df, *, row_levels, row_name: str):
    skel = pl.DataFrame({row_name: row_levels})
    return skel.join(df, on=row_name, how="left", maintain_order="left")


def _reindex_polars(wide, *, row_levels, col_levels, row_name: str):
    wide = pl.DataFrame({row_name: row_levels}).join(
        wide, on=row_name, how="left", maintain_order="left"
    )

    current_cols = [c for c in wide.columns if c != row_name]
    desired_cols = [c for c in col_levels if c in current_cols]
    missing_cols = [c for c in col_levels if c not in current_cols]

    dtype_ref = None
    for c in desired_cols or current_cols:
        dt = wide.schema.get(c)
        if dt is not None and dt != pl.Null and dt != pl.Utf8:
            dtype_ref = dt
            break
    if dtype_ref is None:
        dtype_ref = pl.Float64

    for c in missing_cols:
        wide = wide.with_columns(pl.lit(None).cast(dtype_ref).alias(c))

    return wide.select([row_name] + desired_cols + missing_cols)


def _compose_cell(dfm, *, stats: tuple[str, ...], mode: str):
    def S(s: str) -> pl.Expr:
        return pl.col(f"{s}__str")

    mode = (mode or "auto").lower()

    if mode == "pm" and ("est" in stats and "se" in stats):
        return S("est") + pl.lit(" ± ") + S("se")
    if mode == "ci" and ("est" in stats and "lci" in stats and "uci" in stats):
        return S("est") + pl.lit(" [") + S("lci") + pl.lit(", ") + S("uci") + pl.lit("]")
    if mode == "slash" and ("est" in stats and "se" in stats):
        return S("est") + pl.lit("/") + S("se")
    if mode == "comma":
        parts = [S(s) for s in stats]
        out = parts[0]
        for p in parts[1:]:
            out = out + pl.lit(", ") + p
        return out

    if "est" in stats and "se" in stats:
        return S("est") + pl.lit(" ± ") + S("se")
    if "est" in stats and "lci" in stats and "uci" in stats:
        return S("est") + pl.lit(" [") + S("lci") + pl.lit(", ") + S("uci") + pl.lit("]")
    parts = [S(s) for s in stats]
    out = parts[0]
    for p in parts[1:]:
        out = out + pl.lit(", ") + p
    return out


def _ensure_numeric(df: pl.DataFrame, col: str) -> pl.DataFrame:
    if col not in df.columns:
        return df
    dtype = df.schema.get(col)
    if dtype in (pl.Utf8, pl.Categorical):
        return df.with_columns(pl.col(col).cast(pl.Float64))
    return df


def table_frame(
    r: Any, *, tidy: bool = True, labels: Mapping[str, VarLabels] | None = None
) -> pl.DataFrame:
    """The table of a ``Table``, shared with its serialized form (same field names)."""
    cols = ("rowvar", "colvar", "est", "se", "lci", "uci", "cv", "n")
    if r.estimates:
        df = pl.DataFrame([{f: getattr(c, f) for f in cols} for c in r.estimates])
    else:
        # No levels to type: the level columns are Null.
        df = pl.DataFrame(
            schema=dict.fromkeys(cols[:2], pl.Null)
            | dict.fromkeys(cols[2:7], pl.Float64)
            | {"n": pl.Int64}
        )
    if r.colvar is None:
        df = df.drop("colvar")
    if r.estimates and df["n"].null_count() == df.height:  # a payload saved before cells carried n
        df = df.drop("n")
    if tidy:
        for col, values in (("rowvar", r.rowvals), ("colvar", r.colvals)):
            if values and col in df.columns:
                # Cells spell their levels as text; the table's levels hold the values.
                source = {_level_text(v): v for v in values}
                df = df.with_columns(pl.Series(col, [source.get(t, t) for t in df[col].to_list()]))
        df = df.rename({"rowvar": r.rowvar} | ({"colvar": r.colvar} if r.colvar else {}))
        df = with_label_columns(df, labels, where="Table.to_polars")
    settings = {"share_of": r.share_of, "units": r.units, "variance": r.variance, "alpha": r.alpha}
    return with_settings(df, settings, where="Table.to_polars")
