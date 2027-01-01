# src/svy/categorical/table.py
from __future__ import annotations

import logging

from collections import Counter
from decimal import Decimal
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Self,
    Sequence,
    cast,
)

import msgspec
import polars as pl

from svy.categorical.ttest import fmi_column
from svy.core.containers import ChiSquare, FDist
from svy.core.types import Category, Number
from svy.errors import Code, EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import merge_findings
from svy.estimation.estimate import (
    VarLabels,
    checked_print_width,
    reject_column_clash,
    with_label_columns,
    with_settings,
)

# Import central UI helpers (consistent with estimate.py and ttest.py)
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    level_index_key,
    level_sort_key,
    make_panel,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
)
from svy.utils.experimental import experimental
from svy.utils.formats import _fmt_fixed


if TYPE_CHECKING:
    import numpy as np

    from matplotlib.axes import Axes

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


_CELL_FIELDS = ("row", "col", "est", "se", "cv", "lci", "uci", "n")


def _level_text(value: object) -> str:
    """A level as its cells spell it: polars' text cast, with whole floats as integers."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _as_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _levels_by_text(
    levels: Iterable[Category] | None, texts: Iterable[str]
) -> dict[str, Category]:
    """`levels` in order, each under the text its cells carry."""
    texts = set(texts)
    spelled = {_level_text(v): v for v in levels or ()}
    if not any(isinstance(v, (float, Decimal)) and t not in texts for t, v in spelled.items()):
        return spelled
    # Polars writes some numbers otherwise than Python: 1e-05 as 0.00001, and the
    # Float32 held as 0.10000000149011612 as 0.1.
    exact = {x: t for t in texts if (x := _as_number(t)) is not None}
    single = pl.Series(list(exact), dtype=pl.Float64).cast(pl.Float32).to_list()
    numbers = dict(zip(single, exact.values())) | exact
    out: dict[str, Category] = {}
    for text, level in spelled.items():
        if isinstance(level, (float, Decimal)) and text not in texts:
            cell = numbers.get(float(level), text)
            text = text if cell in spelled or cell in out else cell
        out[text] = level
    return out


class CellEst(msgspec.Struct):
    __getattr__ = guided_getattr("CellEst", "CellEst")

    row: str
    col: str
    est: Number
    se: Number
    cv: Number
    lci: Number
    uci: Number
    #: Records in the table's domain with a nonzero weight and both variables present.
    n: int | None = None
    #: Fraction of missing information, when imputations are combined.
    fmi: float | None = None

    def _record(self) -> dict[str, Category | None]:
        fields = _CELL_FIELDS if self.fmi is None else (*_CELL_FIELDS, "fmi")
        return {f: getattr(self, f) for f in fields}


# =============================================================================
# Table (immutable)
# =============================================================================

# numeric columns we format in the print views
_DECIMAL_KEYS: tuple[str, ...] = ("est", "se", "cv", "lci", "uci")

_TBL_SLOTS: tuple[str, ...] = (
    "row",
    "col",
    "estimates",
    "stats",
    "alpha",
    "row_levels",
    "col_levels",
    "findings",
    "share_of",
    "units",
    "variance",
    "_row_by_text",
    "_col_by_text",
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

    row: str
    col: str | None
    estimates: Sequence[CellEst] | None
    stats: TableStats | None
    alpha: float
    row_levels: Sequence[Category] | None
    col_levels: Sequence[Category] | None
    share_of: Literal["total", "row", "col"]  # what each cell is a share of
    units: Literal["proportion", "percent", "count"]
    variance: str  # "Taylor", or the replicate method; "+ MI" or "+ imputation" if imputed
    _row_by_text: dict[str, Category]  # row_levels, each under the text of its cells
    _col_by_text: dict[str, Category]
    _frozen: bool
    _decimals: int | dict[str, int] | None
    _print_width: int | None
    _use_labels: bool | None
    _metadata: "MetadataStore | None"

    def __init__(
        self,
        *,
        row: str,
        col: str | None = None,
        estimates: Sequence[CellEst] | None = None,
        stats: TableStats | None = None,
        row_levels: Sequence[Category] | None = None,
        col_levels: Sequence[Category] | None = None,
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
        object.__setattr__(self, "row", row)
        object.__setattr__(self, "col", col)
        object.__setattr__(self, "estimates", list(estimates) if estimates is not None else [])
        object.__setattr__(self, "stats", stats)
        object.__setattr__(self, "alpha", float(alpha))
        object.__setattr__(
            self, "row_levels", list(row_levels) if row_levels is not None else None
        )
        object.__setattr__(
            self, "col_levels", list(col_levels) if col_levels is not None else None
        )
        cells = self.estimates or ()
        object.__setattr__(
            self, "_row_by_text", _levels_by_text(self.row_levels, [c.row for c in cells])
        )
        object.__setattr__(
            self, "_col_by_text", _levels_by_text(self.col_levels, [c.col for c in cells])
        )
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
        """Resolve whether to use labels: style() -> svy.set_print_options."""
        if self._use_labels is not None:
            return self._use_labels
        return print_option("use_labels")

    def _get_var_label(self, var: str) -> str:
        """Get variable label or fall back to variable name."""
        if not self._resolve_use_labels() or self._metadata is None:
            return var
        resolved = self._metadata._resolve(var)
        return resolved.var_label if resolved.has_var_label else var

    def _by_text(self, var: str) -> dict[str, Category]:
        return self._row_by_text if var == self.row else self._col_by_text

    def _get_value_label(self, var: str, value: Category) -> str:
        """Get value label or fall back to string representation."""
        text = value if isinstance(value, str) else _level_text(value)
        label = self._text_label(var, text) if self._resolve_use_labels() else None
        return text if label is None else label

    def _text_label(self, var: str, text: str) -> str | None:
        """The label of the level whose cells carry `text`, or None."""
        label = self._value_label(var, self._by_text(var).get(text, text))
        # A Float32 level 0.1 is held as 0.10000000149011612, its label under 0.1.
        return self._value_label(var, text) if label is None else label

    def _value_label(self, var: str, value: Category) -> str | None:
        """`value`'s label in the metadata, or None."""
        if self._metadata is None:
            return None
        label = self._metadata._resolve(var).display(value, levels=self._by_text(var))
        return None if label == str(value) else label

    def _labels(self) -> dict[str, VarLabels]:
        """The label of the row and column variables, and of each of their levels present.

        Empty without metadata; what a serialized table stores.
        """
        if self._metadata is None:
            return {}
        out: dict[str, VarLabels] = {}
        for var, levels in ((self.row, self._row_by_text), (self.col, self._col_by_text)):
            if var is None:
                continue
            resolved = self._metadata._resolve(var)
            values = {
                v: lab for t, v in levels.items() if (lab := self._text_label(var, t)) is not None
            }
            if resolved.has_var_label or values:
                out[var] = VarLabels(resolved.var_label if resolved.has_var_label else "", values)
        return out

    def _get_row_display(self, value: Category) -> str:
        """Get display string for a row value."""
        return self._get_value_label(self.row, value)

    def _get_col_display(self, value: Category) -> str:
        """Get display string for a column value."""
        if self.col is None:
            return str(value)
        return self._get_value_label(self.col, value)

    # =========================================================================
    # Label configuration
    # =========================================================================

    @property
    def use_labels(self) -> bool:
        """Whether to display labels (True) or raw codes (False)."""
        return self._resolve_use_labels()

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
        every = print_option("decimals")
        if every is not None:
            return dict.fromkeys(_DECIMAL_KEYS, every)
        return {k: fallback_each for k in _DECIMAL_KEYS}

    @property
    def decimals(self) -> int | dict[str, int] | None:
        return self._decimals

    @property
    def print_width(self) -> int | None:
        return self._print_width

    def style(
        self,
        *,
        decimals: int | dict[str, int] | None = None,
        print_width: int | None = None,
        use_labels: bool | None = None,
    ) -> Self:
        if decimals is not None:
            if not isinstance(decimals, (int, dict)) or isinstance(decimals, bool):
                raise EstimationError.invalid_type(
                    where="Table.style",
                    param="decimals",
                    got=decimals,
                    expected="int | dict[str, int] | None",
                )
            unknown = (
                [k for k in decimals if k not in _DECIMAL_KEYS]
                if isinstance(decimals, dict)
                else []
            )
            if unknown:
                raise EstimationError.invalid_choice(
                    where="Table.style", param="decimals", got=unknown, allowed=_DECIMAL_KEYS
                )
            object.__setattr__(self, "_decimals", decimals)
        if print_width is not None:
            iv = checked_print_width(print_width, where="Table.style")
            object.__setattr__(self, "_print_width", iv)
        if use_labels is not None:
            object.__setattr__(self, "_use_labels", use_labels)
        return self

    # -------------------------------------------------------------------------

    @property
    def _two_way(self) -> bool:
        return self.col is not None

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

        row_label = self._get_var_label(self.row)
        if self._two_way:
            col_label = self._get_var_label(self.col or "")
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
        row_label = self._get_var_label(self.row)
        if self._two_way:
            col_label = self._get_var_label(self.col or "")
            title = f"Table: {row_label} × {col_label}{self._share_note()}"
        else:
            title = f"Table: {row_label}"
        body = render_plain_table(headers, rows)
        tests = self._test_lines()
        return "\n".join(
            [f"{title}\n\n{body}", *([""] + tests if tests else []), *finding_notes(self.findings)]
        )

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        n = len(self.estimates or [])
        r = (
            len(self.row_levels)
            if self.row_levels is not None
            else len({c.row for c in (self.estimates or [])})
        )
        c = (
            0
            if not self._two_way
            else (
                len(self.col_levels)
                if self.col_levels is not None
                else len({c.col for c in (self.estimates or [])})
            )
        )
        parts = [f"row={self.row!r}"]
        if self._two_way:
            parts.append(f"col={self.col!r}")
            parts.append(f"levels={r}x{c}")
        else:
            parts.append(f"levels={r}")
        parts.append(f"n={n}")
        parts.append(f"alpha={self.alpha:g}")
        return f"Table({', '.join(parts)})"

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        return type(self)(
            row=self.row,
            col=self.col,
            estimates=self.estimates,
            stats=self.stats,
            row_levels=self.row_levels,
            col_levels=self.col_levels,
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

    @experimental
    def plot(
        self,
        *,
        rows: str | None = None,
        facet: str | None = None,
        group: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw each cell as a dot over its confidence interval.

        The row variable goes down the axis and the column variable is a color;
        with ``share_of="col"`` they swap, so shares of one column sit together.
        Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        rows, facet, group : str | None
            The variable down the axis, across panels, and by color.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._categorical import draw_table

        return draw_table(
            self,
            rows=rows,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Table.plot",
        )

    # ------------------------------------------------------------------ #
    # Show and Crosstab view
    # ------------------------------------------------------------------ #

    def _level_names(self, var: str, texts: Iterable[str], *, labels: bool) -> dict[str, str]:
        """Each level's label, with its code when another level shares it; else its code."""
        label = {t: self._text_label(var, t) if labels else None for t in texts}
        name = {t: t if lab is None else lab for t, lab in label.items()}
        uses = Counter(name.values())
        return {t: f"{n} ({t})" if uses[n] > 1 and n != t else n for t, n in name.items()}

    def _positions(
        self, df: pl.DataFrame, axis: Literal["row", "col"], *, labels: bool, sort: bool
    ) -> tuple[pl.DataFrame, list[str]]:
        """`df` with the position of each level in place of its text, and the levels' names."""
        var = self.row if axis == "row" else cast(str, self.col)
        texts = list(self._by_text(var) or df[axis].unique(maintain_order=True))
        names = self._level_names(var, texts, labels=labels)
        if sort:
            texts.sort(key=lambda t: level_sort_key(names[t]))
        at = {t: i for i, t in enumerate(texts)}
        position = pl.col(axis).replace_strict(at, default=None, return_dtype=pl.Int64)
        return df.with_columns(position).drop_nulls(axis), [names[t] for t in texts]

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
            return pl.DataFrame({self.row: pl.Series([], dtype=pl.Utf8)})

        df = pl.DataFrame(recs)

        resolve_labels = use_labels if use_labels is not None else self._resolve_use_labels()

        df, rows = self._positions(
            df, "row", labels=resolve_labels, sort=sort_rows and self.row_levels is None
        )

        # ONE-WAY
        if self.col is None:
            if len(stats) == 1:
                stat = stats[0]
                df = _ensure_numeric(df, stat)
                base = (
                    df.select(["row", stat]).group_by("row").agg(pl.col(stat).last().alias(stat))
                )
                out = _reindex_rows_only(base, rows=rows, row_name=self.row)
                if fill_missing is not None:
                    out = out.fill_null(fill_missing)
                return out

            dfm = df.select(["row"] + list(stats))
            for s in stats:
                if s not in dfm.columns:
                    dfm = dfm.with_columns(pl.lit(None).alias(s))

            dfm = dfm.group_by("row").agg([pl.col(s).last().alias(s) for s in stats]).sort("row")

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

            out = dfm.select(["row", "value"])
            out = _reindex_rows_only(out, rows=rows, row_name=self.row)
            if fill_missing is not None:
                out = out.with_columns(pl.col("value").fill_null(fill_missing))
            return out

        # TWO-WAY
        df, cols = self._positions(
            df, "col", labels=resolve_labels, sort=sort_cols and self.col_levels is None
        )

        if len(stats) == 1:
            stat = stats[0]
            df = _ensure_numeric(df, stat)
            base = df.select(["row", "col", stat]).rename({stat: "value"})
            wide = base.pivot(values="value", index="row", on="col", aggregate_function=None)
            wide = _reindex_polars(wide, rows=rows, cols=cols, row_name=self.row)
            if fill_missing is not None:
                non_row_cols = [c for c in wide.columns if c != self.row]
                if non_row_cols:
                    wide = wide.with_columns([pl.col(c).cast(pl.Float64) for c in non_row_cols])
                wide = wide.fill_null(fill_missing)
            return wide

        dfm = df.select(["row", "col"] + list(stats))
        for s in stats:
            if s not in dfm.columns:
                dfm = dfm.with_columns(pl.lit(None).alias(s))

        dfm = (
            dfm.group_by(["row", "col"])
            .agg([pl.col(s).last().alias(s) for s in stats])
            .sort(["row", "col"])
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

        wide = dfm.select(["row", "col", "__cell__"]).pivot(
            values="__cell__", index="row", on="col", aggregate_function=None
        )
        wide = _reindex_polars(wide, rows=rows, cols=cols, row_name=self.row)
        if fill_missing is not None:
            wide = wide.fill_null(fill_missing)
        return wide


# =============================================================================
# Printing helpers
# =============================================================================


def _headers_for_display(tbl: "Table") -> list[str]:
    base = [tbl._get_var_label(tbl.row)]
    if tbl._two_way:
        base.append(tbl._get_var_label(tbl.col or ""))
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
    Explicit row_levels/col_levels ordering is respected via level_index_key when
    provided; otherwise level_sort_key handles numerics, intervals, and
    natural-sort strings uniformly.
    """
    include_col = tbl.col is not None
    ests = list(tbl.estimates or [])

    # Resolve explicit level orderings (display strings, for post-label sort)
    row_levels = (
        [tbl._get_row_display(t) for t in tbl._row_by_text] if tbl.row_levels is not None else None
    )
    col_levels = (
        [tbl._get_col_display(t) for t in tbl._col_by_text] if tbl.col_levels is not None else None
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
        row_display = tbl._get_row_display(c.row)
        row = [row_display]
        if include_col:
            col_display = tbl._get_col_display(c.col)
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


# =============================================================================
# Polars helpers
# =============================================================================


def _reindex_rows_only(df, *, rows: list[str], row_name: str):
    """`df` with a line for each of `rows`, whose positions are in its "row" column."""
    skel = pl.DataFrame({"row": range(len(rows))}, schema={"row": pl.Int64})
    out = skel.join(df, on="row", how="left", maintain_order="left")
    return out.with_columns(pl.Series("row", rows, pl.String)).rename({"row": row_name})


def _reindex_polars(wide, *, rows: list[str], cols: list[str], row_name: str):
    """As `_reindex_rows_only`, with a column for each of `cols`, named by position in `wide`."""
    present = [str(i) for i in range(len(cols)) if str(i) in wide.columns]
    missing = [str(i) for i in range(len(cols)) if str(i) not in wide.columns]
    dtype = next((wide.schema[c] for c in present if wide.schema[c].is_numeric()), pl.Float64)
    wide = wide.with_columns(pl.lit(None, dtype).alias(c) for c in missing)
    wide = _reindex_rows_only(wide.select("row", *present, *missing), rows=rows, row_name="row")
    return wide.rename({"row": row_name} | {str(i): name for i, name in enumerate(cols)})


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
    if r.estimates:
        cols = ("row", "col", "est", "se", "lci", "uci", "cv", *fmi_column(r.estimates), "n")
        df = pl.DataFrame([{f: getattr(c, f) for f in cols} for c in r.estimates])
    else:
        # No levels to type: the level columns are Null.
        df = pl.DataFrame(
            schema=dict.fromkeys(("row", "col"), pl.Null)
            | dict.fromkeys(("est", "se", "lci", "uci", "cv"), pl.Float64)
            | {"n": pl.Int64}
        )
    if r.col is None:
        df = df.drop("col")
    if r.estimates and df["n"].null_count() == df.height:  # a payload saved before cells carried n
        df = df.drop("n")
    if tidy:
        for col, values in (("row", r.row_levels), ("col", r.col_levels)):
            if values and col in df.columns:
                # Cells spell their levels as text; the table's levels hold the values.
                texts = df[col].to_list()
                source = _levels_by_text(values, texts)
                df = df.with_columns(pl.Series(col, [source.get(t, t) for t in texts]))
        numbers = [c for c in df.columns if c not in ("row", "col")]
        variables = [v for v in (r.row, r.col) if v]
        reject_column_clash(variables, numbers, where="Table.to_polars")
        df = df.rename({"row": r.row} | ({"col": r.col} if r.col else {}))
        df = with_label_columns(df, labels, where="Table.to_polars")
    settings = {"share_of": r.share_of, "units": r.units, "variance": r.variance, "alpha": r.alpha}
    return with_settings(df, settings, where="Table.to_polars")
