# src/svy/categorical/ttest.py
"""Design-based t-tests: one ``TTest`` per call, with a row per domain and group."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Self, Sequence

import msgspec

from svy.core.types import Category, Number
from svy.errors import EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.estimation.estimate import (
    VarLabels,
    _display_level,
    _label_of,
    reject_column_clash,
    with_label_columns,
    with_settings,
)
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    make_panel,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
)
from svy.utils.experimental import experimental
from svy.utils.formats import _fmt_fixed


if TYPE_CHECKING:
    import numpy as np
    import polars as pl

    from matplotlib.axes import Axes

    from svy.metadata.variable_meta import ResolvedLabels


def _level_text(value: Any) -> str:
    """A level in a table cell or title: empty when absent, bools lowercase."""
    return "" if value is None else _display_level(value)


def _level_repr(value: Any) -> str:
    """A level in a ``Groups: [b - a]`` header: text quoted, bools lowercase."""
    return repr(value) if isinstance(value, str) else _level_text(value)


def _fmt_p(p: float, *, small: float = 1e-4) -> str:
    try:
        if p < small:
            return f"<{small:g}"
        return _fmt_fixed(p, dec=4)
    except Exception:
        return str(p)


def _y_header(y: str, pair: Sequence[str] | None) -> str:
    return f"Y = {y!r}" if pair is None else f"Y = {pair[0]!r} - {pair[1]!r}"


def by_cells(by: Sequence[str], by_level: Sequence[Any]) -> list[tuple[str, Any]]:
    """Each ``by`` variable with its level."""
    return list(zip(by, by_level))


def untidy_by(by: Sequence[str], by_level: Sequence[Any]) -> tuple[list[str], dict[str, Any]]:
    """``by`` and ``by_level`` of an untidy row, as an estimate's: names, levels keyed by variable."""
    return list(by), dict(by_cells(by, by_level))


def with_by_labels(
    df: pl.DataFrame,
    by: Sequence[str],
    labels: Mapping[str, VarLabels],
    *,
    tidy: bool,
    where: str,
) -> pl.DataFrame:
    """A by-domain frame with its levels' labels: ``<var>_label`` columns, or ``by_label`` untidy."""
    import polars as pl

    if tidy:
        return with_label_columns(df, labels, where=where)
    if "by_level" not in df.columns or not any(v in labels and labels[v].values for v in by):
        return df
    values = [
        {v: _label_of(labels.get(v), x) for v, x in level.items()}
        for level in df.get_column("by_level").to_list()
    ]
    return df.insert_column(df.get_column_index("by_level") + 1, pl.Series("by_label", values))


def by_labels_present(
    by_labels: Mapping[str, ResolvedLabels],
    by: Sequence[str] | None,
    by_levels: Iterable[Sequence[Any] | None],
) -> dict[str, VarLabels]:
    """The label of each labelled ``by`` variable, and of each of its levels present."""
    present: dict[str, set[Any]] = {var: set() for var in by or ()}
    for level in by_levels:
        for var, value in by_cells(by or (), level or ()):
            present[var].add(value)
    # By value, not text: a float level 1.0 has its label under the code 1.
    return {
        var: VarLabels(lab.var_label, {c: v for c, v in lab.labels.items() if c in present[var]})
        for var, lab in by_labels.items()
        if var in present
    }


def domain_title(by: Sequence[str], by_level: Sequence[Any], labels: Mapping[str, VarLabels]):
    """``a = One, b = x``: each ``by`` variable with its level, labelled when it has a label."""
    return ", ".join(f"{v} = {_label_of(labels.get(v), x)}" for v, x in by_cells(by, by_level))


def numbers_frame(
    rows: list[dict[str, Any]], numbers: Sequence[str], *, lead: Sequence[str]
) -> pl.DataFrame:
    """``rows`` as a frame, numbers as Float64 (``n`` Int64); the typed empty frame when there are none."""
    import polars as pl

    if not rows:
        return pl.DataFrame(
            schema=dict.fromkeys(lead, pl.String)
            | {c: pl.Int64 if c == "n" else pl.Float64 for c in numbers}
        )
    df = pl.DataFrame(rows)
    return df.with_columns(pl.col(c).cast(pl.Int64 if c == "n" else pl.Float64) for c in numbers)


# =============================================================================
# Rows
# =============================================================================


class GroupLevels(msgspec.Struct, frozen=True):
    """The two levels of ``group=`` a two-sample test compares."""

    var: str
    levels: tuple[Category, Category]
    labels: tuple[str, str] | None = None  # value labels of `levels`; None prints codes

    def labelled(self, labels: ResolvedLabels | None) -> GroupLevels:
        """A copy carrying `labels`' text for each level; unchanged when None."""
        if labels is None:
            return self
        a, b = (labels.display(level, levels=self.levels) for level in self.levels)
        return msgspec.structs.replace(self, labels=(a, b))

    def label_of(self, level: Category | None) -> str | None:
        if self.labels is None:
            return None
        return next((lab for lv, lab in zip(self.levels, self.labels) if lv == level), None)


class TTestEst(msgspec.Struct, kw_only=True, frozen=True):
    """The mean of a domain, or of one group in it."""

    by_level: tuple[Category, ...] | None = None
    group_level: Category | None = None
    est: Number
    se: Number
    cv: Number
    lci: Number
    uci: Number
    n: int | None = None
    fmi: float | None = None  # fraction of missing information, when imputations are combined


class TTestRow(msgspec.Struct, kw_only=True, frozen=True):
    """A domain's test: the difference (from ``mean_h0``, or between the groups) and its t."""

    by_level: tuple[Category, ...] | None = None
    diff: Number
    se: Number
    lci: Number
    uci: Number
    t: float
    df: Number
    p_value: float
    fmi: float | None = None  # as on ``TTestEst``


# =============================================================================
# TTest
# =============================================================================


class TTest(msgspec.Struct, kw_only=True, frozen=True):
    """A design-based t-test, one row of ``tests`` per domain.

    ``groups`` is None for a one-sample test of ``mean_h0``; ``pair`` names the
    two variables of a paired test, whose ``y`` is their difference.
    """

    __getattr__ = guided_getattr("TTest", "TTest")

    y: str
    groups: GroupLevels | None = None
    paired: bool = False
    pair: tuple[str, str] | None = None
    mean_h0: Number = 0.0
    alternative: Literal["two-sided", "less", "greater"] = "two-sided"
    alpha: float = 0.05
    variance: str = "Taylor"  # or the replicate method; "+ MI" or "+ imputation" if imputed
    where: str | None = None
    by: tuple[str, ...] | None = None
    estimates: list[TTestEst] = []
    tests: list[TTestRow] = []
    #: What the call found that bears on the result (e.g. DOMAIN_SINGLETON_PSU).
    findings: tuple[SvyWarning, ...] = ()
    _by_labels: dict[str, VarLabels] = {}
    _use_labels: bool | None = None

    def style(self, *, use_labels: bool | None = None) -> TTest:
        """A copy that prints labels (True) or codes (False); the result is unchanged."""
        if use_labels is None:
            return self
        if not isinstance(use_labels, bool):
            raise EstimationError.invalid_type(
                where="TTest.style", param="use_labels", got=use_labels, expected="bool"
            )
        return msgspec.structs.replace(self, _use_labels=use_labels)

    @property
    def use_labels(self) -> bool:
        return print_option("use_labels") if self._use_labels is None else self._use_labels

    def to_polars(
        self,
        component: Literal["tests", "estimates"] = "tests",
        *,
        tidy: bool = True,
        use_labels: bool | None = None,
    ) -> pl.DataFrame:
        """One row per domain (``tests``), or per domain and group (``estimates``)."""
        labels = (
            self._by_labels if (self.use_labels if use_labels is None else use_labels) else None
        )
        return ttest_frame(self, component, tidy=tidy, labels=labels)

    @experimental
    def plot(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw the group means and, beside them, their difference against zero.

        A one-sample or paired test draws its mean against ``mean_h0`` in one
        panel. Domains are rows. The intervals are two-sided whatever the
        ``alternative``. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: two ``Axes`` for two groups, else one. None makes a
            new figure.

        Returns
        -------
        Axes | np.ndarray
            An array of the two ``Axes`` for two groups, else the ``Axes``.
        """
        from svy.viz._categorical import draw_ttest

        return draw_ttest(
            self, title=title, xlabel=xlabel, ylabel=ylabel, ax=ax, where="TTest.plot"
        )

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    # ---------------- Presentation ----------------

    def _title(self) -> str:
        if self.groups is None:
            return "One-sample"
        return f"Two-sample ({'paired' if self.paired else 'unpaired'})"

    def _labels(self) -> Mapping[str, VarLabels]:
        return self._by_labels if self.use_labels else {}

    def _group_text(self, level: Category | None) -> str:
        groups = self.groups
        label = groups.label_of(level) if groups is not None and self.use_labels else None
        return _level_text(level) if label is None else label

    def _groups_header(self) -> str:
        groups = self.groups
        assert groups is not None
        a, b = groups.levels
        if self.use_labels and groups.labels is not None:
            a, b = groups.labels
        else:
            a, b = _level_repr(a), _level_repr(b)
        return f"Groups: {groups.var} = [{b} - {a}]"

    def _header(self) -> list[tuple[str, str]]:
        lines = [("", _y_header(self.y, self.pair))]
        if self.groups is None:
            lines.append(("", f"H₀: μ = {_fmt_fixed(self.mean_h0, dec=4)}"))
        else:
            lines.append(("", self._groups_header()))
        if self.by:
            lines.append(("", f"By: {', '.join(self.by)}"))
        if self.where:
            lines.append(("where: ", self.where))
        return lines

    def _domains(self) -> list[tuple[str | None, list[TTestEst], TTestRow]]:
        """Each domain's title, its estimates and its test."""
        out = []
        for row in self.tests:
            title = (
                None
                if self.by is None or row.by_level is None
                else domain_title(self.by, row.by_level, self._labels())
            )
            ests = [e for e in self.estimates if e.by_level == row.by_level]
            out.append((title, ests, row))
        return out

    def _estimate_rows(self, ests: Sequence[TTestEst]) -> list[list[str]]:
        rows = []
        for e in ests:
            cells = [] if self.groups is None else [self._group_text(e.group_level)]
            cells += [_fmt_fixed(getattr(e, k), dec=4) for k in ("est", "se", "cv", "lci", "uci")]
            rows.append(cells)
        return rows

    def _estimate_headers(self, *, plain: bool) -> list[str]:
        numbers = ["Estimate", "Std Err", "CV", "Lower", "Upper"]
        if self.groups is None:
            return numbers
        return [self.groups.var if plain else "Level", *numbers]

    @staticmethod
    def _test_cells(row: TTestRow) -> list[str]:
        return [
            _fmt_fixed(row.diff, dec=4),
            _fmt_fixed(row.t, dec=4),
            _fmt_fixed(row.df, dec=4),
            _fmt_p(row.p_value),
        ]

    def __rich_console__(self, console, options):
        from rich import box
        from rich.rule import Rule
        from rich.table import Table as RTable
        from rich.text import Text

        children: list = []
        for prefix, text in self._header():
            line = Text()
            if prefix:
                line.append(prefix, style="dim")
            line.append(text)
            children.append(line)
        children.append(Text(""))

        for title, ests, row in self._domains():
            if title is not None:
                children.extend([Rule(title=title, style="dim"), Text("")])
            est_tbl = RTable(
                show_header=True,
                header_style="bold",
                box=box.SIMPLE_HEAVY,
                show_edge=True,
                pad_edge=False,
                highlight=False,
                expand=False,
            )
            for i, h in enumerate(self._estimate_headers(plain=False)):
                text = self.groups is not None and i == 0
                est_tbl.add_column(
                    h,
                    justify="left" if text else "right",
                    no_wrap=text,
                    overflow="ellipsis" if text else "fold",
                )
            for cells in self._estimate_rows(ests):
                est_tbl.add_row(*cells)
            stats_tbl = RTable(
                show_header=True,
                header_style="bold",
                box=box.SIMPLE_HEAVY,
                show_edge=True,
                pad_edge=False,
                highlight=False,
                expand=False,
            )
            for h in ("diff", "t", "df", "p_value"):
                stats_tbl.add_column(h, justify="right", overflow="fold")
            stats_tbl.add_row(*self._test_cells(row))
            children.extend([est_tbl, Text(""), Text("Test statistic", style="bold"), stats_tbl])
            if title is not None:
                children.append(Text(""))

        children.extend(Text(n, style="dim") for n in finding_notes(self.findings))
        yield make_panel(
            children, title=f"T-Test: [bold]{self._title()}[/bold]", obj=self, kind="ttest"
        )

    def __plain_str__(self) -> str:
        lines = [f"T-Test: {self._title()}"]
        lines += [f"  {prefix}{text}" for prefix, text in self._header()]
        lines.append("")
        for title, ests, row in self._domains():
            if title is not None:
                lines.append(f"── {title} " + "─" * 40)
            lines.append(
                render_plain_table(self._estimate_headers(plain=True), self._estimate_rows(ests))
            )
            diff, t, df, p = self._test_cells(row)
            lines += [
                "",
                "  Test statistic",
                f"  diff={diff}, t={t}, df={df}, p_value={p} ({self.alternative})",
            ]
            if title is not None:
                lines.append("")
        return "\n".join([*lines, *finding_notes(self.findings)])

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))


# =============================================================================
# Frames (shared with the saved form, which has the same field names)
# =============================================================================

_TEST_COLS = ("est", "se", "lci", "uci", "t", "df", "p_value")
_ESTIMATE_COLS = ("est", "se", "lci", "uci", "cv", "n")


def by_columns(by: Sequence[str] | None, by_level: Sequence[Any] | None, *, tidy: bool) -> dict:
    """A row's domain: a column per ``by`` variable, or ``by``/``by_level`` untidy."""
    if not by or by_level is None:
        return {}
    if tidy:
        return dict(by_cells(by, by_level))
    names, levels = untidy_by(by, by_level)
    return {"by": names, "by_level": levels}


def _group_labels(groups: Any) -> dict[str, VarLabels]:
    """The group's level labels in the shape frames take; empty when it has none."""
    labels = getattr(groups, "labels", None)
    if groups is None or labels is None:
        return {}
    return {groups.var: VarLabels("", dict(zip(groups.levels, labels)))}


def fmi_column(rows: Sequence[Any]) -> tuple[str, ...]:
    """``("fmi",)`` when the rows combine imputations: an unset one, in a saved form, is not a number."""
    return ("fmi",) if any(isinstance(r.fmi, float) for r in rows) else ()


def ttest_frame(
    r: Any,
    component: str = "tests",
    *,
    tidy: bool = True,
    labels: Mapping[str, VarLabels] | None = None,
) -> pl.DataFrame:
    """The frame of a ``TTest`` or its saved form; ``labels`` (by variables) None for codes."""
    import polars as pl

    if component not in ("tests", "estimates"):
        raise EstimationError.invalid_choice(
            where="TTest.to_polars",
            param="component",
            got=component,
            allowed=["tests", "estimates"],
        )
    groups, by = r.groups, r.by
    if component == "tests":
        lead = ["y_var"] + ([] if groups is None else ["group_var"])
        numbers = _TEST_COLS + fmi_column(r.tests)
        if tidy:
            reject_column_clash(by or (), (*lead, *numbers), where="TTest.to_polars")
        rows = []
        for t in r.tests:
            row: dict[str, Any] = {"y_var": r.y}
            if groups is not None:
                row["group_var"] = groups.var
            row |= by_columns(by, t.by_level, tidy=tidy)
            row |= {"est": t.diff, "se": t.se, "lci": t.lci, "uci": t.uci}
            row |= {"t": t.t, "df": t.df, "p_value": t.p_value}
            rows.append(row | ({"fmi": t.fmi} if "fmi" in numbers else {}))
        df = numbers_frame(rows, numbers, lead=lead)
        settings: dict[str, Any] = {"alternative": r.alternative}
        if groups is None:
            settings["mean_h0"] = float(r.mean_h0)
        else:
            settings["paired"] = bool(r.paired)
    else:
        numbers = (*_ESTIMATE_COLS[:-1], *fmi_column(r.estimates), "n")
        if tidy:
            variables = [*(by or ()), *([] if groups is None else [groups.var])]
            reject_column_clash(variables, ("y_var", *numbers), where="TTest.to_polars")
        rows = []
        for e in r.estimates:
            if tidy:
                row = {"y_var": r.y} | by_columns(by, e.by_level, tidy=True)
                if groups is not None:
                    row[groups.var] = e.group_level
            else:
                row = by_columns(by, e.by_level, tidy=False)
                if groups is not None:
                    row |= {"group": groups.var, "group_level": e.group_level}
                row["y"] = r.y
            rows.append(row | {k: getattr(e, k) for k in numbers})
        df = numbers_frame(rows, numbers, lead=["y_var"])
        settings = {}
    if labels is not None:
        if tidy:
            df = with_label_columns(
                df, {**labels, **_group_labels(groups)}, where="TTest.to_polars"
            )
        else:
            df = with_by_labels(df, by or (), labels, tidy=False, where="TTest.to_polars")
            group_labels = _group_labels(groups)
            if group_labels and "group_level" in df.columns:
                (lab,) = group_labels.values()
                values = [_label_of(lab, v) for v in df["group_level"].to_list()]
                df = df.insert_column(
                    df.get_column_index("group_level") + 1, pl.Series("group_level_label", values)
                )
    settings |= {"variance": r.variance, "alpha": float(r.alpha)}
    return with_settings(df, settings, where="TTest.to_polars")
