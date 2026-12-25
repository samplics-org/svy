# src/svy/categorical/ranktest.py
"""
Design-based rank tests for complex survey data (Lumley & Scott 2013, Biometrika 100(4)).

- Two groups: a t-test on the difference in mean rank scores; more: an F test across groups.
- Scores: Kruskal-Wallis (Wilcoxon for two groups), van der Waerden, median, or ``score_fn``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping, Self, Sequence

import msgspec

from svy.categorical.ttest import (
    _fmt_p,
    _level_repr,
    by_columns,
    domain_title,
    fmi_column,
    numbers_frame,
    with_by_labels,
)
from svy.core.types import Category
from svy.errors import EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.estimation.estimate import (
    VarLabels,
    reject_column_clash,
    with_label_columns,
    with_settings,
)
from svy.ui.options import print_option
from svy.ui.printing import finding_notes, make_panel, render_rich_to_str, resolve_width
from svy.utils.formats import _fmt_fixed


if TYPE_CHECKING:
    import polars as pl


# The label a score takes in print: two groups, then more.
_SCORE_NAMES = {
    "kruskal-wallis": ("Wilcoxon", "Kruskal-Wallis"),
    "vander-waerden": ("van der Waerden", "van der Waerden"),
    "median": ("Median", "Median"),
}


class RankTestRow(msgspec.Struct, kw_only=True, frozen=True):
    """A domain's test: two groups fill ``diff`` to ``df``, more fill ``f`` to ``df_den``."""

    by_level: tuple[Category, ...] | None = None
    levels: tuple[Category, ...]  # the levels compared, in the order ``diff`` takes them
    diff: float | None = None
    se: float | None = None
    lci: float | None = None
    uci: float | None = None
    t: float | None = None
    df: float | None = None
    f: float | None = None
    df_num: float | None = None
    df_den: float | None = None
    p_value: float
    fmi: float | None = None  # fraction of missing information, two groups with imputations

    @property
    def _two_sample(self) -> bool:
        return self.f is None


class RankTest(msgspec.Struct, kw_only=True, frozen=True):
    """A design-based rank test of ``y`` across the levels of ``group``, one row of ``tests`` per domain."""

    __getattr__ = guided_getattr("RankTest", "RankTest")

    y: str
    group: str
    levels: tuple[Category, ...]  # in the analysis domain
    level_labels: tuple[str, ...] | None = None  # value labels of `levels`; None prints codes
    score: str  # the score= name, or score_fn's name
    alternative: Literal["two-sided", "less", "greater"] = "two-sided"  # two groups only
    alpha: float = 0.05
    variance: str = "Taylor"  # or the replicate method; "... + MI" when imputations are combined
    where: str | None = None
    by: tuple[str, ...] | None = None
    tests: list[RankTestRow] = []
    #: What the call found that bears on the result (e.g. DOMAIN_SINGLETON_PSU).
    findings: tuple[SvyWarning, ...] = ()
    _by_labels: dict[str, VarLabels] = {}
    _use_labels: bool | None = None

    def style(self, *, use_labels: bool | None = None) -> RankTest:
        """A copy that prints labels (True) or codes (False); the result is unchanged."""
        if use_labels is None:
            return self
        if not isinstance(use_labels, bool):
            raise EstimationError.invalid_type(
                where="RankTest.style", param="use_labels", got=use_labels, expected="bool"
            )
        return msgspec.structs.replace(self, _use_labels=use_labels)

    @property
    def use_labels(self) -> bool:
        return print_option("use_labels") if self._use_labels is None else self._use_labels

    def to_polars(self, *, tidy: bool = True, use_labels: bool | None = None) -> pl.DataFrame:
        """One row per domain, with the columns of the test that ran."""
        labels = (
            self._by_labels if (self.use_labels if use_labels is None else use_labels) else None
        )
        return ranktest_frame(self, tidy=tidy, labels=labels)

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    # ---------------- Presentation ----------------

    def _two_sample(self) -> bool:
        return all(r._two_sample for r in self.tests) if self.tests else len(self.levels) == 2

    def _title(self) -> str:
        two = self._two_sample()
        name = _SCORE_NAMES.get(self.score, (self.score, self.score))[0 if two else 1]
        return f"{'Two' if two else 'K'}-sample ({name})"

    def _level_text(self, level: Category) -> str:
        if self.use_labels and self.level_labels is not None:
            label = dict(zip(self.levels, self.level_labels)).get(level)
            if label is not None:
                return label
        return _level_repr(level)

    def _header(self) -> list[tuple[str, str]]:
        lines = [("", f"Y = {self.y!r}")]
        if self._two_sample() and len(self.levels) == 2:
            a, b = (self._level_text(v) for v in self.levels)
            lines.append(("", f"Groups: {self.group} = [{b} - {a}]"))
        else:
            lines.append(("", f"Groups: {self.group} ({len(self.levels)} levels)"))
        if self.by:
            lines.append(("", f"By: {', '.join(self.by)}"))
        if self.where:
            lines.append(("where: ", self.where))
        return lines

    def _pair_line(self, row: RankTestRow) -> str | None:
        """The pair a domain compared, when it is not the whole group's."""
        if not row._two_sample or tuple(row.levels) == tuple(self.levels):
            return None
        a, b = (self._level_text(v) for v in row.levels)
        return f"Groups: {self.group} = [{b} - {a}]"

    def _domain_title(self, row: RankTestRow) -> str | None:
        if self.by is None or row.by_level is None:
            return None
        return domain_title(self.by, row.by_level, self._by_labels if self.use_labels else {})

    @staticmethod
    def _stats(row: RankTestRow) -> tuple[list[str], list[str]]:
        if row._two_sample:
            headers = ["diff", "t", "df", "p_value"]
            cells = [_fmt_fixed(row.diff, dec=4), _fmt_fixed(row.t, dec=4)]
            cells += [_fmt_fixed(row.df, dec=4), _fmt_p(row.p_value)]
            return headers, cells
        ndf = int(row.df_num or 0)
        chisq = float(row.f or 0.0) * ndf
        cells = [str(ndf), _fmt_fixed(chisq, dec=4), _fmt_fixed(row.f, dec=4), _fmt_p(row.p_value)]
        return ["df", "Chisq", "F", "p_value"], cells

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
        for row in self.tests:
            title = self._domain_title(row)
            if title is not None:
                children.extend([Rule(title=title, style="dim"), Text("")])
            if (pair := self._pair_line(row)) is not None:
                children.append(Text(pair))
            headers, cells = self._stats(row)
            tbl = RTable(
                show_header=True,
                header_style="bold",
                box=box.SIMPLE_HEAVY,
                show_edge=True,
                pad_edge=False,
                highlight=False,
                expand=False,
            )
            for h in headers:
                tbl.add_column(h, justify="right", overflow="fold")
            tbl.add_row(*cells)
            children.extend([Text("Test statistic", style="bold"), tbl])
            if title is not None:
                children.append(Text(""))
        children.extend(Text(n, style="dim") for n in finding_notes(self.findings))
        title = f"Rank Test: [bold]{self._title()}[/bold]"
        yield make_panel(children, title=title, obj=self, kind="ranktest")

    def __plain_str__(self) -> str:
        lines = [f"Rank Test: {self._title()}"]
        lines += [f"  {prefix}{text}" for prefix, text in self._header()]
        lines.append("")
        for row in self.tests:
            title = self._domain_title(row)
            if title is not None:
                lines.append(f"── {title} " + "─" * 40)
            if (pair := self._pair_line(row)) is not None:
                lines.append(f"  {pair}")
            headers, cells = self._stats(row)
            stats = ", ".join(f"{h}={c}" for h, c in zip(headers, cells))
            if row._two_sample:
                stats += f" ({self.alternative})"
            lines += ["  Test statistic", f"  {stats}"]
            if title is not None:
                lines.append("")
        return "\n".join([*lines, *finding_notes(self.findings)])

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))


# =============================================================================
# Frame (shared with the saved form, which has the same field names)
# =============================================================================

_TWO = ("est", "se", "lci", "uci", "t", "df")
_K = ("f", "df_num", "df_den")


def ranktest_frame(
    r: Any, *, tidy: bool = True, labels: Mapping[str, VarLabels] | None = None
) -> pl.DataFrame:
    """The frame of a ``RankTest`` or its saved form; ``labels`` (by variables) None for codes."""
    two = any(t.f is None for t in r.tests)
    k = any(t.f is not None for t in r.tests)
    numbers = (_TWO if two or not k else ()) + (_K if k else ()) + ("p_value",)
    numbers += fmi_column(r.tests)
    if tidy:
        lead = ("y_var", "group_var")
        reject_column_clash(r.by or (), (*lead, *numbers), where="RankTest.to_polars")
    rows = []
    for t in r.tests:
        row: dict[str, Any] = {"y_var": r.y, "group_var": r.group}
        row |= by_columns(r.by, t.by_level, tidy=tidy)
        values = {"est": t.diff, "se": t.se, "lci": t.lci, "uci": t.uci, "t": t.t, "df": t.df}
        values |= {"f": t.f, "df_num": t.df_num, "df_den": t.df_den, "p_value": t.p_value}
        values["fmi"] = t.fmi
        rows.append(row | {c: values[c] for c in numbers})
    df = numbers_frame(rows, numbers, lead=["y_var", "group_var"])
    if labels is not None:
        if tidy:
            df = with_label_columns(df, labels, where="RankTest.to_polars")
        else:
            df = with_by_labels(df, r.by or (), labels, tidy=False, where="RankTest.to_polars")
    settings: dict[str, Any] = {"score": r.score}
    if two or not k:
        settings["alternative"] = r.alternative
    settings |= {"variance": r.variance, "alpha": float(r.alpha)}
    return with_settings(df, settings, where="RankTest.to_polars")
