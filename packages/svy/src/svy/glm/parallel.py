# src/svy/glm/parallel.py
"""Result container for the parallel-lines test of an ordinal fit."""

from __future__ import annotations

from typing import Any, Sequence

import msgspec
import polars as pl

from msgspec import field

from svy.core.containers import FDist
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.estimation.estimate import with_settings
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    make_panel,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
)
from svy.utils.experimental import experimental
from svy.utils.formats import _fmt_fixed, _fmt_p


ALL_TERMS = "_all_"

_HEADERS = ("Term", "df", "F", "df den", "P>F", "F (adj)", "df den (adj)", "P>F (adj)")


class ParallelTestRow(msgspec.Struct, frozen=True):
    """The Wald test that a term's slopes are equal at every cut."""

    term: str  # "_all_" tests every slope at once
    wald: FDist  # on (q, d)
    wald_adj: FDist  # F (d - q + 1) / d on (q, d - q + 1)


@experimental
class ParallelTest(msgspec.Struct, frozen=True):
    """
    The design-based parallel-lines (Brant) test of an ordinal fit.

    Each row is the Wald test that a term's slopes are the same in the J - 1
    binary fits ``Y <= j`` vs ``Y > j`` (one per cut, with the fit's link):
    q = (J - 2) contrasts per slope, k (J - 2) for the overall row ``_all_``.
    The unadjusted F is on (q, d) and the adjusted ``F (d - q + 1) / d`` on
    (q, d - q + 1), d being the design df. A small p-value says the slopes
    differ across the cuts.
    """

    __getattr__ = guided_getattr("ParallelTest", "ParallelTest")

    y: str
    link: str
    tests: list[ParallelTestRow] = field(default_factory=list)
    variance: str = "Taylor"  # or the replicate method
    where: str | None = None
    findings: tuple[SvyWarning, ...] = ()

    def _add_findings(self, found: Sequence[SvyWarning]) -> ParallelTest:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    def to_polars(self) -> pl.DataFrame:
        """One row per term, the overall test (``term == "_all_"``) first."""
        return parallel_frame(self)

    # --- Printing ---

    def _rows(self) -> list[list[str]]:
        every = print_option("decimals")
        dec = 5 if every is None else every
        return [
            [
                "All" if t.term == ALL_TERMS else t.term,
                f"{t.wald.df_num:g}",
                _fmt_fixed(t.wald.value, dec=dec),
                f"{t.wald.df_den:g}",
                _fmt_p(t.wald.p_value),
                _fmt_fixed(t.wald_adj.value, dec=dec),
                f"{t.wald_adj.df_den:g}",
                _fmt_p(t.wald_adj.p_value),
            ]
            for t in self.tests
        ]

    def _title(self) -> str:
        return f"Parallel-lines test ({self.link})"

    def __rich_console__(self, console, options):
        from rich import box
        from rich.console import Group
        from rich.table import Table as RTable
        from rich.text import Text

        tbl = RTable(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        for i, h in enumerate(_HEADERS):
            tbl.add_column(h, justify="left" if i == 0 else "right")
        for r in self._rows():
            tbl.add_row(*r)

        parts: list[Any] = [Text(f"Modeling: {self.y}", style="dim")]
        if self.where:
            where_text = Text()
            where_text.append("where: ", style="dim")
            where_text.append(self.where)
            parts.append(where_text)
        parts += [Text(""), tbl]
        parts.extend(Text(n, style="dim") for n in finding_notes(self.findings))
        yield make_panel([Group(*parts)], title=self._title(), obj=self, kind="estimate")

    def __plain_str__(self) -> str:
        lines = [self._title(), f"  Modeling : {self.y}"]
        if self.where:
            lines.append(f"  where    : {self.where}")
        lines += [
            "",
            render_plain_table(_HEADERS, self._rows(), numeric_headers=frozenset(_HEADERS[1:])),
        ]
        lines.extend(finding_notes(self.findings))
        return "\n".join(lines)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        return f"ParallelTest(y={self.y!r}, link={self.link!r}, tests={len(self.tests)})"


def parallel_frame(r: Any) -> pl.DataFrame:
    """The table of a ``ParallelTest``, shared with its serialized form (same field names)."""
    rows = [
        {
            "term": t.term,
            "y_var": r.y,
            "df_num": t.wald.df_num,
            "f": t.wald.value,
            "df_den": t.wald.df_den,
            "p": t.wald.p_value,
            "f_adj": t.wald_adj.value,
            "df_den_adj": t.wald_adj.df_den,
            "p_adj": t.wald_adj.p_value,
        }
        for t in r.tests
    ]
    schema = {"term": pl.String, "y_var": pl.String} | dict.fromkeys(
        ("df_num", "f", "df_den", "p", "f_adj", "df_den_adj", "p_adj"), pl.Float64
    )
    df = pl.DataFrame(rows, schema=schema)
    settings = {"link": r.link, "where": r.where, "variance": r.variance}
    return with_settings(df, settings, where="ParallelTest.to_polars")
