# src/svy/glm/ordinal.py
"""Result container for ordinal (cumulative link) regression."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import msgspec
import numpy as np
import polars as pl

from msgspec import field

from svy.core.containers import FDist
from svy.errors import Code, ModelError
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.glm._parallel import ParallelInputs
from svy.glm.glm import (
    RATIO_LINKS,
    FitRows,
    GLMCoef,
    _print_width,
    _ratio_labels,
    coef_frame,
    coef_plain_table,
    coef_rich_table,
    combined_row,
    imputations_text,
    model_stats_frame,
    term_wald,
)
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    make_panel,
    render_rich_to_str,
    resolve_width,
)
from svy.utils.experimental import experimental
from svy.utils.formats import _fmt_fixed, _fmt_level, _fmt_p, _fmt_smart


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.core.result_list import ResultList
    from svy.core.terms import Cat
    from svy.estimation.contrast import Contrast, ContrastExpr
    from svy.glm.margins import GLMMargins
    from svy.glm.parallel import ParallelTest
    from svy.glm.prediction import GLMPred


# exp(beta) is a cumulative odds ratio only on the logit scale; cut points never.
ORDINAL_RATIO_LINKS: dict[str, tuple[str, str]] = {"logit": RATIO_LINKS["logit"]}

_EXP_NOTE = (
    "Std.Err., t and P>|t| are on the link scale; the interval is exp() of the "
    "link-scale bounds. Cut points stay on the link scale."
)


class OrdinalStats(msgspec.Struct, frozen=True):
    """Model-level statistics of an ordinal fit; the Wald tests are on the slopes."""

    n: int
    wald: FDist
    wald_adj: FDist
    deviance: float | None  # -2 sum(w l) / mean(w), as R's svyolr; None over imputations
    iterations: int | None
    converged: bool


@experimental
class OrdinalFit(msgspec.Struct, frozen=True):
    """A fitted cumulative link model: slopes, cut points and model statistics.

    The model is ``F^-1 P(Y <= j) = kappa_j - x'beta``, R ``svyolr``'s and Stata
    ``ologit``'s sign convention: a positive slope moves mass to higher levels.
    """

    __getattr__ = guided_getattr("OrdinalFit", "OrdinalFit")

    y: str
    link: str
    #: The outcome's levels, lowest first.
    levels: tuple[Any, ...]
    stats: OrdinalStats
    coefs: list[GLMCoef] = field(default_factory=list)
    #: One per adjacent pair of levels, named as R names them (``"1|2"``).
    cuts: list[GLMCoef] = field(default_factory=list)
    #: Over the slopes, then the cut points.
    covariance: np.ndarray | None = None
    offset: str | None = None
    alpha: float = 0.05
    variance: str = "Taylor"  # or the replicate method
    where: str | None = None
    findings: tuple[SvyWarning, ...] = ()
    _term_info: dict | None = None
    _level_labels: dict | None = None  # outcome level -> printed label
    _rows: FitRows | None = None
    _parallel: ParallelInputs | None = None
    _exponentiate: bool = False
    _decimals: int | None = None
    _print_width: int | None = None
    _fits: tuple[OrdinalFit, ...] = ()  # one per imputation, when combined

    def style(
        self,
        *,
        exponentiate: bool | None = None,
        decimals: int | None = None,
        print_width: int | None = None,
    ) -> OrdinalFit:
        """A copy that prints with these settings; the fit itself is unchanged.

        ``exponentiate=True`` shows the slopes as cumulative odds ratios, exp(beta)
        and exp(CI); it raises for links other than ``logit``. Cut points are
        never exponentiated.
        """
        changes: dict[str, Any] = {}
        if exponentiate is not None:
            if exponentiate:
                _ratio_labels(self.link, ORDINAL_RATIO_LINKS, where="OrdinalFit.style")
            changes["_exponentiate"] = bool(exponentiate)
        if decimals is not None:
            if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
                raise ModelError.invalid_type(
                    where="OrdinalFit.style",
                    param="decimals",
                    got=decimals,
                    expected="an int >= 0",
                )
            changes["_decimals"] = decimals
        if print_width is not None:
            changes["_print_width"] = _print_width(print_width, where="OrdinalFit.style")
        return msgspec.structs.replace(self, **changes) if changes else self

    def _dec(self) -> int:
        if self._decimals is not None:
            return self._decimals
        every = print_option("decimals")
        return 5 if every is None else every

    def _add_findings(self, found: Sequence[SvyWarning]) -> OrdinalFit:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    def _ci_headers(self) -> tuple[str, str]:
        return f"[{_fmt_level(self.alpha / 2)}", f"{_fmt_level(1 - self.alpha / 2)}]"

    # --- Contrasts & term tests ---

    def keys(self) -> list[str]:
        """Contrast keys: the slopes' names, then the cut points', in covariance order."""
        return [c.term for c in self.coefs] + [c.term for c in self.cuts]

    def _coef_rows(self) -> list[GLMCoef]:
        return [*self.coefs, *self.cuts]

    def _estimates(self) -> list[float]:
        return [c.est for c in self._coef_rows()]

    def _design_df(self) -> float:
        if self._fits:
            return min(f._design_df() for f in self._fits)
        return float(self.cuts[0].wald.df)  # type: ignore[union-attr]

    def contrast(
        self, contrasts: Mapping[Any, Any] | ContrastExpr, *, alpha: float | None = None
    ) -> Contrast:
        """Estimate linear contrasts between coefficients, cut points included.

        ``contrasts`` is a contrast expression over the names in ``keys()``, a
        sparse ``{name: coef}`` dict, or several named contrasts. Inference is
        t-based on the fit's design df; ``alpha=None`` uses the fit's.
        """
        from svy.estimation.contrast import linear_contrast
        from svy.glm._imputed import pooled_of
        from svy.utils.checks import validate_alpha

        alpha = self.alpha if alpha is None else validate_alpha(alpha, where="OrdinalFit.contrast")
        return linear_contrast(
            self.keys(),
            np.array(self._estimates(), dtype=float),
            self.covariance,
            contrasts,
            df=self._design_df(),
            alpha=alpha,
            variance=self.variance,
            pooled=pooled_of(self),
        )

    def term_test(self, term: str | Cat) -> FDist:
        """Joint Wald test that every slope of a model term is zero, on (q, design df).

        ``term`` is a predictor as passed to ``ordinal`` -- a continuous column, a
        categorical (by name, ``Cat`` or ``Ord``) -- or one exact coefficient name.
        """
        from svy.glm._imputed import pooled_of

        name = getattr(term, "name", term)
        if not isinstance(name, str):
            raise ModelError.invalid_type(
                where="OrdinalFit.term_test", param="term", got=term, expected="a str or Cat"
            )
        return term_wald(
            name,
            names=self.keys(),
            est=self._estimates(),
            covariance=self.covariance,
            term_info=self._term_info,
            df_den=self._design_df,
            where="OrdinalFit.term_test",
            pooled=pooled_of(self),
        )

    def _alpha(self, alpha: float | None, *, where: str) -> float:
        from svy.utils.checks import validate_alpha

        return self.alpha if alpha is None else validate_alpha(alpha, where=where)

    # --- Predictions & margins ---

    def predict(self, new_data: pl.DataFrame, *, alpha: float | None = None) -> GLMPred:
        """
        The probability of every outcome level over ``new_data``, with delta-method
        SEs and t intervals on the fit's design df.

        Long format: one row per (row of ``new_data``, level), the level varying
        fastest, in ``level``. ``alpha=None`` uses the fit's.
        """
        from svy.glm.prediction import predict_levels

        return predict_levels(self, new_data, alpha=self._alpha(alpha, where="OrdinalFit.predict"))

    def margins(
        self,
        at: dict[str | tuple[str, ...], list | None] | None = None,
        variables: str | Sequence[str] | None = None,
        *,
        outcome: Any = None,
        alpha: float | None = None,
    ) -> GLMMargins | ResultList[GLMMargins]:
        """
        Predictive margins or average marginal effects on each outcome level's
        probability, as ``GLMFit.margins`` takes ``at`` and ``variables``.

        ``outcome`` selects levels, by code or value label, one or a list;
        None means all. Rows carry their level in ``outcome``, varying fastest.
        """
        from svy.glm.margins import margins

        return margins(
            self,
            at=at,
            variables=variables,
            alpha=self._alpha(alpha, where="OrdinalFit.margins"),
            keep=self._outcome_positions(outcome),
        )

    def _outcome_positions(self, outcome: Any) -> list[int]:
        """Positions in ``levels`` of the selected outcomes, in level order."""
        if outcome is None:
            return list(range(len(self.levels)))
        wanted = list(outcome) if isinstance(outcome, (list, tuple)) else [outcome]
        labels = self._level_labels or {}
        keep: set[int] = set()
        unknown = []
        for item in wanted:
            pos = [i for i, lv in enumerate(self.levels) if _same(lv, item)]
            pos = pos or [i for i, lv in enumerate(self.levels) if labels.get(lv) == item]
            if pos:
                keep.update(pos)
            else:
                unknown.append(item)
        if unknown or not wanted:
            raise ModelError.ValueError(
                title="Unknown outcome level",
                detail=(
                    f"outcome={outcome!r} names no level of {self.y!r}: {unknown!r} "
                    f"is neither a level nor a level's label."
                    if unknown
                    else "outcome= selects no level."
                ),
                code=Code.MARGINS_UNKNOWN_OUTCOME,
                where="OrdinalFit.margins",
                param="outcome",
                got=unknown or outcome,
                expected=list(self.levels),
                hint="Pass levels by code or value label, or None for every level.",
            )
        return sorted(keep)

    @experimental
    def parallel_test(self) -> ParallelTest:
        """
        The design-based parallel-lines (Brant) test: are the slopes the same at
        every cut?

        Refits the model as J - 1 binary splits ``Y <= j`` vs ``Y > j`` with the
        fit's link, design, domain and variance method, and tests each term's slope
        differences between adjacent cuts by a Wald F, jointly for all slopes in
        the row ``_all_``. Replication refits every split under each replicate
        weight.
        """
        from svy.glm._parallel import parallel_test

        return parallel_test(self)

    def to_polars(
        self,
        *,
        component: Literal["coefs", "cuts", "stats"] = "coefs",
        exponentiate: bool = False,
    ) -> pl.DataFrame:
        """
        One row per slope, per cut point (``component="cuts"``), or one row of
        model statistics (``component="stats"``).

        ``exponentiate=True`` gives the slopes as cumulative odds ratios, with
        exp() of the link-scale bounds; ``se``, ``t`` and the p-value stay on
        the link scale. Logit only, and never for cut points.
        """
        return ordinal_frame(self, component=component, exponentiate=exponentiate)

    @experimental
    def plot(
        self,
        *,
        exponentiate: bool | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw the slopes as dots with their confidence intervals as lines.

        A dashed line marks no effect: 0, or 1 for ratios, which go on a log
        axis. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        exponentiate : bool | None
            Draw cumulative odds ratios. None follows ``style()``.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._coefs import draw_coefs

        ratio = self._exponentiate if exponentiate is None else exponentiate
        return draw_coefs(
            self,
            value_title=self._value_title(ratio),
            exponentiate=ratio,
            intercept=False,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="OrdinalFit.plot",
        )

    def _value_title(self, ratio: bool) -> str:
        header = "Coefficient"
        if ratio:
            header = _ratio_labels(self.link, ORDINAL_RATIO_LINKS, where="OrdinalFit.plot")[1]
        return f"{header} for {self.y}"

    # --- Printing ---

    def _stats_rows(self, dec: int) -> list[tuple[str, str, str, str]]:
        st = self.stats
        if self._fits:
            head = [combined_row(self)]
        else:
            head = [
                ("Observations", str(st.n), "Deviance", _fmt_smart(st.deviance)),
                ("DF Residuals", str(st.wald.df_den), "Iterations", str(st.iterations)),
            ]
        return [
            *head,
            (
                "F-stat (adj)",
                _fmt_fixed(st.wald_adj.value, dec=dec),
                "Prob (F-adj)",
                _fmt_p(st.wald_adj.p_value),
            ),
        ]

    def _coef_header(self) -> str:
        if not self._exponentiate:
            return "Coef."
        return _ratio_labels(self.link, ORDINAL_RATIO_LINKS, where="OrdinalFit")[1]

    def _title(self) -> str:
        return f"GLM: Ordinal ({self.link})"

    def __rich_console__(self, console, options):
        yield from self._render_panel()

    def _render_panel(self) -> Any:
        from rich.console import Group
        from rich.table import Table as RTable
        from rich.text import Text

        dec = self._dec()
        stats_grid = RTable.grid(padding=(0, 2))
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")
        for r in self._stats_rows(dec):
            stats_grid.add_row(*r)

        parts: list[Any] = [Text(f"Modeling: {self.y}", style="dim")]
        if self.where:
            where_text = Text()
            where_text.append("where: ", style="dim")
            where_text.append(self.where)
            parts.append(where_text)
        parts += [Text(""), stats_grid, Text("")]
        if self.coefs:
            parts.append(
                coef_rich_table(
                    self.coefs,
                    alpha=self.alpha,
                    dec=dec,
                    ci_headers=self._ci_headers(),
                    coef_header=self._coef_header(),
                    exponentiate=self._exponentiate,
                )
            )
        parts += [
            Text("Cut points", style="bold"),
            coef_rich_table(self.cuts, alpha=self.alpha, dec=dec, ci_headers=self._ci_headers()),
        ]
        if self._exponentiate:
            parts.append(Text(_EXP_NOTE, style="dim"))
        parts.extend(Text(n, style="dim") for n in finding_notes(self.findings))
        yield make_panel([Group(*parts)], title=self._title(), obj=self, kind="estimate")

    def __plain_str__(self) -> str:
        dec = self._dec()
        _L, _V, _R = 13, 12, 13

        def _row(lbl, val, rbl, rval):
            return f"  {lbl:<{_L}}: {str(val):<{_V}}  {rbl:<{_R}}: {rval}".rstrip()

        lines = [self._title(), f"  Modeling : {self.y}"]
        if self.where:
            lines.append(f"  where    : {self.where}")
        lines += [_row(*r) for r in self._stats_rows(dec)]
        if self.coefs:
            lines += ["", "Coefficients:"]
            lines.append(
                coef_plain_table(
                    self.coefs,
                    dec=dec,
                    ci_headers=self._ci_headers(),
                    coef_header=self._coef_header(),
                    exponentiate=self._exponentiate,
                )
            )
        lines += ["", "Cut points:"]
        lines.append(coef_plain_table(self.cuts, dec=dec, ci_headers=self._ci_headers()))
        if self._exponentiate:
            lines.append(_EXP_NOTE)
        lines.extend(finding_notes(self.findings))
        return "\n".join(lines)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        return (
            f"OrdinalFit(y={self.y!r}, link={self.link!r}, n={self.stats.n}, "
            f"coefs={len(self.coefs)}, cuts={len(self.cuts)}{imputations_text(self)})"
        )


def _same(level: Any, item: Any) -> bool:
    # True == 1 in Python; a bool never names a numeric level.
    return isinstance(item, bool) == isinstance(level, bool) and level == item


def ordinal_frame(r: Any, *, component: str = "coefs", exponentiate: bool = False) -> pl.DataFrame:
    """The tables of an ``OrdinalFit``, shared with its serialized form (same field names)."""
    where = "OrdinalFit.to_polars"
    if component not in ("coefs", "cuts", "stats"):
        raise ModelError.invalid_choice(
            where=where, param="component", got=component, allowed=["coefs", "cuts", "stats"]
        )
    if component == "stats":
        return _stats_frame(r)
    if component == "cuts":
        if exponentiate:
            raise ModelError.ValueError(
                title="Not a ratio",
                detail="exponentiate=True applies to the slopes: a cut point is a threshold "
                "on the link scale, and exp() of it is not a ratio.",
                code=Code.EXPONENTIATE_NOT_RATIO,
                where=where,
                param="exponentiate",
                got=True,
                hint="Leave exponentiate=False for component='cuts'.",
            )
        return coef_frame(r.y, r.cuts, _settings(r), where=where)
    est_col = _ratio_labels(r.link, ORDINAL_RATIO_LINKS, where=where)[0] if exponentiate else "est"
    return coef_frame(
        r.y, r.coefs, _settings(r), est_col=est_col, exponentiate=exponentiate, where=where
    )


def _stats_frame(r: Any) -> pl.DataFrame:
    return model_stats_frame(r.y, r.stats, _settings(r), where="OrdinalFit.to_polars")


def _settings(r: Any) -> dict[str, Any]:
    return {
        "link": r.link,
        "where": getattr(r, "where", None),
        "variance": r.variance,
        "alpha": float(r.alpha),
    }
