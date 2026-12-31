# src/svy/glm/multinomial.py
"""Result container for multinomial (baseline-category logit) regression."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import msgspec
import numpy as np
import polars as pl

from msgspec import field

from svy.core.containers import FDist
from svy.errors import ModelError
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.estimation.estimate import with_settings
from svy.glm.glm import (
    FitRows,
    GLMCoef,
    _print_width,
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
    from svy.glm.prediction import GLMPred


_EXP_NOTE = (
    "Relative-risk ratios against the base outcome. Std.Err., t and P>|t| are on the "
    "log scale; the interval is exp() of the log-scale bounds."
)


class MultinomialStats(msgspec.Struct, frozen=True):
    """Model-level statistics of a multinomial fit; the Wald tests are on the slopes."""

    n: int
    wald: FDist
    wald_adj: FDist
    deviance: float | None  # -2 sum(w l) / mean(w); None over imputations
    iterations: int | None
    converged: bool


@experimental
class MultinomialFit(msgspec.Struct, frozen=True):
    """A fitted baseline-category logit: one equation per outcome level but the base.

    The model is ``log P(Y = j) / P(Y = b) = x'beta_j``, Stata ``mlogit``'s:
    ``exp(beta_j)`` is a relative-risk ratio of level ``j`` against the base.
    """

    __getattr__ = guided_getattr("MultinomialFit", "MultinomialFit")

    y: str
    #: The base outcome level, whose equation is fixed at zero.
    base: Any
    #: The outcome's levels, the base among them, in ``Cat`` order.
    levels: tuple[Any, ...]
    stats: MultinomialStats
    #: Non-base outcome level -> its equation's coefficients, the intercept first.
    coefs: dict[Any, list[GLMCoef]] = field(default_factory=dict)
    #: Over the coefficients in ``keys()`` order.
    covariance: np.ndarray | None = None
    alpha: float = 0.05
    variance: str = "Taylor"  # or the replicate method
    where: str | None = None
    findings: tuple[SvyWarning, ...] = ()
    _term_info: dict | None = None
    _level_labels: dict | None = None  # outcome level -> printed label
    _rows: FitRows | None = None
    _exponentiate: bool = False
    _decimals: int | None = None
    _print_width: int | None = None
    _fits: tuple[MultinomialFit, ...] = ()  # one per imputation, when combined

    def style(
        self,
        *,
        exponentiate: bool | None = None,
        decimals: int | None = None,
        print_width: int | None = None,
    ) -> MultinomialFit:
        """A copy that prints with these settings; the fit itself is unchanged.

        ``exponentiate=True`` shows relative-risk ratios, exp(beta) and exp(CI).
        """
        changes: dict[str, Any] = {}
        if exponentiate is not None:
            changes["_exponentiate"] = bool(exponentiate)
        if decimals is not None:
            if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
                raise ModelError.invalid_type(
                    where="MultinomialFit.style",
                    param="decimals",
                    got=decimals,
                    expected="an int >= 0",
                )
            changes["_decimals"] = decimals
        if print_width is not None:
            changes["_print_width"] = _print_width(print_width, where="MultinomialFit.style")
        return msgspec.structs.replace(self, **changes) if changes else self

    def _dec(self) -> int:
        if self._decimals is not None:
            return self._decimals
        every = print_option("decimals")
        return 5 if every is None else every

    def _add_findings(self, found: Sequence[SvyWarning]) -> MultinomialFit:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    def _ci_headers(self) -> tuple[str, str]:
        return f"[{_fmt_level(self.alpha / 2)}", f"{_fmt_level(1 - self.alpha / 2)}]"

    def _outcome_text(self, outcome: Any) -> str:
        labels = self._level_labels or {}
        return str(labels.get(outcome, outcome))

    # --- Contrasts & term tests ---

    def keys(self) -> list[tuple[Any, str]]:
        """Contrast keys: (outcome, term) per coefficient, in covariance order."""
        return [(outcome, c.term) for outcome, rows in self.coefs.items() for c in rows]

    def _coef_rows(self) -> list[GLMCoef]:
        return [c for rows in self.coefs.values() for c in rows]

    def _estimates(self) -> list[float]:
        return [c.est for c in self._coef_rows()]

    def _design_df(self) -> float:
        if self._fits:
            return min(f._design_df() for f in self._fits)
        return float(self._coef_rows()[0].wald.df)  # type: ignore[union-attr]

    def _aliases(self) -> list[tuple[tuple[str, str], int]]:
        """(outcome label, term) for each coefficient, so a key may name the level by label."""
        if not self._level_labels:
            return []
        return [((self._outcome_text(o), t), i) for i, (o, t) in enumerate(self.keys())]

    def contrast(
        self, contrasts: Mapping[Any, Any] | ContrastExpr, *, alpha: float | None = None
    ) -> Contrast:
        """Estimate linear contrasts between coefficients, across equations too.

        ``contrasts`` is a contrast expression over the keys in ``keys()``
        (``svy.estd(outcome, term)``), a sparse ``{(outcome, term): coef}``
        dict, or several named contrasts. Inference is t-based on the fit's
        design df; ``alpha=None`` uses the fit's.
        """
        from svy.estimation.contrast import linear_contrast
        from svy.glm._imputed import pooled_of
        from svy.utils.checks import validate_alpha

        where = "MultinomialFit.contrast"
        alpha = self.alpha if alpha is None else validate_alpha(alpha, where=where)
        return linear_contrast(
            self.keys(),
            np.array(self._estimates(), dtype=float),
            self.covariance,
            contrasts,
            df=self._design_df(),
            alpha=alpha,
            variance=self.variance,
            aliases=self._aliases(),
            pooled=pooled_of(self),
        )

    def term_test(self, term: str | Cat) -> FDist:
        """Joint Wald test that a model term is zero in every equation, on (q, design df).

        ``term`` is a predictor as passed to ``multinomial`` -- a continuous
        column, a categorical (by name, ``Cat`` or ``Ord``) -- or one exact
        coefficient name; q counts its coefficients over all equations, as
        Stata's ``test`` after ``mlogit``.
        """
        from svy.glm._imputed import pooled_of

        name = getattr(term, "name", term)
        if not isinstance(name, str):
            raise ModelError.invalid_type(
                where="MultinomialFit.term_test", param="term", got=term, expected="a str or Cat"
            )
        return term_wald(
            name,
            names=[c.term for c in self._coef_rows()],
            est=self._estimates(),
            covariance=self.covariance,
            term_info=self._term_info,
            df_den=self._design_df,
            where="MultinomialFit.term_test",
            pooled=pooled_of(self),
        )

    def _alpha(self, alpha: float | None, *, where: str) -> float:
        from svy.utils.checks import validate_alpha

        return self.alpha if alpha is None else validate_alpha(alpha, where=where)

    # --- Predictions & margins ---

    def predict(self, new_data: pl.DataFrame, *, alpha: float | None = None) -> GLMPred:
        """
        The probability of every outcome level, the base included, over ``new_data``,
        with delta-method SEs and t intervals on the fit's design df.

        Long format: one row per (row of ``new_data``, level), the level varying
        fastest, in ``level``. ``alpha=None`` uses the fit's.
        """
        from svy.glm.prediction import predict_levels

        where = "MultinomialFit.predict"
        return predict_levels(self, new_data, alpha=self._alpha(alpha, where=where))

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

        ``outcome`` selects levels, the base among them, by code or value label,
        one or a list; None means all. Rows carry their level in ``outcome``,
        varying fastest.
        """
        from svy.glm._response import outcome_positions
        from svy.glm.margins import margins

        where = "MultinomialFit.margins"
        return margins(
            self,
            at=at,
            variables=variables,
            alpha=self._alpha(alpha, where=where),
            keep=outcome_positions(self, outcome, where=where),
        )

    def to_polars(
        self,
        *,
        component: Literal["coefs", "stats"] = "coefs",
        exponentiate: bool = False,
    ) -> pl.DataFrame:
        """
        One row per coefficient, with its ``outcome``, or one row of model
        statistics (``component="stats"``).

        ``exponentiate=True`` gives relative-risk ratios, with exp() of the
        log-scale bounds; ``se``, ``t`` and the p-value stay on the log scale.
        """
        return multinomial_frame(self, component=component, exponentiate=exponentiate)

    @experimental
    def plot(
        self,
        *,
        rows: str | None = None,
        facet: str | None = None,
        group: str | None = None,
        exponentiate: bool | None = None,
        intercept: bool = False,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw the coefficients as dots with their confidence intervals as lines.

        A dashed line marks no effect: 0, or 1 for ratios, which go on a log
        axis. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        rows, facet, group : str | None
            What goes down the axis, across panels, and by color: ``term`` or
            ``outcome``. By default terms are the rows and outcomes the colors.
        exponentiate : bool | None
            Draw relative-risk ratios. None follows ``style()``.
        intercept : bool
            Draw the intercept too; its scale can hide the other coefficients.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.
        """
        from svy.viz._coefs import draw_coefs

        ratio = self._exponentiate if exponentiate is None else exponentiate
        return draw_coefs(
            self,
            value_title=self._value_title(ratio),
            exponentiate=ratio,
            intercept=intercept,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="MultinomialFit.plot",
            rows=rows,
            facet=facet,
            group=group,
        )

    def _value_title(self, ratio: bool) -> str:
        header = "Relative-risk ratio" if ratio else "Coefficient"
        return f"{header} for {self.y}, against {self._outcome_text(self.base)}"

    # --- Printing ---

    def _stats_rows(self, dec: int) -> list[tuple[str, str, str, str]]:
        st = self.stats
        if self._fits:
            head = [combined_row(self)]
        else:
            head = [
                ("Observations", str(st.n), "Deviance", _fmt_smart(st.deviance)),
                ("Design DF", f"{st.wald.df_den:g}", "Iterations", str(st.iterations)),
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
        return "RRR" if self._exponentiate else "Coef."

    def _title(self) -> str:
        return "GLM: Multinomial (logit)"

    def _base_line(self) -> str:
        return f"Base outcome: {self._outcome_text(self.base)}"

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
        parts += [Text(self._base_line(), style="dim"), Text(""), stats_grid, Text("")]
        for outcome, rows in self.coefs.items():
            parts += [
                Text(f"Outcome {self._outcome_text(outcome)}", style="bold"),
                coef_rich_table(
                    rows,
                    alpha=self.alpha,
                    dec=dec,
                    ci_headers=self._ci_headers(),
                    coef_header=self._coef_header(),
                    exponentiate=self._exponentiate,
                ),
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
        lines.append(f"  {self._base_line()}")
        lines += [_row(*r) for r in self._stats_rows(dec)]
        for outcome, rows in self.coefs.items():
            lines += ["", f"Outcome {self._outcome_text(outcome)}:"]
            lines.append(
                coef_plain_table(
                    rows,
                    dec=dec,
                    ci_headers=self._ci_headers(),
                    coef_header=self._coef_header(),
                    exponentiate=self._exponentiate,
                )
            )
        if self._exponentiate:
            lines.append(_EXP_NOTE)
        lines.extend(finding_notes(self.findings))
        return "\n".join(lines)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        return (
            f"MultinomialFit(y={self.y!r}, base={self.base!r}, n={self.stats.n}, "
            f"outcomes={len(self.coefs)}, coefs={len(self.keys())}{imputations_text(self)})"
        )


def multinomial_frame(
    r: Any, *, component: str = "coefs", exponentiate: bool = False
) -> pl.DataFrame:
    """The tables of a ``MultinomialFit``, shared with its serialized form (same field names)."""
    where = "MultinomialFit.to_polars"
    if component not in ("coefs", "stats"):
        raise ModelError.invalid_choice(
            where=where, param="component", got=component, allowed=["coefs", "stats"]
        )
    if component == "stats":
        return _stats_frame(r)
    labels = _level_labels(r)
    est_col = "rrr" if exponentiate else "est"
    blocks = []
    for outcome, rows in _equations(r):
        df = coef_frame(r.y, rows, {}, est_col=est_col, exponentiate=exponentiate, where=where)
        if labels:
            df = df.insert_column(0, pl.Series("outcome_label", [labels[outcome]] * df.height))
        blocks.append(df.insert_column(0, pl.Series("outcome", [outcome] * df.height)))
    return _base_dtype(with_settings(pl.concat(blocks), _settings(r), where=where), r.base)


def _equations(r: Any) -> list[tuple[Any, list[Any]]]:
    if isinstance(r.coefs, dict):
        return list(r.coefs.items())
    return [(eq.outcome, eq.coefs) for eq in r.coefs]


def _level_labels(r: Any) -> dict[Any, str] | None:
    labels = getattr(r, "_level_labels", None)
    if labels is None and getattr(r, "level_labels", None):
        labels = {lv.code: lv.label for lv in r.level_labels}
    return labels or None


def _stats_frame(r: Any) -> pl.DataFrame:
    frame = model_stats_frame(r.y, r.stats, _settings(r), where="MultinomialFit.to_polars")
    return _base_dtype(frame, r.base)


def _base_dtype(df: pl.DataFrame, base: Any) -> pl.DataFrame:
    """The base as its level's dtype (a literal int would be Int32, unlike the outcome)."""
    return df.with_columns(pl.col("base").cast(pl.Series([base]).dtype))


def _settings(r: Any) -> dict[str, Any]:
    return {
        "base": r.base,
        "where": getattr(r, "where", None),
        "variance": r.variance,
        "alpha": float(r.alpha),
    }
