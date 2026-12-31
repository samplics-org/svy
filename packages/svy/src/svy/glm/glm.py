# src/svy/glm/glm.py
"""
Result containers for GLM.
"""

from __future__ import annotations

import logging
import math

from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

import msgspec
import numpy as np
import polars as pl

from msgspec import field

from svy.core.containers import FDist, TDist
from svy.errors import Code, ModelError
from svy.errors._api import guided_getattr
from svy.errors._findings import SvyWarning, merge_findings
from svy.estimation.estimate import with_settings
from svy.glm.links import FAMILY_LABELS
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    make_panel,
    render_plain_table,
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
    from svy.imputation._rubin import Pooled

log = logging.getLogger(__name__)


def offset_values(fit: GLMFit, data: pl.DataFrame) -> np.ndarray | float:
    """
    The model's offset over `data`, or 0.0 when it was fitted without one.

    Scalar rather than a zero vector on the common path so that
    ``eta = X @ beta + offset_values(fit, data)`` costs nothing when unused.
    """
    offset = getattr(fit, "offset", None)  # a multinomial fit has none
    if offset is None:
        return 0.0
    if offset not in data.columns:
        raise ModelError.ValueError(
            title="Offset column missing",
            detail=f"model was fitted with offset={offset!r}, so that column must be "
            f"present in the data passed here; got {list(data.columns)}.",
            code=Code.PRED_COLUMN_MISSING,
            where="GLM.predict",
            param="offset",
            got=offset,
        )
    return data.get_column(offset).to_numpy().astype(float)


# A coefficient the fit does not identify has a NaN row and column in the
# covariance. A quantity whose gradient on it is below this does not depend on
# it: the gradient comes from rows the fit drove to the boundary, where
# d mu / d eta has collapsed with mu to the scale of the convergence tolerance
# (and it is exactly 0 on a row whose column is 0).
_UNIDENTIFIED_GRAD_TOL = 1e-6


def delta_var(grad: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Delta-method variances ``g' V g``, one per row of ``grad`` (or one for a
    single gradient), NaN where the quantity depends on an unidentified
    coefficient.
    """
    g = np.atleast_2d(np.asarray(grad, dtype=float))
    unid = np.isnan(np.diag(cov))
    if unid.any():
        cov = np.where(unid[:, None] | unid[None, :], 0.0, cov)
    var = np.sum((g @ cov) * g, axis=1)
    if unid.any():
        var[np.abs(g[:, unid]).max(axis=1) > _UNIDENTIFIED_GRAD_TOL] = np.nan
    return var[0] if np.ndim(grad) == 1 else var


# =============================================================================
# Result Structs
# =============================================================================


# exp(beta) is a ratio only where the linear predictor is the log of something:
# log-odds, log-mean, log-cumulative-hazard. On identity, probit, cauchit,
# sqrt, inverse and inverse_squared it is a number with no interpretation, so
# `exponentiate=` refuses there instead of printing it.
RATIO_LINKS: dict[str, tuple[str, str]] = {
    "logit": ("odds_ratio", "Odds ratio"),
    "log": ("rate_ratio", "Rate ratio"),
    "cloglog": ("hazard_ratio", "Hazard ratio"),
}

# What exp(beta) is under a log link when the mean is not a rate. Headers only:
# the column is `rate_ratio` for every family, and renaming it would break readers.
_LOG_RATIO_HEADERS: dict[str, str] = {
    "binomial": "Risk ratio",
    "gaussian": "Ratio of means",
    "gamma": "Ratio of means",
    "inverse_gaussian": "Ratio of means",
}


def _ratio_labels(
    link: str, links: Mapping[str, tuple[str, str]] = RATIO_LINKS, *, where: str = "GLMFit"
) -> tuple[str, str]:
    """(column name, display header) for exp(beta) under `link`."""
    try:
        return links[link]
    except KeyError:
        raise ModelError.ValueError(
            title="Not a ratio",
            detail=f"exponentiate=True is not meaningful for the {link!r} link: exp(beta) "
            f"is a ratio only for {', '.join(sorted(links))}.",
            code=Code.EXPONENTIATE_NOT_RATIO,
            where=where,
            param="exponentiate",
            got=link,
            expected=sorted(links),
            hint="Leave exponentiate=False for this link; the coefficients are on its own scale.",
        ) from None


def _print_width(width: Any, *, where: str) -> int:
    try:
        w = int(width)
    except Exception as ex:
        raise ModelError.invalid_type(
            where=where, param="print_width", got=width, expected="int or None"
        ) from ex
    if w <= 20:
        raise ModelError.invalid_range(
            where=where,
            param="print_width",
            got=width,
            min_=20,
            hint="Use more than 20 characters.",
        )
    return w


def term_wald(
    name: str,
    *,
    names: list[str],
    est: Sequence[float],
    covariance: np.ndarray | None,
    term_info: dict | None,
    df_den: Callable[[], float],
    where: str,
    pooled: Pooled | None = None,
) -> FDist:
    """
    Joint Wald F that every coefficient of the term ``name`` is zero, on (q, design df);
    where ``names`` repeats a term (one block per equation), every block's.
    """
    from scipy import stats as sp_stats

    info = (term_info or {}).get(name)
    if info is not None and info.get("type") == "categorical":
        cols = [f"{name}_{lvl}" for lvl in info["levels"][1:]]
    else:
        cols = [name]
    missing = [c for c in cols if c not in names]
    if missing or covariance is None:
        raise ModelError.KeyError(
            title="Unknown model term",
            detail=(
                f"term {name!r} resolves to coefficients {cols!r}, but "
                f"{missing!r} are not in the fit (coefficients: {list(dict.fromkeys(names))!r})."
                if missing
                else "The fit carries no coefficient covariance matrix."
            ),
            code=Code.GLM_UNKNOWN_TERM,
            where=where,
            param="term",
            got=name,
        )

    idx = [i for i, n in enumerate(names) if n in cols]
    if pooled is not None:
        from svy.glm._imputed import wald_tests

        return wald_tests(pooled, idx, df_den())[0]
    beta = np.array([est[i] for i in idx], dtype=float)
    v_sub = covariance[np.ix_(idx, idx)]
    q = len(idx)
    f_val = float(beta @ np.linalg.solve(v_sub, beta)) / q
    df = df_den()
    p_val = float(sp_stats.f.sf(f_val, q, df))
    return FDist(df_num=q, df_den=df, value=f_val, p_value=p_val)


def combined_row(fit: Any) -> tuple[str, str, str, str]:
    """The header row of a printed fit that combines imputations."""
    return ("Observations", str(fit.stats.n), "Imputations", str(len(fit._fits)))


def imputations_text(fit: Any) -> str:
    return f", imputations={len(fit._fits)}" if fit._fits else ""


def coef_rich_table(
    coefs: Sequence[Any],
    *,
    alpha: float,
    dec: int,
    ci_headers: tuple[str, str],
    coef_header: str = "Coef.",
    exponentiate: bool = False,
) -> Any:
    """The coefficient table a fit's panel shows: one row per coefficient."""
    from rich import box
    from rich.table import Table as RTable
    from rich.text import Text

    coef_tbl = RTable(
        show_header=True,
        header_style="bold",
        box=box.SIMPLE_HEAVY,
        show_edge=True,
        show_lines=False,
        pad_edge=False,
        expand=False,
    )
    lci_header, uci_header = ci_headers

    for name, justify in [
        ("Term", "left"),
        (coef_header, "right"),
        ("Std.Err.", "right"),
        ("t", "right"),
        ("P>|t|", "right"),
        (lci_header, "right"),
        (uci_header, "right"),
    ]:
        coef_tbl.add_column(
            name,
            justify=justify,  # type: ignore[arg-type]
            overflow="fold" if justify == "right" else "ellipsis",
        )

    for row in coefs:
        t_val = row.wald.value if row.wald else 0.0
        p_val = row.wald.p_value if row.wald else 1.0
        p_style = "bold red" if p_val < alpha else ""
        est, lci, uci = row.est, row.lci, row.uci
        if exponentiate:
            est, lci, uci = math.exp(est), math.exp(lci), math.exp(uci)
        coef_tbl.add_row(
            row.label or row.term,
            _fmt_fixed(est, dec=dec),
            _fmt_fixed(row.se, dec=dec),
            _fmt_fixed(t_val, dec=dec),
            Text(_fmt_p(p_val), style=p_style),
            _fmt_fixed(lci, dec=dec),
            _fmt_fixed(uci, dec=dec),
        )
    return coef_tbl


def coef_plain_table(
    coefs: Sequence[Any],
    *,
    dec: int,
    ci_headers: tuple[str, str],
    coef_header: str = "Coef.",
    exponentiate: bool = False,
) -> str:
    """The coefficient table of a fit's plain-text form."""
    headers = ["Term", coef_header, "Std.Err.", "t", "P>|t|", *ci_headers]
    rows = []
    for c in coefs:
        t_val = c.wald.value if c.wald else 0.0
        p_val = c.wald.p_value if c.wald else 1.0
        est, lci, uci = c.est, c.lci, c.uci
        if exponentiate:
            est, lci, uci = math.exp(est), math.exp(lci), math.exp(uci)
        rows.append(
            [
                c.label or c.term,
                _fmt_fixed(est, dec=dec),
                _fmt_fixed(c.se, dec=dec),
                _fmt_fixed(t_val, dec=dec),
                _fmt_p(p_val),
                _fmt_fixed(lci, dec=dec),
                _fmt_fixed(uci, dec=dec),
            ]
        )
    return render_plain_table(headers, rows)


class GLMCoef(msgspec.Struct, frozen=True):
    """A single coefficient in a regression table."""

    term: str
    est: float
    se: float
    lci: float
    uci: float
    wald: TDist | None = None
    label: str | None = None  # printed name from value labels; `term` stays the column name
    fmi: float | None = None  # fraction of missing information, when imputations are combined


class GLMStats(msgspec.Struct, frozen=True):
    """Model-level goodness-of-fit statistics.

    A fit that combines imputations has no scale, deviance, AIC, R-squared or
    iterations: they are None.
    """

    n: int
    wald: FDist
    wald_adj: FDist
    scale: float | None
    deviance: float | None
    aic: float | None = None
    bic: float | None = None
    r_squared: float | None = None
    r_squared_adj: float | None = None
    iterations: int | None = None
    #: Negative binomial dispersion: Var(mu) = mu + mu^2/theta. `theta_se` is
    #: design-based, from the joint (coefficients, theta) sandwich.
    theta: float | None = None
    theta_se: float | None = None


class FitRows:
    """The rows a fit used, kept for margins(); never serialized."""

    __slots__ = ("frame", "weight_col", "domain_col")

    def __init__(self, frame: pl.DataFrame, weight_col: str, domain_col: str | None) -> None:
        self.frame = frame
        self.weight_col = weight_col
        self.domain_col = domain_col


class GLMFit(msgspec.Struct, frozen=True):
    """A fitted GLM: coefficients, model statistics, and what predict() and margins() need."""

    __getattr__ = guided_getattr("GLMFit", "GLMFit")

    y: str
    family: str  # as fit(family=) spells it
    link: str
    stats: GLMStats
    coefs: list[GLMCoef] = field(default_factory=list)
    covariance: np.ndarray | None = None
    offset: str | None = None
    #: Significance level of the coefficient intervals.
    alpha: float = 0.05
    variance: str = "Taylor"  # or the replicate method
    #: The fit's ``where=`` domain, formatted for display; None without one.
    where: str | None = None
    #: What the call found that bears on the result (e.g. DOMAIN_SINGLETON_PSU).
    findings: tuple[SvyWarning, ...] = ()
    _term_info: dict | None = None
    _rows: FitRows | None = None
    _exponentiate: bool = False
    _decimals: int | None = None
    _print_width: int | None = None
    _fits: tuple[GLMFit, ...] = ()  # one per imputation, when combined

    def style(
        self,
        *,
        exponentiate: bool | None = None,
        decimals: int | None = None,
        print_width: int | None = None,
    ) -> GLMFit:
        """A copy that prints with these settings; the fit itself is unchanged.

        ``exponentiate=True`` shows exp(beta) and exp(CI) -- odds ratios for
        ``logit``, hazard ratios for ``cloglog``, and for ``log`` rate ratios on a
        count, risk ratios on a binary and ratios of means on a continuous
        outcome -- and raises for links where that is not a ratio.
        """
        changes: dict[str, Any] = {}
        if exponentiate is not None:
            if exponentiate:
                _ratio_labels(self.link)
            changes["_exponentiate"] = bool(exponentiate)
        if decimals is not None:
            if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
                raise ModelError.invalid_type(
                    where="GLMFit.style", param="decimals", got=decimals, expected="an int >= 0"
                )
            changes["_decimals"] = decimals
        if print_width is not None:
            changes["_print_width"] = _print_width(print_width, where="GLMFit.style")
        return msgspec.structs.replace(self, **changes) if changes else self

    def _dec(self) -> int:
        if self._decimals is not None:
            return self._decimals
        every = print_option("decimals")
        return 5 if every is None else every

    def _add_findings(self, found: Sequence[SvyWarning]) -> GLMFit:
        return msgspec.structs.replace(self, findings=merge_findings(self.findings, found))

    def _ci_headers(self) -> tuple[str, str]:
        return f"[{_fmt_level(self.alpha / 2)}", f"{_fmt_level(1 - self.alpha / 2)}]"

    # --- Contrasts & term tests ---

    def keys(self) -> list[str]:
        """Contrast keys: the coefficient names, in covariance order."""
        return [c.term for c in self.coefs]

    def _coef_rows(self) -> list[GLMCoef]:
        return self.coefs

    def _design_df(self) -> float:
        if self._fits:
            return min(f._design_df() for f in self._fits)
        # Every coefficient's Wald t is referred to the same design df.
        for c in self.coefs:
            if c.wald is not None:
                return float(c.wald.df)
        raise ModelError.ValueError(
            title="No degrees of freedom on this fit",
            detail="The fit carries no Wald statistics to take the design df from.",
            code=Code.GLM_NO_DF,
            where="GLM.contrast",
        )

    def contrast(
        self, contrasts: "Mapping[Any, Any] | ContrastExpr", *, alpha: float | None = None
    ) -> "Contrast":
        """Estimate linear contrasts between coefficients.

        ``contrasts`` is a contrast expression over coefficient names
        (``estd("stype_H") - estd("stype_M")``), a sparse ``{name: coef}``
        dict, or several named contrasts. Inference is t-based on the same
        design df as the coefficient table; ``alpha=None`` uses the fit's.
        """
        from svy.estimation.contrast import linear_contrast
        from svy.glm._imputed import pooled_of

        alpha = self._alpha(alpha, where="GLM.contrast")

        if self.covariance is None:
            raise ModelError.ValueError(
                title="No covariance on this fit",
                detail="The fit carries no coefficient covariance matrix.",
                code=Code.GLM_NO_COVARIANCE,
                where="GLM.contrast",
            )
        values = np.array([c.est for c in self.coefs], dtype=float)
        return linear_contrast(
            self.keys(),
            values,
            self.covariance,
            contrasts,
            df=self._design_df(),
            alpha=alpha,
            variance=self.variance,
            pooled=pooled_of(self),
        )

    def term_test(self, term: "str | Cat") -> FDist:
        """Joint Wald test that every coefficient of a model term is zero.

        ``term`` is a feature as passed to ``fit`` — a continuous column
        name, a categorical (by name or ``Cat``), or one exact coefficient
        name. For a categorical this jointly tests all its non-reference
        dummies: ``F = β̂ᵀ V⁻¹ β̂ / q`` on ``(q, design df)``, the
        counterpart of R's ``regTermTest(method="Wald")`` (the working
        likelihood-ratio variant is not implemented).
        """
        from svy.glm._imputed import pooled_of

        name = getattr(term, "name", term)
        if not isinstance(name, str):
            raise ModelError.invalid_type(
                where="GLMFit.term_test", param="term", got=term, expected="a str or Cat"
            )

        return term_wald(
            name,
            names=self.keys(),
            est=[c.est for c in self.coefs],
            covariance=self.covariance,
            term_info=self._term_info,
            df_den=self._design_df,
            where="GLM.term_test",
            pooled=pooled_of(self),
        )

    def _alpha(self, alpha: float | None, *, where: str) -> float:
        from svy.utils.checks import validate_alpha

        return self.alpha if alpha is None else validate_alpha(alpha, where=where)

    def predict(self, new_data: pl.DataFrame, *, alpha: float | None = None) -> GLMPred:
        """
        Predicted means over ``new_data`` with delta-method intervals.

        Residuals come with them when ``new_data`` holds the response column.
        ``alpha=None`` uses the fit's.
        """
        from svy.glm.prediction import predict

        return predict(self, new_data, alpha=self._alpha(alpha, where="GLM.predict"))

    def margins(
        self,
        at: dict[str | tuple[str, ...], list | None] | None = None,
        variables: str | Sequence[str] | None = None,
        *,
        alpha: float | None = None,
    ) -> GLMMargins | ResultList[GLMMargins]:
        """Predictive margins or average marginal effects; see ``svy.glm.margins``."""
        from svy.glm.margins import margins

        return margins(
            self, at=at, variables=variables, alpha=self._alpha(alpha, where="GLM.margins")
        )

    def to_polars(
        self,
        *,
        component: Literal["coefs", "stats"] = "coefs",
        exponentiate: bool = False,
    ) -> pl.DataFrame:
        """
        One row per coefficient, or with ``component="stats"`` one row of
        model statistics.

        With ``exponentiate=True`` the estimate and its confidence bounds are
        returned on the ratio scale and the estimate column is renamed:
        ``odds_ratio`` for ``logit``, ``hazard_ratio`` for ``cloglog``, and
        ``rate_ratio`` for ``log`` whatever the family, though it is a risk
        ratio on a binary outcome and a ratio of means on a continuous one. The bounds are the exponentiated *link-scale*
        bounds, so they are not symmetric about the ratio. ``se``, ``t`` and
        the p-value are left on the link scale, where the Wald
        test is computed; a symmetric standard error around a ratio is the
        mistake this is meant to prevent.
        """
        return glm_frame(self, component=component, exponentiate=exponentiate)

    @experimental
    def plot(
        self,
        *,
        exponentiate: bool | None = None,
        intercept: bool = False,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw the coefficients as dots with their confidence intervals as lines.

        A dashed line marks no effect: 0, or 1 for ratios, which go on a log
        axis. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        exponentiate : bool | None
            Draw exp(coefficient), as ``to_polars(exponentiate=True)`` gives it. None follows ``style()``.
        intercept : bool
            Draw the intercept too; its scale can hide the other coefficients.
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
            intercept=intercept,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="GLMFit.plot",
        )

    def _value_title(self, ratio: bool) -> str:
        return f"{self._ratio_header() if ratio else 'Coefficient'} for {self.y}"

    def __rich_console__(self, console, options):
        yield from self._render_panel()

    def _render_panel(self) -> Any:
        exponentiate, dec = self._exponentiate, self._dec()
        from rich.console import Group
        from rich.table import Table as RTable
        from rich.text import Text

        if not self.coefs:
            yield Text("Empty GLM Model", style="red")
            return

        # Stats grid
        st = self.stats
        df_resid = st.wald.df_den if st.wald else "-"

        if self._fits:
            stats_rows = [combined_row(self)]
        else:
            stats_rows = [
                ("Observations", str(st.n), "AIC", _fmt_smart(st.aic)),
                ("DF Residuals", str(df_resid), "BIC", _fmt_smart(st.bic)),
                ("Deviance", _fmt_smart(st.deviance), "Scale", _fmt_smart(st.scale)),
            ]
        if st.theta is not None:
            stats_rows.append(
                ("Theta", _fmt_smart(st.theta), "SE(theta)", _fmt_smart(st.theta_se))
            )
        if st.r_squared is not None:
            stats_rows.append(
                (
                    "R-squared",
                    _fmt_fixed(st.r_squared, dec=dec),
                    "R-sq (adj)",
                    _fmt_fixed(st.r_squared_adj, dec=dec),
                )
            )
        if st.iterations:
            stats_rows.append(("", "", "Iterations", str(st.iterations)))
        if st.wald_adj:
            stats_rows.append(
                (
                    "F-stat (adj)",
                    _fmt_fixed(st.wald_adj.value, dec=dec),
                    "Prob (F-adj)",
                    _fmt_p(st.wald_adj.p_value),
                )
            )

        stats_grid = RTable.grid(padding=(0, 2))
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")
        for r in stats_rows:
            stats_grid.add_row(*r)

        # Coefficients table
        coef_header = "Coef."
        if exponentiate:
            coef_header = self._ratio_header()
        coef_tbl = coef_rich_table(
            self.coefs,
            alpha=self.alpha,
            dec=dec,
            ci_headers=self._ci_headers(),
            coef_header=coef_header,
            exponentiate=exponentiate,
        )

        parts = [Text(f"Modeling: {self.y}", style="dim")]
        if self.where:
            where_text = Text()
            where_text.append("where: ", style="dim")
            where_text.append(self.where)
            parts.append(where_text)
        parts += [
            Text(""),
            stats_grid,
            Text(""),
            coef_tbl,
        ]
        if exponentiate:
            parts.append(
                Text(
                    "Std.Err., t and P>|t| are on the link scale; "
                    "the interval is exp() of the link-scale bounds.",
                    style="dim",
                )
            )
        parts.extend(Text(n, style="dim") for n in finding_notes(self.findings))
        content = Group(*parts)
        yield make_panel(
            [content],
            title=f"GLM: {self._family_label()} ({self.link})",
            obj=self,
            kind="estimate",
        )

    def __plain_str__(self) -> str:
        exponentiate, dec = self._exponentiate, self._dec()
        st = self.stats
        df_resid = str(st.wald.df_den if st.wald else "-")

        # Two-column stats grid — left and right labels share fixed widths so
        # values stay aligned regardless of their length.
        _L = 13  # left label width
        _V = 12  # left value width
        _R = 13  # right label width

        def _row(lbl, val, rbl="", rval=""):
            left = f"{lbl:<{_L}}: {str(val):<{_V}}"
            right = f"  {rbl:<{_R}}: {rval}" if rbl else ""
            return f"  {left}{right}".rstrip()

        lines = [f"GLM: {self._family_label()} ({self.link})", f"  Modeling : {self.y}"]
        if self.where:
            lines.append(f"  where    : {self.where}")
        if self._fits:
            lines.append(_row(*combined_row(self)))
        else:
            lines += [
                _row("n", st.n, "DF Residuals", df_resid),
                _row("Deviance", _fmt_smart(st.deviance), "Scale", _fmt_smart(st.scale)),
                _row("AIC", _fmt_smart(st.aic), "BIC", _fmt_smart(st.bic)),
            ]
        if st.theta is not None:
            lines.append(_row("Theta", _fmt_smart(st.theta), "SE(theta)", _fmt_smart(st.theta_se)))
        if st.r_squared is not None:
            lines.append(
                _row(
                    "R-squared",
                    _fmt_fixed(st.r_squared, dec=dec),
                    "R-sq (adj)",
                    _fmt_fixed(st.r_squared_adj, dec=dec),
                )
            )
        if st.wald_adj:
            lines.append(
                _row(
                    "F-stat (adj)",
                    _fmt_fixed(st.wald_adj.value, dec=dec),
                    "Prob (F-adj)",
                    _fmt_p(st.wald_adj.p_value),
                )
            )
        lines += ["", "Coefficients:"]
        coef_header = "Coef."
        if exponentiate:
            coef_header = self._ratio_header()
        lines.append(
            coef_plain_table(
                self.coefs,
                dec=dec,
                ci_headers=self._ci_headers(),
                coef_header=coef_header,
                exponentiate=exponentiate,
            )
        )
        if exponentiate:
            lines.append(
                "Std.Err., t and P>|t| are on the link scale; "
                "the interval is exp() of the link-scale bounds."
            )
        lines.extend(finding_notes(self.findings))
        return "\n".join(lines)

    def _ratio_header(self) -> str:
        _, header = _ratio_labels(self.link)
        return _LOG_RATIO_HEADERS.get(self.family, header) if self.link == "log" else header

    def _family_label(self) -> str:
        return FAMILY_LABELS.get(self.family, self.family)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        return (
            f"GLMFit(y={self.y!r}, family={self.family!r}, n={self.stats.n}, "
            f"coefs={len(self.coefs)}{imputations_text(self)})"
        )


def glm_frame(r: Any, *, component: str = "coefs", exponentiate: bool = False) -> pl.DataFrame:
    """The table of a ``GLMFit``, shared with its serialized form (same field names)."""
    if component not in ("coefs", "stats"):
        raise ModelError.invalid_choice(
            where="GLMFit.to_polars", param="component", got=component, allowed=["coefs", "stats"]
        )
    if component == "stats":
        return _stats_frame(r)
    est_col = _ratio_labels(r.link)[0] if exponentiate else "est"
    return coef_frame(
        r.y,
        r.coefs,
        _settings(r),
        est_col=est_col,
        exponentiate=exponentiate,
        where="GLMFit.to_polars",
    )


def coef_frame(
    y: str,
    coefs: Sequence[Any],
    settings: Mapping[str, Any],
    *,
    est_col: str = "est",
    exponentiate: bool = False,
    where: str,
) -> pl.DataFrame:
    """One row per coefficient: term, its label when any has one, the numbers, the settings."""
    scale = math.exp if exponentiate else float
    labelled = any(getattr(c, "label", None) for c in coefs)
    combined = any(isinstance(getattr(c, "fmi", None), float) for c in coefs)
    rows = []
    for c in coefs:
        row: dict[str, Any] = {"term": c.term}
        if labelled:
            row["term_label"] = getattr(c, "label", None) or c.term
        row |= {"y_var": y, est_col: scale(c.est), "se": c.se}
        row |= {"lci": scale(c.lci), "uci": scale(c.uci)}
        wald = c.wald
        row |= {
            "t": wald.value if wald else None,
            "df": float(wald.df) if wald else None,
            "p_value": wald.p_value if wald else None,
        }
        if combined:
            row["fmi"] = c.fmi
        rows.append(row)
    numbers = [est_col, "se", "lci", "uci", "t", "df", "p_value"]
    if not rows:  # an ordinal fit without predictors
        schema = {"term": pl.String, "y_var": pl.String} | dict.fromkeys(numbers, pl.Float64)
        return with_settings(pl.DataFrame(schema=schema), settings, where=where)
    df = pl.DataFrame(rows).with_columns(pl.col(numbers).cast(pl.Float64))
    return with_settings(df, settings, where=where)


def model_stats_frame(y: str, st: Any, settings: Mapping[str, Any], *, where: str) -> pl.DataFrame:
    """One row of an ordinal or multinomial fit's statistics: n, deviance, the slopes' Wald F."""
    row: dict[str, Any] = {
        "y_var": y,
        "n": int(st.n),
        "deviance": st.deviance,
        "iterations": st.iterations,
        "converged": bool(st.converged),
    }
    for prefix, f in (("", st.wald), ("adj_", st.wald_adj)):
        row |= {
            f"{prefix}f": f.value,
            f"{prefix}df_num": float(f.df_num),
            f"{prefix}df_den": float(f.df_den),
            f"{prefix}p_value": f.p_value,
        }
    floats = [k for k in row if k not in ("y_var", "n", "iterations", "converged")]
    df = pl.DataFrame([row]).with_columns(
        pl.col(floats).cast(pl.Float64), pl.col("iterations").cast(pl.Int64)
    )
    return with_settings(df, settings, where=where)


def _stats_frame(r: Any) -> pl.DataFrame:
    st = r.stats
    row: dict[str, Any] = {"y_var": r.y, "n": int(st.n)}
    for name in ("deviance", "scale", "aic", "bic", "r_squared", "r_squared_adj"):
        row[name] = getattr(st, name)
    row["iterations"] = st.iterations
    row |= {"theta": st.theta, "theta_se": st.theta_se}
    for prefix, f in (("", st.wald), ("adj_", st.wald_adj)):
        row |= {
            f"{prefix}f": f.value,
            f"{prefix}df_num": float(f.df_num),
            f"{prefix}df_den": float(f.df_den),
            f"{prefix}p_value": f.p_value,
        }
    floats = [k for k in row if k not in ("y_var", "n", "iterations")]
    df = pl.DataFrame([row]).with_columns(
        pl.col(floats).cast(pl.Float64), pl.col("iterations").cast(pl.Int64)
    )
    return with_settings(df, _settings(r), where="GLMFit.to_polars")


def _settings(r: Any) -> dict[str, Any]:
    return {
        "family": r.family,
        "link": r.link,
        "where": getattr(r, "where", None),
        "variance": r.variance,
        "alpha": float(r.alpha),
    }
