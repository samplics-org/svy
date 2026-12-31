# src/svy/glm/margins.py
"""
Marginal effects and predictive margins for fitted GLM models.
"""

from __future__ import annotations

import itertools
import logging

from typing import TYPE_CHECKING, Any, Sequence

import msgspec
import numpy as np
import polars as pl

from svy.core.result_list import ResultList
from svy.errors import Code, ModelError
from svy.errors._api import guided_getattr
from svy.estimation.estimate import reject_column_clash, with_settings
from svy.glm._response import Response, response_of
from svy.glm._terms import design_terms, prediction_matrix, term_matrix
from svy.glm.glm import delta_var, offset_values
from svy.glm.prediction import row_dfs
from svy.ui.printing import make_panel, render_plain_table, render_rich_to_str, resolve_width
from svy.utils.experimental import experimental
from svy.utils.formats import _fmt_conf_pct


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.glm.glm import GLMFit

log = logging.getLogger(__name__)


# =============================================================================
# Result Container
# =============================================================================


class GLMMargins(msgspec.Struct, frozen=True):
    """
    Marginal effects or predictive margins from a fitted GLM.

    Attributes
    ----------
    y : str
        The fit's response.
    term : str
        Variable name for the margin; ``"a#b"`` for a joint margin.
    at : dict[str, np.ndarray] | None
        The value each variable was set to, one column per variable,
        aligned with ``est``. None for an effect over the observed values.
    contrast : np.ndarray | None
        ``"k - ref"`` labels of a categorical marginal effect.
    est : np.ndarray
        Marginal effect or predicted mean at each value.
    se : np.ndarray
        Standard errors.
    lci : np.ndarray
        Lower confidence interval bounds.
    uci : np.ndarray
        Upper confidence interval bounds.
    df : float | np.ndarray
        Degrees of freedom; one per row when imputations are combined.
    alpha : float
        Significance level.
    margin_type : str
        Type of margin: "ame" (average marginal effect) or "predictive" (predictive margin).
    outcome : np.ndarray | None
        The outcome level of each row, on a model with one prediction per
        level (ordinal); None on a GLM fit.
    """

    __getattr__ = guided_getattr("GLMMargins", "GLMMargins")

    y: str
    term: str
    at: dict[str, np.ndarray] | None
    contrast: np.ndarray | None
    est: np.ndarray
    se: np.ndarray
    lci: np.ndarray
    uci: np.ndarray
    df: float | np.ndarray
    alpha: float
    margin_type: str
    variance: str = "Taylor"  # the fit's: "Taylor" or the replicate method
    outcome: np.ndarray | None = None
    fmi: np.ndarray | None = None  # fraction of missing information, per row, when combined
    # Level -> printed label per categorical `at` variable; empty when it has no value labels.
    _at_labels: dict[str, dict] | None = None
    _outcome_labels: dict | None = None
    _probability: bool = False  # the fit predicts a probability

    def to_polars(self) -> pl.DataFrame:
        """
        One row per margin: ``term``, ``y_var``, the ``at`` values, ``contrast``,
        ``outcome`` (multi-level fits only), the estimates. A level with value
        labels has them in a ``<name>_label`` column after its codes.
        """
        return margins_frame(self)

    @staticmethod
    def _stack_frame(members: Sequence[GLMMargins]) -> pl.DataFrame:
        return stack_margin_frames([m.to_polars() for m in members])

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
        Draw the margins with their confidence intervals.

        Predictions and effects are dots over interval lines, one row each. A
        numeric ``at`` variable set to several values goes across instead, as
        a line with a band. Effects get a dashed line at zero. Needs
        matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        rows, facet, group : str | None
            The ``at`` variable, ``term`` (the effects) or ``outcome`` down
            the axis, across panels, and by color. ``rows=`` with a numeric
            variable draws it as rows.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._margins import draw_margins

        return draw_margins(
            [self],
            rows=rows,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="GLMMargins.plot",
        )

    @staticmethod
    def _plot_all(
        members: Sequence[GLMMargins], *, level: Any = None, **options: Any
    ) -> Axes | np.ndarray:
        if level is not None:
            from svy.errors import VizError

            raise VizError.invalid_value(
                where="ResultList.plot",
                param="level",
                got=level,
                detail="level= picks one category of a proportion; margins have none.",
                hint="Leave level= out when plotting margins.",
            )
        from svy.viz._margins import draw_margins

        return draw_margins(members, where="ResultList.plot", **options)

    def __len__(self) -> int:
        return len(self.est)

    def _table(self) -> tuple[list[str], list[list[str]]]:
        """Headers and formatted rows shared by the rich and plain renderers."""
        conf_pct = _fmt_conf_pct(self.alpha)
        levels = self._at_labels or {}
        label_cols = [
            (var, _level_text(col, levels[var]) if var in levels else [_fmt_value(v) for v in col])
            for var, col in (self.at or {}).items()
        ]
        if self.contrast is not None:
            label_cols.append(("Contrast", [str(c) for c in self.contrast]))
        if self.outcome is not None:
            label_cols.append(("Outcome", _level_text(self.outcome, self._outcome_labels)))
        headers = [name for name, _ in label_cols] + ["Margin", "SE", f"{conf_pct}% CI"]
        rows = [
            [col[i] for _, col in label_cols]
            + [
                f"{self.est[i]:.6f}",
                f"{self.se[i]:.6f}",
                f"[{self.lci[i]:.6f}, {self.uci[i]:.6f}]",
            ]
            for i in range(len(self.est))
        ]
        return headers, rows

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __plain_str__(self) -> str:
        """Plain-text fallback when rich is not installed. Never calls str(self)."""
        conf_pct = _fmt_conf_pct(self.alpha)
        title = f"GLM Margins: {self.term} ({self.margin_type}, {conf_pct}% CI)"
        headers, rows = self._table()
        return f"{title}\n\n{render_plain_table(headers, rows)}"

    def __repr__(self) -> str:
        conf_pct = _fmt_conf_pct(self.alpha)
        if self.at is not None or self.contrast is not None or self.outcome is not None:
            return f"GLMMargins(term='{self.term}', n={len(self)}, {conf_pct}% CI, type={self.margin_type})"
        return f"GLMMargins(term='{self.term}', {conf_pct}% CI, type={self.margin_type})"

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table as RTable

        conf_pct = _fmt_conf_pct(self.alpha)

        table = RTable(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        headers, rows = self._table()
        for h in headers:
            table.add_column(h, justify="right", overflow="fold")
        for row in rows:
            table.add_row(*row)

        title = f"GLM Margins: [bold]{self.term}[/bold] ({self.margin_type}, {conf_pct}% CI)"
        yield make_panel([table], title=title, obj=self, kind="estimate")


def margins_frame(r: Any) -> pl.DataFrame:
    """The frame of a ``GLMMargins`` or its saved form, which has the same field names."""
    n = len(r.est)
    data: dict = {"term": [r.term] * n, "y_var": [r.y] * n}
    at_labels, outcome_labels = _labels_of(r)
    columns = {*data, "est", "se", "lci", "uci"}
    if r.contrast is not None:
        columns.add("contrast")
    if getattr(r, "outcome", None) is not None:
        columns |= {"outcome", "outcome_label"} if outcome_labels else {"outcome"}
    reject_column_clash(r.at or {}, columns, where="GLMMargins.to_polars")
    for var, col in (r.at or {}).items():
        data[var] = col
        # An `at` variable already named `<var>_label` keeps the column.
        if at_labels.get(var) and f"{var}_label" not in r.at:
            data[f"{var}_label"] = _level_text(col, at_labels[var])
    if r.contrast is not None:
        data["contrast"] = r.contrast
    if getattr(r, "outcome", None) is not None:
        data["outcome"] = r.outcome
        if outcome_labels:
            data["outcome_label"] = _level_text(r.outcome, outcome_labels)
    columns, settings = row_dfs(r)
    data |= {"est": r.est, "se": r.se, "lci": r.lci, "uci": r.uci} | columns
    settings |= {
        "margin_type": r.margin_type,
        "variance": r.variance,
        "alpha": float(r.alpha),
    }
    return with_settings(pl.DataFrame(data), settings, where="GLMMargins.to_polars")


def _labels_of(r: Any) -> tuple[dict[str, dict], dict | None]:
    """The level labels of the ``at`` variables and of the outcome, from a live or saved result."""
    if isinstance(r, GLMMargins):
        return r._at_labels or {}, r._outcome_labels
    at = {v.var: {lv.code: lv.label for lv in v.values} for v in r.at_labels or []}
    return at, {lv.code: lv.label for lv in r.outcome_labels or []}


def stack_margin_frames(frames: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """
    ``term``, ``y_var``, each ``at`` variable (null where unset), ``contrast``,
    ``outcome``, the estimates.
    """
    df = pl.concat(frames, how="diagonal_relaxed")
    tail = (
        "contrast",
        "outcome",
        "outcome_label",
        "est",
        "se",
        "lci",
        "uci",
        "df",
        "margin_type",
        "variance",
        "alpha",
    )
    tail = tuple(c for c in tail if c in df.columns)
    head = ("term", "y_var")
    return df.select(*head, *[c for c in df.columns if c not in (*head, *tail)], *tail)


def _level_text(levels: Any, labels: dict | None) -> list[str]:
    """Each level as its value label, or as the code itself."""
    return [str((labels or {}).get(lv, lv)) for lv in levels]


def _fmt_value(v: object) -> str:
    return (
        f"{v:.2f}"
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        else str(v)
    )


# =============================================================================
# Validation
# =============================================================================


def _get_model_variables(fit: GLMFit) -> set[str]:
    """
    Get all variable names used in the model.

    Returns both raw variable names and categorical base names.
    """
    term_info = fit._term_info or {}

    variables = set()

    # From term_info (continuous and categorical base names)
    for name, info in term_info.items():
        variables.add(name)

    # From coefficient names (for safety)
    for term in design_terms(fit):
        if term == "_intercept_":
            continue

        # Handle interaction terms
        if ":" in term:
            for part in term.split(":"):
                # Handle dummy variables (var_level)
                if "_" in part:
                    for i in range(len(part) - 1, 0, -1):
                        if part[i] == "_":
                            variables.add(part[:i])
                            break
                else:
                    variables.add(part)
        # Handle dummy variables
        elif "_" in term:
            for i in range(len(term) - 1, 0, -1):
                if term[i] == "_":
                    variables.add(term[:i])
                    break
        else:
            variables.add(term)

    return variables


def _validate_at_variables(fit: GLMFit, at: dict[str, list]) -> None:
    """
    Validate that all variables in `at` are in the model.

    Raises
    ------
    ValueError
        If a variable in `at` is not in the model.
    """
    model_vars = _get_model_variables(fit)

    for var in at.keys():
        if var not in model_vars:
            raise _unknown_variable(var, sorted(model_vars), param="at")


def _unknown_variable(var: str, known: list[str], *, param: str) -> ModelError:
    return ModelError.ValueError(
        title="Variable not in the model",
        detail=f"Variable '{var}' not found in model. Available variables: {known}",
        code=Code.MARGINS_UNKNOWN_VARIABLE,
        where="GLM.margins",
        param=param,
        got=var,
        expected=known,
    )


def _validate_ame_variables(fit: GLMFit, variables: list[str]) -> list[str]:
    """
    Validate variables for AME computation.

    Returns validated list of continuous variables.
    """
    term_info = fit._term_info or {}

    valid_vars = []
    for var in variables:
        if var not in term_info:
            raise _unknown_variable(var, sorted(term_info.keys()), param="variables")

        kind = term_info[var].get("type")
        if kind not in ("continuous", "categorical"):
            raise ModelError.ValueError(
                title="No marginal effect",
                detail=f"Variable {var!r} has unsupported type {kind!r} for marginal effects.",
                code=Code.MARGINS_NO_EFFECT,
                where="GLM.margins",
                param="variables",
                got=var,
            )

        valid_vars.append(var)

    return valid_vars


# =============================================================================
# Margins Computation Functions
# =============================================================================


def _fitted_frame(fit: GLMFit) -> tuple[pl.DataFrame, np.ndarray]:
    """
    Return the (data, weights) the fit actually used.

    The frame is persisted by the ``GLM`` fit (post null-drop, post weight
    filter) and restricted here to in-domain rows when the fit had a
    ``where=`` clause, so margins average over exactly the fitted
    observations — matching Stata ``margins`` after a domain fit and R
    ``marginaleffects`` on ``svyglm(design = subset(...))``.
    """
    rows = fit._rows
    if rows is None:
        raise ModelError.ValueError(
            title="No fitted rows on this fit",
            detail="margins() averages over the rows the model was fitted on, which "
            "only a fit from sample.glm.continuous(), binary() or count() carries.",
            code=Code.MODEL_NOT_FITTED,
            where="GLM.margins",
        )
    frame, w_col, d_col = rows.frame, rows.weight_col, rows.domain_col
    if d_col is not None and d_col in frame.columns:
        frame = frame.filter(pl.col(d_col)).drop(d_col)

    weights = frame.get_column(w_col).to_numpy().astype(float)
    return frame, weights


def _term_derivative_matrix(
    fit: GLMFit,
    data: pl.DataFrame,
    var: str,
) -> np.ndarray:
    """
    Build the n x k matrix D with D[:, j] = d X_j / d var.

    Each engineered feature column is a product of factors (split on
    ':'). The derivative w.r.t. a continuous variable follows the
    product rule: sum over each occurrence of `var` of the product of
    the remaining factors (Cat dummies and other covariates evaluated
    at their observed values). Terms not involving `var` have zero
    derivative.
    """
    terms = design_terms(fit)
    n = data.height
    D = np.zeros((n, len(terms)))

    # Every factor that survives the product rule, evaluated once.
    needed = sorted(
        {
            part
            for term in terms
            if term != "_intercept_"
            for parts in [term.split(":")]
            if var in parts
            for part in parts
        }
    )
    factors = term_matrix(data, fit, needed) if needed else np.zeros((n, 0))
    factor_idx = {name: i for i, name in enumerate(needed)}

    for j, term in enumerate(terms):
        if term == "_intercept_":
            continue
        parts = term.split(":")
        occurrences = [i for i, p in enumerate(parts) if p == var]
        if not occurrences:
            continue
        dcol = np.zeros(n)
        for occ in occurrences:
            prod = np.ones(n)
            for i, part in enumerate(parts):
                if i == occ:
                    continue
                prod = prod * factors[:, factor_idx[part]]
            dcol += prod
        D[:, j] = dcol

    return D


def _assign(data: pl.DataFrame, fit: GLMFit, values: dict[str, object]) -> pl.DataFrame:
    """Set each variable to one value on every row (the counterfactual data)."""
    term_info = fit._term_info or {}
    exprs = []
    for var, val in values.items():
        # A categorical level must keep the column's fitted dtype so the rebuilt
        # dummies match; a continuous one must not, or an integer column would
        # truncate a fractional value.
        is_cat = (term_info.get(var) or {}).get("type") == "categorical"
        exprs.append(pl.lit(val, dtype=data.schema.get(var) if is_cat else None).alias(var))
    return data.with_columns(exprs)


def _continuous_ame(
    fit: GLMFit,
    resp: Response,
    data: pl.DataFrame,
    X: np.ndarray,
    var: str,
    *,
    weights: np.ndarray,
    w_sum: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Average derivative of each outcome's prediction with respect to a
    continuous `var`, one per outcome.

    The derivative covers the full linear predictor, so interaction terms
    contribute beta_x + beta_{x:z} * z at the observed z.
    """
    D = _term_derivative_matrix(fit, data, var)
    if not D.any():
        raise ModelError.ValueError(
            title="No marginal effect",
            detail=f"Variable {var!r} has no derivative with respect to any fitted "
            f"coefficient; it cannot have a marginal effect in this model.",
            code=Code.MARGINS_NO_EFFECT,
            where="GLM.margins",
            param="variables",
            got=var,
        )
    est, grad = resp.slope(X, D, offset_values(fit, data), weights)
    return est / w_sum, _se(grad / w_sum, resp.cov)


def _se(grad: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Delta-method SEs, one per row of ``grad``; NaN where it touches an unidentified coefficient."""
    return np.sqrt(np.maximum(delta_var(np.atleast_2d(grad), cov), 0.0))


def _categorical_contrasts(
    fit: GLMFit,
    resp: Response,
    data: pl.DataFrame,
    var: str,
    info: dict,
    *,
    weights: np.ndarray,
    w_sum: float,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Average marginal effect of a categorical predictor: a discrete contrast,
    not a derivative.

    For each non-reference level k, with every other covariate held at its
    observed value,

        AME_k = mean_w[ mu(x, var=k) - mu(x, var=ref) ]

    and by the delta method, with mu'(.) = dmu/deta,

        d(AME_k)/dbeta = mean_w[ mu'(eta_k) x_k - mu'(eta_ref) x_ref ]

    per outcome. Matches `avg_slopes()` in R marginaleffects, which reports
    the same quantity for a factor under the label "k - ref".
    """
    levels = list(info.get("levels") or [])
    labels = info.get("labels") or {}

    def text(level: object) -> str:
        return str(labels.get(level, level))

    ref = info.get("ref")
    others = [lv for lv in levels if lv != ref]
    if not others:
        raise ModelError.ValueError(
            title="No marginal effect",
            detail=f"Categorical {var!r} has no non-reference level to contrast.",
            code=Code.MARGINS_NO_EFFECT,
            where="GLM.margins",
            param="variables",
            got=var,
        )

    offset = offset_values(fit, data)

    def _counterfactual(level: object) -> tuple[np.ndarray, np.ndarray]:
        X = prediction_matrix(_assign(data, fit, {var: level}), fit)
        return resp.values(X, offset), resp.grad(X, offset, weights)

    mu_ref, grad_ref = _counterfactual(ref)
    margins, se = [], []
    for level in others:
        mu_k, grad_k = _counterfactual(level)
        margins.append(weights @ (mu_k - mu_ref) / w_sum)
        se.append(_se((grad_k - grad_ref) / w_sum, resp.cov))

    return [f"{text(lv)} - {text(ref)}" for lv in others], np.array(margins), np.array(se)


def _with_ci(
    fit: GLMFit,
    resp: Response,
    term: str,
    margins: np.ndarray,
    se: np.ndarray,
    *,
    alpha: float,
    margin_type: str,
    keep: list[int],
    at: dict[str, np.ndarray] | None = None,
    contrast: np.ndarray | None = None,
) -> GLMMargins:
    """
    One margin per row of ``margins`` (cells x outcomes) and kept outcome,
    the outcome varying fastest; ``at`` and ``contrast`` are per cell.
    """
    from scipy import stats

    m, s = margins[:, keep].ravel(), se[:, keep].ravel()
    per_cell = len(keep)
    t_crit = stats.t.ppf(1 - alpha / 2, resp.df)
    outcome = None
    if resp.outcomes is not None:
        outcome = np.tile(np.asarray(resp.outcomes)[keep], margins.shape[0])
    term_info = fit._term_info or {}
    at_labels = {
        var: term_info[var].get("labels") or {}
        for var in at or {}
        if (term_info.get(var) or {}).get("type") == "categorical"
    }
    return GLMMargins(
        y=fit.y,
        term=term,
        at=None if at is None else {k: np.repeat(v, per_cell) for k, v in at.items()},
        contrast=None if contrast is None else np.repeat(contrast, per_cell),
        est=m,
        se=s,
        lci=m - t_crit * s,
        uci=m + t_crit * s,
        df=resp.df,
        alpha=alpha,
        margin_type=margin_type,
        outcome=outcome,
        _at_labels=at_labels or None,
        _outcome_labels=getattr(fit, "_level_labels", None),
        _probability=outcome is not None or getattr(fit, "family", None) == "binomial",
    )


def _fitted_parts(fit: GLMFit) -> tuple[pl.DataFrame, np.ndarray, Response]:
    """The fit's frame and weights, and its outcomes' predictions."""
    if fit.covariance is None:
        raise ValueError("Covariance matrix not available")
    data, weights = _fitted_frame(fit)
    return data, weights, response_of(fit)


# =============================================================================
# The at= specification
# =============================================================================


class _AtSpec(msgspec.Struct, frozen=True):
    key: str | tuple[str, ...]
    names: tuple[str, ...]
    cells: list[tuple]

    @property
    def term(self) -> str:
        return "#".join(self.names)

    def column(self, j: int) -> np.ndarray:
        return np.asarray([cell[j] for cell in self.cells])


def _fitted_levels(fit: GLMFit, var: str, key: object) -> list:
    from svy.errors._model import ModelError

    info = (fit._term_info or {}).get(var) or {}
    if info.get("type") != "categorical":
        raise ModelError.ValueError(
            title="No levels to enumerate",
            detail=(
                f"at={{{key!r}: None}} asks for every fitted level of {var!r}, "
                "but it is not categorical in the model."
            ),
            code=Code.MARGINS_AT_LEVELS,
            where="GLM.margins",
            param="at",
            got=var,
            hint=f"List the values of {var!r} to use.",
        )
    return list(info.get("levels") or [])


def _parse_at(fit: GLMFit, at: dict) -> list[_AtSpec]:
    """
    Turn `at=` into cells: a string key is one variable at each value, a
    tuple key is several variables at each listed cell; None enumerates the
    fitted levels (the full grid for a tuple key).
    """
    from svy.errors._model import ModelError

    if not isinstance(at, dict):
        raise ModelError.TypeError(
            title="at= must be a dict",
            detail=f"Got {type(at).__name__}.",
            code=Code.MARGINS_AT_TYPE,
            where="GLM.margins",
            param="at",
            got=type(at).__name__,
            hint='e.g. at={"x": [1, 2]} or at={("a", "b"): [("a1", "b1"), ("a2", "b2")]}',
        )

    specs: list[_AtSpec] = []
    for key, values in at.items():
        if isinstance(key, str):
            names: tuple[str, ...] = (key,)
        elif (
            isinstance(key, tuple)
            and key
            and all(isinstance(k, str) for k in key)
            and len(set(key)) == len(key)
        ):
            names = key
        else:
            raise ModelError.ValueError(
                title="Invalid at= key",
                detail=(
                    f"{key!r} is neither a variable name nor a tuple of distinct variable names."
                ),
                code=Code.MARGINS_AT_KEY,
                where="GLM.margins",
                param="at",
                got=key,
                hint='Use "x" for one variable or ("a", "b") for a joint margin.',
            )
        _validate_at_variables(fit, dict.fromkeys(names))

        if values is None:
            grid = [_fitted_levels(fit, var, key) for var in names]
            cells = list(itertools.product(*grid))
        elif isinstance(key, str):
            cells = [(v,) for v in values]
        else:
            cells = []
            for cell in values:
                if not isinstance(cell, (tuple, list)) or len(cell) != len(names):
                    raise ModelError.ValueError(
                        title="Cell does not match its key",
                        detail=(
                            f"at={{{key!r}: ...}} needs one value per variable in "
                            f"each cell; got {cell!r}."
                        ),
                        code=Code.MARGINS_AT_CELL,
                        where="GLM.margins",
                        param="at",
                        got=cell,
                        expected=f"a tuple of {len(names)} values",
                        hint=f"e.g. {tuple(f'<{n}>' for n in names)!r}, or None for every fitted level.",
                    )
                cells.append(tuple(cell))
        specs.append(_AtSpec(key=key, names=names, cells=cells))
    return specs


# =============================================================================
# Margins Computation Functions
# =============================================================================


def compute_predictive_margins(
    fit: GLMFit,
    variable: str,
    at_values: list | np.ndarray,
    alpha: float = 0.05,
    keep: list[int] | None = None,
) -> GLMMargins:
    """
    Compute predictive margins at specific values of a variable.

    For each value v, every fitted observation is set counterfactually
    to ``variable = v``, predictions are averaged with the survey
    weights, and the SE comes from the delta method over the
    design-based V(beta): se^2 = g' V g with
    g = sum_i w_i mu'(eta_i) x_i / sum_i w_i  (Stata ``margins``
    convention; covariates treated as fixed).
    """
    data, weights, resp = _fitted_parts(fit)
    at_values = np.asarray(at_values)

    # The single-column fast path is only valid when `variable` is a plain
    # feature column that appears in no interaction term; otherwise the
    # interaction columns must be rebuilt from the counterfactual data.
    terms = design_terms(fit)
    col_idx = terms.index(variable) if variable in terms else None
    in_interaction = any(":" in t and variable in t.split(":") for t in terms)
    if col_idx is not None and not in_interaction:
        X_base = prediction_matrix(data, fit)

        def design(value: object) -> np.ndarray:
            X_cf = X_base.copy()
            X_cf[:, col_idx] = float(value)  # type: ignore[arg-type]
            return X_cf
    else:

        def design(value: object) -> np.ndarray:
            return prediction_matrix(_assign(data, fit, {variable: value}), fit)

    margins, se = _average_predictions(fit, resp, data, weights, map(design, at_values))
    return _with_ci(
        fit,
        resp,
        variable,
        margins,
        se,
        alpha=alpha,
        margin_type="predictive",
        keep=_all(resp) if keep is None else keep,
        at={variable: at_values},
    )


def compute_joint_predictive_margins(
    fit: GLMFit, spec: _AtSpec, alpha: float = 0.05, keep: list[int] | None = None
) -> GLMMargins:
    """Predictive margins with several variables set together, one row per cell."""
    data, weights, resp = _fitted_parts(fit)
    designs = (
        prediction_matrix(_assign(data, fit, dict(zip(spec.names, cell))), fit)
        for cell in spec.cells
    )
    margins, se = _average_predictions(fit, resp, data, weights, designs)
    return _with_ci(
        fit,
        resp,
        spec.term,
        margins,
        se,
        alpha=alpha,
        margin_type="predictive",
        keep=_all(resp) if keep is None else keep,
        at={name: spec.column(j) for j, name in enumerate(spec.names)},
    )


def _all(resp: Response) -> list[int]:
    return list(range(1 if resp.outcomes is None else len(resp.outcomes)))


def _average_predictions(
    fit: GLMFit,
    resp: Response,
    data: pl.DataFrame,
    weights: np.ndarray,
    designs,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean prediction of each outcome and its delta-method SE, per design matrix."""
    # Counterfactual rows are the fitted rows with columns overwritten, so the
    # offset is the same for every design.
    offset = offset_values(fit, data)
    w_sum = weights.sum()
    margins, se = [], []
    for X_cf in designs:
        margins.append(weights @ resp.values(X_cf, offset) / w_sum)
        se.append(_se(resp.grad(X_cf, offset, weights) / w_sum, resp.cov))
    n_out = len(_all(resp))
    return (
        np.asarray(margins, dtype=float).reshape(-1, n_out),
        np.asarray(se, dtype=float).reshape(-1, n_out),
    )


def compute_average_marginal_effects(
    fit: GLMFit,
    variables: list[str] | None = None,
    alpha: float = 0.05,
    keep: list[int] | None = None,
) -> ResultList[GLMMargins]:
    """
    Compute average marginal effects: a derivative for a continuous
    predictor, a contrast per non-reference level for a categorical one.
    SEs use the delta method over the design-based V(beta).
    """
    data, weights, resp = _fitted_parts(fit)
    keep = _all(resp) if keep is None else keep
    w_sum = weights.sum()
    term_info = fit._term_info or {}

    if variables is None:
        variables = [
            name
            for name, info in term_info.items()
            if info.get("type") in ("continuous", "categorical")
        ]
    else:
        variables = _validate_ame_variables(fit, variables)

    X = prediction_matrix(data, fit)
    kw = dict(weights=weights, w_sum=w_sum)

    results = []
    for var in variables:
        info = term_info.get(var) or {}
        if info.get("type") == "categorical":
            labels, m, s = _categorical_contrasts(fit, resp, data, var, info, **kw)
            contrast = np.array(labels, dtype=object)
        else:
            ame, se_val = _continuous_ame(fit, resp, data, X, var, **kw)
            m, s, contrast = ame[None, :], se_val[None, :], None
        results.append(
            _with_ci(
                fit, resp, var, m, s, alpha=alpha, margin_type="ame", keep=keep, contrast=contrast
            )
        )
    return ResultList(results)


def compute_conditional_effects(
    fit: GLMFit,
    variables: list[str],
    specs: list[_AtSpec],
    alpha: float = 0.05,
    keep: list[int] | None = None,
) -> ResultList[GLMMargins]:
    """
    Average marginal effects with the `at` variables set to each cell on
    every fitted row: one result per (variable, at key), one row per cell
    (per cell and contrast for a categorical variable).
    """
    from svy.errors._model import ModelError

    data, weights, resp = _fitted_parts(fit)
    keep = _all(resp) if keep is None else keep
    w_sum = weights.sum()
    term_info = fit._term_info or {}
    variables = _validate_ame_variables(fit, variables)
    kw = dict(weights=weights, w_sum=w_sum)

    results = []
    for var in variables:
        info = term_info.get(var) or {}
        is_cat = info.get("type") == "categorical"
        for spec in specs:
            if var in spec.names:
                raise ModelError.ValueError(
                    title="Effect variable fixed by at=",
                    detail=(
                        f"{var!r} is in variables= and in at={{{spec.key!r}: ...}}; "
                        "its effect cannot be taken with it held fixed."
                    ),
                    code=Code.MARGINS_AT_CONFLICT,
                    where="GLM.margins",
                    param="at",
                    got=var,
                    hint=(
                        f"Drop {var!r} from at=, or drop variables= for its predictive margins."
                    ),
                )
            labels: list[str] = []
            rows: list[tuple] = []
            margins: list[np.ndarray] = []
            ses: list[np.ndarray] = []
            for cell in spec.cells:
                cf = _assign(data, fit, dict(zip(spec.names, cell)))
                if is_cat:
                    lab, m, s = _categorical_contrasts(fit, resp, cf, var, info, **kw)
                    labels.extend(lab)
                else:
                    X = prediction_matrix(cf, fit)
                    ame, se_val = _continuous_ame(fit, resp, cf, X, var, **kw)
                    m, s = ame[None, :], se_val[None, :]
                rows.extend([cell] * len(m))
                margins.extend(m)
                ses.extend(s)
            results.append(
                _with_ci(
                    fit,
                    resp,
                    var,
                    np.asarray(margins, dtype=float),
                    np.asarray(ses, dtype=float),
                    alpha=alpha,
                    margin_type="ame",
                    keep=keep,
                    contrast=np.array(labels, dtype=object) if is_cat else None,
                    at={
                        name: np.asarray([r[j] for r in rows]) for j, name in enumerate(spec.names)
                    },
                )
            )
    return ResultList(results)


# =============================================================================
# Main Entry Point
# =============================================================================


def margins(
    fit: GLMFit,
    at: dict[str | tuple[str, ...], list | None] | None = None,
    variables: str | Sequence[str] | None = None,
    *,
    alpha: float,
    keep: list[int] | None = None,
) -> GLMMargins | ResultList[GLMMargins]:
    """
    Compute marginal effects or predictive margins.

    Parameters
    ----------
    fit : GLMFit or OrdinalFit
        Fitted model.
    at : dict, optional
        Values to set on every fitted row, one margin per key. A string key
        sets one variable to each value: ``{"meals": [20, 50, 80]}``. A tuple
        key sets several together, one row per listed cell:
        ``{("a", "b"): [("a1", "b1"), ("a2", "b2")]}``. ``None`` as the value
        means every fitted level of a categorical (every combination for a
        tuple key).
    variables : str or sequence of str, optional
        Variables to compute marginal effects for. With `at`, the effects
        are taken at each `at` cell instead of over the observed values.
    alpha : float
        Significance level for confidence intervals.
    keep : list of int, optional
        Positions of the outcomes to report on a multi-level fit; None for all.

    Returns
    -------
    GLMMargins or ResultList
        One ``GLMMargins`` when the call names one term: ``variables`` a
        string, or one ``at`` key without ``variables``. Otherwise a list,
        one per (variable, ``at`` key); ``variables=None`` without ``at``
        means every predictor.

    Raises
    ------
    ValueError
        If a variable in `at` or `variables` is not in the model.
    """
    one_term = isinstance(variables, str) if variables is not None else at is not None
    if one_term and at is not None and len(at) != 1:
        one_term = False
    names = [variables] if isinstance(variables, str) else variables
    if fit._fits:
        from svy.glm._imputed import each_fit

        # Each fit averages over its own rows, which hold one imputation.
        if variables is not None and not isinstance(variables, str):
            variables = list(variables)
        return each_fit(
            fit,
            lambda f: margins(f, at=at, variables=variables, alpha=alpha, keep=keep),
            alpha=alpha,
        )

    if at is None:
        results = compute_average_marginal_effects(fit, names, alpha, keep)
    elif names is not None:
        results = compute_conditional_effects(fit, names, _parse_at(fit, at), alpha, keep)
    else:
        results = [
            compute_predictive_margins(fit, spec.key, [c[0] for c in spec.cells], alpha, keep)
            if isinstance(spec.key, str)
            else compute_joint_predictive_margins(fit, spec, alpha, keep)
            for spec in _parse_at(fit, at)
        ]
    if one_term:
        return _with_variance(results[0], fit.variance)
    return _with_variance(ResultList(results), fit.variance)


def _with_variance(result: Any, variance: str) -> Any:
    """``result``, or each margin of a list, naming the fit's variance method."""
    if isinstance(result, ResultList):
        return ResultList(msgspec.structs.replace(m, variance=variance) for m in result)
    return msgspec.structs.replace(result, variance=variance)
