# src/svy/glm/prediction.py
"""
Prediction results for fitted GLM models.
"""

from __future__ import annotations

import logging

from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import polars as pl

from svy.errors import Code, ModelError
from svy.errors._api import guided_getattr
from svy.estimation.estimate import with_settings
from svy.glm._terms import prediction_matrix
from svy.glm.glm import delta_var, offset_values
from svy.glm.links import link_inverse, link_mu_eta
from svy.imputation._rubin import pool_rows
from svy.ui.printing import make_panel, render_rich_to_str, resolve_width
from svy.utils.formats import _fmt_conf_pct


if TYPE_CHECKING:
    from svy.glm.glm import GLMFit


log = logging.getLogger(__name__)

# Cells of the rows x levels x parameters gradients held at once; whole, they outgrow memory.
_GRADIENT_CELLS = 1 << 18


def df_text(df: float | np.ndarray) -> str:
    """One number, or the range of those of the rows."""
    low, high = f"{np.min(df):.1f}", f"{np.max(df):.1f}"
    return low if low == high else f"{low} to {high}"


def row_dfs(r: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """df as columns, with the FMI, when imputations are combined; else as a setting."""
    if np.ndim(r.df) == 0:
        return {}, {"df": float(r.df)}
    return {k: pl.Series(getattr(r, k), dtype=pl.Float64) for k in ("df", "fmi")}, {}


class GLMPred(msgspec.Struct, frozen=True):
    """
    Prediction results from a fitted model: one row per row of ``new_data``,
    or per (row, outcome level) on a multi-level fit, the level varying fastest.
    """

    __getattr__ = guided_getattr("GLMPred", "GLMPred")

    y: str  # the fit's response
    est: np.ndarray
    se: np.ndarray
    lci: np.ndarray
    uci: np.ndarray
    df: float | np.ndarray  # one per row when imputations are combined
    alpha: float
    residuals: np.ndarray | None = None
    variance: str = "Taylor"  # the fit's: "Taylor" or the replicate method
    #: The outcome level each row predicts; None on a GLM fit.
    level: np.ndarray | None = None
    fmi: np.ndarray | None = None  # fraction of missing information, per row, when combined
    _level_labels: dict | None = None  # level -> printed label

    def to_polars(self) -> pl.DataFrame:
        """
        One row per row of ``new_data``, in its order (per row and ``level`` on
        a multi-level fit, with ``level_label`` when the levels have value
        labels); ``row`` is the position in ``new_data``.
        """
        return glm_pred_frame(self)

    def _title(self) -> str:
        what = "GLM Predictions" if self.level is None else "Predicted probabilities"
        return f"{what} ({_fmt_conf_pct(self.alpha)}% CI)"

    def _level_rows(self) -> list[tuple[str, str, str, str]]:
        """Header rows of a multi-level prediction: the mean probability and SE per level."""
        levels = list(dict.fromkeys(self.level.tolist()))  # type: ignore[union-attr]
        rows = [("n", str(len(self) // max(1, len(levels))), "DF", df_text(self.df))]
        labels = self._level_labels or {}
        for lv in levels:
            at = self.level == lv  # type: ignore[union-attr]
            rows.append(
                (
                    f"P({labels.get(lv, lv)})",
                    f"{self.est[at].mean():.4f}",
                    "Mean SE",
                    f"{self.se[at].mean():.4f}",
                )
            )
        return rows

    def __len__(self) -> int:
        return len(self.est)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __plain_str__(self) -> str:
        """Plain-text fallback when rich is not installed. Never calls str(self)."""
        _L, _V, _R = 10, 10, 10

        def _row(lbl, val, rbl="", rval=""):
            left = f"{lbl:<{_L}}: {str(val):<{_V}}"
            right = f"  {rbl:<{_R}}: {rval}" if rbl else ""
            return f"  {left}{right}".rstrip()

        if self.level is not None:
            lines = [self._title()] + [_row(*r) for r in self._level_rows()]
            return "\n".join([*lines, "", "  Use .to_polars() for full results"])
        lines = [
            self._title(),
            _row("n", len(self), "DF", df_text(self.df)),
            _row("Mean ŷ", f"{self.est.mean():.4f}", "Mean SE", f"{self.se.mean():.4f}"),
            _row("Min ŷ", f"{self.est.min():.4f}", "Max ŷ", f"{self.est.max():.4f}"),
        ]
        if self.residuals is not None:
            lines.append(
                _row(
                    "Mean resid",
                    f"{self.residuals.mean():.4f}",
                    "Std resid",
                    f"{self.residuals.std():.4f}",
                )
            )
        lines += ["", "  Use .to_polars() for full results"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        conf_pct = _fmt_conf_pct(self.alpha)
        res_str = ", with residuals" if self.residuals is not None else ""
        if self.level is not None:
            res_str += f", {len(set(self.level.tolist()))} levels"
        return f"GLMPred(n={len(self)}, {conf_pct}% CI, df={df_text(self.df)}{res_str})"

    def __rich_console__(self, console, options):
        from rich.table import Table as RTable
        from rich.text import Text

        grid = RTable.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column(justify="right")
        grid.add_column(style="bold")
        grid.add_column(justify="right")

        if self.level is not None:
            for r in self._level_rows():
                grid.add_row(*r)
            children = [grid, Text(""), Text("Use .to_polars() for full results", style="dim")]
            yield make_panel(children, title=self._title(), obj=self, kind="estimate")
            return

        grid.add_row("n", str(len(self)), "DF", df_text(self.df))
        grid.add_row("Mean ŷ", f"{self.est.mean():.4f}", "Mean SE", f"{self.se.mean():.4f}")
        grid.add_row("Min ŷ", f"{self.est.min():.4f}", "Max ŷ", f"{self.est.max():.4f}")

        if self.residuals is not None:
            grid.add_row(
                "Mean resid",
                f"{self.residuals.mean():.4f}",
                "Std resid",
                f"{self.residuals.std():.4f}",
            )

        children = [grid, Text(""), Text("Use .to_polars() for full results", style="dim")]
        yield make_panel(children, title=self._title(), obj=self, kind="estimate")


def glm_pred_frame(r: Any) -> pl.DataFrame:
    """The table of a ``GLMPred``, shared with its serialized form (same field names)."""
    n = len(r.est)
    level = getattr(r, "level", None)
    per_row = 1 if level is None else max(1, len(dict.fromkeys(list(level))))
    data: dict[str, Any] = {
        "row": pl.Series(np.arange(n // per_row).repeat(per_row), dtype=pl.UInt32),
        "y_var": pl.Series([r.y] * n, dtype=pl.String),
    }
    if level is not None:
        data["level"] = pl.Series(level)
        labels = _labels_of(r)
        if labels:
            text = [labels.get(lv, str(lv)) for lv in level]
            data["level_label"] = pl.Series(text, dtype=pl.String)
    numbers = {"est": r.est, "se": r.se, "lci": r.lci, "uci": r.uci}
    if r.residuals is not None:
        numbers["residuals"] = r.residuals
    columns, settings = row_dfs(r)
    data |= {k: pl.Series(v, dtype=pl.Float64) for k, v in numbers.items()} | columns
    settings |= {"variance": r.variance, "alpha": float(r.alpha)}
    return with_settings(pl.DataFrame(data), settings, where="GLMPred.to_polars")


def _labels_of(r: Any) -> dict[Any, str]:
    """The level labels of a ``GLMPred`` or its saved form."""
    if isinstance(r, GLMPred):
        return r._level_labels or {}
    return {lv.code: lv.label for lv in r.level_labels or []}


def predict(fit: GLMFit, new_data: pl.DataFrame, *, alpha: float) -> GLMPred:
    from scipy import stats

    if not isinstance(new_data, pl.DataFrame):
        raise ModelError.invalid_type(
            where="GLM.predict", param="new_data", got=new_data, expected="a polars DataFrame"
        )
    if fit.covariance is None:
        raise ModelError.ValueError(
            title="No covariance on this fit",
            detail="The fit carries no coefficient covariance matrix.",
            code=Code.GLM_NO_COVARIANCE,
            where="GLM.predict",
        )

    X = prediction_matrix(new_data, fit)

    def linear(f: GLMFit) -> tuple[np.ndarray, np.ndarray]:
        beta = np.array([c.est for c in f.coefs])
        # The offset carries no coefficient, so it shifts eta without entering the variance.
        eta = X @ beta + offset_values(f, new_data)
        cov = cast(np.ndarray, f.covariance)
        return eta, np.sqrt(np.maximum(delta_var(X, cov), 0))

    df: float | np.ndarray
    if fit._fits:
        etas, ses = map(np.array, zip(*map(linear, fit._fits)))
        eta, se_eta, df, fmi = pool_rows(etas, ses, fit._design_df())
    else:
        (eta, se_eta), fmi = linear(fit), None
        df = fit.coefs[0].wald.df if fit.coefs[0].wald else 1e6

    t_crit = stats.t.ppf(1 - alpha / 2, df)
    est = link_inverse(fit.link, eta)
    # A decreasing link (inverse, inverse_squared) maps the upper eta bound to the lower mean.
    ends = (
        link_inverse(fit.link, eta - t_crit * se_eta),
        link_inverse(fit.link, eta + t_crit * se_eta),
    )
    lci, uci = np.minimum(*ends), np.maximum(*ends)
    se = se_eta * np.abs(link_mu_eta(fit.link, eta))

    residuals = None
    if fit.y in new_data.columns:
        residuals = new_data.get_column(fit.y).cast(pl.Float64).to_numpy() - est

    return GLMPred(
        y=fit.y,
        est=est,
        se=se,
        lci=lci,
        uci=uci,
        df=df,
        alpha=alpha,
        residuals=residuals,
        variance=fit.variance,
        fmi=fmi,
    )


def predict_levels(fit: Any, new_data: pl.DataFrame, *, alpha: float) -> GLMPred:
    """The probability of each outcome level of a multi-level fit, with symmetric t intervals."""
    from scipy import stats

    from svy.glm._imputed import each_fit
    from svy.glm._response import response_of

    if not isinstance(new_data, pl.DataFrame):
        raise ModelError.invalid_type(
            where="GLM.predict", param="new_data", got=new_data, expected="a polars DataFrame"
        )
    if fit._fits:
        return each_fit(fit, lambda f: predict_levels(f, new_data, alpha=alpha), alpha=alpha)
    resp = response_of(fit)
    X = prediction_matrix(new_data, fit)
    offset = offset_values(fit, new_data)
    probs = resp.values(X, offset)
    n, n_levels = probs.shape
    n_params = len(resp.theta)
    se = np.empty((n, n_levels))
    step = max(1, _GRADIENT_CELLS // (n_levels * n_params))
    for start in range(0, n, step):
        rows = slice(start, start + step)
        grads = resp.row_grads(X[rows], offset[rows] if np.ndim(offset) else offset)  # type: ignore[attr-defined]
        var = delta_var(grads.reshape(-1, n_params), resp.cov)
        se[rows] = np.sqrt(np.maximum(var, 0.0)).reshape(-1, n_levels)
    est, se = probs.ravel(), se.ravel()
    t_crit = stats.t.ppf(1 - alpha / 2, resp.df)
    return GLMPred(
        y=fit.y,
        est=est,
        se=se,
        lci=est - t_crit * se,
        uci=est + t_crit * se,
        df=resp.df,
        alpha=alpha,
        variance=fit.variance,
        level=np.tile(np.asarray(resp.outcomes), new_data.height),
        _level_labels=fit._level_labels,
    )
