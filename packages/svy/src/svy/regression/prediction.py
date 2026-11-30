# src/svy/regression/prediction.py
"""
Prediction results for fitted GLM models.
"""

from __future__ import annotations

import logging

from typing import TYPE_CHECKING, Any, ClassVar

import msgspec
import numpy as np
import polars as pl

from svy.errors import Code, ModelError
from svy.errors._api import guided_getattr
from svy.estimation.estimate import with_settings
from svy.regression._terms import prediction_matrix
from svy.regression.glm import _print_width, delta_var, offset_values
from svy.regression.links import link_inverse, link_mu_eta
from svy.ui.printing import make_panel, render_rich_to_str, resolve_width
from svy.utils.formats import _fmt_conf_pct


if TYPE_CHECKING:
    from svy.regression.glm import GLMFit


log = logging.getLogger(__name__)


class GLMPred(msgspec.Struct, frozen=True):
    """Prediction results from a fitted GLM."""

    PRINT_WIDTH: ClassVar[int | None] = None

    __getattr__ = guided_getattr("GLMPred", "GLMPred")

    y: str  # the fit's response
    est: np.ndarray
    se: np.ndarray
    lci: np.ndarray
    uci: np.ndarray
    df: float
    alpha: float
    residuals: np.ndarray | None = None
    variance: str = "Taylor"  # the fit's: "Taylor" or the replicate method

    @classmethod
    def set_default_print_width(cls, width: int | None) -> None:
        if width is None:
            cls.PRINT_WIDTH = None
            return
        cls.PRINT_WIDTH = _print_width(width, where="GLMPred.set_default_print_width")

    def to_polars(self) -> pl.DataFrame:
        """One row per row of ``new_data``, in its order; ``row`` is the position."""
        return glm_pred_frame(self)

    def __len__(self) -> int:
        return len(self.est)

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __plain_str__(self) -> str:
        """Plain-text fallback when rich is not installed. Never calls str(self)."""
        conf_pct = _fmt_conf_pct(self.alpha)

        _L, _V, _R = 10, 10, 10

        def _row(lbl, val, rbl="", rval=""):
            left = f"{lbl:<{_L}}: {str(val):<{_V}}"
            right = f"  {rbl:<{_R}}: {rval}" if rbl else ""
            return f"  {left}{right}".rstrip()

        lines = [
            f"GLM Predictions ({conf_pct}% CI)",
            _row("n", len(self), "DF", f"{self.df:.1f}"),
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
        return f"GLMPred(n={len(self)}, {conf_pct}% CI, df={self.df:.1f}{res_str})"

    def __rich_console__(self, console, options):
        from rich.table import Table as RTable
        from rich.text import Text

        conf_pct = _fmt_conf_pct(self.alpha)

        grid = RTable.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column(justify="right")
        grid.add_column(style="bold")
        grid.add_column(justify="right")

        grid.add_row("n", str(len(self)), "DF", f"{self.df:.1f}")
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
        title = f"GLM Predictions ({conf_pct}% CI)"
        yield make_panel(children, title=title, obj=self, kind="estimate")

    def show(self, *, use_rich: bool = True) -> None:
        from svy.ui.printing import rich_available

        if use_rich and rich_available():
            import sys

            from rich.console import Console

            Console(
                file=sys.stdout,
                force_terminal=True,
                emoji=False,
                width=resolve_width(self),
                soft_wrap=True,
            ).print(self)
            return
        print(self.__plain_str__())


def glm_pred_frame(r: Any) -> pl.DataFrame:
    """The table of a ``GLMPred``, shared with its serialized form (same field names)."""
    n = len(r.est)
    data: dict[str, Any] = {
        "row": pl.Series(np.arange(n), dtype=pl.UInt32),
        "y_var": pl.Series([r.y] * n, dtype=pl.String),
    }
    numbers = {"est": r.est, "se": r.se, "lci": r.lci, "uci": r.uci}
    if r.residuals is not None:
        numbers["residuals"] = r.residuals
    data |= {k: pl.Series(v, dtype=pl.Float64) for k, v in numbers.items()}
    settings = {"df": float(r.df), "variance": r.variance, "alpha": float(r.alpha)}
    return with_settings(pl.DataFrame(data), settings, where="GLMPred.to_polars")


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
    beta = np.array([c.est for c in fit.coefs])
    df = fit.coefs[0].wald.df if fit.coefs[0].wald else 1e6

    # The offset carries no coefficient, so it shifts eta without entering the variance.
    eta = X @ beta + offset_values(fit, new_data)
    se_eta = np.sqrt(np.maximum(delta_var(X, fit.covariance), 0))

    t_crit = stats.t.ppf(1 - alpha / 2, df)
    est = link_inverse(fit.link, eta)
    lci = link_inverse(fit.link, eta - t_crit * se_eta)
    uci = link_inverse(fit.link, eta + t_crit * se_eta)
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
    )
