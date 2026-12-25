"""Plots of a fit's stored diagnostics; each returns the matplotlib Axes it drew on."""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl

from svy.errors import UsageError


class ResultsPlots:
    """`results.plots`: reads only what the fit stored, so it works on decoded results too."""

    __slots__ = ("_res",)

    def __init__(self, results):
        self._res = results

    def qq(self, level: Literal["area", "residual"] = "area", *, ax=None):
        """Normal Q-Q plot of the standardized area effects or residuals (unit residuals at unit level)."""
        _choose(level, {"area": None, "residual": None}, "level")
        if level == "area":
            table, column, label = self._sampled(), "u_std", "area effects"
        else:
            table, column, _, label = self._residual_columns()
        test = "shapiro_area_effects" if level == "area" else "shapiro_residuals"
        values = np.sort(table[column].drop_nulls().to_numpy())
        from scipy import stats

        theory = stats.norm.ppf((np.arange(1, len(values) + 1) - 0.5) / len(values))
        ax = _axes(ax)
        ax.plot(theory, values, "o", alpha=0.7)
        # Reference line through the quartiles.
        q = np.quantile(values, [0.25, 0.75])
        z = stats.norm.ppf([0.25, 0.75])
        slope = (q[1] - q[0]) / (z[1] - z[0])
        ax.axline((z[0], q[0]), slope=slope, color="grey", linestyle="--")
        ax.set_xlabel("Normal quantiles")
        ax.set_ylabel(label.capitalize())
        ax.set_title(f"Q-Q: {label}{_p(self._test(test))}")
        return ax

    def residuals(self, against: str = "fitted", *, ax=None):
        """Standardized residuals against the fitted values (model scale) or a covariate."""
        table, resid, fitted, label = self._residual_columns()
        covariates = [c.removeprefix("x_") for c in table.columns if c.startswith("x_")]
        if against != "fitted" and against not in covariates:
            raise UsageError(
                title="Unknown residual plot",
                detail=f"against={against!r} is neither 'fitted' nor a covariate of this fit.",
                param="against",
                got=against,
                expected=["fitted"] + covariates,
            )
        x = table[fitted if against == "fitted" else f"x_{against}"].to_numpy()
        ax = _axes(ax)
        ax.plot(x, table[resid].to_numpy(), "o", alpha=0.7)
        ax.axhline(0, color="grey", linestyle="--")
        ax.set_xlabel("Fitted (model scale)" if against == "fitted" else against)
        ax.set_ylabel(label.capitalize())
        test = self._test(f"resid_vs_{against}")
        has_r = test is not None and test.statistic is not None
        r = f" (r = {test.statistic:.2f}{_p(test, prefix=', ')})" if has_r else ""
        ax.set_title(f"Residuals against {against}{r}")
        return ax

    def shrinkage(self, *, ax=None):
        """Shrinkage factor against the sampling variance: noisy areas lean on the model."""
        table = self._sampled(area_level="shrinkage")
        var = "direct_var_t" if "direct_var_t" in table.columns else "direct_var"
        ax = _axes(ax)
        ax.plot(table[var].to_numpy(), table["gamma"].to_numpy(), "o", alpha=0.7)
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Sampling variance" + (" (model scale)" if var.endswith("_t") else ""))
        ax.set_ylabel("Weight on the direct estimate (gamma)")
        ax.set_title("Shrinkage")
        return ax

    def model_vs_direct(self, *, ax=None):
        """Model estimates against the direct ones, with the 45-degree line."""
        table = self._sampled(area_level="model_vs_direct")
        direct, pred = table["direct"].to_numpy(), table["pred"].to_numpy()
        ax = _axes(ax)
        ax.plot(direct, pred, "o", alpha=0.7)
        lo, hi = np.nanmin([direct, pred]), np.nanmax([direct, pred])
        ax.plot([lo, hi], [lo, hi], color="grey", linestyle="--")
        ax.set_xlabel("Direct estimate")
        ax.set_ylabel("Model estimate")
        ax.set_title(f"Model against direct (Brown{_p(self._test('brown'), prefix=' ')})")
        return ax

    def cv(self, *, ax=None):
        """Absolute CVs of direct and model estimates, by direct CV; unsampled areas last."""
        table = self._table(area_level="cv")
        sampled = table.filter(pl.col("in_sample")).sort("direct_cv", nulls_last=True)
        unsampled = table.filter(~pl.col("in_sample"))
        n = sampled.height
        ax = _axes(ax)
        ax.plot(np.arange(n), sampled["direct_cv"].to_numpy(), "o", alpha=0.7, label="Direct")
        model_cv = np.abs(np.concatenate([sampled["cv"].to_numpy(), unsampled["cv"].to_numpy()]))
        ax.plot(np.arange(len(model_cv)), model_cv, "o", alpha=0.7, label="Model")
        if unsampled.height:
            ax.axvline(n - 0.5, color="grey", linestyle=":")
        ax.set_xlabel("Areas, by direct CV (unsampled last)")
        ax.set_ylabel("CV")
        ax.set_title("Precision")
        ax.legend()
        return ax

    def cooks(self, threshold: float | None = None, *, ax=None):
        """Cook's distance by area; `threshold` defaults to 4 / number of sampled areas."""
        table = self._sampled()
        d = table["cooks_d"].to_numpy(allow_copy=True).astype(float)
        threshold = 4 / table.height if threshold is None else threshold
        x = np.arange(len(d))
        ax = _axes(ax)
        ax.vlines(x, 0, d)
        ax.axhline(threshold, color="grey", linestyle="--")
        areas = table["area"].to_list()
        for i in np.argsort(-np.nan_to_num(d))[:5]:
            if d[i] > threshold:
                ax.annotate(str(areas[i]), (x[i], d[i]), fontsize=8)
        ax.set_xlabel("Area")
        ax.set_ylabel("Cook's distance")
        ax.set_title("Influence")
        return ax

    def benchmark(self, *, ax=None):
        """Relative change benchmarking made to each group."""
        if self._res.benchmark is None:
            raise UsageError(
                title="Not benchmarked",
                detail="This fit has no benchmark to plot.",
                hint="Fit with fh(..., benchmark=Benchmark(...)).",
            )
        b = self._res.to_polars("benchmark")
        ax = _axes(ax)
        ax.bar([str(g) for g in b["group"].to_list()], b["change"].to_numpy())
        ax.axhline(0, color="grey")
        ax.set_xlabel("Group")
        ax.set_ylabel("Target / estimate before - 1")
        ax.set_title(f"Benchmarking ({b.height} groups)")
        return ax

    def compare(
        self,
        *others,
        what: Literal["cv", "pred"] = "cv",
        labels: list[str] | None = None,
        ax=None,
    ):
        """This fit against others on their common areas: absolute CVs by area, or estimates."""
        _choose(what, {"cv": None, "pred": None}, "what")
        fits = [self._res, *others]
        labels = labels or [r.model_type for r in fits]
        if len(labels) != len(fits):
            raise UsageError(
                title="One label per fit",
                detail=f"{len(fits)} fits but {len(labels)} labels.",
                param="labels",
            )
        tables = [
            ResultsPlots(r)
            ._table(area_level="compare")
            .select("area", "in_sample", "direct_cv", what)
            for r in fits
        ]
        joined = tables[0]
        for i, t in enumerate(tables[1:], start=1):
            joined = joined.join(t.select("area", pl.col(what).alias(f"{what}_{i}")), on="area")
        if joined.height == 0:
            raise UsageError(title="No common areas", detail="The fits share no area.")
        ax = _axes(ax)
        if what == "cv":
            joined = joined.sort(
                ["in_sample", "direct_cv"], descending=[True, False], nulls_last=True
            )
            x = np.arange(joined.height)
            ax.plot(x, joined["cv"].abs().to_numpy(), "o", alpha=0.7, label=labels[0])
            for i in range(1, len(fits)):
                ax.plot(x, joined[f"cv_{i}"].abs().to_numpy(), "o", alpha=0.7, label=labels[i])
            ax.set_xlabel("Areas, by direct CV (unsampled last)")
            ax.set_ylabel("CV")
        else:
            base = joined["pred"].to_numpy()
            for i in range(1, len(fits)):
                ax.plot(base, joined[f"pred_{i}"].to_numpy(), "o", alpha=0.7, label=labels[i])
            ax.axline((base.min(), base.min()), slope=1, color="grey", linestyle="--")
            ax.set_xlabel(labels[0])
            ax.set_ylabel("Other fit")
        ax.set_title(f"Comparison: {what}")
        ax.legend()
        return ax

    def _table(self, area_level: str | None = None) -> pl.DataFrame:
        """`area_level` names a plot that needs direct estimates, which unit-level fits lack."""
        d = self._res.diagnostics
        if d is None:
            raise UsageError(
                title="No diagnostics to plot",
                detail=f"This fit ({self._res.level}) carries no diagnostics.",
            )
        if area_level and d.level != "area":
            raise UsageError(
                title=f"No {area_level} plot for a unit-level fit",
                detail="It compares with direct estimates, which a unit-level fit does not have.",
                hint="Use qq(), residuals() or cooks().",
            )
        return self._res.to_polars("diagnostics")

    def _sampled(self, area_level: str | None = None) -> pl.DataFrame:
        return self._table(area_level).filter(pl.col("in_sample"))

    def _residual_columns(self):
        """Residual table and its residual and fitted columns: units at unit level."""
        d = self._res.diagnostics
        if d is not None and d.level == "unit":
            units = self._res.to_polars("units")
            return units, "resid_std", "fitted_conditional", "standardized unit residuals"
        return self._sampled(), "resid_std", "fitted", "standardized residuals"

    def _test(self, name: str):
        return self._res.diagnostics.test(name)


def _axes(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots()[1]


def _choose(value: str, options: dict, param: str):
    if value not in options:
        raise UsageError(
            title=f"Unknown {param}",
            detail=f"{param}={value!r} is not available.",
            param=param,
            got=value,
            expected=list(options),
        )
    return options[value]


def _p(test, prefix: str = " (") -> str:
    if test is None or test.p_value is None:
        return ""
    text = f"{prefix}p = {test.p_value:.3g}"
    return text + ")" if prefix == " (" else text
