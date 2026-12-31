# svy/viz/_weights.py
"""The weight charts of ``sample.viz``: distributions, adjustment factors and trimming."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Sequence, cast

import numpy as np
import polars as pl

from svy.core._check import check_weights
from svy.errors import Code, DataError, VizError, WeightingError
from svy.viz._facet import (
    TITLE_LENGTH,
    ChartLabels,
    check_labels,
    fact_line,
    given_panels,
    make_panels,
    panel_grid,
    set_axis_labels,
    set_chart_title,
)
from svy.viz._intervals import as_number, wrapped
from svy.viz._options import figure_width, palette, sample_labels
from svy.viz._style import MARKERS, REFERENCE, SURFACE, load_pyplot, rc_params
from svy.weighting.trimming import _domain_masks


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.core.sample import Sample


class _Step(NamedTuple):
    prev: str
    new: str
    kind: str


class _Panel(NamedTuple):
    title: str | None
    rows: np.ndarray
    lower: float | None
    upper: float | None


def draw_weights(
    sample: Sample,
    *,
    wgts: Sequence[str] | None,
    relative: bool,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    steps = _steps(sample)
    if wgts is None:
        names = _lineage(sample, steps, where=where)
    else:
        names = [wgts] if isinstance(wgts, str) else list(wgts)
        if not names:
            raise VizError.invalid_value(
                where=where, param="wgts", got=names, detail="wgts= names no weight."
            )
    values = [_weights(sample, name, param="wgts", where=where) for name in names]
    checks = [check_weights(sample._data, name) for name in names]
    drawn = [w[np.isfinite(w) & (w != 0)] for w in values]
    if relative:
        drawn = [w / c.mean if c.mean else w for w, c in zip(drawn, checks)]
    edges = _edges(np.concatenate(drawn))

    created = ax is None
    with plt.rc_context({**rc_params(), "axes.grid.axis": "y"}) if created else nullcontext():
        if created:
            _, grid = plt.subplots(
                len(names),
                1,
                figsize=(figure_width(), 0.6 + 1.7 * len(names)),
                sharex=True,
                sharey=True,
                squeeze=False,
                layout="constrained",
            )
            axes = grid.ravel()
        else:
            axes = given_panels(ax, len(names), where=where)
        ylabel_text = "Units" if labels.ylabel is None else labels.ylabel
        for a, name, w, c in zip(axes, names, drawn, checks):
            _draw_histogram(a, w, edges, created=created, ylabel=ylabel_text)
            step = steps.get(name)
            facts = [f"{c.n - c.n_null - c.n_nonfinite - c.n_zero:,} units"]
            if c.deff is not None and c.ess is not None:
                facts += [f"Kish deff {c.deff:.2f}", f"effective n {c.ess:,.0f}"]
            facts += _left_out(zero=c.n_zero, missing=c.n_null + c.n_nonfinite)
            head = name if step is None else f"{name} ({step.kind})"
            a.set_title(f"{head}\n{fact_line(facts, created=created)}")
        default_x = "Weight / mean weight" if relative else "Weight"
        axes[-1].set_xlabel(default_x if labels.xlabel is None else labels.xlabel)
        set_chart_title(axes, labels, created=created)
    return axes


def draw_factors(
    sample: Sample,
    *,
    wgt: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    new = _current(sample, where=where) if wgt is None else wgt
    after = _weights(sample, new, param="wgt", where=where)
    step = _steps(sample).get(new)
    if step is None:
        raise VizError.adjustment_missing(
            where=where,
            detail=f"No adjustment that made {new!r} from another weight column is recorded.",
            hint="Chart a weight that a sample.weighting method made as a new column.",
        )
    before = _weights(sample, step.prev, param="wgt", where=where)
    known = np.isfinite(before) & np.isfinite(after) & (before != 0)
    factor = after[known] / before[known]
    drawn = factor[factor != 0]

    created = ax is None
    with plt.rc_context({**rc_params(), "axes.grid.axis": "y"}) if created else nullcontext():
        if created:
            _, a = plt.subplots(figsize=(figure_width(), 3.2), layout="constrained")
        else:
            a = given_panels(ax, 1, where=where)[0]
        a.axvline(1, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
        _draw_histogram(
            a,
            drawn,
            _edges(drawn),
            created=created,
            ylabel="Units" if labels.ylabel is None else labels.ylabel,
        )
        facts = [f"{drawn.size:,} units"]
        if drawn.size:
            facts.append(f"factors {drawn.min():,.3g} to {drawn.max():,.3g}")
        if zeroed := factor.size - drawn.size:
            facts.append(f"{zeroed:,} set to zero")
        facts += _left_out(
            zero=int((before == 0).sum()), missing=int((~known & (before != 0)).sum())
        )
        a.set_title(f"{new} ({step.kind})\n{fact_line(facts, created=created)}")
        default_x = f"Adjustment factor ({new} / {step.prev})"
        a.set_xlabel(default_x if labels.xlabel is None else labels.xlabel)
        set_chart_title([a], labels, created=created)
    return a


def draw_trimming(
    sample: Sample,
    *,
    wgt: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    records = _trim_records(sample, wgt, where=where)
    prev, new, by = (records[0][k] for k in ("prev_wgt", "new_wgt", "by"))
    before = _weights(sample, prev, param="wgt", where=where)
    after = _weights(sample, new, param="wgt", where=where)
    panels = _trim_panels(sample, records, by, before=before, after=after, where=where)

    created = ax is None
    grid = panel_grid(len(panels), created=created, beside=0.6 + 1.4)
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            n_cols = grid.columns
            axes = make_panels(
                plt,
                len(panels),
                n_cols,
                width=(5.2 if n_cols == 1 else 0.6 + 2.9 * n_cols) + 1.4,
                height=3.8,
                sharex=True,
                sharey=True,
            )
        else:
            axes = given_panels(ax, len(panels), where=where)
        for a, panel in zip(axes, panels):
            _draw_trimmed(a, panel, before, after, title_length=grid.title)
        _finish_trimming(axes, prev, new, created=created, labels=labels)
        set_chart_title(axes, labels, created=created)
    return axes if by else axes[0]


def _current(sample: Sample, *, where: str) -> str:
    wgt = sample._design.wgt
    if wgt is None:
        raise WeightingError.no_weight(where=where, method=where.rsplit(".", 1)[-1])
    return wgt


def _weights(sample: Sample, name: str, *, param: str, where: str) -> np.ndarray:
    data = cast(pl.DataFrame, sample._data)
    if name not in data.columns:
        raise DataError.missing_columns(
            where=where, param=param, missing=[name], available=data.columns
        )
    column = data.get_column(name)
    if not column.dtype.is_numeric():
        raise VizError.invalid_type(
            where=where, param=param, got=column.dtype, expected=f"a numeric column in {name!r}"
        )
    return column.cast(pl.Float64).fill_null(float("nan")).to_numpy()


def _steps(sample: Sample) -> dict[str, _Step]:
    """The recorded adjustment behind each weight, by the column it made."""
    records = [d.wgt_adjustment for d in sample.design_history if d.wgt_adjustment is not None]
    return {
        r.new_wgt: _Step(r.prev_wgt, r.new_wgt, r.kind) for r in records if r.prev_wgt != r.new_wgt
    }


def _lineage(sample: Sample, steps: dict[str, _Step], *, where: str) -> list[str]:
    """The current weight and the ones it was made from, first to last."""
    names = [_current(sample, where=where)]
    while (step := steps.get(names[-1])) and step.prev not in names:
        names.append(step.prev)
    return [n for n in reversed(names) if n in cast(pl.DataFrame, sample._data).columns]


def _edges(x: np.ndarray) -> np.ndarray:
    if not x.size:
        return np.array([0.0, 1.0])
    low, high = float(x.min()), float(x.max())
    if high - low <= 1e-9 * max(abs(low), abs(high)):
        half = 0.025 * abs(high)
        return np.array([low - half, high + half])
    return np.linspace(low, high, int(np.clip(np.ceil(2 * np.cbrt(x.size)), 10, 40)) + 1)


def _draw_histogram(
    ax: Axes, x: np.ndarray, edges: np.ndarray, *, created: bool, ylabel: str = "Units"
) -> None:
    from matplotlib.ticker import MaxNLocator

    from svy.viz._ticks import TICK_STEPS, FittingLocator

    ax.hist(x, bins=edges.tolist(), color=palette()[0], edgecolor=SURFACE, linewidth=0.6, zorder=2)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(as_number)
    ax.yaxis.set_major_formatter(as_number)
    if created:
        ax.xaxis.set_major_locator(FittingLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=TICK_STEPS, integer=True))


def _left_out(*, zero: int, missing: int) -> list[str]:
    parts = ((zero, "with zero weight"), (missing, "without a weight"))
    return [f"{n:,} {what}" for n, what in parts if n]


def _trim_records(sample: Sample, wgt: str | None, *, where: str) -> list[Mapping[str, Any]]:
    """What ``trim()`` recorded for ``wgt``, or for the last weight it made: one per domain."""
    found = [w.extra for w in sample.warnings.list(code=Code.WEIGHT_ADJ_AUDIT) if w.extra]
    found = [r for r in found if r.get("new_wgt") is not None]
    name = wgt if wgt is not None else found[-1]["new_wgt"] if found else None
    records = [r for r in found if r["new_wgt"] == name]
    if not records:
        what = "" if wgt is None else f" that made {wgt!r}"
        raise VizError.adjustment_missing(
            where=where,
            detail=f"No trim(){what} is recorded with a weight before and one after.",
            hint="Trim into a new column, sample.weighting.trim(..., wgt_name=...); "
            "wgt_name=None and trimming= in another method keep no weight from before.",
        )
    return records


def _trim_panels(
    sample: Sample,
    records: list[Mapping[str, Any]],
    by: list[str] | None,
    *,
    before: np.ndarray,
    after: np.ndarray,
    where: str,
) -> list[_Panel]:
    bounds = {r["domain"]: (r["lower_threshold"], r["upper_threshold"]) for r in records}
    if by is None:
        return [_Panel(None, np.ones(before.size, dtype=bool), *bounds["(global)"])]
    data = cast(pl.DataFrame, sample._data)
    missing = [c for c in by if c not in data.columns]
    if missing:
        raise DataError.missing_columns(
            where=where, param="by", missing=missing, available=data.columns
        )
    domains, _ = _domain_masks(data, by)
    panels = []
    for label, rows in domains:
        if label not in bounds and not np.array_equal(before[rows], after[rows], equal_nan=True):
            raise VizError.adjustment_missing(
                where=where,
                detail=f"The bounds that trimmed domain {label!r} are not recorded.",
                hint="Trim again if the domains changed since.",
            )
        title = _domain_title(sample, by, data.row(int(np.argmax(rows)), named=True))
        panels.append(_Panel(title, rows, *bounds.get(label, (None, None))))
    placed = np.any([rows for _, rows in domains], axis=0)
    if not np.all(placed):
        panels.append(_Panel("In no domain", ~placed, None, None))
    return panels


def _domain_title(sample: Sample, by: list[str], row: dict[str, Any]) -> str:
    parts = []
    for c in by:
        name, labels = sample_labels(sample, c)
        parts.append(f"{name}: {labels.get(row[c], row[c])}")
    return ", ".join(parts)


def _draw_trimmed(
    ax: Axes, panel: _Panel, before: np.ndarray, after: np.ndarray, *, title_length: int
) -> None:
    rows = panel.rows & np.isfinite(before) & np.isfinite(after) & (before > 0)
    x, y = before[rows], after[rows]
    # By the weight before: redistribution moves trimmed weights off the bound again.
    trimmed = np.zeros(x.size, dtype=bool)
    lines = [] if panel.title is None else [wrapped(panel.title, title_length)]
    for bound, side in ((panel.upper, "above"), (panel.lower, "below")):
        if bound is None:
            continue
        beyond = x > bound if side == "above" else x < bound
        trimmed |= beyond
        ax.axhline(bound, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
        lines.append(f"{beyond.sum():,} of {x.size:,} {side} {bound:,.4g}")
    if panel.lower is None and panel.upper is None:
        lines.append(f"Not trimmed: {x.size:,} units")
    elif x.size:
        ess = [w.sum() ** 2 / np.sum(w**2) for w in (x, y)]
        lines.append(f"Effective n {ess[0]:,.0f} to {ess[1]:,.0f}")
    if title_length < TITLE_LENGTH:
        lines = [wrapped(line, title_length) for line in lines]
    ax.set_title("\n".join(lines))
    ax.axline((0, 0), slope=1, color=REFERENCE, linewidth=0.8, label="No change", zorder=1)
    for k, (mine, label) in enumerate(((~trimmed, "Not trimmed"), (trimmed, "Trimmed"))):
        ax.plot(
            x[mine],
            y[mine],
            linestyle="none",
            marker=MARKERS[k],
            markersize=5,
            markerfacecolor=palette()[k],
            markeredgecolor=SURFACE,
            markeredgewidth=0.5,
            label=label,
            zorder=3,
        )


def _finish_trimming(
    axes: np.ndarray, prev: str, new: str, *, created: bool, labels: ChartLabels
) -> None:
    from matplotlib.ticker import MaxNLocator

    from svy.viz._ticks import TICK_STEPS, FittingLocator

    across, up = f"Weight before ({prev})", f"Weight after ({new})"
    set_axis_labels(axes, xlabel=across, ylabel=up, labels=labels, created=created)
    together = created and len(axes) > 1
    if together:
        axes[0].figure.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper")
    for a in axes:
        a.xaxis.set_major_formatter(as_number)
        a.yaxis.set_major_formatter(as_number)
        if created:
            a.grid(visible=True, axis="both")
            a.xaxis.set_major_locator(FittingLocator(3 if together else 6))
            a.yaxis.set_major_locator(MaxNLocator(6, steps=TICK_STEPS))
    if not together:
        axes[0].legend(**({"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)} if created else {}))
