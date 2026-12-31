# svy/viz/_reliability.py
"""The chart of CVs behind ``Estimate.reliability()`` and ``viz.reliability()``."""

from __future__ import annotations

from contextlib import nullcontext
from numbers import Real
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.ui.theme import PALETTE
from svy.viz._facet import (
    ChartLabels,
    Layout,
    check_labels,
    check_places,
    given_panels,
    make_panels,
    panel_grid,
    set_axis_labels,
    set_chart_title,
)
from svy.viz._intervals import (
    add_legend,
    as_number,
    as_percent,
    panel_title,
    split_panels,
)
from svy.viz._normalize import OUTCOME, PlotData, normalize
from svy.viz._options import palette
from svy.viz._style import COLORS, MARKERS, REFERENCE, SURFACE, load_pyplot, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.text import Annotation


# Past this many estimates in a panel, only those over a cut-off are named.
_NAME_ALL = 20
# Where a name may go around its dot: offset in points, then alignment.
_SPOTS = (
    ((8, 0), "left", "center"),
    ((-8, 0), "right", "center"),
    ((0, 7), "center", "bottom"),
    ((0, -7), "center", "top"),
)


def draw_reliability(
    data: Any,
    *,
    caution: float | None,
    suppress: float | None,
    facet: str | None,
    group: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    _check_cutoffs(caution, suppress, where=where)
    d = normalize(data, where=where, numbers=("est", "cv"))
    check_places(d, {"facet": facet, "group": group}, where=where)
    if facet is None:
        # Estimates of different things have no common size.
        apart = [OUTCOME] if d.several_outcomes else []
        apart += ["param"] if "param" in d.columns and d.only("param") is None else []
        facet = next((c for c in apart if c != group), None)
    layout = Layout(None, facet, group)
    panels = split_panels(d, facet)
    groups = [None] if group is None else list(d.levels(group))
    if len(groups) > len(COLORS):
        raise VizError.too_many_groups(
            where=where, column=str(group), n=len(groups), limit=len(COLORS)
        )

    cv = np.abs(d.numbers["cv"])  # a negative estimate has a negative CV
    cutoffs = [c for c in (caution, suppress) if c is not None]
    top = _top(cv, cutoffs)
    created = ax is None
    legend = 0 if group is None else 1.2
    names = 1.2 if cutoffs else 0  # the names of the bands, right of the last panel
    grid = panel_grid(len(panels), created=created, beside=0.8 + legend + names)
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            n_cols = grid.columns
            axes = make_panels(
                plt,
                len(panels),
                n_cols,
                width=(6.4 if n_cols == 1 else 1.4 + 2.8 * n_cols) + legend,
                height=4.0,
                sharex=facet not in (OUTCOME, "param"),
                sharey=True,
            )
        else:
            axes = given_panels(ax, len(panels), where=where)

        for k, (a, (level, at)) in enumerate(zip(axes, panels)):
            last = (k + 1) % grid.columns == 0 or k + 1 == len(axes)
            _draw_bands(a, caution, suppress, top=top, named=last)
            for j, lev in enumerate(groups):
                mine = [i for i in at if group is None or d.columns[group][i] == lev]
                _draw_dots(
                    a,
                    d.numbers["est"][mine],
                    cv[mine],
                    top=top,
                    color=palette()[j],
                    marker=MARKERS[j],
                    label=None if lev is None else lev.text,
                )
            if level is not None:
                a.set_title(panel_title(d, facet, level, grid.title))
        _finish_axes(axes, d, layout, top=top, created=created, labels=labels)
        add_legend(axes, d, layout, created=created, own=False)
        set_chart_title(axes, labels, created=created)
        axes[0].get_figure(root=True).draw_without_rendering()  # settles where the dots are
        for a, (_, at) in zip(axes, panels):
            _name_dots(a, d, layout, at, cv, top=top, cutoffs=cutoffs)
    return axes[0] if facet is None else axes


def _check_cutoffs(caution: float | None, suppress: float | None, *, where: str) -> None:
    for param, value in (("caution", caution), ("suppress", suppress)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise VizError.invalid_type(
                where=where, param=param, got=value, expected="a CV, e.g. 0.3 for 30%"
            )
        if not 0 < value < 1:
            hint = f"For {value:g}%, pass {value / 100:g}." if 1 <= value < 100 else None
            raise VizError.invalid_value(
                where=where,
                param=param,
                got=value,
                detail=f"{param}= is a CV as a fraction, between 0 and 1.",
                hint=hint,
            )
    if caution is not None and suppress is not None and caution >= suppress:
        raise VizError.invalid_value(
            where=where,
            param="caution",
            got=caution,
            detail=f"caution= must be below suppress= ({suppress:g}).",
        )


def _top(cv: np.ndarray, cutoffs: list[float]) -> float:
    """The top of the CV axis: at most 100%, which a CV near a zero estimate can pass by far."""
    if (cv > 1).any():
        return 1.0
    highest = max([*cv[~np.isnan(cv)], *(1.1 * c for c in cutoffs)], default=0.0)
    return min(1.0, 1.15 * highest) or 1.0


def _draw_bands(
    ax: Axes, caution: float | None, suppress: float | None, *, top: float, named: bool
) -> None:
    support = PALETTE["support"]
    ceiling = 1.08 * top
    for low, high, color, name in (
        (caution, suppress or ceiling, support["warning"], "Use with caution"),
        (suppress, ceiling, support["error"], "Suppress"),
    ):
        if low is None:
            continue
        ax.axhspan(low, high, color=color, alpha=0.10, linewidth=0, zorder=0)
        ax.axhline(low, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
        if named:
            ax.text(
                1.01,
                (low + high) / 2,
                f"{name}\nabove {100 * low:.10g}%",
                transform=ax.get_yaxis_transform(),
                va="center",
                size="small",
                color=REFERENCE,
            )


def _draw_dots(
    ax: Axes,
    est: np.ndarray,
    cv: np.ndarray,
    *,
    top: float,
    color: str,
    marker: str,
    label: str | None,
) -> None:
    inside = cv <= 1
    ax.plot(
        est[inside],
        cv[inside],
        linestyle="none",
        marker=marker,
        markersize=7,
        markerfacecolor=color,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        label=label,
        zorder=3,
    )
    beyond = cv > 1
    if beyond.any():
        ax.plot(
            est[beyond],
            np.full(beyond.sum(), 1.04 * top),
            linestyle="none",
            marker="^",
            markersize=7,
            markerfacecolor=SURFACE,
            markeredgecolor=color,
            markeredgewidth=1.5,
            zorder=3,
        )


def _finish_axes(
    axes: np.ndarray,
    d: PlotData,
    layout: Layout,
    *,
    top: float,
    created: bool,
    labels: ChartLabels,
) -> None:
    from matplotlib.ticker import MaxNLocator

    from svy.viz._ticks import TICK_STEPS, FittingLocator

    percent = d.only("param") == PopParam.PROP
    across, up = _estimate_title(d, layout), "Coefficient of variation (CV)"
    set_axis_labels(axes, xlabel=across, ylabel=up, labels=labels, created=created)
    for a in axes:
        a.set_ylim(0, 1.08 * top)
        a.margins(x=0.08)
        a.yaxis.set_major_formatter(as_percent)
        a.xaxis.set_major_formatter(as_percent if percent else as_number)
        if created:
            a.xaxis.set_major_locator(FittingLocator(3 if len(axes) > 1 else 6))
            a.yaxis.set_major_locator(MaxNLocator(6, steps=TICK_STEPS))
            a.grid(visible=True, axis="both")


def _estimate_title(d: PlotData, layout: Layout) -> str:
    param = d.only("param")
    text = "Estimate" if param is None else str(param)
    outcome = d.columns.get(OUTCOME)
    if outcome and outcome[0] and not d.several_outcomes and d.category is None:
        text += f" of {outcome[0].text}"
    return text


def _name_dots(
    ax: Axes,
    d: PlotData,
    layout: Layout,
    at: list[int],
    cv: np.ndarray,
    *,
    top: float,
    cutoffs: list[float],
) -> None:
    """Name the estimates, least reliable first, wherever a name covers nothing else."""
    unnamed = [d.numbers["est"][i] for i in at if np.isnan(cv[i])]
    at = [i for i in at if not np.isnan(cv[i])]
    if unnamed:
        ax.text(
            0.01,
            0.98,
            f"{len(unnamed)} without a CV",
            transform=ax.transAxes,
            va="top",
            size="small",
            color=REFERENCE,
        )
    if len(at) > _NAME_ALL:
        at = [i for i in at if cv[i] > min(cutoffs, default=1)]
    several = ["param"] if "param" in d.columns and d.only("param") is None else []
    named_by = [c for c in (*d.dimensions, *several) if c not in (layout.facet, layout.group)]

    frame = ax.get_window_extent()
    pad = 3.5 * ax.figure.dpi / 72  # a dot's radius
    spots = {i: (d.numbers["est"][i], cv[i] if cv[i] <= 1 else 1.04 * top) for i in at}
    dots = ax.transData.transform(list(spots.values())) if spots else np.empty((0, 2))
    lines = [ax.transData.transform((0, c))[1] for c in cutoffs]
    taken = [t.get_window_extent() for t in ax.texts]

    def free(box: Any, *, off_lines: bool) -> bool:
        inside = frame.x0 <= box.x0 and box.x1 <= frame.x1
        inside = inside and frame.y0 <= box.y0 and box.y1 <= frame.y1
        crossed = off_lines and any(box.y0 <= y <= box.y1 for y in lines)
        return (
            inside
            and not crossed
            and not box.count_overlaps(taken)
            and not box.padded(pad).count_contains(dots)
        )

    for i in sorted(at, key=lambda i: -cv[i]):
        text = ", ".join(lev.text for c in named_by if (lev := d.columns[c][i]) is not None)
        if cv[i] > 1:
            size = f"CV {100 * cv[i]:,.1f}%" if np.isfinite(cv[i]) else "no CV, estimate is 0"
            text = f"{text}: {size}" if text else size
        if not text:
            continue
        note = ax.annotate(
            text, spots[i], textcoords="offset points", xytext=(0, 0), size="small", zorder=4
        )
        if _place(note, free):
            taken.append(note.get_window_extent())
        else:
            note.remove()


def _place(note: Annotation, free: Callable[..., bool]) -> bool:
    """Move ``note`` to a free spot around its dot, off the cut-off lines if it can."""
    for off_lines in (True, False):
        for offset, ha, va in _SPOTS:
            note.xyann = offset
            note.set(ha=ha, va=va)
            if free(note.get_window_extent(), off_lines=off_lines):
                return True
    return False
