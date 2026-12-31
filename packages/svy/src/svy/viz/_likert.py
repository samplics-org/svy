# svy/viz/_likert.py
"""Stacked bars around a center, behind ``Estimate.likert()`` and ``viz.likert()``."""

from __future__ import annotations

from contextlib import nullcontext
from numbers import Real
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.estimation.estimate import Estimate
from svy.ui.theme import PALETTE
from svy.viz._facet import (
    ChartLabels,
    Layout,
    check_labels,
    check_places,
    given_panels,
    make_panels,
    panel_grid,
    reject_overlap,
    set_axis_labels,
    set_chart_title,
)
from svy.viz._intervals import (
    add_legend,
    as_percent,
    panel_title,
    split_panels,
    wrapped,
)
from svy.viz._normalize import OUTCOME, PROB, Level, PlotData, normalize
from svy.viz._options import palette
from svy.viz._style import REFERENCE, SURFACE, load_pyplot, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes


AUTO = "auto"
_NEUTRAL = PALETTE["neutral"]["300"]
# More shades than this of two colors look alike.
_MAX_CATEGORIES = 11


class Scale(NamedTuple):
    """The categories in order, some perhaps chosen by nobody, and where the center is."""

    levels: list[Level]
    below: int  # how many categories lie left of the center
    neutral: Level | None

    def side(self, level: Level) -> int:
        """-1 left of the center, 0 on it, 1 right of it."""
        if level == self.neutral:
            return 0
        return -1 if self.levels.index(level) < self.below else 1


def draw_likert(
    data: Any,
    *,
    neutral: Any,
    rows: str | None,
    facet: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    d = normalize(data, where=where, numbers=("est",))
    category = _category(d, where=where)
    layout = _assign(d, category, rows=rows, facet=facet, where=where)
    # Leaving answers out with where= leaves their category, with no share.
    chosen = {lev for lev, est in zip(d.columns[category], d.numbers["est"]) if est != 0}
    scale = _scale(data, d, category, neutral, chosen, where=where)
    colors = _colors(scale)

    panels = split_panels(d, layout.facet)
    bars: list[Level | None] = [None] if layout.rows is None else list(d.levels(layout.rows))
    created = ax is None
    grid = panel_grid(len(panels), created=created, beside=1.4 + 1.2)
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            n_cols = grid.columns
            axes = make_panels(
                plt,
                len(panels),
                n_cols,
                width=(6.4 if n_cols == 1 else 1.4 + 2.8 * n_cols) + 1.2,
                height=max(0.9 + 0.42 * len(bars), 0.24 * (len(chosen) + 2)),
                sharex=True,
                sharey=True,
            )
        else:
            axes = given_panels(ax, len(panels), where=where)

        numbers = []
        for a, (level, at) in zip(axes, panels):
            shares = _shares(d, layout, category, at, bars, scale)
            numbers += _draw_bars(a, shares, scale, colors, chosen)
            a.set_yticks(range(len(bars)), [wrapped(b.text) if b else "" for b in bars])
            a.set_ylim(len(bars) - 0.5, -0.5)
            if level is not None:
                a.set_title(panel_title(d, layout.facet, level, grid.title))
        _finish_axes(axes, d, layout, scale, created=created, labels=labels)
        add_legend(axes, d, layout, created=created, own=False)
        set_chart_title(axes, labels, created=created)
        axes[0].get_figure(root=True).draw_without_rendering()  # settles how wide a bar is
        for text, bar in numbers:
            if text.get_window_extent().width > 0.9 * bar.get_window_extent().width:
                text.remove()
    return axes[0] if layout.facet is None else axes


def _category(d: PlotData, *, where: str) -> str:
    """The variable whose categories are stacked."""
    params = {lev.value if lev else None for lev in d.columns.get("param", ())}
    if d.category is None or d.category == PROB or params - {PopParam.PROP}:
        raise VizError.invalid_value(
            where=where,
            param="data",
            got=sorted(map(str, params)),
            detail="A Likert chart stacks the shares of a variable's categories.",
            hint="Estimate them first: sample.estimation.prop(...).",
        )
    return d.category


def _assign(
    d: PlotData, category: str, *, rows: str | None, facet: str | None, where: str
) -> Layout:
    given = {"rows": rows, "facet": facet}
    check_places(d, given, where=where)
    for param, name in given.items():
        if name == category:
            raise VizError.invalid_value(
                where=where,
                param=param,
                got=name,
                detail=f"The categories of '{name}' are the parts of each bar.",
            )
    left = [c for c in d.dimensions if c != category and c not in given.values()]
    if rows is None:
        rows = left.pop(0) if left else None
    if facet is None and left:
        facet = left.pop(0)
    if left:
        used = {"rows": rows, "facet": facet}
        raise VizError.unassigned(
            where=where,
            columns=left,
            assigned=", ".join(f"{k}={v!r}" for k, v in used.items()),
            places="two variables: rows= and facet=",
            function="likert",
        )
    layout = Layout(rows, facet, category)
    reject_overlap(d, layout, where=where, places=("rows", "facet"))
    return layout


# ---- the scale ------------------------------------------------------------------


def _scale(
    data: Any, d: PlotData, category: str, neutral: Any, chosen: set, *, where: str
) -> Scale:
    members: list[Estimate] = [data] if isinstance(data, Estimate) else []
    if isinstance(data, (list, tuple)):
        members = [e for e in data if e.estimates]
    seen = _seen(d, category, members, where=where)
    unused = [*(lev for lev in seen if lev not in chosen), *_unlisted(seen, members)]
    seen = [lev for lev in seen if lev in chosen]
    everything = _ordered([*seen, *unused], members, where=where)
    if len(everything) > _MAX_CATEGORIES:
        raise VizError.invalid_value(
            where=where,
            param="data",
            got=len(everything),
            detail=f"The scale has {len(everything)} categories; "
            f"two colors shade at most {_MAX_CATEGORIES} apart.",
            hint="Group some first, e.g. with sample.wrangling.recode().",
        )

    if neutral is not None and neutral != AUTO:
        level = _named(everything, neutral)
        if level is None:
            raise VizError.invalid_choice(
                where=where,
                param="neutral",
                got=neutral,
                allowed=[AUTO, None, *(lev.value for lev in everything)],
            )
        return Scale(everything, everything.index(level), level)

    scales = [s for c in (seen, everything) if (s := _halved(c, neutral)) is not None]
    if not scales:
        raise VizError.invalid_value(
            where=where,
            param="neutral",
            got=neutral,
            detail=f"The scale has {len(everything)} categories, so no center lies between two.",
            hint=f"Name the neutral one, e.g. neutral={everything[len(everything) // 2].value!r}.",
        )
    if len({tuple(s.side(lev) for lev in seen) for s in scales}) > 1:
        names = " or ".join(
            repr(lev.value) if lev.text == str(lev.value) else f"{lev.value!r} ({lev.text})"
            for lev in unused
        )
        raise VizError.invalid_value(
            where=where,
            param="neutral",
            got=neutral,
            detail=f"The center is unclear: no answer is {names}, and counting it moves the center.",
            hint="Name the neutral category with neutral=, or pass neutral=None if there is none.",
        )
    return scales[-1]


def _halved(levels: list[Level], neutral: str | None) -> Scale | None:
    """The scale split at its middle; None when it is odd and has no neutral category."""
    half, odd = divmod(len(levels), 2)
    if odd and neutral is None:
        return None
    return Scale(levels, half, levels[half] if odd else None)


def _seen(d: PlotData, category: str, members: Sequence[Estimate], *, where: str) -> list[Level]:
    """The categories of the results, which several questions must share."""
    seen = d.levels(category)
    texts: dict[Any, str] = {}
    for lev in seen:
        if texts.setdefault(lev.value, lev.text) != lev.text:
            raise _different_scales(where, f"{lev.value!r} is {texts[lev.value]} and {lev.text}")
    if d.nested:
        of: dict[Any, set] = {}
        for y, lev in zip(d.columns[OUTCOME], d.columns[category]):
            of.setdefault(y, set()).add(lev)
        first, *others = of.items()
        for y, levels in others:
            if not levels & first[1]:
                raise _different_scales(
                    where, f"{first[0].text} and {y.text} have no category in common"
                )
    return _ordered(seen, members, where=where)


def _different_scales(where: str, detail: str) -> VizError:
    return VizError.invalid_value(
        where=where,
        param="data",
        got=None,
        detail=f"The questions have different answers: {detail}.",
        hint="Chart the questions of one scale together.",
    )


def _unlisted(seen: list[Level], members: Sequence[Estimate]) -> list[Level]:
    """The categories no estimate has, which only an Enum or value labels can tell."""
    known = {lev.value for lev in seen}
    out: dict[Any, Level] = {}
    for e in members:
        var = e.estimates[0].y
        for name in e.level_orders.get(var, ()):
            out.setdefault(name, Level(name, str(name)))
        if e.metadata is not None:
            for label in e.metadata._resolve(var).value_labels:
                if isinstance(label.code, Real):
                    out.setdefault(label.code, Level(label.code, label.label))
    return [lev for value, lev in out.items() if value not in known]


def _ordered(levels: list[Level], members: Sequence[Estimate], *, where: str) -> list[Level]:
    if all(isinstance(lev.value, Real) for lev in levels):
        return sorted(levels, key=lambda lev: lev.value)
    if not members:
        return levels  # a frame's rows give the order
    orders = {tuple(e.level_orders.get(e.estimates[0].y, ())) for e in members}
    if () in orders:
        raise VizError.invalid_value(
            where=where,
            param="data",
            got=[lev.value for lev in levels],
            detail="Text answers have no order but the alphabet's.",
            hint="Give them one before estimating: cast the column to pl.Enum([...]) with "
            "sample.wrangling.mutate(), from one end of the scale to the other.",
        )
    if len(orders) > 1:
        raise _different_scales(where, "their Enums differ")
    (order,) = orders
    return sorted(levels, key=lambda lev: order.index(lev.value))


def _named(levels: list[Level], name: Any) -> Level | None:
    """The category with this value, or else this label."""
    by_value = next((lev for lev in levels if lev.value == name), None)
    return by_value or next((lev for lev in levels if lev.text == name), None)


# ---- drawing --------------------------------------------------------------------


def _colors(scale: Scale) -> dict[Level, tuple[float, float, float]]:
    """Two colors that fade toward the center, and gray on it."""
    from matplotlib.colors import to_rgb

    below = [lev for lev in scale.levels if scale.side(lev) < 0]
    above = [lev for lev in scale.levels if scale.side(lev) > 0]
    out = {} if scale.neutral is None else {scale.neutral: to_rgb(_NEUTRAL)}
    high, low = palette()[:2]
    for color, outward in ((low, below[::-1]), (high, above)):
        for k, lev in enumerate(outward, start=1):
            strength = 1.0 if len(outward) == 1 else 0.4 + 0.6 * (k - 1) / (len(outward) - 1)
            r, g, b = (1 - strength * (1 - c) for c in to_rgb(color))
            out[lev] = (r, g, b)
    return out


def _shares(
    d: PlotData,
    layout: Layout,
    category: str,
    at: list[int],
    bars: list[Level | None],
    scale: Scale,
) -> np.ndarray:
    """A row per bar and a column per category; NaN where there is no estimate."""
    shares = np.zeros((len(bars), len(scale.levels)))
    for i in at:
        bar = 0 if layout.rows is None else bars.index(d.columns[layout.rows][i])
        level = d.columns[category][i]
        assert level is not None
        shares[bar, scale.levels.index(level)] = d.numbers["est"][i]
    return shares


def _draw_bars(
    ax: Axes, shares: np.ndarray, scale: Scale, colors: dict, chosen: set
) -> list[tuple[Any, Any]]:
    """The bars; returns each share's text with the bar part it must fit in."""
    lost = np.isnan(shares).any(axis=1)
    shares = np.where(lost[:, None], 0.0, shares)
    sides = np.array([scale.side(lev) for lev in scale.levels])
    left = -shares[:, sides < 0].sum(axis=1) - shares[:, sides == 0].sum(axis=1) / 2
    ax.axvline(0, color=REFERENCE, linewidth=1.0, zorder=1)
    out = []
    for k, level in enumerate(scale.levels):
        if level not in chosen:
            continue
        width, color = shares[:, k], colors[level]
        drawn = ax.barh(
            range(len(width)),
            width,
            left=left,
            height=0.72,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.0,
            label=level.text,
            zorder=2,
        )
        dark = np.dot(color, (0.299, 0.587, 0.114)) < 0.55
        for y, (w, start, bar) in enumerate(zip(width, left, drawn)):
            if w > 0:
                text = ax.text(
                    start + w / 2,
                    y,
                    f"{100 * w:.0f}%",
                    ha="center",
                    va="center",
                    size="small",
                    color=SURFACE if dark else PALETTE["neutral"]["900"],
                    zorder=3,
                )
                out.append((text, bar))
        left = left + width
    for y in map(float, np.flatnonzero(lost)):
        ax.text(0, y, " no estimate", va="center", size="small", color=REFERENCE)
    return out


def _finish_axes(
    axes: np.ndarray,
    d: PlotData,
    layout: Layout,
    scale: Scale,
    *,
    created: bool,
    labels: ChartLabels,
) -> None:
    from svy.viz._ticks import FittingLocator

    if scale.neutral is not None:
        center = f"on {scale.neutral.text}"
    else:
        low, high = scale.levels[scale.below - 1], scale.levels[scale.below]
        center = f"between {low.text} and {high.text}"
    across = f"Share of answers, centered {center}"
    up = "" if layout.rows is None else d.title(layout.rows)
    set_axis_labels(axes, xlabel=across, ylabel=up, labels=labels, created=created)
    for a in axes:
        if created:
            a.use_sticky_edges = False
            a.autoscale_view(scaley=False)
            a.xaxis.set_major_locator(FittingLocator(4 if len(axes) > 1 else 8))
        a.xaxis.set_major_formatter(lambda value, _pos=None: as_percent(abs(value)))
