# svy/viz/_size.py
"""The charts behind ``Power.plot()``, ``SampleSize.plot()`` and ``viz.allocations()``."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, Mapping, NamedTuple, cast

import msgspec
import numpy as np

from svy.errors import Code, SvyError, VizError
from svy.size._frames import stratum_label
from svy.size.power import Power
from svy.size.types import TargetMean, TargetProp
from svy.viz._facet import (
    ChartLabels,
    check_labels,
    given_panels,
    set_axis_labels,
    set_chart_title,
)
from svy.viz._intervals import as_number, as_percent, wrapped
from svy.viz._options import figure_width, palette
from svy.viz._style import COLORS, MARKERS, REFERENCE, SURFACE, load_pyplot, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.size.base import SampleSize


_POINTS = 80
_ENOUGH_POWER = 0.9
# What a goal refuses past the reach of a curve: it stops there.
_BEYOND = (Code.POWER_UNREACHABLE, Code.POWER_N_EXCEEDS_POPULATION, Code.INVALID_RANGE)


class _Curve(NamedTuple):
    label: str | None
    x: np.ndarray
    y: np.ndarray
    at: tuple[float, float]


class _Goal(NamedTuple):
    """One stratum's goal, to ask again at another n."""

    label: str | None
    method: str
    args: dict[str, Any]
    n: float | tuple[float, float]

    def ask(self, times: float) -> Power | None:
        pair = isinstance(self.args.get("n"), tuple)
        n = tuple(v * times for v in cast(tuple, self.n)) if pair else _first(self.n) * times
        return _reach(getattr(Power(), self.method), **{**self.args, "n": n})


def draw_power(
    power: Power,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    target = power.target
    if target is None:
        raise VizError.empty_estimates(where=where, param="power")
    goals = [
        _Goal(_label(r.stratum), target.goal, _of_stratum(target.args, r.stratum), cast(Any, r.n))
        for r in power.rows
    ]
    if target.solve == "power":
        return _draw_power_curves(plt, goals, targets=[], ax=ax, where=where, labels=labels)
    levels = {float(g.args["power"]) for g in goals}
    at = f" at {as_percent(levels.pop())} power" if len(levels) == 1 else ""
    value_title = f"Smallest detectable difference{at}"
    if "prop" in target.goal:
        value_title += "\n(percentage points)"
    scale, across = _across(goals)
    curves = []
    for g in goals:
        times = np.geomspace(0.25, 2, _POINTS)
        curves.append(_curve(g, times, scale, lambda p: p.rows[0].effect))
    form = _as_points if "prop" in target.goal else as_number
    return _draw_curves(plt, curves, across, value_title, form, ax=ax, where=where, labels=labels)


def draw_sample_size(
    size: SampleSize,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes:
    if size.allocation is not None:
        return draw_allocations(
            {"": size}, title=title, xlabel=xlabel, ylabel=ylabel, ax=ax, where=where
        )
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    target = size.target
    if target is None:
        raise VizError.empty_estimates(where=where, param="size")
    args = msgspec.structs.asdict(target)
    if isinstance(target, (TargetProp, TargetMean)):
        return _draw_margins(plt, size, args, ax=ax, where=where, labels=labels)
    goals, targets = [], []
    for s in size.size:
        mine = _of_stratum(args, s.stratum)
        targets.append(float(mine.pop("power")))
        method = size.to_polars("sizes")["goal"][0]
        goals.append(_Goal(_label(s.stratum), method, mine, cast(Any, s.n)))
    return _draw_power_curves(plt, goals, targets=targets, ax=ax, where=where, labels=labels)


def draw_allocations(
    sizes: Mapping[str, SampleSize],
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes:
    from svy.size.base import SampleSize

    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    if not isinstance(sizes, Mapping) or not all(
        isinstance(s, SampleSize) for s in sizes.values()
    ):
        raise VizError.invalid_type(
            where=where, param="data", got=sizes, expected="a mapping of names to SampleSize"
        )
    if not sizes:
        raise VizError.empty_estimates(where=where, param="data")
    found = {}
    for name, s in sizes.items():
        if s.allocation is None:
            raise VizError.invalid_value(
                where=where,
                param="data",
                got=name,
                detail=f"{name!r} holds no allocation.",
                hint="Call allocate(...) on it first.",
            )
        found[name] = {a.stratum: a.n for a in s.allocation}
    strata = list(next(iter(found.values())))
    for name, by_stratum in found.items():
        if set(by_stratum) != set(strata):
            raise VizError.invalid_value(
                where=where,
                param="data",
                got=name,
                detail="The allocations are of different strata.",
                hint="Allocate each one with the same pop_size keys.",
            )
    _check_groups(len(found), column="data", where=where)

    created = ax is None
    height = 0.8 / len(found)
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            inches = 1.0 + len(strata) * (0.26 + 0.16 * len(found))
            _, a = plt.subplots(figsize=(figure_width(), inches), layout="constrained")
        else:
            a = given_panels(ax, 1, where=where)[0]
        for k, (name, by_stratum) in enumerate(found.items()):
            y = np.arange(len(strata)) + (k - (len(found) - 1) / 2) * height
            bars = a.barh(
                y,
                [by_stratum[s] for s in strata],
                height=height,
                color=palette()[k],
                edgecolor=SURFACE,
                linewidth=0.8,
                label=name or None,
                zorder=2,
            )
            a.bar_label(bars, [f"{by_stratum[s]:,}" for s in strata], padding=3, fontsize="small")
        a.set_yticks(range(len(strata)), [wrapped(stratum_label(s)) for s in strata])
        a.set_ylim(len(strata) - 0.5, -0.5)
        a.margins(x=0.1)
        a.xaxis.set_major_formatter(as_number)
        set_axis_labels([a], xlabel="Sample size", ylabel="", labels=labels, created=created)
        _finish(a, created=created, legend=len(found) > 1)
        set_chart_title([a], labels, created=created)
    return a


def _draw_power_curves(
    plt: Any,
    goals: list[_Goal],
    *,
    targets: list[float],
    ax: Any,
    where: str,
    labels: ChartLabels,
) -> Axes:
    scale, across = _across(goals)
    end = 2.0 * max(scale(g.n) for g in goals)
    ends = [end]
    for g in goals:
        for longer in (1, 2, 4, 8):
            far = g.ask(longer * end / scale(g.n))
            if far is not None and far.rows[0].power >= _ENOUGH_POWER:
                ends.append(longer * end)
                break
    curves = []
    for g in goals:
        reach = max(ends) / scale(g.n)
        times = np.append(np.linspace(reach / _POINTS, reach, _POINTS), 1.0)
        curves.append(_curve(g, np.sort(times), scale, lambda p: p.rows[0].power))
    a = _draw_curves(plt, curves, across, "Power", as_percent, ax=ax, where=where, labels=labels)
    for level in sorted(set(targets)):
        a.axhline(level, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
    a.set_ylim(0, 1.04)
    return a


def _draw_margins(
    plt: Any,
    size: SampleSize,
    args: dict[str, Any],
    *,
    ax: Any,
    where: str,
    labels: ChartLabels,
) -> Axes:
    from svy.size.base import SampleSize

    prop = isinstance(size.target, TargetProp)
    ask = SampleSize().estimate_prop if prop else SampleSize().estimate_mean
    curves = []
    for s in size.size:
        mine = _of_stratum(args, s.stratum)
        moe = float(mine["moe"])
        reached: dict[float, float] = {}
        for m in moe * np.geomspace(0.6, 3, _POINTS):
            found = _reach(ask, **{**mine, "moe": float(m)})
            if found is not None:
                # Sizes are whole units: keep the tightest margin each one gives.
                reached.setdefault(float(found.size[0].n), float(m))
        x = np.array(sorted(reached))
        curves.append(
            _Curve(_label(s.stratum), x, np.array([reached[n] for n in x]), (_first(s.n), moe))
        )
    value_title = "Margin of error" + (" (percentage points)" if prop else "")
    form = _as_points if prop else as_number
    return _draw_curves(
        plt, curves, "Sample size", value_title, form, ax=ax, where=where, labels=labels
    )


def _draw_curves(
    plt: Any,
    curves: list[_Curve],
    across: str,
    value_title: str,
    form: Callable[..., str],
    *,
    ax: Any,
    where: str,
    labels: ChartLabels,
) -> Axes:
    _check_groups(len(curves), column="stratum", where=where)
    created = ax is None
    with plt.rc_context({**rc_params(), "axes.grid.axis": "both"}) if created else nullcontext():
        if created:
            _, a = plt.subplots(figsize=(figure_width(), 3.8), layout="constrained")
        else:
            a = given_panels(ax, 1, where=where)[0]
        for k, c in enumerate(curves):
            a.plot(c.x, c.y, color=palette()[k], linewidth=1.5, zorder=2)
            a.plot(
                *[[v] for v in c.at],
                linestyle="none",
                marker=MARKERS[k],
                markersize=7,
                markerfacecolor=palette()[k],
                markeredgecolor=SURFACE,
                markeredgewidth=1.0,
                label=c.label,
                zorder=3,
            )
        a.set_xlim(left=0)
        set_axis_labels([a], xlabel=across, ylabel=value_title, labels=labels, created=created)
        a.xaxis.set_major_formatter(as_number)
        a.yaxis.set_major_formatter(form)
        _finish(a, created=created, legend=any(c.label for c in curves), title="Stratum")
        set_chart_title([a], labels, created=created)
    return a


def _finish(a: Axes, *, created: bool, legend: bool, title: str | None = None) -> None:
    from svy.viz._ticks import FittingLocator

    if created:
        a.xaxis.set_major_locator(FittingLocator(6))
    if legend:
        beside: dict[str, Any] = {
            "loc": "upper left",
            "bbox_to_anchor": (1.0, 1.0),
            "alignment": "left",
        }
        a.legend(title=title, **(beside if created else {}))


def _curve(
    goal: _Goal, times: np.ndarray, scale: Callable[[Any], float], read: Callable[[Power], Any]
) -> _Curve:
    x, y = [], []
    for t in times:
        found = goal.ask(float(t))
        if found is not None:
            x.append(scale(found.rows[0].n))
            y.append(float(read(found)))
    here = cast(Power, goal.ask(1.0))
    return _Curve(goal.label, np.array(x), np.array(y), (scale(goal.n), float(read(here))))


def _across(goals: list[_Goal]) -> tuple[Callable[[Any], float], str]:
    """How one n is read on the axis: each group's size when equal, else both together."""
    if not any(isinstance(g.n, tuple) for g in goals):
        return _first, "Sample size"
    if all(cast(tuple, g.n)[0] == cast(tuple, g.n)[1] for g in goals):
        return _first, "Sample size per group"
    return lambda n: float(sum(n)), "Sample size, both groups together"


def _reach(ask: Callable[..., Any], **args: Any) -> Any:
    try:
        return ask(**args)
    except SvyError as e:
        if e.code in _BEYOND:
            return None
        raise


def _of_stratum(args: Mapping[str, Any], stratum: Any) -> dict[str, Any]:
    return {k: v[stratum] if isinstance(v, Mapping) else v for k, v in args.items()}


def _first(n: Any) -> float:
    return float(n[0] if isinstance(n, tuple) else n)


def _label(stratum: Any) -> str | None:
    return None if stratum is None else stratum_label(stratum)


def _as_points(x: float, _pos: float | None = None) -> str:
    return as_number(100 * x)


def _check_groups(n: int, *, column: str, where: str) -> None:
    if n > len(COLORS):
        raise VizError.too_many_groups(
            where=where,
            column=column,
            n=n,
            limit=len(COLORS),
            param=column,
            hint="Chart fewer at a time.",
        )
