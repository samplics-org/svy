# svy/viz/_options.py
"""What every chart follows: the width and colors of ``svy.viz.set_options()``, and the label setting."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from svy.core.types import _MissingType
from svy.errors import VizError
from svy.ui.options import print_option
from svy.viz._style import COLORS, load_pyplot


if TYPE_CHECKING:
    from svy.core.sample import Sample


# Inches: narrower leaves no room for the axes, and a wider one is likely pixels or points.
_NARROWEST, _WIDEST = 3, 50

_options: dict[str, Any] = {"width": None, "colors": ()}


def update_options(
    *,
    width: float | None | _MissingType,
    colors: str | Sequence[str] | None | _MissingType,
    where: str,
) -> None:
    updates: dict[str, Any] = {}
    if not isinstance(width, _MissingType):
        updates["width"] = None if width is None else _checked_width(width, where=where)
    if not isinstance(colors, _MissingType):
        updates["colors"] = () if colors is None else _checked_colors(colors, where=where)
    _options.update(updates)


def set_width() -> float | None:
    width: float | None = _options["width"]
    return width


def figure_width(own: float = 6.4) -> float:
    """The width set for every figure, else the chart's ``own``."""
    width = set_width()
    return own if width is None else width


def palette() -> tuple[str, ...]:
    """The colors set, then svy's others in their order: always as many as ``COLORS``."""
    chosen = _options["colors"]
    return (*chosen, *(c for c in COLORS if c not in chosen))[: len(COLORS)]


def sample_labels(sample: Sample, var: str) -> tuple[str, Mapping[Any, str]]:
    """A variable's label and its codes' labels; its name and none under ``use_labels=False``."""
    if not print_option("use_labels"):
        return var, {}
    return sample.meta.var_labels.get(var) or var, sample.meta.value_labels.get(var) or {}


def _checked_width(width: Any, *, where: str) -> float:
    if isinstance(width, bool) or not isinstance(width, Real):
        raise VizError.invalid_type(
            where=where, param="width", got=width, expected="a number of inches, or None"
        )
    if not _NARROWEST < float(width) < _WIDEST:
        raise VizError.invalid_range(
            where=where,
            param="width",
            got=width,
            min_=_NARROWEST,
            max_=_WIDEST,
            detail="width= is the width of a figure in inches.",
        )
    return float(width)


def _checked_colors(colors: Any, *, where: str) -> tuple[str, ...]:
    names = [colors] if isinstance(colors, str) else colors
    if not isinstance(names, (list, tuple)) or not all(isinstance(c, str) for c in names):
        raise VizError.invalid_type(
            where=where,
            param="colors",
            got=colors,
            expected="hex codes or color names, e.g. ['#1F4E79', 'orange'], or None",
        )

    def refuse(got: Any, detail: str, hint: str | None = None) -> VizError:
        return VizError.invalid_value(
            where=where, param="colors", got=got, detail=detail, hint=hint
        )

    if not names:
        raise refuse(colors, "colors= names no color.", "Pass None for svy's own colors.")
    if len(names) > len(COLORS):
        raise refuse(len(names), f"A chart tells at most {len(COLORS)} groups apart.")

    load_pyplot(where=where)
    from matplotlib.colors import to_hex, to_rgba

    out: list[str] = []
    for name in names:
        try:
            alpha = to_rgba(name)[3]
        except ValueError:
            alpha = None
        if alpha is None or name.lower() == "none":
            raise refuse(name, f"{name!r} is not a color.", "Use a hex code, e.g. '#1F4E79'.")
        if alpha != 1:
            raise refuse(name, f"{name!r} is see-through; charts need solid colors.")
        code = to_hex(name).upper()
        if code in out:
            raise refuse(name, f"colors= has {code} twice, so two groups would look the same.")
        out.append(code)
    return tuple(out)
