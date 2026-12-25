"""svy-wide print defaults; an object's ``style()`` overrides them for that object."""

from __future__ import annotations

from typing import Any

from svy.core.types import _MISSING, _MissingType
from svy.errors import UsageError


_DEFAULTS: dict[str, Any] = {"width": None, "decimals": None, "use_labels": True}
_options: dict[str, Any] = dict(_DEFAULTS)


def set_print_options(
    *,
    width: int | None | _MissingType = _MISSING,
    decimals: int | None | _MissingType = _MISSING,
    use_labels: bool | None | _MissingType = _MISSING,
) -> None:
    """Set how every svy object prints; only the options passed change, and None restores one.

    Parameters
    ----------
    width
        Characters per line (more than 20). None: ``SVY_PRINT_WIDTH``, else 120.
    decimals
        Decimal places for estimates and tables. None: each result's own.
    use_labels
        Show value labels instead of codes, in charts too. None: True.
    """
    where = "svy.set_print_options"
    updates: dict[str, Any] = {}
    if not isinstance(width, _MissingType):
        if width is not None and (isinstance(width, bool) or not isinstance(width, int)):
            raise UsageError.invalid_type(
                where=where, param="width", got=width, expected="int or None"
            )
        if width is not None and width <= 20:
            raise UsageError.invalid_range(
                where=where, param="width", got=width, hint="Use more than 20 characters."
            )
        updates["width"] = width
    if not isinstance(decimals, _MissingType):
        if decimals is not None and (isinstance(decimals, bool) or not isinstance(decimals, int)):
            raise UsageError.invalid_type(
                where=where, param="decimals", got=decimals, expected="int or None"
            )
        if decimals is not None and decimals < 0:
            raise UsageError.invalid_range(where=where, param="decimals", got=decimals, min_=0)
        updates["decimals"] = decimals
    if not isinstance(use_labels, _MissingType):
        if use_labels is not None and not isinstance(use_labels, bool):
            raise UsageError.invalid_type(
                where=where, param="use_labels", got=use_labels, expected="bool or None"
            )
        updates["use_labels"] = _DEFAULTS["use_labels"] if use_labels is None else use_labels
    _options.update(updates)


def print_option(name: str) -> Any:
    return _options[name]
