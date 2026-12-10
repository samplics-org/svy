# svy/utils/experimental.py
"""Mark a function or class experimental: it may change in any release, without a deprecation period."""

from __future__ import annotations

import functools
import inspect
import warnings

from typing import Any, Callable, TypeVar

from svy.errors import Code, ExperimentalWarning


F = TypeVar("F", bound=Callable[..., Any])

_NOTE = "**Experimental.** It may change in any release, without a deprecation period."
_WARNED: set[str] = set()


def _marked(doc: str | None) -> str:
    if not doc:
        return _NOTE
    summary, _, rest = inspect.cleandoc(doc).partition("\n")
    return f"{summary}\n\n{_NOTE}\n{rest}" if rest else f"{summary}\n\n{_NOTE}"


def _warning_first(fn: Callable[..., Any], name: str, kind: str) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        note = ExperimentalWarning(
            code=Code.EXPERIMENTAL,
            title=f"Experimental {kind}",
            detail=f"{name}() is experimental; it may change in any release, "
            "without a deprecation period.",
            hint="Silence it with warnings.filterwarnings('ignore', "
            "category=svy.errors.ExperimentalWarning).",
        )
        if name not in _WARNED:
            _WARNED.add(name)
            warnings.warn(note, stacklevel=2)
        result = fn(*args, **kwargs)
        add_findings = getattr(result, "_add_findings", None)
        return add_findings([note]) if callable(add_findings) else result

    return wrapper


def experimental(obj: F) -> F:
    """Warn on the first call, and note on every result, that ``obj`` is experimental.

    A class warns on its first construction. The warning is not recorded in
    ``sample.warnings``: it is about svy, not the data.
    """
    name = obj.__qualname__
    if inspect.isclass(obj):
        obj.__init__ = _warning_first(obj.__init__, name, "class")  # type: ignore[misc]
        obj.__doc__ = _marked(obj.__doc__)
        obj.__svy_experimental__ = True  # type: ignore[attr-defined]
        return obj
    wrapper = _warning_first(obj, name, "method")
    wrapper.__doc__ = _marked(obj.__doc__)
    wrapper.__svy_experimental__ = True  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]
