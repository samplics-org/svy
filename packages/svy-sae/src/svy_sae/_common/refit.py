"""The arguments a fit was made with, kept on its results so it can be refitted."""

from __future__ import annotations

import inspect


class Call:
    __slots__ = ("estimator", "method", "arguments")

    def __init__(self, method: str, arguments: dict):
        """`arguments` is the method's locals() before its first statement."""
        arguments = dict(arguments)
        self.estimator = arguments.pop("self")
        self.method = method
        self.arguments = arguments

    def attach(self, results):
        results._call = self
        return results

    def rerun(self, changes: dict):
        from svy.errors import UsageError

        method = getattr(self.estimator, self.method)
        valid = list(inspect.signature(method).parameters)
        unknown = sorted(set(changes) - set(valid))
        if unknown:
            raise UsageError(
                title="Unknown argument",
                detail=f"{self.method}() has no argument {', '.join(map(repr, unknown))}.",
                param=unknown[0],
                got=unknown,
                expected=valid,
            )
        return method(**(self.arguments | changes))
