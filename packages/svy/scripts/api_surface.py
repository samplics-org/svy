"""Write svy's public API surface, read by introspection, as a JSON snapshot.

Each object is described once, under its first public spelling; namespaces map names to it.

    uv run python scripts/api_surface.py            # write tests/svy/api/surface.json
    uv run python scripts/api_surface.py --check    # exit 1 if the snapshot is stale
"""

from __future__ import annotations

import argparse
import collections
import enum
import importlib
import inspect
import json
import re
import sys
import types
import typing

from pathlib import Path
from typing import Any


SNAPSHOT = Path(__file__).resolve().parents[1] / "tests" / "svy" / "api" / "surface.json"

# Order matters: an object exported in several places is described under the first.
NAMESPACES = (
    "svy",
    "svy.estimation",
    "svy.categorical",
    "svy.glm",
    "svy.weighting",
    "svy.imputation",
    "svy.wrangling",
    "svy.sampling",
    "svy.size",
    "svy.io",
    "svy.metadata",
    "svy.serialize",
    "svy.datasets",
    "svy.viz",
    "svy.errors",
    "svy.enums",
    "svy.typing",
    "svy.utils",
    "svy.extensions",
    "svy.core",
)

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_SIMPLE = (bool, int, float, str, bytes, type(None))
# Slots (msgspec structs) and NamedTuple fields.
_FIELD_TYPES = (types.MemberDescriptorType, type(collections.namedtuple("_T", "a").a))


def _is_svy(obj: Any) -> bool:
    return (getattr(obj, "__module__", None) or "").split(".")[0] == "svy"


def _default(value: Any) -> str:
    # Sentinels repr with their address, which changes on every run.
    return _ADDRESS.sub("", repr(value))


class _Surface:
    def __init__(self) -> None:
        self.public: dict[int, str] = {}  # id(obj) -> first public spelling
        self.namespaces: dict[str, dict[str, str]] = {}
        self.objects: dict[str, dict[str, Any]] = {}

    def ref(self, obj: Any) -> str:
        if id(obj) in self.public:
            return self.public[id(obj)]
        module = getattr(obj, "__module__", "")
        qualname = getattr(obj, "__qualname__", type(obj).__qualname__)
        return qualname if module == "builtins" else f"{module}.{qualname}"

    def format_type(self, tp: Any) -> str:
        # typing's own reprs differ across Python versions (Optional[X] vs X | None).
        if tp is None or tp is type(None):
            return "None"
        if isinstance(tp, str):
            return tp
        if isinstance(tp, typing.ForwardRef):
            return tp.__forward_arg__
        if isinstance(tp, typing.TypeVar):
            return tp.__name__
        if isinstance(tp, list):
            return f"[{', '.join(self.format_type(a) for a in tp)}]"
        origin, args = typing.get_origin(tp), typing.get_args(tp)
        if origin in (typing.Union, types.UnionType):
            return " | ".join(self.format_type(a) for a in args)
        if origin is typing.Literal:
            return f"Literal[{', '.join(repr(a) for a in args)}]"
        if origin is not None and args:
            inner = ", ".join("..." if a is Ellipsis else self.format_type(a) for a in args)
            return f"{self.format_type(origin)}[{inner}]"
        if inspect.isclass(tp):
            return tp.__qualname__ if tp.__module__ == "typing" else self.ref(tp)
        return inspect.formatannotation(tp)

    def annotation(self, value: Any) -> str | None:
        return None if value is inspect.Parameter.empty else self.format_type(value)

    def signature(self, fn: Any, *, drop_first: bool = False) -> dict[str, Any] | None:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return None
        params = []
        for p in list(sig.parameters.values())[1 if drop_first else 0 :]:
            entry: dict[str, Any] = {"name": p.name, "kind": p.kind.name.lower()}
            if p.default is not inspect.Parameter.empty:
                entry["default"] = _default(p.default)
            if (ann := self.annotation(p.annotation)) is not None:
                entry["annotation"] = ann
            params.append(entry)
        out: dict[str, Any] = {"params": params}
        if (ret := self.annotation(sig.return_annotation)) is not None:
            out["returns"] = ret
        return out

    def collect(self) -> dict[str, Any]:
        for ns in NAMESPACES:
            module = importlib.import_module(ns)
            for name in sorted(module.__all__):
                obj = getattr(module, name)
                self.public.setdefault(id(obj), f"{ns}.{name}")
        for ns in NAMESPACES:
            module = importlib.import_module(ns)
            entries = {}
            for name in sorted(module.__all__):
                obj = getattr(module, name)
                path = self.public[id(obj)]
                entries[name] = path
                if path not in self.objects:
                    self.objects[path] = self.describe(obj)
            self.namespaces[ns] = entries
        return {
            "namespaces": self.namespaces,
            "objects": dict(sorted(self.objects.items())),
        }

    def describe(self, obj: Any) -> dict[str, Any]:
        if isinstance(obj, types.ModuleType):
            return {"kind": "module", "name": obj.__name__}
        if typing.get_origin(obj) is not None or isinstance(obj, typing.TypeVar):
            return {"kind": "alias", "type": self.format_type(obj)}
        if not _is_svy(obj) and (inspect.isclass(obj) or callable(obj)):
            return {"kind": "external", "ref": self.ref(obj)}
        if inspect.isclass(obj):
            return self.describe_class(obj)
        if callable(obj):
            return self.describe_function(obj)
        return {"kind": "value", "type": type(obj).__qualname__, "repr": _default(obj)}

    def describe_function(self, fn: Any, *, drop_first: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "function"}
        if (sig := self.signature(fn, drop_first=drop_first)) is not None:
            out.update(sig)
        if getattr(fn, "__svy_experimental__", False):
            out["experimental"] = True
        return out

    def describe_class(self, cls: type) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "class",
            "bases": [self.ref(b) for b in cls.__bases__ if b is not object],
        }
        if issubclass(cls, enum.Enum):
            out["kind"] = "enum"
            out["members"] = {m.name: _default(m.value) for m in cls}
        elif (sig := self.signature(cls)) is not None:
            out["init"] = sig
        out["attributes"] = self.describe_attributes(cls)
        if cls.__dict__.get("__svy_experimental__", False):
            out["experimental"] = True
        return out

    def describe_attributes(self, cls: type) -> dict[str, Any]:
        enum_members = set(cls.__members__) if issubclass(cls, enum.Enum) else set()
        out: dict[str, Any] = {}
        for name in sorted(dir(cls)):
            if name.startswith("_") or name in enum_members:
                continue
            owner = next((k for k in cls.__mro__ if name in vars(k)), None)
            if owner is None or not _is_svy(owner):
                continue
            out[name] = self.describe_attribute(vars(owner)[name], self.field_type(cls, name))
        return out

    def field_type(self, cls: type, name: str) -> str | None:
        for klass in cls.__mro__:
            annotations = inspect.get_annotations(klass)
            if name in annotations:
                return self.format_type(annotations[name])
        return None

    def describe_attribute(self, raw: Any, annotation: str | None) -> dict[str, Any]:
        if isinstance(raw, _FIELD_TYPES):
            return (
                {"kind": "field"}
                if annotation is None
                else {"kind": "field", "annotation": annotation}
            )
        if isinstance(raw, property):
            sig = self.signature(raw.fget) if raw.fget else None
            out: dict[str, Any] = {"kind": "property"}
            if sig and "returns" in sig:
                out["returns"] = sig["returns"]
            return out
        if isinstance(raw, staticmethod):
            return {**self.describe_function(raw.__func__), "kind": "staticmethod"}
        if isinstance(raw, classmethod):
            fn = raw.__func__
            return {**self.describe_function(fn, drop_first=True), "kind": "classmethod"}
        if inspect.isclass(raw):
            return {"kind": "class", "ref": self.ref(raw)}
        if inspect.isfunction(raw):
            return {**self.describe_function(raw, drop_first=True), "kind": "method"}
        if isinstance(raw, _SIMPLE):
            return {"kind": "value", "type": type(raw).__qualname__, "repr": _default(raw)}
        return {"kind": "attribute", "type": self.ref(type(raw))}


def surface() -> dict[str, Any]:
    return _Surface().collect()


def render() -> str:
    return json.dumps(surface(), indent=1, sort_keys=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the snapshot is stale")
    args = parser.parse_args()
    text = render()
    if args.check:
        if SNAPSHOT.read_text(encoding="utf-8") != text:
            print(f"{SNAPSHOT} is stale; run scripts/api_surface.py", file=sys.stderr)
            return 1
        return 0
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
