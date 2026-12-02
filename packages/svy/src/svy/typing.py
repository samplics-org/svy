"""Type aliases for annotating code that calls svy."""

from svy.core.repwgts import RepWgts
from svy.core.terms import Feature
from svy.core.types import DF, DT, Category, Number, RNGLike
from svy.size.types import Target


__all__ = [
    "DF",
    "DT",
    "Category",
    "Feature",
    "Number",
    "RNGLike",
    "RepWgts",
    "Target",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(
        owner="svy.typing", label="svy.typing", name=name, available=__all__
    )
