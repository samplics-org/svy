"""Variable labels, value labels and label schemes: ``sample.meta`` and its records."""

from svy.metadata.labels import CategoryScheme, LabellingCatalog, SchemeEntry
from svy.metadata.variable_meta import (
    MetadataStore,
    SchemeRef,
    UserMissing,
    ValueLabel,
    VariableMeta,
)


__all__ = [
    "MetadataStore",
    "VariableMeta",
    "ValueLabel",
    "UserMissing",
    "SchemeRef",
    "LabellingCatalog",
    "CategoryScheme",
    "SchemeEntry",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(
        owner="svy.metadata", label="svy.metadata", name=name, available=__all__
    )
