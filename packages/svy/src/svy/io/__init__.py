"""Read files into a labelled ``Sample``, and write a ``Sample`` out."""

from .base import (
    read_csv,
    read_parquet,
    read_sas,
    read_spss,
    read_stata,
    write_csv,
    write_parquet,
    write_sas,
    write_spss,
    write_stata,
)


__all__ = [
    "read_csv",
    "read_parquet",
    "read_spss",
    "read_stata",
    "read_sas",
    "write_csv",
    "write_parquet",
    "write_spss",
    "write_stata",
    "write_sas",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(owner="svy.io", label="svy.io", name=name, available=__all__)
