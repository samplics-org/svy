from .deprecation import deprecated, deprecated_param
from .experimental import experimental
from .logconfig import enable_debug, enable_logging, temporary_log_level  # re-export
from .random_state import seed_from_rng


__all__ = [
    "deprecated",
    "deprecated_param",
    "experimental",
    "enable_logging",
    "enable_debug",
    "temporary_log_level",
    "seed_from_rng",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(
        owner="svy.utils", label="svy.utils", name=name, available=__all__
    )
