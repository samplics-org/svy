import importlib.util
import os

from pathlib import Path
from typing import TYPE_CHECKING


# Set through the environment rather than `jax.config` so that importing svy_sae does not
# import JAX (public names resolve lazily); JAX reads them when it is first imported.
os.environ.setdefault("JAX_ENABLE_X64", "1")

if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
    try:
        _cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        _cache_dir = _cache_root / "svy_sae" / "jax_cache"
        if not _cache_dir.is_symlink():
            _cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not _cache_dir.is_symlink():
                os.environ["JAX_COMPILATION_CACHE_DIR"] = str(_cache_dir)
    except (OSError, RuntimeError):
        pass

# JAX caches only computations slower to compile than this (default 1 s); our kernels
# are many and small, so the default would cache none of them.
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.0")

# Without filelock, a size limit makes JAX silently disable the cache, not leave it unbounded.
if importlib.util.find_spec("filelock") is not None:
    os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", str(512 * 1024 * 1024))


if TYPE_CHECKING:
    from .area import AreaLevel
    from .proximity import (
        ContiguityProx,
        DistanceProx,
        NearestProx,
        PairsProx,
        Prox,
        Proximity,
    )
    from .results import (
        AreaMatch,
        BenchmarkReport,
        Candidate,
        FixedEffect,
        SAEPred,
        SAEResults,
        SAEStats,
        Stepwise,
        VarianceComponent,
        compare,
    )
    from .smoothing import smooth_variance
    from .specs import (
        AR1,
        SAR,
        ArcsinTransform,
        Benchmark,
        Dynamic,
        Independent,
        Indicator,
        LogitTransform,
        LogTransform,
    )
    from .unit import UnitLevel
    from .warmup import warmup


# Public name -> defining submodule, imported on first use: `.area` and `.unit` pull in JAX.
_LAZY_NAMES = {
    "AreaLevel": ".area",
    "UnitLevel": ".unit",
    "smooth_variance": ".smoothing",
    "warmup": ".warmup",
    "Benchmark": ".specs",
    "LogTransform": ".specs",
    "ArcsinTransform": ".specs",
    "LogitTransform": ".specs",
    "Indicator": ".specs",
    "Independent": ".specs",
    "AR1": ".specs",
    "Dynamic": ".specs",
    "SAR": ".specs",
    "ContiguityProx": ".proximity",
    "NearestProx": ".proximity",
    "DistanceProx": ".proximity",
    "PairsProx": ".proximity",
    "Proximity": ".proximity",
    "Prox": ".proximity",
    "SAEResults": ".results",
    "SAEStats": ".results",
    "SAEPred": ".results",
    "AreaMatch": ".results",
    "BenchmarkReport": ".results",
    "FixedEffect": ".results",
    "VarianceComponent": ".results",
    "Candidate": ".results",
    "Stepwise": ".results",
    "compare": ".results",
}


def __getattr__(name: str):
    module = _LAZY_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(module, __name__), name)
    globals()[name] = value  # cache so later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "AreaLevel",
    "UnitLevel",
    "smooth_variance",
    "Benchmark",
    "LogTransform",
    "ArcsinTransform",
    "LogitTransform",
    "Indicator",
    "Independent",
    "AR1",
    "Dynamic",
    "SAR",
    "ContiguityProx",
    "NearestProx",
    "DistanceProx",
    "PairsProx",
    "Proximity",
    "Prox",
    "SAEStats",
    "SAEPred",
    "AreaMatch",
    "BenchmarkReport",
    "FixedEffect",
    "VarianceComponent",
    "Candidate",
    "Stepwise",
    "SAEResults",
    "compare",
    "warmup",
]

__version__ = "0.10.0"
