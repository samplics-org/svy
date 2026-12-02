"""Numerical kernels: arrays in, arrays out; no polars, svy or results types."""

import importlib.util
import os

import jax


# Re-applied in case JAX was imported before svy_sae set the environment variables:
# variance components must not run in single precision.
jax.config.update("jax_enable_x64", True)

_cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
if _cache_dir:
    jax.config.update("jax_compilation_cache_dir", _cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    # Without filelock, a size limit disables the cache.
    if importlib.util.find_spec("filelock") is not None:
        jax.config.update("jax_compilation_cache_max_size", 512 * 1024 * 1024)
