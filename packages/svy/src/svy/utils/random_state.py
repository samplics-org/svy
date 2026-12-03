# svy/utils/rng.py
from __future__ import annotations

import hashlib
import logging

from typing import Hashable, Sequence

import numpy as np
import numpy.typing as npt

from svy.core.types import RNGLike
from svy.errors import UsageError


log = logging.getLogger(__name__)


__all__ = [
    "RNGLike",
    "resolve_rng",
    "resolve_seed_sequence",
    "spawn_child_rngs",
    "seed_from_rng",
]


# ------------------------
# Helpers
# ------------------------


def _hash_to_words(
    *parts: str | bytes | int | float,
    salt: bytes = b"svy",
    digest_size: int = 16,  # 16 bytes = 4x uint32 (128 bits), sufficient for SeedSequence
) -> npt.NDArray[np.uint32]:
    """
    Stable hash of inputs into uint32 words for SeedSequence entropy.
    Uses BLAKE2b for speed and security.
    """
    # BLAKE2b 'person' must be <= 16 bytes.
    # We use it to domain-separate our hashes.
    h = hashlib.blake2b(digest_size=digest_size, person=salt[:16])

    for p in parts:
        if isinstance(p, str):
            h.update(p.encode("utf-8"))
        elif isinstance(p, (bytes, bytearray)):
            h.update(p)
        elif isinstance(p, (int, float)):
            h.update(str(p).encode("ascii"))
        else:
            # Fallback for hashable objects
            h.update(str(p).encode("utf-8"))

    # Buffer is guaranteed to be a multiple of 4 bytes if digest_size is.
    return np.frombuffer(h.digest(), dtype=np.uint32)


# ------------------------
# Public API
# ------------------------


def _check_random_state(rng: object) -> None:
    if rng is None or isinstance(
        rng, (np.random.Generator, np.random.SeedSequence, np.random.RandomState)
    ):
        return
    if not isinstance(rng, (int, np.integer)):
        raise UsageError.invalid_type(
            where=None,
            param="rng",
            got=rng,
            expected="an int seed, a numpy Generator or SeedSequence, or None",
        )
    if rng < 0:
        raise UsageError.invalid_range(
            where=None, param="rng", got=rng, hint="Seeds are non-negative integers."
        )


def resolve_rng(rng: RNGLike) -> np.random.Generator:
    """
    Resolve a flexible 'rng' into a np.random.Generator.

    - int / np.integer -> seeded Generator (default_rng)
    - SeedSequence     -> Generator from that seed sequence
    - Generator        -> returned as-is
    - None             -> fresh unseeded Generator
    """
    _check_random_state(rng)
    if isinstance(rng, np.random.Generator):
        return rng

    if isinstance(rng, np.random.SeedSequence):
        return np.random.Generator(np.random.PCG64(rng))

    # Integers or None are handled by default_rng directly
    return np.random.default_rng(rng)


def resolve_seed_sequence(rng: RNGLike) -> np.random.SeedSequence:
    """
    Resolve to a SeedSequence for reproducible, order-invariant derivations.
    """
    _check_random_state(rng)
    if isinstance(rng, np.random.SeedSequence):
        return rng

    if isinstance(rng, (int, np.integer)):
        return np.random.SeedSequence(rng)

    if isinstance(rng, np.random.RandomState):
        rng = np.random.default_rng(rng)

    if isinstance(rng, np.random.Generator):
        # Extract the state from the generator to create a stable seed.
        # Note: This is a heavy operation but ensures we don't disturb the generator.
        state = rng.bit_generator.state
        # We hash the repr of the state to get deterministic entropy
        words = _hash_to_words(repr(state), salt=b"svy_rng_state")
        return np.random.SeedSequence(words)

    # None -> Entropy from OS
    return np.random.SeedSequence()


def spawn_child_rngs(
    rng_or_state: RNGLike,
    keys: Sequence[Hashable] | npt.NDArray,
    *,
    salt: bytes = b"svy_child",
) -> dict[Hashable, np.random.Generator]:
    """
    Create independent child Generators for a list of keys (e.g. strata).

    Optimization:
    Uses `SeedSequence.spawn()` which is the idiomatic and fastest way
    to create independent streams from a root seed.
    """
    # FIX: Use len() check which works for both list and numpy arrays
    if len(keys) == 0:
        return {}

    # 1. Resolve root entropy
    root_ss = resolve_seed_sequence(rng_or_state)

    # 2. Mix in the salt to separate this operation from others using same seed
    # We create a new root specific to this salt/operation
    salted_root = np.random.SeedSequence(
        entropy=root_ss.entropy,
        spawn_key=root_ss.spawn_key + (int.from_bytes(salt, "big"),),
        pool_size=root_ss.pool_size,
    )

    # 3. Spawn N children efficiently
    # This uses the underlying bit generator's jump/split capabilities if available,
    # or hashing if not. It's much faster than manual hashing loops.
    children_ss = salted_root.spawn(len(keys))

    return {k: np.random.Generator(np.random.PCG64(ss)) for k, ss in zip(keys, children_ss)}


def advance_generator(rng: RNGLike) -> RNGLike:
    """A caller's Generator or RandomState as a SeedSequence drawn from it, which advances it; else unchanged."""
    # Entry points hash state into a seed; without this a reused generator gave the same draw.
    if isinstance(rng, np.random.RandomState):
        # default_rng wraps the RandomState's own bit generator, so this draw advances it.
        rng = np.random.default_rng(rng)
    if isinstance(rng, np.random.Generator):
        return np.random.SeedSequence(rng.integers(0, 2**32, size=4, dtype=np.uint32))
    return rng


def seed_from_rng(rng: RNGLike) -> int | None:
    """
    Convert RNGLike to a single 32-bit integer seed.
    Useful for interoperability with libraries requiring a simple int seed (e.g. Polars).
    """
    _check_random_state(rng)
    if rng is None:
        return None

    if isinstance(rng, (int, np.integer)):
        return int(rng)

    # Derive a deterministic integer from the complex state
    ss = resolve_seed_sequence(rng)

    # generate_state(1) returns a uint array, we take the first element
    return int(ss.generate_state(1, dtype=np.uint32)[0])
