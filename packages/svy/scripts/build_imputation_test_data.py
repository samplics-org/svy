# scripts/build_imputation_test_data.py
"""Simulate tests/test_data/imputation_24122026.csv: a survey with missing values.

5 strata of 4 PSUs; ``y`` and ``e`` are missing on some rows, ``b1``-``b20`` are
bootstrap weights and ``u1``, ``u2`` the first uniforms of numpy's generators 1 and 2,
so that R can repeat a random imputation made by svy with ``rng=1`` and ``rng=2``.

Run from packages/svy:  python scripts/build_imputation_test_data.py
"""

import numpy as np
import polars as pl


rng = np.random.default_rng(24122026)
n, reps = 300, 20
st = np.repeat(np.arange(1, 6), 60)
psu = np.arange(n) // 15 + 1
g = rng.integers(1, 4, n)
e = np.minimum(g + rng.integers(0, 2, n), 3)
x = rng.gamma(4, 2, n)
y = 4 * g + 3 * e + 1.5 * x + rng.normal(0, 2, 21)[psu] + rng.normal(0, 4, n)
w = rng.uniform(1, 4, n)

weights = {}
for r in range(1, reps + 1):
    # Rao and Wu: in each stratum, 3 of the 4 PSUs with replacement.
    times = np.concatenate([np.bincount(rng.integers(0, 4, 3), minlength=4) for _ in range(5)])
    weights[f"b{r}"] = w * times[psu - 1] * 4 / 3

pl.DataFrame(
    {
        "st": st,
        "psu": psu,
        "g": g,
        "w": w.round(3),
        "x": x.round(3),
        "y": y.round(2),
        "e": e,
        "u1": np.random.default_rng(1).random(n),
        "u2": np.random.default_rng(2).random(n),
        **{k: v.round(3) for k, v in weights.items()},
    }
).with_columns(
    y=pl.when(pl.Series(rng.random(n) >= 0.35)).then("y"),
    e=pl.when(pl.Series(rng.random(n) >= 0.25)).then("e"),
).write_csv("tests/test_data/imputation_24122026.csv")
