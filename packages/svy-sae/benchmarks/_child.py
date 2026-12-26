"""Run one benchmark case in a fresh interpreter and print its elapsed seconds.

Invoked as ``python _child.py <case> [scale] [reps]`` by bench_timing.py, never
directly by a person. It lives in its own process because the two things being
measured — a cold import and a cold XLA compilation — only happen once per
interpreter. Timing them a second time in the same process measures nothing.

Prints exactly one line: ``ELAPSED <seconds>``.
"""

from __future__ import annotations

import sys
import time

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fixtures  # noqa: E402


def case_import(scale: int, reps: int) -> float:
    """Reaching `import svy_sae` — what every CLI invocation pays."""
    t0 = time.perf_counter()
    import svy_sae  # noqa: F401

    return time.perf_counter() - t0


def case_first_fit_access(scale: int, reps: int) -> float:
    """Import plus the first estimator lookup, which loads JAX and svy."""
    t0 = time.perf_counter()
    import svy_sae

    _ = svy_sae.UnitLevel
    return time.perf_counter() - t0


def _survey():
    import polars as pl

    survey_pq, _ = _fixtures.prepare()
    return pl.read_parquet(survey_pq)


def case_fh(scale: int, reps: int) -> float:
    """Area-level Fay-Herriot on the survey aggregated to geo2 (61 areas)."""
    import polars as pl

    from svy_sae import AreaLevel

    smp = _survey()
    agg = smp.group_by("geo2").agg(
        pl.col(_fixtures.OUTCOME).mean().alias("direct"),
        (pl.col(_fixtures.OUTCOME).var() / pl.len()).alias("var_direct"),
        pl.col("hhsize").mean().alias("hhsize"),
        pl.col("rooms").mean().alias("rooms"),
    )
    t0 = time.perf_counter()
    AreaLevel(agg).fh(
        y="direct", x=["hhsize", "rooms"], variance="var_direct",
        area="geo2", method="REML",
    )
    return time.perf_counter() - t0


def _eblup(area: str, scale: int, reps: int) -> float:
    """One unit-level fit. `reps` > 0 selects the parametric bootstrap for MSE."""
    import polars as pl

    from svy_sae import UnitLevel

    survey_pq, _ = _fixtures.prepare()
    smp = pl.read_parquet(survey_pq)
    cen = pl.read_parquet(_fixtures.census_slice(scale))  # pre-cut; no sampling here

    kwargs = dict(
        y=_fixtures.OUTCOME, x=_fixtures.COVARIATES, area=area, pop_data=cen,
        method="REML", intercept=True, max_iter=200, tol=1e-4,
    )
    if reps:
        # Seeded, so the work is identical run to run — a bootstrap whose replicate
        # count is stable but whose draws are not would make every comparison noise.
        kwargs.update(mse="Bootstrap", n_reps=reps, rng=42)
    else:
        kwargs.update(mse="Analytical")

    t0 = time.perf_counter()
    UnitLevel(smp).eblup(**kwargs)
    return time.perf_counter() - t0


def case_eblup_geo2(scale: int, reps: int) -> float:
    """61 areas, all sampled — the ordinary unit-level case."""
    return _eblup("geo2", scale, reps)


def case_eblup_ea(scale: int, reps: int) -> float:
    """5,940 areas of which 320 are sampled — mostly out-of-sample prediction."""
    return _eblup("ea", scale, reps)


def case_ebp(scale: int, reps: int) -> float:
    """Molina-Rao EBP, where `reps` is n_mc — the Monte Carlo population draws.

    Unlike the BHF bootstrap, this one genuinely scales with the census: each draw
    simulates a full population, so cost climbs with census x n_mc (1M at n_mc=50
    is ~10 s against ~4 s at n_mc=10). Kept at modest settings by default for that
    reason. Only `transformation="boxcox"` is exercised because "log" and "none"
    currently raise — the forward transform branches on the option but the inverse
    inside the simulator always applies Box-Cox, to a lambda left at None.
    """
    import polars as pl

    from svy_sae import Indicator, UnitLevel

    survey_pq, _ = _fixtures.prepare()
    smp = pl.read_parquet(survey_pq)
    cen = pl.read_parquet(_fixtures.census_slice(scale))
    line = 0.6 * smp[_fixtures.OUTCOME].median()

    t0 = time.perf_counter()
    UnitLevel(smp).ebp(
        y=_fixtures.OUTCOME, x=_fixtures.COVARIATES, area="geo2", pop_data=cen,
        transformation="boxcox", indicators=Indicator.FGT(line=line, alpha=[0, 1]), n_mc=reps, n_reps=0,
        rng=42, max_iter=200, tol=1e-4,
    )
    return time.perf_counter() - t0


def _sar_grid(m: int):
    """A side x side grid of square districts with SAR(rho=0.6) area effects under rook W.

    Synthetic, seeded and data-free: the synthetic census file has no geography, and spatial
    cost is set by the number of areas (dense O(m^3) algebra), not by unit counts.
    """
    import math

    import numpy as np
    import polars as pl
    import polars_st as st

    side = math.isqrt(m)
    rng = np.random.default_rng(0)
    cells = [(i, j) for i in range(side) for j in range(side)]
    W = np.zeros((m, m))
    for a, (i, j) in enumerate(cells):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= i + di < side and 0 <= j + dj < side:
                W[a, (i + di) * side + j + dj] = 1.0
    W /= W.sum(axis=1, keepdims=True)
    u = np.linalg.solve(np.eye(m) - 0.6 * W, rng.normal(size=m))
    x1, x2, D = rng.normal(size=m), rng.normal(size=m), rng.uniform(0.5, 1.5, m)
    wkt = [f"POLYGON(({i} {j},{i+1} {j},{i+1} {j+1},{i} {j+1},{i} {j}))" for i, j in cells]
    return pl.DataFrame(
        {
            "area": range(m), "geometry": wkt, "x1": x1, "x2": x2, "D": D,
            "y": 1 + x1 - 0.5 * x2 + u + rng.normal(size=m) * np.sqrt(D),
        }
    ).with_columns(st.from_wkt("geometry"))


def case_fh_sar(scale: int, reps: int) -> float:
    """Spatial FH on `scale` grid districts, W from rook contiguity of the polygons.

    `reps` > 0 selects the parametric bootstrap, which refits per replicate and so
    pays the O(m^3) algebra reps times: 4 s at 225 areas, 103 s at 900 (200 reps).
    """
    from svy_sae import SAR, AreaLevel, ContiguityProx

    df = _sar_grid(scale)
    kwargs = dict(mse="bootstrap", n_reps=reps, rng=42) if reps else {}
    t0 = time.perf_counter()
    AreaLevel(df).fh(
        y="y", x=["x1", "x2"], area="area", variance="D",
        random=SAR(ContiguityProx(rule="rook")), method="REML", **kwargs,
    )
    return time.perf_counter() - t0


def _rao_yu(m: int, T: int) -> float:
    """Rao-Yu FH on a balanced m x T panel simulated from the model itself."""
    import numpy as np
    import polars as pl

    from svy_sae import AR1, AreaLevel

    rng = np.random.default_rng(0)
    rho, s2u, s2v = 0.6, 0.5, 0.3
    e = np.zeros((m, T))
    e[:, 0] = rng.normal(size=m) * np.sqrt(s2u / (1 - rho**2))
    for t in range(1, T):
        e[:, t] = rho * e[:, t - 1] + rng.normal(size=m) * np.sqrt(s2u)
    v = rng.normal(size=(m, 1)) * np.sqrt(s2v)
    x1, x2, D = rng.normal(size=(m, T)), rng.normal(size=(m, T)), rng.uniform(0.5, 1.5, (m, T))
    y = 1 + x1 - 0.5 * x2 + v + e + rng.normal(size=(m, T)) * np.sqrt(D)
    df = pl.DataFrame(
        {
            "area": np.repeat(np.arange(m), T), "time": np.tile(np.arange(T), m),
            "x1": x1.ravel(), "x2": x2.ravel(), "D": D.ravel(), "y": y.ravel(),
        }
    )
    t0 = time.perf_counter()
    AreaLevel(df).fh(
        y="y", x=["x1", "x2"], area="area", time="time", variance="D",
        random=AR1(), method="REML",
    )
    return time.perf_counter() - t0


def case_fh_rao_yu_t5(scale: int, reps: int) -> float:
    """`scale` areas over 5 periods."""
    return _rao_yu(scale, 5)


def case_fh_rao_yu_t10(scale: int, reps: int) -> float:
    """`scale` areas over 10 periods."""
    return _rao_yu(scale, 10)


CASES = {
    "import": case_import,
    "first-fit-access": case_first_fit_access,
    "fh": case_fh,
    "eblup-geo2": case_eblup_geo2,
    "eblup-ea": case_eblup_ea,
    "ebp": case_ebp,
    "fh-sar": case_fh_sar,
    "fh-rao-yu-t5": case_fh_rao_yu_t5,
    "fh-rao-yu-t10": case_fh_rao_yu_t10,
}


if __name__ == "__main__":
    name = sys.argv[1]
    scale = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    print(f"ELAPSED {CASES[name](scale, reps)}")
