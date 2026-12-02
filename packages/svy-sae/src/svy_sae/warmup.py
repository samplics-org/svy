"""Pre-compile the estimator kernels so no real fit pays a cold start.

- With no arguments only built-in shapes are warmed: the compile cache is keyed by shape.
- Pass the real data, `n_mc` and `transformations` to warm the shapes you will fit.
"""

from __future__ import annotations

import logging
import time

from typing import Sequence


log = logging.getLogger(__name__)

#: One full bootstrap batch (capped at 100 replicates); larger counts reuse its executable.
_WARM_REPS = 100


def _synthetic_pair():
    """A tiny survey/census pair: 30 areas, 6 sampled and 40 census units each."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    n_areas, n_smp, n_pop = 30, 6, 40

    def frame(units_per_area: int) -> pl.DataFrame:
        area = np.repeat(np.arange(n_areas), units_per_area)
        u = np.repeat(rng.normal(0.0, 0.3, n_areas), units_per_area)
        x1 = rng.uniform(1.0, 6.0, area.size)
        x2 = rng.uniform(0.0, 4.0, area.size)
        y = np.exp(1.0 + 0.4 * x1 + 0.2 * x2 + u + rng.normal(0.0, 0.5, area.size))
        return pl.DataFrame({"area": area, "x1": x1, "x2": x2, "y": y})

    return frame(n_smp), frame(n_pop).drop("y")


def warmup(
    data=None,
    *,
    y: str | None = None,
    x: str | Sequence[str] | None = None,
    area: str | None = None,
    pop_data=None,
    transformations: Sequence[str] = ("boxcox",),
    threshold=None,
    n_mc: int = 200,
    rstate: int = 0,
    verbose: bool = True,
) -> dict[str, float]:
    """Run every estimator path once, populating the persistent compile cache.

    Returns ``{path: seconds}``. Without `data`, a fit on differently shaped data still
    compiles.

    Parameters
    ----------
    data
        Survey microdata, as for `UnitLevel`. None uses the synthetic dataset.
    y, x, area, pop_data
        As for `UnitLevel.ebp`; needed with `data`. The area-level path fits `data`
        aggregated to areas.
    transformations
        Transformations of the EBP paths to warm.
    threshold
        Poverty line of the EBP paths. None takes 0.6 times the median of `y`.
    n_mc
        As for `UnitLevel.ebp`. It is compiled into the simulation kernels, so pass
        the value the real fits will use.
    rstate
        Seed for the warmup fits.
    verbose
        Log each path's time.
    """
    import polars as pl

    from svy.errors import UsageError
    from svy_sae import AreaLevel, UnitLevel

    if data is None:
        if pop_data is not None or y is not None:
            raise UsageError(
                title="Sample missing",
                detail="pass `data` (the sample) when passing pop_data/y/x/area",
                param="data",
            )
        data, pop_data = _synthetic_pair()
        y, x, area = "y", ["x1", "x2"], "area"
    elif pop_data is None or y is None or x is None or area is None:
        raise UsageError(
            title="Warmup arguments incomplete",
            detail="warmup with data requires y=, x=, area= and pop_data=",
            param="data",
        )

    smp = data.collect() if isinstance(data, pl.LazyFrame) else data
    x = [x] if isinstance(x, str) else list(x)
    if threshold is None:
        threshold = 0.6 * float(smp[y].median())

    timings: dict[str, float] = {}

    def run(name: str, fn) -> None:
        t0 = time.perf_counter()
        fn()
        timings[name] = time.perf_counter() - t0
        if verbose:
            log.info(f"warmup {name}: {timings[name]:.2f}s")

    # Area level, on the sample aggregated to areas. Warms fh's kernels for this
    # area count; singleton areas have no variance estimate and are dropped.
    agg = (
        smp.group_by(area)
        .agg(
            pl.col(y).mean().alias("_direct"),
            (pl.col(y).var() / pl.len()).alias("_var"),
            *[pl.col(c).mean() for c in x],
        )
        .drop_nulls("_var")
    )
    run(
        "fh",
        lambda: AreaLevel(agg).fh(
            y="_direct",
            x=x,
            variance="_var",
            area=area,
            rstate=rstate,
        ),
    )

    run(
        "eblup",
        lambda: UnitLevel(smp).eblup(
            y=y,
            x=x,
            area=area,
            pop_data=pop_data,
            mse="analytical",
        ),
    )
    run(
        "eblup/bootstrap",
        lambda: UnitLevel(smp).eblup(
            y=y,
            x=x,
            area=area,
            pop_data=pop_data,
            mse="bootstrap",
            n_reps=_WARM_REPS,
            rstate=rstate,
        ),
    )

    for tr in transformations:
        run(
            f"ebp/{tr}",
            lambda tr=tr: UnitLevel(smp).ebp(
                y=y,
                x=x,
                area=area,
                pop_data=pop_data,
                transformation=tr,
                threshold=threshold,
                n_mc=n_mc,
                n_reps=_WARM_REPS,
                rstate=rstate,
            ),
        )

    if verbose:
        log.info(f"warmup done: {len(timings)} paths in {sum(timings.values()):.2f}s")
    return timings
