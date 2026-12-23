"""Truth and estimates of an area-level bootstrap replicate, on the scale the user reads."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.area.scale import backtransform, inverse, naive
from svy_sae.kernels.benchmark import apply_benchmark


class AreaOptions(NamedTuple):
    reml: bool
    kind: str  # transformation
    bt: str  # back-transformation
    bench: str
    direct: bool  # the benchmark targets are direct estimates

    @property
    def model_scale(self) -> bool:
        """Neither transformed nor benchmarked: errors stay on the scaled model scale."""
        return self.kind == "none" and self.bench == "none"


def reported_truth(theta, data, options: AreaOptions):
    if options.model_scale:
        return theta
    theta = theta * data["y_scale"]
    if options.kind != "none":
        theta = inverse(options.kind, theta)
    return jnp.where(data["rows"], theta, 0.0)


def reported_estimate(pred, s2, y, data, options: AreaOptions):
    """`s2` is what the back-transformation takes; unused without one."""
    if options.model_scale:
        return pred
    scale, rows = data["y_scale"], data["rows"]
    est = pred * scale
    if options.kind != "none":
        est = backtransform(options.kind, options.bt, est, s2 * scale**2)
    # Padded rows carry weight 0, but a non-finite value would still poison the group sums.
    est = jnp.where(rows, est, 0.0)
    if options.bench == "none":
        return est

    # Known totals stay fixed; direct targets are re-estimated from y, with `targets`
    # holding T - sum(a y) so that T itself is met when T = sum(a y).
    targets = data["targets"]
    if options.direct:
        y_direct = y * scale if options.kind == "none" else naive(options.kind, y * scale)
        y_rows = jnp.concatenate([y_direct, jnp.zeros(rows.shape[0] - y.shape[0])])
        targets = targets + jax.ops.segment_sum(
            data["direct_weights"] * jnp.where(rows, y_rows, 0.0),
            data["group_index"],
            num_segments=targets.shape[0],
        )
    return apply_benchmark(est, data["group_index"], data["weights"], targets, options.bench)


def benchmark_arrays(benchmark, n_rows: int, place) -> tuple[str, bool, dict]:
    """Method, whether targets are direct, and the padded arrays; `place` pads one of them."""
    if benchmark is None:
        zeros = np.zeros(n_rows)
        arrays = dict(
            group_index=zeros.astype(int), weights=zeros, targets=np.zeros(1), direct_weights=zeros
        )
        return "none", False, arrays
    direct = benchmark.direct_weights is not None
    targets = np.asarray(benchmark.targets)
    arrays = dict(
        group_index=place(benchmark.group_index),
        weights=place(benchmark.weights),
        targets=pad(targets, (bucket(targets.shape[0], 4),), fill=1.0),
        direct_weights=place(benchmark.direct_weights) if direct else np.zeros(n_rows),
    )
    return benchmark.method, direct, arrays
