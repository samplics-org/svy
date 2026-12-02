import jax


def apply_benchmark(est, group_index, weights, targets, method: str):
    """Benchmarked estimates; shared by the point estimates and every bootstrap replicate."""
    mean = jax.ops.segment_sum(weights * est, group_index, num_segments=targets.shape[0])
    if method == "ratio":
        return est * (targets / mean)[group_index]
    return est + (targets - mean)[group_index]
