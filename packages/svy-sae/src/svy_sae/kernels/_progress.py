"""Bootstrap progress on stderr; TQDM_DISABLE=1 silences it."""

from tqdm import tqdm


#: Seconds before the bar appears, so fast fits print nothing.
_DELAY = 2.0


def progress_iterator(*, n_batches, batch_size, n_reps, enabled, desc):
    """Batch indices, counting finished replicates once the run outlasts `_DELAY`."""
    if not enabled:
        yield from range(n_batches)
        return
    with tqdm(total=n_reps, desc=desc, unit="rep", delay=_DELAY) as bar:
        for i in range(n_batches):
            yield i
            bar.update(min(batch_size, n_reps - i * batch_size))
