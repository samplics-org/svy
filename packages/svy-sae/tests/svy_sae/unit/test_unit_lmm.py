import numpy as np
import pytest

from svy_sae.kernels.unit.lmm import evaluate_lmm_stats


@pytest.mark.parametrize("method", ["reml", "MLE", ""])
def test_an_unknown_method_raises_naming_it(method):
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(12), rng.normal(size=12)])
    with pytest.raises(ValueError, match=f"got '{method}'"):
        evaluate_lmm_stats(
            np.zeros(2), X, rng.normal(size=12), np.repeat(np.arange(3), 4), 3, method
        )
