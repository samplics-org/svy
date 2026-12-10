import pytest

from svy.core.enumerations import DistFamily


@pytest.fixture
def fit_family():
    """Fit with the outcome method for ``family``, for tests parametrized over families."""

    def fit(sample, *args, family, **kw):
        key = family.name.lower() if isinstance(family, DistFamily) else family.lower()
        if key == "binomial":
            return sample.glm.binary(*args, **kw)
        method = "count" if key in ("poisson", "negative_binomial") else "continuous"
        return getattr(sample.glm, method)(*args, family=family, **kw)

    return fit
