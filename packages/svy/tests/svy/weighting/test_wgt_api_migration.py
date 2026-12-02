# tests/svy/weighting/test_wgt_api_migration.py
"""An unknown keyword to a weighting method fails as Python's own TypeError."""

import polars as pl
import pytest

from svy import Design, Sample


@pytest.fixture
def sample():
    df = pl.DataFrame({"w": [1.0, 2.0, 3.0, 4.0], "g": ["a", "a", "b", "b"]})
    return Sample(df, Design(wgt="w"))


def test_unknown_keyword_still_raises_plain_type_error(sample):
    """The guard must not swallow ordinary typos."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        sample.weighting.normalize(bogus=1)
