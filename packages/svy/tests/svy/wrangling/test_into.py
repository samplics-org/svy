"""`into=` names a derived column; the source's own name overwrites it; any other taken name is refused."""

import polars as pl
import pytest

import svy

from svy.errors import Code, DataError


@pytest.fixture
def s() -> svy.Sample:
    df = pl.DataFrame(
        {
            "a": [1.0, 5.0, 9.0, 3.0],
            "b": [2.0, 8.0, 4.0, 6.0],
            "g": ["x", "y", "x", "z"],
            "taken": [0, 0, 0, 0],
            "w": [1.0, 1.0, 1.0, 1.0],
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


CALLS = {
    "top_code": lambda s, into: s.wrangling.top_code({"a": 6.0}, into=into),
    "bottom_code": lambda s, into: s.wrangling.bottom_code({"a": 2.0}, into=into),
    "bottom_and_top_code": lambda s, into: s.wrangling.bottom_and_top_code(
        {"a": (2.0, 6.0)}, into=into
    ),
    "recode": lambda s, into: s.wrangling.recode("g", {"xy": ["x", "y"]}, into=into),
    "categorize": lambda s, into: s.wrangling.categorize("a", bins=[0, 5, 10], into=into),
}
SOURCE = {"recode": "g"}
SUFFIX = {
    "top_code": "top_coded",
    "bottom_code": "bottom_coded",
    "bottom_and_top_code": "bottom_and_top_coded",
    "recode": "recoded",
    "categorize": "categorized",
}


@pytest.mark.parametrize("method", list(CALLS))
class TestInto:
    def test_default_is_a_new_column(self, s, method):
        src = SOURCE.get(method, "a")
        out = CALLS[method](s, None)
        assert out.data.columns == [*s.data.columns, f"svy_{src}_{SUFFIX[method]}"]
        assert out.data[src].equals(s.data[src])

    def test_named_column(self, s, method):
        out = CALLS[method](s, "new")
        assert out.data.columns == [*s.data.columns, "new"]

    def test_source_name_overwrites(self, s, method):
        src = SOURCE.get(method, "a")
        out = CALLS[method](s, src)
        assert out.data.columns == s.data.columns
        assert not out.data[src].equals(s.data[src])

    def test_other_existing_name_refused(self, s, method):
        with pytest.raises(DataError) as ei:
            CALLS[method](s, "taken")
        err = ei.value
        assert err.code == Code.OUTPUT_COLUMN_EXISTS
        assert err.param == "into" and err.got == "taken"
        assert err.where == f"wrangling.{method}"
        assert "'taken'" in err.detail


def test_mapping_overwrites_one_and_names_the_other(s):
    out = s.wrangling.top_code({"a": 6.0, "b": 5.0}, into={"a": "a"})
    assert out.data["a"].to_list() == [1.0, 5.0, 6.0, 3.0]
    assert out.data["svy_b_top_coded"].to_list() == [2.0, 5.0, 4.0, 5.0]
    assert out.data["b"].equals(s.data["b"])


def test_overwriting_a_weight_is_still_guarded(s):
    with pytest.raises(DataError):
        s.wrangling.top_code({"w": 0.5}, into="w")
