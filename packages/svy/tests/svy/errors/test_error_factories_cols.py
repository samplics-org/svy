"""The column-naming error factories take cols=, as every column-list parameter in svy does."""

import pytest

from svy.errors import Code, DataError, DesignError


def test_reserved_columns_takes_cols():
    err = DataError.reserved_columns(where="mutate", cols=["__svy_w", "__svy_x"])
    assert (err.code, err.param, err.got) == (
        Code.RESERVED_COLUMN,
        "__svy_w",
        ["__svy_w", "__svy_x"],
    )
    assert "data.drop(['__svy_w', '__svy_x'])" in err.hint


def test_weight_overwrite_takes_cols():
    err = DesignError.weight_overwrite(where="mutate", cols={"w": "the design weight"})
    assert (err.code, err.param, err.got) == (Code.WEIGHT_OVERWRITE, "w", ["w"])
    assert err.detail.startswith("'w' is the design weight.")


@pytest.mark.parametrize(
    "build",
    [
        lambda: DataError.reserved_columns(where="x", columns=["__svy_w"]),
        lambda: DataError.weight_overwrite(where="x", columns={"w": "the weight"}),
    ],
    ids=["reserved_columns", "weight_overwrite"],
)
def test_columns_keyword_is_refused(build):
    with pytest.raises(TypeError, match="columns"):
        build()
