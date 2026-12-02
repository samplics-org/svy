"""Tables name their axes row/col and their observed levels row_levels/col_levels; saved fields keep their 0.x names."""

import json

import polars as pl
import pytest

import svy

from svy.categorical.table import CellEst
from svy.errors import UnknownNameError
from svy.serialize import from_json, to_json, to_polars


@pytest.fixture
def sample():
    df = pl.DataFrame(
        {
            "sex": ["m", "m", "f", "f", "f"],
            "region": [2, 1, 1, 1, 3],
            "w": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


def test_two_way_table_names_its_axes_and_levels(sample):
    t = sample.categorical.tabulate(row="sex", col="region")
    assert (t.row, t.col) == ("sex", "region")
    assert (t.row_levels, t.col_levels) == (["f", "m"], [1, 2, 3])
    # Five equal weights: f has three records (two in region 1, one in 3), m two.
    cells = {(c.row, c.col): c.est for c in t.estimates}
    assert cells == pytest.approx(
        {("f", "1"): 0.4, ("f", "3"): 0.2, ("m", "1"): 0.2, ("m", "2"): 0.2}
    )


def test_one_way_table_has_no_col(sample):
    t = sample.categorical.tabulate("region")
    assert (t.row, t.col, t.col_levels) == ("region", None, None)
    assert t.row_levels == [1, 2, 3]


@pytest.mark.parametrize("old", ["rowvar", "colvar"])
def test_old_keywords_are_refused(sample, old):
    with pytest.raises(TypeError, match=old):
        sample.categorical.tabulate("sex", **{old: "region"})


@pytest.mark.parametrize(
    "get, new",
    [
        (lambda t: t.rowvar, "row"),
        (lambda t: t.colvar, "col"),
        (lambda t: t.rowvals, "row_levels"),
        (lambda t: t.colvals, "col_levels"),
        (lambda t: t.type, "col, which is None for a one-way table"),
        (lambda t: t.estimates[0].rowvar, "row"),
        (lambda t: t.estimates[0].colvar, "col"),
    ],
    ids=["rowvar", "colvar", "rowvals", "colvals", "type", "cell rowvar", "cell colvar"],
)
def test_old_names_point_to_the_new(sample, get, new):
    t = sample.categorical.tabulate("sex", "region")
    with pytest.raises(UnknownNameError) as e:
        get(t)
    assert e.value.detail == f"Use {new}."


def test_cells_take_the_new_keywords():
    c = CellEst(row="a", col="x", est=0.5, se=0.1, cv=0.2, lci=0.3, uci=0.7)
    assert (c.row, c.col) == ("a", "x")


def test_saved_fields_keep_their_names_until_1_0(sample):
    t = sample.categorical.tabulate("sex", "region")
    payload = json.loads(to_json(t))
    assert (payload["rowvar"], payload["colvar"]) == ("sex", "region")
    assert (payload["rowvals"], payload["colvals"]) == (["f", "m"], [1, 2, 3])
    assert {"rowvar", "colvar"} <= payload["estimates"][0].keys()
    assert not {"row", "col", "row_levels", "col_levels"} & payload.keys()
    back = from_json(to_json(t))
    assert (back.row, back.col, back.row_levels, back.col_levels) == (
        "sex",
        "region",
        ["f", "m"],
        [1, 2, 3],
    )
    assert to_polars(back).equals(t.to_polars())


def test_variables_named_col_and_row_keep_their_places():
    df = pl.DataFrame({"col": ["a", "a", "b", "b"], "row": [1, 2, 1, 1], "w": [1.0] * 4})
    t = svy.Sample(df, svy.Design(wgt="w")).categorical.tabulate(row="col", col="row")
    frame = t.to_polars()
    assert frame.columns[:3] == ["col", "row", "est"]
    # Four equal weights: (a, 1), (a, 2) one record each, (b, 1) two.
    assert frame.select("col", "row", "est").rows() == [
        ("a", 1, 0.25),
        ("a", 2, 0.25),
        ("b", 1, 0.5),
    ]
    wide = t.crosstab()
    assert wide.columns == ["col", "1", "2"]
    assert wide.rows() == [("a", 0.25, 0.25), ("b", 0.5, None)]
