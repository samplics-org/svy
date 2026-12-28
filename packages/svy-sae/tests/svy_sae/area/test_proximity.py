from pathlib import Path

import msgspec
import polars as pl
import pytest

from polars.testing import assert_frame_equal

from svy.errors import UsageError
from svy_sae import (
    SAR,
    AreaLevel,
    ContiguityProx,
    DistanceProx,
    NearestProx,
    PairsProx,
    Proximity,
)


DATA_DIR = Path(__file__).parents[1] / "data"
PAIRS = pl.DataFrame({"a": [1, 2], "b": [2, 1]})


@pytest.mark.parametrize(
    "method, options, expected",
    [
        ("contiguity", dict(rule="rook"), ContiguityProx(rule="rook")),
        (" Contiguity ", {}, ContiguityProx()),
        ("nearest", dict(x="lon", y="lat", k=5), NearestProx(x="lon", y="lat", k=5)),
        ("KNN", dict(x="lon", y="lat", k=5), NearestProx(x="lon", y="lat", k=5)),
        (
            "distance-band",
            dict(x="e", y="n", distance=9.0),
            DistanceProx(x="e", y="n", distance=9.0),
        ),
    ],
)
def test_factory_returns_the_type_for_the_method(method, options, expected):
    assert Proximity(method, **options) == expected


def test_factory_builds_pairs():
    prox = Proximity("pairs", neighbors=PAIRS, area="a", neighbor="b")
    assert isinstance(prox, PairsProx) and prox.neighbors is PAIRS


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: Proximity("rook"), "Unknown proximity method"),
        (lambda: Proximity(3), "must be a string"),
        (lambda: Proximity("contiguity", k=5), "Wrong options for ContiguityProx"),
        (lambda: Proximity("nearest", x="lon", y="lat"), "Wrong options for NearestProx"),
    ],
)
def test_factory_refuses(call, message):
    with pytest.raises(UsageError, match=message):
        call()


def test_wrong_options_name_the_accepted_ones():
    with pytest.raises(UsageError) as err:
        Proximity("contiguity", k=5)
    assert "'k'" in str(err.value)
    assert {"geometry", "rule", "by", "islands"} <= set(err.value.expected)


def test_choices_ignore_case_and_whitespace():
    prox = ContiguityProx(rule=" Rook ", by="Border_Length", islands="NEAREST")
    assert (prox.rule, prox.by, prox.islands) == ("rook", "border_length", "nearest")


@pytest.mark.parametrize(
    "prox",
    [
        ContiguityProx(geometry="geom", rule="rook", by="border_length", islands="nearest"),
        NearestProx(x="lon", y="lat", k=3, by="inverse_distance", power=2.0, lonlat=True),
        DistanceProx(x="e", y="n", distance=120.0),
    ],
)
def test_computed_types_round_trip_with_their_method_tag(prox):
    union = ContiguityProx | NearestProx | DistanceProx
    encoded = msgspec.json.encode(prox)
    assert msgspec.json.decode(encoded)["method"] == type(prox).__struct_config__.tag
    assert msgspec.json.decode(encoded, type=union) == prox


def test_sar_takes_a_proximity_only():
    with pytest.raises(UsageError, match="SAR needs a proximity"):
        SAR(PAIRS)
    assert SAR(ContiguityProx()).proximity == ContiguityProx()


def test_neighbours_are_only_kept_for_spatial_fits():
    grapes = pl.read_csv(DATA_DIR / "grapes.csv")
    res = AreaLevel(grapes).fh(
        y="grapehect", x=["area", "workdays"], area="area_id", variance="var"
    )
    with pytest.raises(ValueError, match="Only spatial fits"):
        res.to_polars("neighbors")


def _weighted(**kw):
    neighbors = pl.DataFrame({"a": [3, 1, 1, 2, 3], "b": [2, 2, 3, 1, 1], "w": [2.0, 3, 1, 1, 2]})
    return PairsProx(neighbors=neighbors, area="a", neighbor="b", **kw)


# Eight areas in a line, each next to the ones before and after it.
LINE = pl.DataFrame({"id": [str(i) for i in range(4, 12)], "x": range(8), "y": 0.0})


def test_show_matrix_gives_the_row_standardised_weights():
    expected = {"a": [1, 2, 3], "1": [0, 1, 0.5], "2": [0.75, 0, 0.5], "3": [0.25, 0, 0]}
    assert_frame_equal(_weighted(value="w").show_matrix(), pl.DataFrame(expected, strict=False))


def test_show_matrix_counts_neighbours_equally_without_a_value():
    expected = {"a": [1, 2, 3], "1": [0, 1, 0.5], "2": [0.5, 0, 0.5], "3": [0.5, 0, 0]}
    assert_frame_equal(_weighted().show_matrix(), pl.DataFrame(expected, strict=False))


def test_show_matrix_equals_the_matrix_of_sae():
    w = pl.read_csv(DATA_DIR / "grapes_W.csv")
    source, target, weight = w.columns
    W = PairsProx(neighbors=w, area=source, neighbor=target, value=weight).show_matrix(n=None)
    assert W.shape == (274, 275)
    long = (
        W.unpivot(index=source, variable_name=target, value_name=weight)
        .filter(pl.col(weight) > 0)
        .cast({target: w.schema[target]})
        .sort(source, target)
    )
    assert_frame_equal(long, w.sort(source, target), check_dtypes=False)


def test_show_matrix_takes_areas_in_the_order_given():
    # The weights are those of the full matrix, so a row of a slice need not sum to one.
    expected = {"a": [3, 1], "3": [0, 0.25], "1": [0.5, 0]}
    got = _weighted(value="w").show_matrix(areas=[3, 1, 3])
    assert_frame_equal(got, pl.DataFrame(expected, strict=False))
    assert _weighted().show_matrix(areas=2).rows() == [(2, 0.0)]


@pytest.mark.parametrize("n, shown", [(5, 5), (2, 2), (0, 0), (99, 8), (None, 8)])
def test_show_matrix_starts_from_the_first_areas_in_numeric_order(n, shown):
    ids = [str(i) for i in range(4, 12)]
    got = DistanceProx(x="x", y="y", distance=1).show_matrix(LINE.reverse(), area="id", n=n)
    assert got["id"].to_list() == ids[:shown]
    assert got.columns == ["id", *ids[:shown]]


@pytest.mark.parametrize(
    "prox, first",
    [
        (DistanceProx(x="x", y="y", distance=1), [0, 1, 0, 0]),
        (DistanceProx(x="x", y="y", distance=2), [0, 0.5, 0.5, 0]),
        (DistanceProx(x="x", y="y", distance=2, by="inverse_distance"), [0, 2 / 3, 1 / 3, 0]),
        (NearestProx(x="x", y="y", k=3), [0, 1 / 3, 1 / 3, 1 / 3]),
    ],
)
def test_show_matrix_finds_the_neighbours_in_the_data(prox, first):
    got = prox.show_matrix(LINE, area="id", areas=["4", "5", "6", "7"])
    assert got.row(0) == ("4", *(pytest.approx(v) for v in first))


def test_show_matrix_reads_polygons():
    st = pytest.importorskip("polars_st")
    # Three unit squares in a row: the middle one touches both others.
    wkt = [f"POLYGON(({i} 0, {i + 1} 0, {i + 1} 1, {i} 1, {i} 0))" for i in range(3)]
    frame = pl.DataFrame({"id": [1, 2, 3], "wkt": wkt}).select(
        "id", geometry=st.from_wkt(pl.col("wkt"))
    )
    got = ContiguityProx().show_matrix(frame, area="id")
    assert got.rows() == [(1, 0, 1, 0), (2, 0.5, 0, 0.5), (3, 0, 1, 0)]


def test_show_matrix_reads_neighbours_of_another_integer_type():
    neighbors = PAIRS.cast({"b": pl.Int16})
    got = PairsProx(neighbors=neighbors, area="a", neighbor="b").show_matrix()
    assert_frame_equal(got, pl.DataFrame({"a": [1, 2], "1": [0.0, 1.0], "2": [1.0, 0.0]}))


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: _weighted().show_matrix(areas=[1, 9]), r"\[9\] are not in 'a'"),
        (lambda: _weighted().show_matrix(areas=["1"]), r"\['1'\] are not in 'a'"),
        (lambda: _weighted().show_matrix(n=-1), "non-negative integer or None, got -1"),
        (lambda: _weighted().show_matrix(n=2.5), "non-negative integer or None, got 2.5"),
        (lambda: _weighted().show_matrix(n=True), "non-negative integer or None, got True"),
        (
            lambda: PairsProx(neighbors=PAIRS.head(1), area="a", neighbor="b").show_matrix(),
            r"\[2\] have no neighbour in W",
        ),
        (
            lambda: PairsProx(
                neighbors=PAIRS.with_columns(pl.col("a").cast(pl.Int8), b=pl.Series([2, 300])),
                area="a",
                neighbor="b",
            ).show_matrix(),
            "cannot be read as Int8",
        ),
        (
            lambda: DistanceProx(x="x", y="y", distance=1).show_matrix(
                LINE.with_columns(id=pl.col("id").replace("4", "id")), area="id", areas=["id"]
            ),
            "both the area column and an area",
        ),
    ],
)
def test_show_matrix_refuses(call, message):
    with pytest.raises(UsageError, match=message):
        call()


@pytest.mark.parametrize(
    "a, b, text",
    [
        ([1, 2], [2, 1], "2 areas, 2 pairs, 1 neighbour per area"),
        ([1, 1, 2, 2, 3, 3], [2, 3, 1, 3, 1, 2], "3 areas, 6 pairs, 2 neighbours per area"),
        ([1, 1, 2, 3], [2, 3, 1, 1], "3 areas, 4 pairs, 1 to 2 neighbours per area"),
        ([1, 2], [2, 3], "3 areas, 2 pairs, 0 to 1 neighbours per area"),
        ([], [], "0 areas, 0 pairs, 0 neighbours per area"),
    ],
)
def test_pairs_print_their_size(a, b, text):
    frame = pl.DataFrame({"a": a, "b": b}, schema={"a": pl.Int64, "b": pl.Int64})
    assert str(PairsProx(neighbors=frame, area="a", neighbor="b")) == f"Neighbour pairs: {text}"


def test_weighted_pairs_print_the_column_of_their_weights():
    assert str(_weighted(value="w")).endswith("1 to 2 neighbours per area, weighted by 'w'")
