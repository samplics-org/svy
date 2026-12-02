import sys

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import SAR, AreaLevel, ContiguityProx


st = pytest.importorskip("polars_st")

DATA_DIR = Path(__file__).parents[1] / "data"


def _box(x0, y0, x1, y1):
    return f"POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"


# A [0,2]x[0,1] and B [2,5]x[0,1] sit under C [0,5]x[1,3]; D touches C at the corner
# (5, 3) only; E is an island.
LAYOUT = {
    "A": _box(0, 0, 2, 1),
    "B": _box(2, 0, 5, 1),
    "C": _box(0, 1, 5, 3),
    "D": _box(5, 3, 6, 4),
    "E": _box(10, 10, 11, 11),
}
BORDERS = {("A", "B"): 1.0, ("A", "C"): 2.0, ("B", "C"): 3.0, ("C", "D"): 0.0}


def _layout():
    return pl.DataFrame({"zone": list(LAYOUT), "geometry": list(LAYOUT.values())}).with_columns(
        st.from_wkt("geometry")
    )


def _expected(rule):
    pairs = {p: b for p, b in BORDERS.items() if rule == "queen" or b > 0}
    return pairs | {(b, a): w for (a, b), w in pairs.items()}


def _pairs(frame, column="proximity"):
    return {(a, b): w for a, b, w in frame.select("area", "neighbor", column).iter_rows()}


@pytest.fixture(scope="module")
def counties():
    return st.read_file(DATA_DIR / "nc_counties.gpkg")


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(
        DATA_DIR / "polygon_reference.csv",
        schema_overrides={"area": pl.Utf8, "neighbor": pl.Utf8},
    )


@pytest.mark.parametrize("rule", ["queen", "rook"])
def test_matches_spdep(counties, reference, rule):
    sar = ContiguityProx(geometry="geom", rule=rule).pairs(counties, area="FIPS")
    ref = reference.filter(pl.col("rule") == rule)
    assert set(_pairs(sar)) == set(zip(ref["area"], ref["neighbor"]))
    assert set(_pairs(sar).values()) == {1.0}


def test_border_lengths_match_sf(counties, reference):
    prox = ContiguityProx(geometry="geom", rule="rook", by="border_length")
    sar = prox.pairs(counties, area="FIPS")
    ref = reference.filter(pl.col("rule") == "rook")
    got = _pairs(sar)
    expected = [got[a, b] for a, b in zip(ref["area"], ref["neighbor"])]
    np.testing.assert_allclose(expected, ref["border"], rtol=1e-9)


@pytest.mark.parametrize("rule", ["queen", "rook"])
def test_hand_drawn_layout(rule):
    sar = ContiguityProx(rule=rule).pairs(_layout(), area="zone")
    assert _pairs(sar, "border") == pytest.approx(_expected(rule))


def test_border_length_proximity_and_island():
    sar = ContiguityProx(rule="rook", by="border_length").pairs(_layout(), area="zone")
    assert _pairs(sar) == pytest.approx(_expected("rook"))
    assert "E" not in sar["area"].to_list()


def test_row_order_and_key_dtype_do_not_matter():
    frame = _layout().with_columns(zone=pl.Series([10, 20, 30, 40, 50], dtype=pl.Int16))
    sar = ContiguityProx(rule="rook").pairs(frame.reverse(), area="zone")
    assert sar["area"].dtype == pl.Int16
    assert set(_pairs(sar)) == {(10, 20), (20, 10), (10, 30), (30, 10), (20, 30), (30, 20)}


def test_fits_with_polygons_in_the_data(counties):
    prox = ContiguityProx(geometry="geom", rule="rook", by="border_length")
    rng = np.random.default_rng(4)
    n = counties.height
    data = counties.with_columns(z=rng.normal(size=n), var=rng.uniform(0.5, 1.5, n))
    data = data.with_columns(est=1 + 2 * pl.col("z") + rng.normal(size=n) * 1.2)
    res = AreaLevel(data).fh(y="est", x="z", area="FIPS", variance="var", random=SAR(prox))
    assert res.component("rho_spatial") is not None
    assert "SAR on rook contiguity, border length" in res.model_type
    assert res.to_polars("neighbors").equals(prox.pairs(counties, area="FIPS"))


# Gaps from the hand-drawn layout: E is sqrt(4^2 + 6^2) from D and sqrt(5^2 + 7^2) from C;
# under rook, D (corner-only) is 0 from C and 2 from B.
@pytest.mark.parametrize(
    "rule, links", [("queen", {("E", "D")}), ("rook", {("D", "C"), ("E", "D")})]
)
def test_islands_link_to_the_nearest_polygon(rule, links):
    sar = ContiguityProx(rule=rule, islands="nearest").pairs(_layout(), area="zone")
    expected = {p: 1.0 for p in _expected(rule)} | {p: 1.0 for p in links}
    assert _pairs(sar) == expected


def test_island_links_with_border_length_proximity():
    prox = ContiguityProx(rule="rook", by="border_length", islands="nearest")
    sar = prox.pairs(_layout(), area="zone")
    assert _pairs(sar) == pytest.approx(_expected("rook") | {("D", "C"): 1.0, ("E", "D"): 1.0})


def test_island_tie_goes_to_the_smaller_key():
    # T sits 2 above both P and Q.
    shapes = {"Q": _box(1, 0, 2, 1), "P": _box(0, 0, 1, 1), "T": _box(0, 3, 2, 4)}
    frame = pl.DataFrame({"zone": list(shapes), "geometry": list(shapes.values())})
    frame = frame.with_columns(st.from_wkt("geometry"))
    for f in (frame, frame.reverse()):
        sar = ContiguityProx(islands="nearest").pairs(f, area="zone")
        assert set(_pairs(sar)) == {("P", "Q"), ("Q", "P"), ("T", "P")}


def test_without_islands_nearest_changes_nothing(counties):
    plain = ContiguityProx(geometry="geom").pairs(counties, area="FIPS")
    linked = ContiguityProx(geometry="geom", islands="nearest").pairs(counties, area="FIPS")
    assert linked.equals(plain)


def test_offshore_island_fits_only_when_linked(counties):
    (x0, y0, x1, y1) = counties.select(st.geom("geom").st.total_bounds()).row(0)[0]
    island = pl.DataFrame(
        {"FIPS": ["99999"], "NAME": ["Island"], "geom": [_box(x1 + 5e4, y0, x1 + 6e4, y0 + 1e4)]}
    ).with_columns(st.from_wkt("geom").st.set_srid(32119))
    frame = pl.concat([counties, island])
    rng = np.random.default_rng(6)
    n = frame.height
    data = frame.with_columns(
        z=rng.normal(size=n), var=rng.uniform(0.5, 1.5, n), est=rng.normal(size=n)
    )
    fit = dict(y="est", x="z", area="FIPS", variance="var")
    with pytest.raises(UsageError, match="Areas without neighbours"):
        AreaLevel(data).fh(**fit, random=SAR(ContiguityProx(geometry="geom")))
    linked = ContiguityProx(geometry="geom", islands="nearest")
    assert linked.pairs(frame, area="FIPS").filter(pl.col("area") == "99999").height == 1
    res = AreaLevel(data).fh(**fit, random=SAR(linked))
    assert res.to_polars("predictions").height == n


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(rule="bishop"), "Unknown rule"),
        (dict(by="inverse_distance"), "Unknown by"),
        (dict(rule="queen", by="border_length"), "Queen neighbours with border_length proximity"),
        (dict(islands="farthest"), "Unknown islands"),
    ],
)
def test_invalid_options(kw, message):
    with pytest.raises(UsageError, match=message):
        ContiguityProx(**kw)


def test_geometry_column_must_exist():
    with pytest.raises(UsageError, match="Missing columns"):
        ContiguityProx(geometry="shape").pairs(_layout(), area="zone")


@pytest.mark.parametrize(
    "zone, wkt, message",
    [
        ("A", _box(0, 0, 1, 1), "unique"),
        ("F", None, "Missing polygons"),
        ("F", "LINESTRING(0 0, 1 1)", "Not polygons"),
        ("F", "POLYGON((0 0, 1 1, 1 0, 0 1, 0 0))", "Invalid polygons"),
    ],
)
def test_invalid_polygons(zone, wkt, message):
    extra = pl.DataFrame(
        {"zone": [zone], "geometry": [wkt]}, schema={"zone": pl.Utf8, "geometry": pl.Utf8}
    )
    frame = pl.concat([_layout(), extra.with_columns(st.from_wkt("geometry"))])
    with pytest.raises(UsageError, match=message):
        ContiguityProx().pairs(frame, area="zone")


def test_missing_polars_st_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "polars_st", None)
    with pytest.raises(ImportError, match=r"svy-sae\[spatial\]"):
        ContiguityProx().pairs(_layout(), area="zone")
