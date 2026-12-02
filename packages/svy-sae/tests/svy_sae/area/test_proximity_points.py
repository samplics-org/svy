import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import SAR, AreaLevel, DistanceProx, NearestProx


R_KM = 6371.0088


def _points(n=40, seed=0, lonlat=False):
    rng = np.random.default_rng(seed)
    if lonlat:
        # High latitude, where degrees are far from distances.
        x, y = rng.uniform(5, 30, n), rng.uniform(58, 70, n)
    else:
        x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    return pl.DataFrame({"district": [f"d{i:02d}" for i in range(n)], "x": x, "y": y})


def _distances(frame, lonlat):
    x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
    if not lonlat:
        return np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    lon, lat = np.radians(x), np.radians(y)
    a = (
        np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
    )
    return 2 * R_KM * np.arcsin(np.sqrt(a))  # haversine


def _pairs(frame):
    return {(a, b): w for a, b, w in frame.select("area", "neighbor", "proximity").iter_rows()}


@pytest.mark.parametrize("lonlat", [False, True])
def test_k_nearest_match_brute_force(lonlat):
    frame = _points(lonlat=lonlat)
    sar = NearestProx(x="x", y="y", k=4, lonlat=lonlat).pairs(frame, area="district")
    d = _distances(frame, lonlat)
    np.fill_diagonal(d, np.inf)
    keys = frame["district"].to_list()
    expected = {(keys[i], keys[j]) for i in range(len(keys)) for j in np.argsort(d[i])[:4]}
    assert set(_pairs(sar)) == expected


@pytest.mark.parametrize("lonlat", [False, True])
def test_distance_band_matches_brute_force(lonlat):
    frame = _points(lonlat=lonlat)
    d = _distances(frame, lonlat)
    np.fill_diagonal(d, np.inf)
    # Wide enough that every area has a neighbour, narrow enough to leave most pairs out.
    distance = 1.5 * d.min(axis=1).max()
    sar = DistanceProx(x="x", y="y", distance=distance, lonlat=lonlat).pairs(
        frame, area="district"
    )
    keys = frame["district"].to_list()
    n = len(keys)
    expected = {(keys[i], keys[j]) for i in range(n) for j in range(n) if d[i, j] <= distance}
    assert set(_pairs(sar)) == expected
    assert len(expected) < n * (n - 1) / 2


@pytest.mark.parametrize("lonlat", [False, True])
def test_inverse_distance_proximity(lonlat):
    frame = _points(lonlat=lonlat)
    sar = NearestProx(x="x", y="y", k=3, by="inverse_distance", power=2, lonlat=lonlat).pairs(
        frame, area="district"
    )
    d = _distances(frame, lonlat)
    index = {k: i for i, k in enumerate(frame["district"])}
    got = _pairs(sar)
    expected = [d[index[a], index[b]] ** -2 for a, b in got]
    np.testing.assert_allclose(list(got.values()), expected, rtol=1e-9)


def test_keys_keep_their_dtype_and_every_area_appears():
    frame = _points(n=12).with_columns(district=pl.int_range(100, 112))
    sar = NearestProx(x="x", y="y", k=2).pairs(frame, area="district")
    assert sar["area"].dtype == frame["district"].dtype
    assert sorted(set(sar["area"])) == list(range(100, 112))


def test_fits_with_coordinates_in_the_data():
    frame = _points(n=60, seed=1)
    rng = np.random.default_rng(2)
    data = frame.with_columns(z=rng.normal(size=60), var=rng.uniform(0.5, 1.5, 60)).with_columns(
        est=1 + 2 * pl.col("z") + rng.normal(size=60) * 1.2
    )
    prox = NearestProx(x="x", y="y", k=5)
    res = AreaLevel(data).fh(y="est", x="z", area="district", variance="var", random=SAR(prox))
    assert res.component("rho_spatial") is not None
    assert "SAR on 5 nearest" in res.model_type
    assert res.to_polars("neighbors").equals(prox.pairs(frame, area="district"))


def test_neighbours_come_from_the_fitted_areas_only():
    frame = _points(n=60, seed=1)
    rng = np.random.default_rng(2)
    est = rng.normal(size=60)
    est[:6] = np.nan
    data = frame.with_columns(
        z=rng.normal(size=60), var=rng.uniform(0.5, 1.5, 60), est=pl.Series(est).fill_nan(None)
    )
    prox = NearestProx(x="x", y="y", k=3)
    res = AreaLevel(data).fh(
        y="est", x="z", area="district", variance="var", random=SAR(prox), drop_nulls=True
    )
    expected = prox.pairs(frame.slice(6), area="district")
    assert res.to_polars("neighbors").equals(expected)


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: NearestProx(x="x", y="y", k=0), "Invalid k"),
        (lambda: NearestProx(x="x", y="y", k=2.5), "Invalid k"),
        (lambda: NearestProx(x="x", y="y", k=True), "Invalid k"),
        (lambda: NearestProx(x="x", y="y", k=2, by="gaussian"), "Unknown by"),
        (lambda: NearestProx(x="x", y="y", k=2, power=0), "Invalid power"),
        (lambda: DistanceProx(x="x", y="y", distance=0), "Invalid distance"),
        (lambda: DistanceProx(x="x", y="y", distance=float("inf")), "Invalid distance"),
    ],
)
def test_invalid_options(make, message):
    with pytest.raises(UsageError, match=message):
        make()


@pytest.mark.parametrize(
    "prox, message",
    [
        (NearestProx(x="x", y="y", k=40), "Invalid k"),
        (DistanceProx(x="x", y="y", distance=0.5), "without neighbours"),
    ],
)
def test_options_the_points_cannot_meet(prox, message):
    with pytest.raises(UsageError, match=message):
        prox.pairs(_points(), area="district")


def test_invalid_points():
    frame = _points()
    knn = NearestProx(x="x", y="y", k=2)
    with pytest.raises(UsageError, match="unique"):
        knn.pairs(pl.concat([frame, frame.head(1)]), area="district")
    with pytest.raises(UsageError, match="Missing coordinates"):
        knn.pairs(
            frame.with_columns(x=pl.when(pl.col("x") > 50).then(None).otherwise(pl.col("x"))),
            area="district",
        )
    with pytest.raises(UsageError, match="longitude/latitude"):
        NearestProx(x="x", y="y", k=2, lonlat=True).pairs(frame, area="district")
    twin = pl.concat([frame, frame.head(1).with_columns(district=pl.lit("twin"))])
    with pytest.raises(UsageError, match="Coincident"):
        NearestProx(x="x", y="y", k=2, by="inverse_distance").pairs(twin, area="district")
    # Equal proximities accept coincident points; each still gets k other areas.
    pairs = knn.pairs(twin, area="district")
    assert pairs.group_by("area").len()["len"].unique().to_list() == [2]
