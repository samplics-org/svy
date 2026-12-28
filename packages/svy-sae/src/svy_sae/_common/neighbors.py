"""Neighbour pairs behind the proximity types, from points or polygons, and their matrix W."""

from __future__ import annotations

import numpy as np


EARTH_RADIUS_KM = 6371.0088  # mean radius (IUGG)


def coordinate_pairs(frame, area, x, y, k, distance, by, power, lonlat):
    import polars as pl

    from scipy.spatial import cKDTree

    from svy.errors import UsageError
    from svy_sae.specs import _require_columns

    _require_columns(frame, [area, x, y], "frame")
    keys = frame[area]
    n = frame.height
    if keys.null_count() or keys.is_duplicated().any():
        raise UsageError(
            title="Area keys must be unique and non-null",
            detail=f"{area!r} identifies one point per area.",
            param="area",
        )
    xy = frame.select(pl.col(x, y).cast(pl.Float64)).to_numpy()
    if not np.isfinite(xy).all():
        raise UsageError(
            title="Missing coordinates",
            detail=f"{x!r} and {y!r} must be finite for every area.",
            param="frame",
        )
    if k is not None and k >= n:
        raise UsageError(
            title="Invalid k",
            detail=f"k must be below the number of areas ({n}), got {k}.",
            param="k",
        )

    if lonlat:
        if np.abs(xy[:, 1]).max() > 90 or np.abs(xy[:, 0]).max() > 360:
            raise UsageError(
                title="Not longitude/latitude",
                detail=f"With lonlat=True, {x!r} is longitude and {y!r} latitude, in degrees.",
                param="lonlat",
            )
        lon, lat = np.radians(xy[:, 0]), np.radians(xy[:, 1])
        # Points on the unit sphere: straight-line (chord) order is great-circle order.
        pts = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    else:
        pts = xy
    tree = cKDTree(pts)

    if k is not None:
        _, idx = tree.query(pts, k=k + 1)
        # Each point's own index is dropped; with coincident points it need not come first.
        rows = [[j for j in idx[i] if j != i][:k] for i in range(n)]
        i_idx = np.repeat(np.arange(n), k)
        j_idx = np.concatenate(rows)
    else:
        if lonlat:
            # Past pi * R every pair on the sphere is within the antipodal chord of 2.
            r = (
                2.0
                if distance >= np.pi * EARTH_RADIUS_KM
                else 2 * np.sin(distance / (2 * EARTH_RADIUS_KM))
            )
        else:
            r = distance
        pairs = np.array(sorted(tree.query_pairs(r)), dtype=int).reshape(-1, 2)
        i_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
        j_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])
        alone = np.setdiff1d(np.arange(n), i_idx)
        if alone.size:
            raise UsageError(
                title="Areas without neighbours",
                detail=(
                    f"{keys.gather(alone[:10]).to_list()} have no other area within "
                    f"{distance}{' km' if lonlat else ''}."
                ),
                param="distance",
                hint="Raise distance, or use k= so every area has neighbours.",
            )

    chord = np.linalg.norm(pts[i_idx] - pts[j_idx], axis=1)
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1)) if lonlat else chord
    if by is None:
        w = np.ones(len(dist))
    else:
        if (dist == 0).any():
            raise UsageError(
                title="Coincident coordinates",
                detail="Two neighbouring areas share a point, so 1 / distance is infinite.",
                param="by",
                hint="Use by=None, or separate the points.",
            )
        w = dist ** (-float(power))

    order = np.lexsort((dist, i_idx))
    return pl.DataFrame(
        {
            "area": keys.gather(i_idx[order]),
            "neighbor": keys.gather(j_idx[order]),
            "distance": dist[order],
            "proximity": w[order],
        }
    )


def polygon_pairs(frame, area, geometry, rule, by, islands):
    import polars as pl

    from svy.errors import UsageError
    from svy_sae.specs import _require_columns

    try:
        import polars_st as st
    except ImportError:
        raise ImportError(
            "ContiguityProx needs polars-st: pip install 'svy-sae[spatial]'."
        ) from None

    _require_columns(frame, [area, geometry], "frame")
    keys = frame[area]
    if keys.null_count() or keys.is_duplicated().any():
        raise UsageError(
            title="Area keys must be unique and non-null",
            detail=f"{area!r} identifies one polygon per area; merge an area's parts first.",
            param="area",
        )
    geom = st.geom(geometry)
    shapes = frame.select(
        pl.col(geometry).is_null().alias("missing"),
        geom.st.geometry_type().cast(pl.Utf8).alias("type"),
        geom.st.is_valid_reason().alias("reason"),
    )
    if shapes["missing"].any():
        raise UsageError(
            title="Missing polygons",
            detail=f"{keys.filter(shapes['missing']).to_list()[:10]} have no geometry.",
            param="frame",
        )
    not_polygon = ~shapes["type"].is_in(["Polygon", "MultiPolygon"])
    if not_polygon.any():
        raise UsageError(
            title="Not polygons",
            detail=(
                f"{keys.filter(not_polygon).to_list()[:10]} are "
                f"{shapes['type'].filter(not_polygon).unique().sort().to_list()}."
            ),
            param="frame",
            hint="Use NearestProx or DistanceProx for one point per area.",
        )
    invalid = shapes["reason"] != "Valid Geometry"
    if invalid.any():
        raise UsageError(
            title="Invalid polygons",
            detail=f"{dict(zip(keys.filter(invalid).to_list()[:5], shapes['reason'].filter(invalid)))}",
            param="frame",
            hint=f"Repair them first: frame.with_columns(st.geom({geometry!r}).st.make_valid()).",
        )

    g = (
        frame.select(pl.col(area).alias("area"), geom.alias("geometry"))
        .with_row_index("i")
        .with_columns(
            st.geom("geometry").st.bounds().arr.to_struct(["x0", "y0", "x1", "y1"]).alias("box")
        )
        .unnest("box")
    )
    # Bounding boxes that overlap are the only candidates; GEOS then tests the shapes.
    pairs = (
        g.join_where(
            g,
            pl.col("i") < pl.col("i_nb"),
            pl.col("x0") <= pl.col("x1_nb"),
            pl.col("x0_nb") <= pl.col("x1"),
            pl.col("y0") <= pl.col("y1_nb"),
            pl.col("y0_nb") <= pl.col("y1"),
            suffix="_nb",
        )
        .filter(st.geom("geometry").st.intersects(st.geom("geometry_nb")))
        .select(
            "area",
            "area_nb",
            border=st.geom("geometry")
            .st.boundary()
            .st.intersection(st.geom("geometry_nb").st.boundary())
            .st.length(),
        )
    )
    if rule == "rook":
        pairs = pairs.filter(pl.col("border") > 0)
    both = pl.concat(
        [
            pairs.select("area", neighbor="area_nb", border="border"),
            pairs.select(area="area_nb", neighbor="area", border="border"),
        ]
    )
    w = pl.lit(1.0) if by is None else pl.col("border")
    both = both.with_columns(proximity=w)
    if islands == "nearest":
        both = pl.concat([both, _nearest_to_islands(g, both, st)])
    return both.sort("area", "neighbor")


def _nearest_to_islands(g, pairs, st):
    import polars as pl

    shapes = g.select("i", "area", "geometry")
    return (
        shapes.filter(~pl.col("area").is_in(pairs["area"].unique().implode()))
        .join(shapes, how="cross", suffix="_nb")
        .filter(pl.col("i") != pl.col("i_nb"))
        .with_columns(gap=st.geom("geometry").st.distance(st.geom("geometry_nb")))
        .sort("gap", "area_nb")
        .group_by("i", maintain_order=True)
        .first()
        # The island's only link is all of its row once W is row-standardised.
        .select("area", neighbor="area_nb", border=pl.lit(0.0), proximity=pl.lit(1.0))
    )


def neighbour_matrix(pairs, area_ids, area_dtype) -> np.ndarray:
    """Row-standardised W, rows and columns in the order of `area_ids`."""
    import polars as pl

    from svy.errors import UsageError

    cols = ["area", "neighbor"]
    pairs = pairs.with_columns(pl.col(cols).cast(area_dtype, strict=False))
    if pairs.select(pl.col(cols).null_count().sum()).sum_horizontal().item():
        raise UsageError(
            title="Neighbour keys do not match the area column",
            detail=f"Some {cols} values cannot be read as {area_dtype}.",
            param="proximity",
        )
    index = {a: i for i, a in enumerate(area_ids)}
    unknown = sorted({k for c in cols for k in pairs[c].to_list() if k not in index}, key=str)
    if unknown:
        raise UsageError(
            title="Neighbours outside the fitted areas",
            detail=(
                f"{unknown[:10]}{' ...' if len(unknown) > 10 else ''} are not among the areas "
                "with direct estimates. Spatial prediction of out-of-sample areas is not "
                "built yet, so W must cover exactly the fitted areas."
            ),
            param="proximity",
        )
    W = np.zeros((len(area_ids), len(area_ids)))
    i = np.array([index[a] for a in pairs["area"].to_list()], dtype=int)
    j = np.array([index[a] for a in pairs["neighbor"].to_list()], dtype=int)
    W[i, j] = pairs["proximity"].to_numpy()
    isolated = [area_ids[k] for k in np.flatnonzero(W.sum(axis=1) == 0)]
    if isolated:
        raise UsageError(
            title="Areas without neighbours",
            detail=f"{isolated[:10]} have no neighbour in W, so rho says nothing about them.",
            param="proximity",
            hint=(
                "ContiguityProx(islands='nearest') links islands to the closest polygon; "
                "with PairsProx, add a pair for each."
            ),
        )
    return W / W.sum(axis=1, keepdims=True)


def matrix_slice(pairs, keys, name, areas, n):
    """W between some of the areas in `keys`, as a frame: areas in rows, neighbours in columns."""
    import polars as pl

    from svy.errors import UsageError

    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 0):
        raise UsageError(
            title="Invalid n",
            detail=f"n must be a non-negative integer or None, got {n!r}.",
            param="n",
        )
    ids = keys.to_list()
    W = neighbour_matrix(pairs, ids, keys.dtype)
    index = {a: i for i, a in enumerate(ids)}
    if areas is None:
        shown = _in_order(ids)[:n]
    else:
        shown = list(dict.fromkeys([areas] if np.isscalar(areas) else areas))
        unknown = [a for a in shown if a not in index]
        if unknown:
            raise UsageError(
                title="Areas not in the matrix",
                detail=f"{unknown[:10]}{' ...' if len(unknown) > 10 else ''} are not in {name!r}.",
                param="areas",
            )
    if name in map(str, shown):
        raise UsageError(
            title="Area named like its column",
            detail=f"{name!r} is both the area column and an area, so two columns would share it.",
            param="area",
            hint="Rename the column.",
        )
    at = [index[a] for a in shown]
    return pl.DataFrame(
        [
            pl.Series(name, shown, dtype=keys.dtype),
            *(pl.Series(str(a), W[at, j]) for a, j in zip(shown, at)),
        ]
    )


def _in_order(ids):
    """Numerically when every id is a number, as the predictions are sorted."""
    try:
        return sorted(ids, key=float)
    except (TypeError, ValueError):
        return sorted(ids, key=str)
