"""Proximity W for spatial area effects, one type per way of building it.

- A type exists when its parameters differ; how much a neighbour counts is a `by=` value.
- Computed types name columns of the fitted data; PairsProx carries its own pairs.
"""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, Literal, Union

import msgspec


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import polars as pl


def _choice(struct, field: str, allowed: tuple) -> None:
    from svy.errors import UsageError

    value = getattr(struct, field)
    resolved = value.strip().lower() if isinstance(value, str) else value
    if resolved not in allowed:
        raise UsageError(
            title=f"Unknown {field} for {type(struct).__name__}",
            detail=f"{field}={value!r}.",
            param=field,
            expected=list(allowed),
        )
    msgspec.structs.force_setattr(struct, field, resolved)


def _check_power(struct) -> None:
    from svy.errors import UsageError

    if not (math.isfinite(struct.power) and struct.power > 0):
        raise UsageError(
            title="Invalid power",
            detail=f"power must be positive and finite, got {struct.power!r}.",
            param="power",
        )


def _distance_label(struct) -> str:
    if struct.by is None:
        return ""
    return ", inverse distance" + ("" if struct.power == 1 else f"^{struct.power:g}")


class _FromFrame:
    """Shared by the types that find the pairs in the data."""

    __slots__ = ()

    if TYPE_CHECKING:

        def pairs(self, frame: pl.DataFrame, *, area: str) -> pl.DataFrame: ...

    def show_matrix(
        self,
        frame: pl.DataFrame,
        *,
        area: str,
        areas: Sequence[Any] | None = None,
        n: int | None = 5,
    ) -> pl.DataFrame:
        """A slice of W between the areas of `frame`: areas in rows, neighbours in columns.

        Each full row sums to one.

        Parameters
        ----------
        areas
            Areas to show, in this order. None shows the first `n`, sorted.
        n
            Used without `areas`; None shows every area.
        """
        from svy_sae._common.neighbors import matrix_slice

        return matrix_slice(self.pairs(frame, area=area), frame[area], area, areas, n)


class ContiguityProx(
    _FromFrame, msgspec.Struct, frozen=True, kw_only=True, tag="contiguity", tag_field="method"
):
    """Neighbours whose polygons share a border (rook) or any boundary point (queen).

    Polygons are taken as drawn. Needs svy-sae[spatial].

    Parameters
    ----------
    geometry
        Column of area polygons in the fitted data.
    rule
        "rook" needs a shared border, "queen" any shared boundary point.
    by
        None counts every neighbour equally; "border_length" weights it by the
        shared border, in the geometry's units: project lon/lat polygons first, or
        degrees of longitude count as distance. Needs ``rule="rook"``.
    islands
        "nearest" links each area left without neighbours to the closest polygon,
        one way.
    """

    geometry: str = "geometry"
    rule: Literal["queen", "rook"] = "queen"
    by: Literal["border_length"] | None = None
    islands: Literal["nearest"] | None = None

    def __post_init__(self) -> None:
        from svy.errors import UsageError

        _choice(self, "rule", ("queen", "rook"))
        _choice(self, "by", (None, "border_length"))
        _choice(self, "islands", (None, "nearest"))
        if self.rule == "queen" and self.by == "border_length":
            raise UsageError(
                title="Queen neighbours with border_length proximity",
                detail="Corner-only neighbours share no border, so their proximity would be 0.",
                param="by",
                hint="Use rule='rook' with border_length, or by=None with queen.",
            )

    def pairs(self, frame: pl.DataFrame, *, area: str) -> pl.DataFrame:
        """One row per (area, neighbour) with the shared border and the proximity."""
        from svy_sae._common.neighbors import polygon_pairs

        return polygon_pairs(frame, area, self.geometry, self.rule, self.by, self.islands)

    def _label(self) -> str:
        by = ", border length" if self.by else ""
        islands = ", islands to nearest" if self.islands else ""
        return f"{self.rule} contiguity{by}{islands}"


class NearestProx(
    _FromFrame, msgspec.Struct, frozen=True, kw_only=True, tag="nearest", tag_field="method"
):
    """Each area's k nearest areas, from one point per area (e.g. centroids).

    Parameters
    ----------
    x, y
        Columns of each area's point coordinates in the fitted data.
    k
        Number of neighbours of each area.
    by
        None counts every neighbour equally; "inverse_distance" gives a neighbour
        1 / distance**power.
    power
        Exponent of the inverse distance.
    lonlat
        Read `x` and `y` as longitude and latitude in degrees; distances are then
        great-circle km.
    """

    x: str
    y: str
    k: int
    by: Literal["inverse_distance"] | None = None
    power: float = 1.0
    lonlat: bool = False

    def __post_init__(self) -> None:
        from svy.errors import UsageError

        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise UsageError(
                title="Invalid k",
                detail=f"k must be a positive integer, got {self.k!r}.",
                param="k",
            )
        _choice(self, "by", (None, "inverse_distance"))
        _check_power(self)

    def pairs(self, frame: pl.DataFrame, *, area: str) -> pl.DataFrame:
        """One row per (area, neighbour) with the distance and the proximity."""
        from svy_sae._common.neighbors import coordinate_pairs

        return coordinate_pairs(
            frame, area, self.x, self.y, self.k, None, self.by, self.power, self.lonlat
        )

    def _label(self) -> str:
        return f"{self.k} nearest neighbours{_distance_label(self)}"


class DistanceProx(
    _FromFrame, msgspec.Struct, frozen=True, kw_only=True, tag="distance", tag_field="method"
):
    """All areas within `distance` of each other, from one point per area.

    Parameters
    ----------
    x, y
        Columns of each area's point coordinates in the fitted data.
    distance
        Largest distance between neighbours, in km with `lonlat`.
    by
        None counts every neighbour equally; "inverse_distance" gives a neighbour
        1 / distance**power.
    power
        Exponent of the inverse distance.
    lonlat
        Read `x` and `y` as longitude and latitude in degrees; distances are then
        great-circle km.
    """

    x: str
    y: str
    distance: float
    by: Literal["inverse_distance"] | None = None
    power: float = 1.0
    lonlat: bool = False

    def __post_init__(self) -> None:
        from svy.errors import UsageError

        if not (math.isfinite(self.distance) and self.distance > 0):
            raise UsageError(
                title="Invalid distance",
                detail=f"distance must be positive and finite, got {self.distance!r}.",
                param="distance",
            )
        _choice(self, "by", (None, "inverse_distance"))
        _check_power(self)

    def pairs(self, frame: pl.DataFrame, *, area: str) -> pl.DataFrame:
        """One row per (area, neighbour) with the distance and the proximity."""
        from svy_sae._common.neighbors import coordinate_pairs

        return coordinate_pairs(
            frame, area, self.x, self.y, None, self.distance, self.by, self.power, self.lonlat
        )

    def _label(self) -> str:
        unit = " km" if self.lonlat else ""
        return f"neighbours within {self.distance:g}{unit}{_distance_label(self)}"


class PairsProx(msgspec.Struct, frozen=True, kw_only=True, tag="pairs", tag_field="method"):
    """W given as neighbour pairs, one row per (area, neighbour).

    Parameters
    ----------
    neighbors
        One row per (area, neighbour) pair; each pair once, no area its own neighbour.
    area
        Column of areas in `neighbors`.
    neighbor
        Column of their neighbours.
    value
        Column of positive proximities. None counts every neighbour equally.
    """

    neighbors: pl.DataFrame
    area: str
    neighbor: str
    value: str | None = None

    def __post_init__(self) -> None:
        import polars as pl

        from svy.errors import UsageError
        from svy_sae.specs import _require_columns

        cols = [self.area, self.neighbor] + ([self.value] if self.value else [])
        _require_columns(self.neighbors, cols, "neighbors")
        pairs = self.neighbors.select(self.area, self.neighbor)
        if pairs.null_count().sum_horizontal().item():
            raise UsageError(title="Null keys in neighbors", detail="Area keys cannot be null.")
        try:
            own = pairs.filter(pl.col(self.area) == pl.col(self.neighbor)).height
        except pl.exceptions.PolarsError:  # mixed integer sizes compare, so they pass
            raise UsageError(
                title="Neighbour key types differ",
                detail=(
                    f"{self.area!r} is {pairs.schema[self.area]} but {self.neighbor!r} is "
                    f"{pairs.schema[self.neighbor]}, so no neighbour can match an area."
                ),
                param="neighbors",
                hint="Cast one column to the type of the other.",
            ) from None
        if own:
            raise UsageError(
                title="Area listed as its own neighbour",
                detail="W has a zero diagonal; drop the pairs where area equals neighbour.",
                param="neighbors",
            )
        if pairs.is_duplicated().any():
            raise UsageError(
                title="Duplicate neighbour pairs",
                detail="Each (area, neighbour) pair must appear once.",
                param="neighbors",
            )
        if self.value:
            w = self.neighbors[self.value]
            if w.null_count() or not (w.is_finite() & (w > 0)).all():
                raise UsageError(
                    title="Invalid proximity values",
                    detail=f"{self.value!r} must be positive and finite.",
                    param="value",
                )

    def __str__(self) -> str:
        pairs = self._listed()
        n_areas = len(self._areas(pairs))
        counts = pairs["area"].value_counts()["count"].to_list()
        low = min(counts, default=0) if len(counts) == n_areas else 0
        high = max(counts, default=0)
        each = f"{high}" if low == high else f"{low} to {high}"
        by = f", weighted by {self.value!r}" if self.value else ""
        return (
            f"Neighbour pairs: {n_areas:,} areas, {pairs.height:,} pairs, "
            f"{each} neighbour{'' if each == '1' else 's'} per area{by}"
        )

    def show_matrix(
        self, *, areas: Sequence[Any] | None = None, n: int | None = 5
    ) -> pl.DataFrame:
        """A slice of W between the areas of the pairs: areas in rows, neighbours in columns.

        Each full row sums to one.

        Parameters
        ----------
        areas
            Areas to show, in this order. None shows the first `n`, sorted.
        n
            Used without `areas`; None shows every area.
        """
        from svy_sae._common.neighbors import matrix_slice

        pairs = self._listed()
        return matrix_slice(pairs, self._areas(pairs), self.area, areas, n)

    def _listed(self) -> pl.DataFrame:
        """area, neighbor, proximity."""
        import polars as pl

        value = pl.col(self.value) if self.value else pl.lit(1.0)
        return self.neighbors.select(
            pl.col(self.area).alias("area"),
            pl.col(self.neighbor).alias("neighbor"),
            value.cast(pl.Float64).alias("proximity"),
        )

    @staticmethod
    def _areas(pairs: pl.DataFrame) -> pl.Series:
        """Every key on either side; an area listed only as a neighbour is one too."""
        import polars as pl

        other = pairs["neighbor"].cast(pairs.schema["area"], strict=False)
        return pl.concat([pairs["area"], other]).drop_nulls().unique(maintain_order=True)

    def _label(self) -> str:
        return "given neighbour pairs"


Prox = Union[ContiguityProx, NearestProx, DistanceProx, PairsProx]

_TYPES = (ContiguityProx, NearestProx, DistanceProx, PairsProx)

_METHODS: dict[str, type[Prox]] = {
    "contiguity": ContiguityProx,
    "nearest": NearestProx,
    "knn": NearestProx,
    "k_nearest": NearestProx,
    "distance": DistanceProx,
    "distance_band": DistanceProx,
    "pairs": PairsProx,
}


def Proximity(  # noqa: N802 - a factory named like the types it returns
    method: Literal["contiguity", "nearest", "distance", "pairs"] | str, **options
) -> Prox:
    """The proximity type for a method named by a string; construct the type directly otherwise.

    >>> Proximity("contiguity", rule="rook")  # same as ContiguityProx(rule="rook")

    Parameters
    ----------
    method
        "contiguity", "nearest", "distance" or "pairs".
    **options
        Arguments of that type.
    """
    from svy.errors import UsageError

    expected = ["contiguity", "nearest", "distance", "pairs"]
    if not isinstance(method, str):
        raise UsageError(
            title="Proximity method must be a string",
            detail=f"Got {type(method).__name__}.",
            param="method",
            expected=expected,
        )
    variant = _METHODS.get(method.strip().lower().replace("-", "_").replace(" ", "_"))
    if variant is None:
        raise UsageError(
            title="Unknown proximity method",
            detail=f"method={method!r}.",
            param="method",
            expected=expected,
        )
    try:
        return variant(**options)
    except TypeError as e:  # msgspec: an unexpected or missing keyword
        raise UsageError(
            title=f"Wrong options for {variant.__name__}",
            detail=str(e),
            param="method",
            expected=[f.name for f in msgspec.structs.fields(variant)],
        ) from None
