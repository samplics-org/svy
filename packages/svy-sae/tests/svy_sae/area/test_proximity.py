from pathlib import Path

import msgspec
import polars as pl
import pytest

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
