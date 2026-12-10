"""A payload that does not decode raises SerializationError naming what is wrong."""

import json
import math

import polars as pl
import pytest

import svy

from svy.enums import PopParam
from svy.errors import Code, SerializationError
from svy.estimation import Estimate, ParamEst
from svy.serialize import from_dict, from_json, to_dict, to_json


def _estimate(**row) -> Estimate:
    est = Estimate(PopParam.MEAN)
    est.estimates = [ParamEst(y="y", est=1.0, se=0.1, cv=0.1, lci=0.8, uci=1.2, **row)]
    return est


def _with(payload: dict, **changes) -> dict:
    return {**payload, **changes}


def _raw() -> dict:
    return to_dict(_estimate(by=("g",), by_level=("a",)))


def _bad_pointer() -> dict:
    return _with(_raw(), nonfinite={"/estimates/9/cv": "nan"})


def _bad_tag() -> dict:
    return _with(_raw(), nonfinite={"/estimates/0/cv": "huge"})


def _bad_date() -> dict:
    return _with(_raw(), temporal={"/estimates/0/by_level/0": "date"})


def _bad_type() -> dict:
    return _with(_raw(), n_psus="many")


def _bad_member() -> dict:
    return {"kind": "result_list", "members": [3]}


@pytest.mark.parametrize(
    "payload,names",
    [
        (_bad_pointer, "/estimates/9/cv"),
        (_bad_tag, "/estimates/0/cv"),
        (_bad_date, "/estimates/0/by_level/0"),
        (_bad_type, "n_psus"),
        (_bad_member, "int"),
    ],
    ids=["nonfinite_pointer", "nonfinite_tag", "temporal_value", "field_type", "list_member"],
)
@pytest.mark.parametrize("read", [from_dict, lambda d: from_json(json.dumps(d).encode())])
def test_an_undecodable_payload_names_the_problem(payload, names, read):
    with pytest.raises(SerializationError) as e:
        read(payload())
    assert e.value.code == Code.PAYLOAD_INVALID
    assert isinstance(e.value, ValueError)
    assert names in e.value.detail


def test_text_that_is_not_json_is_invalid():
    with pytest.raises(SerializationError) as e:
        from_json(b'{"kind": "estimate",')
    assert e.value.code == Code.PAYLOAD_INVALID
    assert e.value.where == "from_json"


@pytest.mark.parametrize("read", [from_dict, lambda d: from_json(json.dumps(d).encode())])
def test_json_that_is_not_an_object_is_invalid(read):
    with pytest.raises(SerializationError) as e:
        read([1, 2])
    assert e.value.code == Code.PAYLOAD_INVALID
    assert "list" in e.value.detail


def test_a_kind_that_is_not_a_string_is_unknown():
    with pytest.raises(SerializationError) as e:
        from_dict({"kind": ["estimate"]})
    assert e.value.code == Code.PAYLOAD_UNKNOWN_KIND


def test_a_null_level_is_not_read_as_nan():
    """svy levels are never null; a null one is refused, not turned into NaN."""
    with pytest.raises(SerializationError) as e:
        from_json(to_json(_estimate(by=("g",), by_level=(None,))))
    assert e.value.code == Code.PAYLOAD_INVALID
    assert "by_level" in e.value.detail


def test_a_nan_level_still_reads_back():
    row = from_json(to_json(_estimate(by=("g",), by_level=(math.nan,)))).estimates[0]
    assert math.isnan(row.by_level[0])


def test_a_null_float_from_an_older_payload_still_reads_as_nan():
    raw = to_dict(svy.core.ChiSquare(df=2, value=1.0, p_value=0.6))
    data = from_dict(_with(raw, value=None))
    assert math.isnan(data.value)


def test_a_null_int_or_float_df_from_an_older_payload_still_reads_as_nan():
    """A coefficient's df is ``int | float``: a number either way, so null is NaN."""
    df = pl.DataFrame({"y": [1.0, 2.0, 4.0, 3.0, 5.0], "x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    raw = to_dict(svy.Sample(df, svy.Design()).glm.continuous("y", x=["x"]))
    raw["coefs"][0]["wald"]["df"] = None
    assert math.isnan(from_dict(raw).coefs[0].wald.df)
