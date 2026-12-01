"""Reading refuses a payload from another schema or major version; minors only add."""

import msgspec
import polars as pl
import pytest

import svy

from svy.errors import Code, SerializationError
from svy.serialize import DESIGN_SCHEMA_VERSION, SCHEMA_VERSION, from_dict, from_json, to_dict


@pytest.fixture
def sample() -> svy.Sample:
    df = pl.DataFrame({"y": [1.0, 2.0, 4.0, 5.0], "s": [1, 1, 2, 2], "w": [1.0, 2.0, 1.0, 1.0]})
    return svy.Sample(df, svy.Design(stratum="s", wgt="w"))


def _bump_major(version: str) -> str:
    name, number = version.split("/")
    return f"{name}/{int(number.split('.')[0]) + 1}.0"


def _bump_minor(version: str) -> str:
    name, number = version.split("/")
    major, minor = number.split(".")
    return f"{name}/{major}.{int(minor) + 7}"


@pytest.mark.parametrize("read", [from_dict, lambda d: from_json(msgspec.json.encode(d))])
def test_a_newer_major_is_refused(sample, read):
    payload = {
        **to_dict(sample.estimation.mean("y")),
        "schema_version": _bump_major(SCHEMA_VERSION),
    }
    with pytest.raises(SerializationError) as e:
        read(payload)
    err = e.value
    assert err.code == Code.PAYLOAD_SCHEMA_MISMATCH and err.param == "schema_version"
    assert (err.got, err.expected) == (_bump_major(SCHEMA_VERSION), SCHEMA_VERSION)
    assert isinstance(err, ValueError)


def test_a_newer_minor_reads(sample):
    payload = {
        **to_dict(sample.estimation.mean("y")),
        "schema_version": _bump_minor(SCHEMA_VERSION),
    }
    # (1*1 + 2*2 + 4*1 + 5*1) / 5
    assert from_dict(payload).estimates[0].est == pytest.approx(2.8)


def test_a_payload_without_a_version_reads(sample):
    payload = to_dict(sample.estimation.mean("y"))
    del payload["schema_version"]
    assert from_dict(payload).kind == "estimate"


def test_a_result_version_on_a_design_is_refused(sample):
    payload = {**to_dict(sample.design), "schema_version": SCHEMA_VERSION}
    with pytest.raises(SerializationError) as e:
        from_dict(payload)
    assert e.value.code == Code.PAYLOAD_SCHEMA_MISMATCH
    assert e.value.expected == DESIGN_SCHEMA_VERSION


def test_a_newer_design_major_is_refused(sample):
    payload = {**to_dict(sample.design), "schema_version": _bump_major(DESIGN_SCHEMA_VERSION)}
    with pytest.raises(SerializationError) as e:
        from_dict(payload)
    assert e.value.code == Code.PAYLOAD_SCHEMA_MISMATCH


def test_the_versions_this_svy_writes_read_back(sample):
    est = sample.estimation.mean("y")
    assert from_dict(to_dict(est)).schema_version == SCHEMA_VERSION
    assert from_dict(to_dict(sample.design)).schema_version == DESIGN_SCHEMA_VERSION
