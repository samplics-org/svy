import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel, Indicator, UnitLevel


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(3)
    area = rng.integers(1, 11, 200)
    x = rng.normal(size=200)
    sample = pl.DataFrame({"area": area, "x": x, "y": 5.0 + x + rng.normal(size=200)})
    pop = pl.DataFrame({"area": np.repeat(np.arange(1, 11), 30), "x": rng.normal(size=300)})
    return sample, pop


def _cast(df, dtype):
    return df.with_columns(pl.col("area").cast(dtype))


def _fits(sample, pop):
    unit = UnitLevel(sample)
    direct = sample.group_by("area").agg(pl.mean("y"), pl.mean("x")).with_columns(v=pl.lit(0.1))
    return {
        "eblup": unit.eblup(y="y", x="x", area="area", pop_data=pop),
        "ebp": unit.ebp(
            "y",
            x="x",
            area="area",
            pop_data=pop,
            indicators=Indicator.FGT(line=5.0),
            n_mc=10,
            n_reps=0,
        ),
        "fh": AreaLevel(direct).fh(y="y", x="x", area="area", variance="v"),
    }


@pytest.mark.parametrize(
    ("dtype", "py_type"), [(pl.Int64, int), (pl.Int32, int), (pl.String, str)]
)
def test_area_keeps_the_callers_dtype(frames, dtype, py_type):
    sample, pop = (_cast(f, dtype) for f in frames)
    for name, res in _fits(sample, pop).items():
        assert all(isinstance(p.area, py_type) for p in res.prediction), name
        out = res.to_polars("predictions")
        assert out.schema["area"] == dtype, name
        assert out.join(pop.select("area").unique(), on="area").height == out.height, name


def test_zero_padded_codes_come_back_as_given():
    sample = pl.DataFrame(
        {"area": ["01", "02", "01", "02", "10"], "x": [1.0, 2, 3, 4, 5], "y": [1.0, 2, 2, 5, 6]}
    )
    pop = pl.DataFrame({"area": ["01", "02", "10"], "x": [1.0, 2, 3]})
    res = UnitLevel(sample).eblup(y="y", x="x", area="area", pop_data=pop)
    assert [p.area for p in res.prediction] == ["01", "02", "10"]
