import math

import msgspec
import numpy as np
import polars as pl
import pytest

from svy_sae import SAR, AreaLevel, PairsProx, SAEResults, UnitLevel, compare
from svy_sae.results import enc_hook


N_AREAS = 10
MODEL = dict(y="y", x="x", area="area")
CODES = [f'it\'s "{i}"' for i in range(1, N_AREAS + 1)]
AREA_TABLES = {
    "eblup": ["predictions", "diagnostics", "units"],
    "ebp": ["predictions", "diagnostics", "units"],
    "weighted_eblup": ["predictions", "diagnostics", "units"],
    "weighted_ebp": ["predictions", "diagnostics", "units"],
    "fh": ["predictions", "diagnostics"],
    "sar": ["predictions", "neighbors"],
}


def _frames(ids):
    rng = np.random.default_rng(3)
    unit = np.repeat(np.arange(N_AREAS), 12)
    x = rng.normal(size=unit.size)
    y = 20 + x + rng.normal(size=N_AREAS)[unit] + rng.normal(size=unit.size)
    sample = pl.DataFrame({"area": ids[unit], "x": x, "y": y, "w": rng.uniform(1, 3, unit.size)})
    pop_unit = np.repeat(np.arange(N_AREAS), 30)
    return sample, pl.DataFrame({"area": ids[pop_unit], "x": rng.normal(size=pop_unit.size)})


def _fit(kind, dtype):
    text = dtype in (pl.Categorical, pl.Enum)
    numbers = pl.Series("area", range(1, N_AREAS + 1))
    ids = pl.Series("area", CODES, dtype=dtype) if text else numbers.cast(dtype)
    sample, pop = _frames(ids)
    if kind in ("fh", "sar"):
        direct = sample.group_by("area", maintain_order=True).agg(pl.mean("y"), pl.mean("x"))
        random = {}
        if kind == "sar":
            pairs = pl.DataFrame(
                {"a": pl.concat([ids[:-1], ids[1:]]), "b": pl.concat([ids[1:], ids[:-1]])}
            )
            random = dict(random=SAR(PairsProx(neighbors=pairs, area="a", neighbor="b")))
        return AreaLevel(direct.with_columns(v=pl.lit(0.1))).fh(**MODEL, variance="v", **random)

    weights = dict(weights="w") if kind.startswith("weighted") else {}
    if kind.endswith("eblup"):
        return UnitLevel(sample).eblup(**MODEL, pop_data=pop, **weights)
    return UnitLevel(sample).ebp(
        **MODEL,
        pop_data=pop,
        threshold=20.0,
        indicators=["mean"],
        transformation="none",
        n_mc=10,
        n_reps=2,
        rng=1,
        progress_bar=False,
        **weights,
    )


def _round_trip(fit):
    return msgspec.json.decode(msgspec.json.encode(fit, enc_hook=enc_hook), type=SAEResults)


@pytest.mark.parametrize("dtype", [pl.String, pl.Int64, pl.Int32], ids=str)
@pytest.mark.parametrize("kind", AREA_TABLES)
def test_decoded_tables_equal_the_originals(kind, dtype):
    fit = _fit(kind, dtype)
    decoded = _round_trip(fit)
    for name in [*AREA_TABLES[kind], "fixed", "components"]:
        got, expected = decoded.to_polars(name), fit.to_polars(name)
        assert got.schema == expected.schema, name
        assert got.equals(expected), name
        if name in AREA_TABLES[kind]:
            assert got.schema["area"] == dtype, name
    assert decoded.fixed_effects == fit.fixed_effects
    assert str(decoded) == str(fit)


@pytest.mark.parametrize("dtype", [pl.String, pl.Int64, pl.Int32], ids=str)
def test_a_decoded_fit_compares_by_area_with_the_original(dtype):
    fit = _fit("eblup", dtype)
    table = compare(fit, _round_trip(fit), labels=["fit", "decoded"], by="area")
    assert table.schema["area"] == dtype
    assert table.height == N_AREAS
    for name in ("pred", "mse", "cv"):
        assert table[f"{name}_decoded"].to_list() == table[f"{name}_fit"].to_list(), name


@pytest.mark.parametrize(
    "dtype",
    [pl.Categorical(), pl.Enum(CODES), pl.Decimal(10, 2), pl.Float64()],
    ids=lambda dtype: type(dtype).__name__,
)
def test_types_with_parameters_are_restored(dtype):
    fit = _fit("fh", dtype)
    got = _round_trip(fit).to_polars("predictions")
    assert got.schema["area"] == dtype
    assert got.equals(fit.to_polars("predictions"))


@pytest.mark.parametrize("text", ["NoSuchType", "DataFrame", "read_csv(source='x')", "Int64()()"])
def test_an_unknown_area_type_is_refused(text):
    encoded = msgspec.json.decode(msgspec.json.encode(_fit("fh", pl.Int64), enc_hook=enc_hook))
    encoded["_area_dtype"] = text
    with pytest.raises(msgspec.ValidationError, match="unknown area id type"):
        msgspec.json.decode(msgspec.json.encode(encoded), type=SAEResults)


def test_weighted_ebp_coefficients_have_no_standard_errors():
    fit = _fit("weighted_ebp", pl.Int64)
    missing = ["se", "t_score", "p_value", "lci", "uci"]
    fixed = fit.to_polars("fixed")
    assert np.isfinite(fixed["est"].to_numpy()).all()
    for f in fit.fixed_effects:
        assert [getattr(f, name) for name in missing] == [None] * 5, f.term
        assert str(f) == f"FixedEffect(term={f.term!r}, est={f.est:.4f}, se=—, z=—, p=—)"
    for name in missing:
        assert fixed.schema[name] == pl.Float64, name
        assert fixed[name].null_count() == fixed.height == 2, name


def test_unweighted_ebp_coefficients_are_gls_at_its_variance_components():
    fit = _fit("ebp", pl.Int64)
    sample, _ = _frames(pl.Series(range(1, N_AREAS + 1)))
    X = np.column_stack([np.ones(sample.height), sample["x"]])
    area = sample["area"].to_numpy()
    same_area = area[:, None] == area[None, :]
    V = fit.component("area").est * same_area + fit.component("residual").est * np.eye(len(X))
    cov = np.linalg.inv(X.T @ np.linalg.solve(V, X))
    est = cov @ X.T @ np.linalg.solve(V, sample["y"].to_numpy())
    se = np.sqrt(np.diag(cov))
    expected = {
        "est": est,
        "se": se,
        "t_score": est / se,
        "p_value": [math.erfc(z / math.sqrt(2)) for z in abs(est / se)],
        "lci": est - 1.96 * se,
        "uci": est + 1.96 * se,
    }
    fixed = fit.to_polars("fixed")
    for name, values in expected.items():
        np.testing.assert_allclose(fixed[name], values, rtol=1e-9, atol=1e-14, err_msg=name)
