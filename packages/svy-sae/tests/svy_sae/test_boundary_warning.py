import warnings

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning
from svy_sae import SAR, AreaLevel, Indicator, LogTransform, PairsProx, UnitLevel


M, SIDE = 25, 5
ZERO = "area variance estimated at zero"
RHO = "spatial correlation estimated at its limit"
ROW, COL = np.divmod(np.arange(M), SIDE)


def _lattice():
    near = np.abs(ROW[:, None] - ROW) + np.abs(COL[:, None] - COL) == 1
    i, j = np.nonzero(near)
    pairs = pl.DataFrame({"from": i + 1, "to": j + 1})
    return SAR(PairsProx(neighbors=pairs, area="from", neighbor="to"))


def _areas(effects):
    """Direct estimates around 10 + x + effects, with almost no sampling error showing."""
    rng = np.random.default_rng(0)
    x, D = rng.normal(size=M), rng.uniform(0.5, 2.0, M)
    y = 10 + x + effects + 0.1 * np.sqrt(D) * rng.normal(size=M)
    return pl.DataFrame({"area": np.arange(1, M + 1), "y": y, "x": x, "D": D})


def _fh(effects, **kw):
    kw = dict(mse="bootstrap", n_reps=10, rng=1) | kw
    return AreaLevel(_areas(effects)).fh(y="y", x="x", area="area", variance="D", **kw)


def _units(sd_area):
    """Six units in each area; the errors average exactly 0 in each."""
    rng = np.random.default_rng(1)
    x, e = rng.normal(5, 1, (M, 6)), rng.normal(size=(M, 6))
    y = 20 + x + (e - e.mean(axis=1, keepdims=True)) + sd_area * rng.normal(size=(M, 1))
    smp = pl.DataFrame({"area": np.repeat(np.arange(M), 6), "x": x.ravel(), "y": y.ravel()})
    pop = pl.DataFrame({"area": np.repeat(np.arange(M), 20), "x": rng.normal(5, 1, 20 * M)})
    return smp, pop


def _eblup(sd_area, **kw):
    smp, pop = _units(sd_area)
    kw = dict(mse="bootstrap", n_reps=10, rng=1) | kw
    means = pop.group_by("area").mean()
    return UnitLevel(smp).eblup(y="y", x="x", area="area", pop_data=means, **kw)


def _ebp(sd_area, **kw):
    smp, pop = _units(sd_area)
    kw = dict(n_reps=5, n_mc=5, rng=1) | kw
    return UnitLevel(smp).ebp(
        y="y",
        x="x",
        area="area",
        pop_data=pop,
        transformation="none",
        indicators=Indicator.FGT(line=24.0),
        **kw,
    )


# Each model on data with no area effects, and with clear ones.
EFFECTS = 3 * np.random.default_rng(2).normal(size=M)
MODELS = {
    "fh": (lambda **kw: _fh(0, **kw), lambda **kw: _fh(EFFECTS, **kw)),
    "sar": (
        lambda **kw: _fh(0, random=_lattice(), **kw),
        lambda **kw: _fh(EFFECTS, random=_lattice(), **kw),
    ),
    "eblup": (lambda **kw: _eblup(0, **kw), lambda **kw: _eblup(2, **kw)),
    "ebp": (lambda **kw: _ebp(0, **kw), lambda **kw: _ebp(2, **kw)),
}


def _boundary_warnings(fit, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit(**kw)
    return [w.message for w in rec if "Bootstrap MSE unreliable" in str(w.message)]


@pytest.mark.parametrize("at_zero", [m[0] for m in MODELS.values()], ids=MODELS)
def test_bootstrap_with_no_area_variance_warns_at_the_caller(at_zero):
    with pytest.warns(ModelWarning, match=ZERO) as rec:
        res = at_zero()
    assert [w.filename for w in rec if ZERO in str(w.message)] == [__file__]
    area = res.component("area").est
    assert 0 <= area < 1e-3


@pytest.mark.parametrize("clear", [m[1] for m in MODELS.values()], ids=MODELS)
def test_bootstrap_with_area_effects_does_not_warn(clear):
    assert _boundary_warnings(clear) == []


@pytest.mark.parametrize(
    "model, no_bootstrap",
    [("fh", {"mse": "analytical"}), ("eblup", {"mse": "analytical"}), ("ebp", {"n_reps": 0})],
)
def test_no_warning_without_a_bootstrap(model, no_bootstrap):
    assert _boundary_warnings(MODELS[model][0], **no_bootstrap) == []


@pytest.mark.parametrize(
    "fit, points_to_analytical",
    [
        (MODELS["fh"][0], True),
        (MODELS["eblup"][0], True),
        (MODELS["sar"][0], True),
        (lambda: _fh(2.0 * (ROW + COL), random=_lattice()), True),
        # Unreliable at zero for the log; the last two have none.
        (lambda: _fh(0, transformation=LogTransform()), False),
        (lambda: _fh(0, random=_lattice(), transformation=LogTransform()), False),
        (MODELS["ebp"][0], False),
    ],
    ids=["fh", "eblup", "sar", "sar-rho", "log", "sar-log", "ebp"],
)
def test_the_hint_names_the_analytical_mse_only_where_it_helps(fit, points_to_analytical):
    (warning,) = _boundary_warnings(fit)
    assert ("mse='analytical'" in warning.hint) is points_to_analytical


def test_rho_at_its_limit_warns_at_the_caller():
    # A trend across the lattice, which rho -> 1 fits best.
    with pytest.warns(ModelWarning, match=RHO) as rec:
        res = _fh(2.0 * (ROW + COL), random=_lattice())
    assert [w.filename for w in rec if RHO in str(w.message)] == [__file__]
    assert res.component("rho_spatial").est > 0.99
    assert not any(ZERO in str(w.message) for w in rec)


def test_without_area_variance_rho_is_not_mentioned():
    (warning,) = _boundary_warnings(MODELS["sar"][0])
    assert ZERO in str(warning)
