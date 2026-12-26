import re

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel, UnitLevel, VarianceComponent


DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def milk():
    return pl.read_csv(DATA_DIR / "milk.csv").with_columns(variance=pl.col("SD") ** 2)


@pytest.fixture(scope="module")
def fh(milk):
    return AreaLevel(milk).fh(
        y="yi", x="MajorArea", area="SmallArea", variance="variance", tol=1e-10, max_iter=1000
    )


@pytest.fixture(scope="module")
def bhf():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    return UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        drop_nulls=True,
    )


def _reml_loglik(s2, y, X, D):
    V = s2 + D
    Vi = 1 / V
    A = (X.T * Vi) @ X
    r = y - X @ np.linalg.solve(A, (X.T * Vi) @ y)
    return -0.5 * (np.log(V).sum() + np.linalg.slogdet(A)[1] + (r * r * Vi).sum())


def test_fh_area_variance_and_its_standard_error(fh, milk):
    c = fh.component("area")
    assert (c.name, c.kind) == ("area", "variance")
    y, D = milk["yi"].to_numpy(), milk["variance"].to_numpy()
    X = np.column_stack([np.ones(milk.height), milk["MajorArea"].to_numpy()])
    # Inverse observed information of the REML likelihood in sigma_u^2, by central difference.
    h = 1e-4 * c.est
    curvature = (
        _reml_loglik(c.est + h, y, X, D)
        - 2 * _reml_loglik(c.est, y, X, D)
        + _reml_loglik(c.est - h, y, X, D)
    ) / h**2
    np.testing.assert_allclose(c.se, (-1 / curvature) ** 0.5, rtol=1e-3)


def test_fh_has_no_residual_component(fh):
    assert [c.name for c in fh.variance_components] == ["area"]
    assert fh.component("residual") is None


def test_bhf_has_area_and_residual_variances(bhf):
    # Values from R sae::eblupBHF on cornsoybean (as in test_unit_bhf).
    assert bhf.component("area").est == pytest.approx(63.3149, rel=1e-3)
    assert bhf.component("residual").est == pytest.approx(297.7128, rel=1e-3)
    assert all(c.se is None for c in bhf.variance_components)


def test_component_lookup_respects_keys(fh):
    assert fh.component("area", indicator="p_sev") is None
    assert fh.component("area", time=2020) is None


def test_components_export(fh, bhf):
    assert fh.to_polars("variance_components").columns == ["name", "kind", "est", "se"]
    df = bhf.to_polars("variance_components")
    assert df["name"].to_list() == ["area", "residual"]
    assert df["se"].null_count() == 2


def test_unused_keys_are_left_out_of_exports(fh):
    assert "time" not in fh.to_polars("predictions").columns
    assert "indicator" in fh.to_polars("predictions").columns  # always set, as before
    fixed = fh.to_polars("fixed").columns
    assert "indicator" not in fixed and "time" not in fixed
    assert all(p.time is None for p in fh.prediction)


def test_random_component_is_gone(fh):
    with pytest.raises(ValueError, match="'variance_components'"):
        fh.to_polars("random")


@pytest.mark.parametrize(
    "given, meant",
    [
        ("components", "variance_components"),
        ("prediction", "predictions"),
        ("neighbours", "neighbors"),
    ],
)
def test_a_wrong_table_name_suggests_the_closest(fh, given, meant):
    with pytest.raises(ValueError, match=rf"'{given}'\. Did you mean '{meant}'\?"):
        fh.to_polars(given)


@pytest.mark.parametrize("given", ["random", "xyz", "", None])
def test_a_name_close_to_no_table_lists_them_all(fh, given):
    with pytest.raises(ValueError, match="Invalid component") as err:
        fh.to_polars(given)
    assert "Did you mean" not in str(err.value)
    for name in (
        "fixed",
        "predictions",
        "variance_components",
        "diagnostics",
        "units",
        "tests",
        "findings",
        "benchmark",
        "neighbors",
    ):
        assert repr(name) in str(err.value)


def test_stats_are_model_level_only(fh):
    for gone in ("sigma_u", "sigma_e", "icc"):
        assert not hasattr(fh.stats, gone)


def _plain(res) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", str(res))


def test_print_lists_the_components(fh, bhf):
    assert "Variance components: area variance" in _plain(fh)
    assert "residual variance" in _plain(bhf)


@pytest.mark.parametrize(
    "se, shown",
    [
        (0.25, "VarianceComponent(name='area', kind=variance, est=1.5, se=0.25)"),
        (None, "VarianceComponent(name='area', kind=variance, est=1.5)"),
    ],
)
def test_component_str_shows_se_when_estimated(se, shown):
    assert str(VarianceComponent(name="area", kind="variance", est=1.5, se=se)) == shown


def test_component_is_public():
    c = VarianceComponent(name="area", kind="variance", est=1.0)
    assert c.se is None and c.indicator is None and c.time is None
