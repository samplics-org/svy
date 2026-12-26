import numpy as np
import polars as pl
import pytest

from svy_sae import AreaLevel, Poverty, UnitLevel, compare
from svy_sae.specs import ArcsinTransform


FH = dict(y="y", x="z", area="area", variance="v")


@pytest.fixture(scope="module")
def eblup():
    rng = np.random.default_rng(3)
    means = np.array([-3.0, -1.0, 0.0, 2.0, 3.0])
    sample = pl.DataFrame(
        {
            "area": np.repeat(np.arange(5), 4),
            "x": rng.normal(size=20),
            "y": np.repeat(means, 4) + np.tile([-1.0, 1.0], 10),
        }
    )
    pop = (
        sample.group_by("area", maintain_order=True)
        .agg(pl.col("x").mean())
        # Area 2 is fully sampled: its EB estimate is its sample mean, exactly 0.
        .with_columns(size=pl.Series([40, 40, 4, 40, 40]))
    )
    return UnitLevel(sample).eblup(
        y="y", x="x", area="area", pop_data=pop, pop_size="size", predictor="eb"
    )


@pytest.fixture(scope="module")
def ebp():
    rng = np.random.default_rng(3)
    area = np.repeat(np.arange(1, 9), 15)
    x = rng.normal(size=120)
    sample = pl.DataFrame({"area": area, "x": x, "y": x + (area - 4.5) + rng.normal(size=120)})
    pop = pl.DataFrame({"area": np.repeat(np.arange(1, 9), 30), "x": rng.normal(size=240)})
    return UnitLevel(sample).ebp(
        y="y",
        x="x",
        area="area",
        pop_data=pop,
        transformation="none",
        # Nobody is poor in the richest areas.
        indicators=["mean", Poverty(line=-3.0, measures="headcount")],
        n_mc=10,
        n_reps=10,
        rng=1,
        progress_bar=False,
    )


@pytest.fixture(scope="module")
def area_data():
    rng = np.random.default_rng(5)
    z = np.linspace(-2, 2, 12)
    y = z + rng.normal(scale=0.5, size=12)
    return pl.DataFrame({"area": np.arange(12), "z": z, "y": y, "v": np.full(12, 0.16)})


@pytest.fixture(scope="module")
def fh(area_data):
    return AreaLevel(area_data).fh(**FH)


@pytest.fixture(scope="module")
def fh_zeros():
    """Poverty rates whose naive back-transform is clipped at 0 in the poorest-fitting areas."""
    z = np.linspace(-1, 1, 14)
    rate = np.sin(np.clip(0.1 + 0.45 * z, 0.02, None)) ** 2
    data = pl.DataFrame({"area": np.arange(14), "z": z, "y": rate, "v": np.full(14, 4e-4)})
    return AreaLevel(data).fh(
        **FH,
        transformation=ArcsinTransform(backtransform="naive"),
        mse="bootstrap",
        n_reps=20,
        rng=1,
        progress_bar=False,
    )


def _check_cvs(predictions, signs):
    assert signs <= {np.sign(p.pred) for p in predictions}
    for p in predictions:
        if p.pred == 0:
            assert p.cv is None, p
        else:
            assert p.mse > 0 and p.cv == pytest.approx(p.mse**0.5 / p.pred, rel=1e-6), p


def test_eblup_cv_follows_the_sign_of_the_prediction(eblup):
    _check_cvs(eblup.prediction, {-1, 0, 1})


def test_ebp_cv_follows_the_sign_of_the_prediction(ebp):
    _check_cvs(ebp.prediction, {-1, 0, 1})
    zeros = [p for p in ebp.prediction if p.pred == 0]
    assert all(p.mse > 0 for p in zeros)


def test_fh_cv_follows_the_sign_of_the_prediction(fh, fh_zeros):
    _check_cvs(fh.prediction, {-1, 1})
    _check_cvs(fh_zeros.prediction, {0, 1})
    zeros = [p for p in fh_zeros.prediction if p.pred == 0]
    assert all(p.mse > 0 for p in zeros)


def test_a_prediction_of_zero_exports_and_prints_without_a_cv(ebp):
    zeros = ebp.to_polars("predictions").filter(pl.col("pred") == 0)
    assert zeros.schema["cv"] == pl.Float64
    assert zeros["cv"].null_count() == zeros.height > 0
    assert zeros["mse"].null_count() == 0
    assert str(next(p for p in ebp.prediction if p.pred == 0)).endswith("cv=—)")


@pytest.mark.parametrize("name", ["eblup", "ebp", "fh", "fh_zeros"])
def test_compare_summarises_the_defined_cvs_in_absolute_value(name, request):
    fit = request.getfixturevalue(name)
    table = compare(fit, cv_max=0.3)
    for row, indicator in zip(
        table.iter_rows(named=True), dict.fromkeys(p.indicator for p in fit.prediction)
    ):
        cvs = [
            p.mse**0.5 / abs(p.pred)
            for p in fit.prediction
            if p.indicator == indicator and p.pred != 0
        ]
        assert row["mean_cv"] == pytest.approx(np.mean(cvs), rel=1e-6)
        assert row["max_cv"] == pytest.approx(max(cvs), rel=1e-6)
        assert row["n_cv_above"] == sum(cv > 0.3 for cv in cvs)


def test_cv_findings_ignore_the_sign_of_the_outcome(area_data, fh):
    flipped = AreaLevel(area_data.with_columns(-pl.col("y"))).fh(**FH)
    cv_codes = ["SAE_HIGH_CV", "SAE_NO_CV_GAIN"]
    found, mirrored = (
        r.findings(cv_max=0.3).filter(pl.col("code").is_in(cv_codes)) for r in (fh, flipped)
    )
    assert found["code"].to_list() == cv_codes
    assert mirrored.equals(found)


def test_high_cv_counts_negative_estimates(fh):
    high = [p for p in fh.prediction if p.mse**0.5 > 0.3 * abs(p.pred)]
    assert any(p.pred < 0 for p in high)
    title = fh.findings(cv_max=0.3).filter(pl.col("code") == "SAE_HIGH_CV")["title"].item()
    assert title == f"{len(high)} of 12 areas with CV above 0.3"


@pytest.mark.filterwarnings("error:divide by zero:RuntimeWarning")
def test_a_prediction_of_zero_gives_no_division_warning(fh_zeros):
    assert any(p.pred == 0 for p in fh_zeros.refit().prediction)


def test_findings_skip_areas_predicted_at_zero(fh_zeros):
    defined = [p.mse**0.5 / p.pred for p in fh_zeros.prediction if p.pred != 0]
    title = fh_zeros.findings(cv_max=0.3).filter(pl.col("code") == "SAE_HIGH_CV")["title"].item()
    assert title == f"{sum(cv > 0.3 for cv in defined)} of 14 areas with CV above 0.3"
