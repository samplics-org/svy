from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from scipy import stats

from svy.errors import UsageError
from svy_sae import AreaLevel, Benchmark, UnitLevel


matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

DATA_DIR = Path(__file__).parent / "data"
MODEL = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")
UNSAMPLED = ["Baden", "Bludenz"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def res(smp, pop):
    return AreaLevel(smp.filter(~pl.col("Domain").is_in(UNSAMPLED))).fh(pop_data=pop, **MODEL)


@pytest.fixture(scope="module")
def bhf():
    return UnitLevel(pl.read_csv(DATA_DIR / "cornsoybean.csv")).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv"),
        pop_size="PopnSegments",
        drop_nulls=True,
    )


@pytest.fixture(scope="module")
def table(res):
    return res.to_polars("diagnostics")


def _sampled(table):
    return table.filter(pl.col("in_sample"))


def _points(ax, i=0):
    line = ax.lines[i]
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


@pytest.mark.parametrize("level, column", [("area", "u_std"), ("residual", "resid_std")])
def test_qq_plots_sorted_values_against_normal_quantiles(res, table, level, column):
    ax = res.plots.qq(level)
    x, y = _points(ax)
    values = np.sort(_sampled(table)[column].to_numpy())
    n = len(values)
    np.testing.assert_allclose(y, values)
    np.testing.assert_allclose(x, stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n))
    assert "p = " in ax.get_title()


@pytest.mark.parametrize("against, column", [("fitted", "fitted"), ("cash", "x_cash")])
def test_residuals_against(res, table, against, column):
    x, y = _points(res.plots.residuals(against))
    s = _sampled(table)
    np.testing.assert_allclose(x, s[column].to_numpy())
    np.testing.assert_allclose(y, s["resid_std"].to_numpy())


def test_residuals_against_unknown_lists_the_options(res):
    with pytest.raises(UsageError, match="neither 'fitted' nor a covariate") as e:
        res.plots.residuals("age")
    assert e.value.expected == ["fitted", "cash", "self_empl"]


def test_shrinkage(res, table):
    ax = res.plots.shrinkage()
    x, y = _points(ax)
    s = _sampled(table)
    np.testing.assert_allclose(x, s["direct_var"].to_numpy())
    np.testing.assert_allclose(y, s["gamma"].to_numpy())
    assert ax.get_xscale() == "log"


def test_shrinkage_uses_the_model_scale_when_transformed(smp, pop):
    res = AreaLevel(smp).fh(
        pop_data=pop, transformation="log", mse="bootstrap", n_reps=10, **MODEL
    )
    ax = res.plots.shrinkage()
    np.testing.assert_allclose(
        _points(ax)[0], res.to_polars("diagnostics")["direct_var_t"].to_numpy()
    )
    assert "model scale" in ax.get_xlabel()


def test_model_vs_direct(res, table):
    x, y = _points(res.plots.model_vs_direct())
    s = _sampled(table)
    np.testing.assert_allclose(x, s["direct"].to_numpy())
    np.testing.assert_allclose(y, s["pred"].to_numpy())


def test_cv_orders_by_direct_cv_with_unsampled_last(res, table):
    ax = res.plots.cv()
    s = _sampled(table).sort("direct_cv")
    unsampled = table.filter(~pl.col("in_sample"))
    _, direct = _points(ax, 0)
    _, model = _points(ax, 1)
    np.testing.assert_allclose(direct, s["direct_cv"].to_numpy())
    np.testing.assert_allclose(model, np.concatenate([s["cv"], unsampled["cv"]]))
    assert len(model) == table.height


def test_cv_plots_are_absolute(smp, pop, res):
    losses = smp.filter(~pl.col("Domain").is_in(UNSAMPLED)).with_columns(-pl.col("Mean"))
    neg = AreaLevel(losses).fh(pop_data=pop, **MODEL)
    assert max(p.pred for p in neg.prediction) < 0
    for i in range(2):
        np.testing.assert_allclose(_points(neg.plots.cv(), i)[1], _points(res.plots.cv(), i)[1])
    ax = neg.plots.compare(res)
    np.testing.assert_allclose(_points(ax, 0)[1], _points(ax, 1)[1])
    assert _points(ax, 0)[1].min() > 0


def test_cooks(res, table):
    ax = res.plots.cooks()
    s = _sampled(table)
    heights = [seg[1, 1] for seg in ax.collections[0].get_segments()]
    np.testing.assert_allclose(heights, s["cooks_d"].to_numpy())
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [4 / s.height] * 2)
    assert "Eisenstadt (Stadt)" in [t.get_text() for t in ax.texts]


def test_cooks_threshold_is_the_callers(res):
    ax = res.plots.cooks(threshold=2.0)
    assert len(ax.texts) == 0


def test_benchmark(smp, pop):
    sizes = pop.select("Domain", "ratio_n")
    bm = Benchmark(method="ratio", targets=20000.0, sizes=sizes, area="Domain", size="ratio_n")
    res = AreaLevel(smp).fh(pop_data=pop, benchmark=bm, mse="bootstrap", n_reps=10, **MODEL)
    ax = res.plots.benchmark()
    heights = [p.get_height() for p in ax.patches]
    np.testing.assert_allclose(heights, res.to_polars("benchmark")["change"].to_numpy())


def test_benchmark_plot_needs_a_benchmark(res):
    with pytest.raises(UsageError, match="no benchmark to plot"):
        res.plots.benchmark()


def test_compare_joins_fits_on_their_common_areas(res, smp, pop):
    other = AreaLevel(smp).fh(
        pop_data=pop, transformation="log", mse="bootstrap", n_reps=10, **MODEL
    )
    ax = res.plots.compare(other, labels=["FH", "FH log"])
    assert len(ax.lines) == 2
    assert len(ax.lines[0].get_xdata()) == res.to_polars("diagnostics").height
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["FH", "FH log"]

    ax = res.plots.compare(other, what="pred")
    x, y = _points(ax)
    joined = res.to_polars("diagnostics").join(
        other.to_polars("diagnostics").select("area", pl.col("pred").alias("other")), on="area"
    )
    np.testing.assert_allclose(x, joined["pred"].to_numpy())
    np.testing.assert_allclose(y, joined["other"].to_numpy())


def test_compare_labels_must_match_the_fits(res):
    with pytest.raises(UsageError, match="2 fits but 1 labels"):
        res.plots.compare(res, labels=["only one"])


@pytest.mark.parametrize("call", [lambda p: p.qq("unit"), lambda p: p.compare(what="mse")])
def test_unknown_option_raises(res, call):
    with pytest.raises(UsageError, match="is not available"):
        call(res.plots)


def test_draws_on_the_given_axes(res):
    _, ax = plt.subplots()
    assert res.plots.qq(ax=ax) is ax


def test_fit_without_diagnostics_raises():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    unit = UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        drop_nulls=True,
    )
    with pytest.raises(UsageError, match="carries no diagnostics"):
        msgspec.structs.replace(unit, diagnostics=None).plots.qq()


def test_plots_are_not_part_of_the_results_data(res):
    assert "plots" not in res.to_dict()


@pytest.mark.parametrize(
    "fit, label", [("res", "Standardized residuals"), ("bhf", "Standardized unit residuals")]
)
def test_residual_plots_share_their_label(request, fit, label):
    plots = request.getfixturevalue(fit).plots
    assert plots.qq("residual").get_ylabel() == label
    assert plots.residuals().get_ylabel() == label


def test_unit_residual_plots_use_conditional_residuals(bhf):
    units = bhf.to_polars("units")
    x, y = _points(bhf.plots.residuals())
    np.testing.assert_allclose(x, units["fitted_conditional"].to_numpy())
    np.testing.assert_allclose(y, units["resid_std"].to_numpy())
