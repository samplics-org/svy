"""continuous(), binary() and count() are fit() for their families; fit() is deprecated."""

import warnings

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.enumerations import DistFamily
from svy.errors import Code, ModelError
from svy.serialize import to_json


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    rng = np.random.default_rng(20261210)
    n = 240
    x = rng.normal(size=n)
    return pl.DataFrame(
        {
            "stratum": np.repeat([1, 2, 3, 4], 60),
            "psu": np.repeat(np.arange(24), 10),
            "wgt": rng.uniform(1, 5, n),
            "x": x,
            "g": rng.choice(["a", "b"], n),
            "d": rng.choice(["in", "out"], n),
            "y": 1.0 + 2.0 * x + rng.normal(size=n),
            "pos": np.exp(0.5 + 0.3 * x + rng.normal(0, 0.3, n)),
            "b": rng.binomial(1, 1 / (1 + np.exp(-(0.3 + 0.8 * x)))),
            "c": rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.3 * x))),
        }
    )


@pytest.fixture(scope="module")
def sample(data) -> svy.Sample:
    return svy.Sample(data, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))


@pytest.fixture(scope="module")
def jk_sample(sample) -> svy.Sample:
    return sample.weighting.create_jk_wgts()


def _fit(sample, *args, **kw):
    with pytest.warns(DeprecationWarning):
        return sample.glm.fit(*args, **kw)


def _no_warning(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


# (method, method kwargs, fit kwargs)
SAME_AS_FIT = [
    ("continuous", {}, {}),
    ("continuous", {"link": "log"}, {"family": "gaussian", "link": "log"}),
    ("continuous", {"family": "gamma", "link": "log"}, {"family": "gamma", "link": "log"}),
    ("continuous", {"family": "inverse_gaussian", "link": "log"}, {"family": "inverse_gaussian", "link": "log"}),
    ("binary", {}, {"family": "binomial"}),
    ("binary", {"link": "probit"}, {"family": "binomial", "link": "probit"}),
    ("binary", {"link": "cloglog"}, {"family": "binomial", "link": "cloglog"}),
    ("count", {}, {"family": "poisson"}),
    ("count", {"link": "sqrt"}, {"family": "poisson", "link": "sqrt"}),
    ("count", {"family": "negative_binomial", "theta": 2.0}, {"family": "negative_binomial", "theta": 2.0}),
]  # fmt: skip
Y = {"continuous": "y", "binary": "b", "count": "c"}


def _y(method: str, kw: dict) -> str:
    return "pos" if kw.get("family") in ("gamma", "inverse_gaussian") else Y[method]


class TestSameAsFit:
    @pytest.mark.parametrize("method, kw, fit_kw", SAME_AS_FIT)
    @pytest.mark.parametrize("domain", [False, True], ids=["full", "where"])
    def test_taylor(self, sample, method, kw, fit_kw, domain):
        where = {"where": svy.col("d") == "in"} if domain else {}
        y = _y(method, kw)
        new = _no_warning(
            lambda: getattr(sample.glm, method)(y, x=["x", svy.Cat("g")], **kw, **where)
        )
        old = _fit(sample, y, x=["x", svy.Cat("g")], **fit_kw, **where)
        assert to_json(new) == to_json(old)
        assert [(c.est, c.se, c.lci, c.uci) for c in new.coefs] == [
            (c.est, c.se, c.lci, c.uci) for c in old.coefs
        ]

    @pytest.mark.parametrize("method, kw, fit_kw", SAME_AS_FIT)
    def test_replication(self, jk_sample, method, kw, fit_kw):
        y = _y(method, kw)
        new = getattr(jk_sample.glm, method)(y, x=["x"], method="replication", **kw)
        old = _fit(jk_sample, y, x=["x"], method="replication", **fit_kw)
        assert new.variance == old.variance
        assert to_json(new) == to_json(old)

    def test_negative_binomial_with_estimated_theta(self, sample):
        new = sample.glm.count("c", x=["x"], family="negative_binomial")
        old = _fit(sample, "c", x=["x"], family="negative_binomial")
        assert new.stats.theta == old.stats.theta and new.stats.theta_se == old.stats.theta_se
        assert to_json(new) == to_json(old)

    def test_shared_options_pass_through(self, sample, data):
        df = data.with_columns(expo=pl.lit(1.5).log())
        s = svy.Sample(df, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        kw = {"x": ["x"], "intercept": False, "offset": "expo", "tol": 1e-12, "max_iter": 50}
        new = s.glm.count("c", alpha=0.1, **kw)
        old = _fit(s, "c", family="poisson", alpha=0.1, **kw)
        assert new.alpha == 0.1 and new.keys() == ["x"]
        assert to_json(new) == to_json(old)

    def test_findings_are_kept_on_the_result(self, data):
        sample = svy.Sample(data, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        with pytest.warns(svy.SvyWarning, match="GLM_NOT_CONVERGED"):
            fit = sample.glm.binary("b", x=["x"], max_iter=1)
        assert [f.code for f in fit.findings] == [Code.GLM_NOT_CONVERGED]


class TestFamilySpelling:
    @pytest.mark.parametrize(
        "method, given, stored",
        [
            ("continuous", "Gamma", "gamma"),
            ("continuous", DistFamily.INVERSE_GAUSSIAN, "inverse_gaussian"),
            ("continuous", " gaussian ", "gaussian"),
            ("count", DistFamily.NEGATIVE_BINOMIAL, "negative_binomial"),
            ("count", "Poisson", "poisson"),
        ],
    )
    def test_stored_as_fit_stores_it(self, sample, method, given, stored):
        y = "pos" if method == "continuous" else "c"
        assert getattr(sample.glm, method)(y, family=given).family == stored

    def test_binary_stores_binomial(self, sample):
        fit = sample.glm.binary("b", x=["x"])
        assert (fit.family, fit.link) == ("binomial", "logit")


class TestWrongFamily:
    @pytest.mark.parametrize(
        "method, family, detail, hint",
        [
            ("continuous", "binomial", "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not 'binomial'.", "Use sample.glm.binary()."),
            ("continuous", "poisson", "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not 'poisson'.", "Use sample.glm.count(family='poisson')."),
            ("continuous", "nb", "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not 'nb'.", "Use sample.glm.count(family='negative_binomial')."),
            ("continuous", "inversegaussian", "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not 'inversegaussian'.", "Spell it family='inverse_gaussian'."),
            ("continuous", "logistic", "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not 'logistic'.", None),
            ("continuous", DistFamily.BINOMIAL, "continuous() fits family 'gaussian', 'gamma' or 'inverse_gaussian', not <DistFamily.BINOMIAL: 'Binomial'>.", "Use sample.glm.binary()."),
            ("count", "gaussian", "count() fits family 'poisson' or 'negative_binomial', not 'gaussian'.", "Use sample.glm.continuous(family='gaussian')."),
            ("count", "gamma", "count() fits family 'poisson' or 'negative_binomial', not 'gamma'.", "Use sample.glm.continuous(family='gamma')."),
            ("count", "binomial", "count() fits family 'poisson' or 'negative_binomial', not 'binomial'.", "Use sample.glm.binary()."),
            ("count", "nb", "count() fits family 'poisson' or 'negative_binomial', not 'nb'.", "Spell it family='negative_binomial'."),
            ("count", "", "count() fits family 'poisson' or 'negative_binomial', not ''.", None),
        ],
    )  # fmt: skip
    def test_refused_naming_the_method_that_fits_it(self, sample, method, family, detail, hint):
        with pytest.raises(ModelError) as exc:
            getattr(sample.glm, method)("y", x=["x"], family=family)
        e = exc.value
        assert isinstance(e, ValueError)
        assert e.code == Code.INVALID_CHOICE
        assert (e.where, e.param, e.got) == (f"GLM.{method}", "family", family)
        assert e.detail == detail
        assert e.hint == hint

    @pytest.mark.parametrize("method", ["continuous", "count"])
    @pytest.mark.parametrize("family", [3, None, ["poisson"]])
    def test_not_a_string(self, sample, method, family):
        with pytest.raises(ModelError) as exc:
            getattr(sample.glm, method)("y", x=["x"], family=family)
        assert isinstance(exc.value, TypeError)
        assert exc.value.code == Code.INVALID_TYPE
        assert (exc.value.where, exc.value.param) == (f"GLM.{method}", "family")

    @pytest.mark.parametrize(
        "method, kw",
        [
            ("binary", {"family": "binomial"}),
            ("continuous", {"theta": 2.0}),
            ("binary", {"theta": 2.0}),
        ],
    )
    def test_options_of_other_methods_cannot_be_written(self, sample, method, kw):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{next(iter(kw))}'"):
            getattr(sample.glm, method)("y", x=["x"], **kw)


class TestWrongLink:
    # R's okLinks per family: gaussian, binomial, poisson, Gamma, inverse.gaussian, MASS's NB.
    @pytest.mark.parametrize(
        "method, kw, family, link, admitted",
        [
            ("continuous", {}, "gaussian", "logit", ["identity", "inverse", "log"]),
            ("continuous", {"family": "gamma"}, "gamma", "sqrt", ["identity", "inverse", "log"]),
            ("continuous", {"family": "inverse_gaussian"}, "inversegaussian", "probit", ["identity", "inverse", "inverse_squared", "log"]),
            ("binary", {}, "binomial", "sqrt", ["cauchit", "cloglog", "identity", "log", "logit", "probit"]),
            ("binary", {}, "binomial", "inverse_squared", ["cauchit", "cloglog", "identity", "log", "logit", "probit"]),
            ("count", {}, "poisson", "cloglog", ["identity", "log", "sqrt"]),
            ("count", {"family": "negative_binomial"}, "negativebinomial", "inverse", ["identity", "log", "sqrt"]),
        ],
    )  # fmt: skip
    def test_link_not_admitted(self, sample, method, kw, family, link, admitted):
        with pytest.raises(ModelError) as exc:
            getattr(sample.glm, method)(_y(method, kw), x=["x"], link=link, **kw)
        e = exc.value
        assert isinstance(e, ValueError)
        assert e.code == Code.LINK_NOT_ADMITTED
        assert (e.param, e.got, e.expected) == ("link", link, admitted)
        assert e.detail == f"family {family!r} does not admit link {link!r}."

    @pytest.mark.parametrize("method", ["continuous", "binary", "count"])
    def test_unknown_link(self, sample, method):
        with pytest.raises(ModelError) as exc:
            getattr(sample.glm, method)(Y[method], x=["x"], link="logistic")
        assert exc.value.code == Code.INVALID_CHOICE
        assert exc.value.detail.startswith("Unknown link 'logistic'.")

    @pytest.mark.parametrize(
        "method, kw, link",
        [
            ("continuous", {}, "identity"),
            ("continuous", {"family": "gamma"}, "inverse"),
            ("continuous", {"family": "inverse_gaussian"}, "inverse_squared"),
            ("binary", {}, "logit"),
            ("count", {}, "log"),
            ("count", {"family": "negative_binomial"}, "log"),
        ],
    )
    def test_none_is_the_canonical_link(self, sample, method, kw, link):
        fit = getattr(sample.glm, method)(_y(method, kw), **kw)
        assert fit.link == link


class TestResponse:
    @pytest.mark.parametrize("values", [[0, 1, 2], [0.0, 0.5, 1.0], [-1, 0, 1]])
    def test_binary_needs_zero_one(self, data, values):
        df = data.with_columns(b=pl.Series(np.resize(values, data.height)))
        s = svy.Sample(df, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        with pytest.raises(ModelError) as exc:
            s.glm.binary("b", x=["x"])
        assert exc.value.code == Code.DOMAIN_VIOLATION
        assert exc.value.detail == (
            "The target data violates the requirements for family 'binomial': Non-binary target."
        )

    @pytest.mark.parametrize("family", ["poisson", "negative_binomial"])
    def test_count_refuses_negative_values(self, data, family):
        df = data.with_columns(c=pl.col("c") - 1)
        s = svy.Sample(df, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        with pytest.raises(ModelError) as exc:
            s.glm.count("c", x=["x"], family=family)
        assert exc.value.code == Code.DOMAIN_VIOLATION
        assert exc.value.detail.endswith(": Negative values.")

    def test_count_takes_non_integer_values_as_fit_does(self, sample):
        new = sample.glm.count("pos", x=["x"])
        old = _fit(sample, "pos", x=["x"], family="poisson")
        assert to_json(new) == to_json(old)

    @pytest.mark.parametrize("family", ["gamma", "inverse_gaussian"])
    def test_continuous_positive_families_refuse_zero(self, data, family):
        df = data.with_columns(pos=pl.when(pl.col("x") > 0).then(pl.col("pos")).otherwise(0.0))
        s = svy.Sample(df, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        with pytest.raises(ModelError) as exc:
            s.glm.continuous("pos", x=["x"], family=family)
        assert exc.value.code == Code.DOMAIN_VIOLATION
        assert exc.value.detail.endswith(": Non-positive values.")


# (method, its y, fit's family)
CALLED = [("continuous", "y", "gaussian"), ("binary", "b", "binomial"), ("count", "c", "poisson")]


def _call(sample, called: str, y: str, family: str, **kw):
    if called != "fit":
        return getattr(sample.glm, called)(y, **kw)
    with pytest.warns(DeprecationWarning):
        return sample.glm.fit(y, family=family, **kw)


class TestErrorsNameTheMethodCalled:
    @pytest.mark.parametrize("via_fit", [False, True], ids=["method", "fit"])
    @pytest.mark.parametrize("method, y, family", CALLED)
    @pytest.mark.parametrize(
        "kw, code",
        [
            ({"x": ["x"], "alpha": 0}, Code.INVALID_RANGE),
            ({"x": ["x"], "max_iter": 0}, Code.INVALID_RANGE),
            ({"x": ["x"], "tol": "small"}, Code.INVALID_TYPE),
            ({"x": ["x"], "link": "logistic"}, Code.INVALID_CHOICE),
            ({"x": ["x"], "link": "inverse_squared"}, Code.LINK_NOT_ADMITTED),
            ({"x": ["x"], "offset": "nope"}, Code.MISSING_COLUMNS),
            ({"x": [3]}, Code.INVALID_TYPE),
            ({"x": ["x", svy.Cat("g", ref="z")]}, None),
            ({"x": ["x"], "method": "replication"}, None),
        ],
        ids=["alpha", "max_iter", "tol", "link", "pairing", "offset", "x", "ref", "replication"],
    )
    def test_errors(self, sample, method, y, family, kw, code, via_fit):
        called = "fit" if via_fit else method
        with pytest.raises(svy.SvyError) as exc:
            _call(sample, called, y, family, **kw)
        assert exc.value.where == f"GLM.{called}"
        if code is not None:
            assert exc.value.code == code

    @pytest.mark.parametrize("via_fit", [False, True], ids=["method", "fit"])
    @pytest.mark.parametrize(
        "method, y, family, kw",
        [
            ("continuous", "y", "gamma", {"family": "gamma"}),
            ("binary", "y", "binomial", {}),
            ("count", "y", "poisson", {}),
        ],
    )
    def test_response_check(self, sample, method, y, family, kw, via_fit):
        called = "fit" if via_fit else method
        with pytest.raises(ModelError) as exc:
            if via_fit:
                _call(sample, "fit", y, family, x=["x"])
            else:
                getattr(sample.glm, method)(y, x=["x"], **kw)
        assert exc.value.code == Code.DOMAIN_VIOLATION
        assert exc.value.where == f"GLM.{called}"

    @pytest.mark.parametrize("via_fit", [False, True], ids=["method", "fit"])
    @pytest.mark.parametrize("method, y, family", CALLED[1:])
    def test_findings(self, data, method, y, family, via_fit):
        called = "fit" if via_fit else method
        # A fresh sample: one sample raises a repeated finding only once.
        sample = svy.Sample(data, svy.Design(stratum="stratum", psu="psu", wgt="wgt"))
        with pytest.warns(svy.SvyWarning, match="GLM_NOT_CONVERGED"):
            fit = _call(sample, called, y, family, x=["x"], max_iter=1)
        assert [(f.code, f.where) for f in fit.findings] == [
            (Code.GLM_NOT_CONVERGED, f"GLM.{called}")
        ]


class TestTheta:
    def test_ignored_by_poisson_as_in_fit(self, sample):
        with_theta = sample.glm.count("c", x=["x"], theta=2.0)
        assert to_json(with_theta) == to_json(sample.glm.count("c", x=["x"]))
        assert to_json(with_theta) == to_json(
            _fit(sample, "c", x=["x"], family="poisson", theta=2.0)
        )

    def test_given_theta_is_known(self, sample):
        fit = sample.glm.count("c", x=["x"], family="negative_binomial", theta=2.0)
        assert fit.stats.theta == 2.0 and fit.stats.theta_se is None

    def test_replication_needs_theta_as_in_fit(self, jk_sample):
        with pytest.raises(ModelError) as exc:
            jk_sample.glm.count("c", x=["x"], family="negative_binomial", method="replication")
        assert exc.value.code == Code.NB_REPLICATE_THETA


class TestFitDeprecated:
    @pytest.mark.parametrize(
        "family, y, use",
        [
            ("gaussian", "y", "sample.glm.continuous(family='gaussian')"),
            ("gamma", "pos", "sample.glm.continuous(family='gamma')"),
            ("inverse_gaussian", "pos", "sample.glm.continuous(family='inverse_gaussian')"),
            ("binomial", "b", "sample.glm.binary()"),
            ("poisson", "c", "sample.glm.count(family='poisson')"),
            ("negative_binomial", "c", "sample.glm.count(family='negative_binomial')"),
            (DistFamily.GAMMA, "pos", "sample.glm.continuous(family='gamma')"),
            ("Binomial", "b", "sample.glm.binary()"),
        ],
    )
    def test_warning_names_the_method_for_the_family(self, sample, family, y, use):
        with pytest.warns(DeprecationWarning) as rec:
            sample.glm.fit(y, family=family)
        (w,) = [r for r in rec if r.category is DeprecationWarning]
        assert str(w.message) == (
            "sample.glm.fit() is deprecated since svy 2026.1 and will be removed in 2027.0. "
            f"Use {use} instead."
        )
        assert w.filename == __file__

    def test_default_family_names_continuous(self, sample):
        with pytest.warns(
            DeprecationWarning,
            match=r"Use sample\.glm\.continuous\(family='gaussian'\) instead\.$",
        ):
            sample.glm.fit("y", x=["x"])

    def test_unknown_family_raises_without_warning(self, sample):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            with pytest.raises(ModelError, match="Unknown family 'logistic'"):
                sample.glm.fit("y", x=["x"], family="logistic")
        assert not [r for r in rec if r.category is DeprecationWarning]

    def test_docstring_says_deprecated(self):
        assert svy.glm.GLM.fit.__doc__.lstrip().startswith(".. deprecated:: 2026.1")

    @pytest.mark.parametrize("method", ["continuous", "binary", "count"])
    def test_new_methods_do_not_warn(self, sample, method):
        _no_warning(lambda: getattr(sample.glm, method)(Y[method], x=["x"]))
