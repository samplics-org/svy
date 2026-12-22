# src/svy/errors/_api.py
"""Guiding errors for names and arguments that do not exist in svy's API."""

from __future__ import annotations

import difflib

from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, ClassVar, Iterable

import polars as pl

from ._base import SvyError, SvyWarning
from ._codes import Code


_NAMESPACES = ("wrangling", "estimation", "categorical", "glm", "weighting", "sampling")
# Present on several objects; pointing to one namespace for them would mislead.
_NOT_INDEXED = frozenset({"to_polars", "keys", "contrast"})

_SAMPLE_AND_DESIGN = "svy.Sample(data, svy.Design(stratum=..., psu=..., wgt=...))"
_FILTER = (
    "wrangling.filter_records(...) to drop rows; for a subpopulation estimate pass where= instead"
)
_TO_POLARS = "result.to_polars()"
_READERS = frozenset({"read_csv", "read_parquet", "read_spss", "read_stata", "read_sas"})

# Names other software uses, or that are commonly guessed, mapped to svy's.
_ALIASES: dict[str, dict[str, str]] = {
    "svy": {
        "SvyUserWarning": "svy.SvyWarning, its name since 0.36.0",
        "MethodError": "the error of the part of svy you called, in svy.errors (EstimationError, "
        "WeightingError, DataError, ...), or the builtin it also is (ValueError, TypeError)",
        "DimensionError": "the error of the part of svy you called, in svy.errors (DataError, "
        "EstimationError, ...); a missing column is also a KeyError",
        "EstimateList": "svy.estimation.ResultList",
        "RandomState": "svy.typing.RNGLike",
        "seed_from_random_state": "svy.utils.seed_from_rng",
        "TTestOneGroup": "svy.categorical.TTest",
        "TTestTwoGroups": "svy.categorical.TTest",
        "Survey": _SAMPLE_AND_DESIGN,
        "SurveyDesign": _SAMPLE_AND_DESIGN,
        "survey_design": _SAMPLE_AND_DESIGN,
        "svydesign": _SAMPLE_AND_DESIGN,
        "design": "svy.Design(...)",
        "Cap": "svy.Threshold, the same class",
        "selection": "svy.sampling, the same module",
        "Selection": "svy.sampling.Sampling, the same class",
        "regression": "svy.glm, the same module",
        "TargetMean": "svy.size.TargetMean, the same class",
        "TargetProp": "svy.size.TargetProp, the same class",
        "TargetTwoMeans": "svy.size.TargetTwoMeans, the same class",
        "TargetTwoProps": "svy.size.TargetTwoProps, the same class",
        "sample": "svy.Sample(data, design)",
        "mean": "svy.Sample(data, design).estimation.mean(...)",
        "read_excel": "polars.read_excel(...), then svy.Sample(...)",
    },
    "svy.metadata": {
        "MetadataSource": "svy.enums.MetadataSource, the same enum",
        "Label": "sample.meta.set_var_labels(...) and sample.meta.set_value_labels(...)",
    },
    "svy.estimation": {
        "EstimateList": "svy.estimation.ResultList",
    },
    "svy.glm": {
        "GLMMarginsList": "svy.glm.ResultList",
    },
    "svy.typing": {
        "RandomState": "svy.typing.RNGLike, which takes what numpy.random.default_rng takes",
    },
    "svy.utils": {
        "RandomState": "svy.typing.RNGLike",
        "seed_from_random_state": "svy.utils.seed_from_rng",
    },
    "svy.categorical": {
        "TTestOneGroup": "svy.categorical.TTest",
        "TTestTwoGroups": "svy.categorical.TTest",
        "TTestByResult": "svy.categorical.TTest: by= domains are rows of its tests",
        "TtestEst": "svy.categorical.TTestEst",
        "RankTestTwoSample": "svy.categorical.RankTest",
        "RankTestKSample": "svy.categorical.RankTest",
        "RankTestByResult": "svy.categorical.RankTest: by= domains are rows of its tests",
    },
    "TTest": {
        "stats": "tests: a row per domain with diff, se, lci, uci, t, df and p_value",
        "diff": "tests: a row per domain with diff, se, lci, uci, t, df and p_value",
        "results": "tests and estimates: by= domains are their rows",
    },
    "RankTest": {
        "stats": "tests: a row per domain with the test that ran",
        "diff": "tests: a row per domain with the test that ran",
        "results": "tests: by= domains are its rows",
        "method_name": "score",
        "group_var": "group",
        "group_levels": "levels",
        "groups": "group and levels",
        "estimates": "tests: a rank test has no estimates",
    },
    "ResultList": {
        "reliability": "svy.viz.reliability(results)",
        "likert": "svy.viz.likert(results)",
        "contrast": "result[i].contrast(...): a list's members are estimated apart, "
        "with no covariance between them",
    },
    "svy.datasets": {
        "DatasetError": "svy.errors.DatasetError, the same class",
    },
    "svy.io": {
        "read_sav": "svy.io.read_spss",
        "write_sav": "svy.io.write_spss",
        "create_from_sav": "svy.io.read_spss, which returns the labelled Sample",
        "read_sav_with_labels": "svy.io.read_spss: the frame is .data, the labels .meta",
        "create_from_spss": "svy.io.read_spss, which returns the labelled Sample",
        "read_spss_with_labels": "svy.io.read_spss: the frame is .data, the labels .meta",
        "read_dta": "svy.io.read_stata",
        "write_dta": "svy.io.write_stata",
        "create_from_dta": "svy.io.read_stata, which returns the labelled Sample",
        "read_dta_with_labels": "svy.io.read_stata: the frame is .data, the labels .meta",
        "create_from_stata": "svy.io.read_stata, which returns the labelled Sample",
        "read_stata_with_labels": "svy.io.read_stata: the frame is .data, the labels .meta",
        "read_xpt": "svy.io.read_sas",
        "write_xpt": "svy.io.write_sas",
        "create_from_xpt": "svy.io.read_sas, which returns the labelled Sample",
        "read_xpt_with_labels": "svy.io.read_sas: the frame is .data, the labels .meta",
        "create_from_sas": "svy.io.read_sas, which returns the labelled Sample",
        "read_sas_with_labels": "svy.io.read_sas: the frame is .data, the labels .meta",
        "create_from_csv": "svy.io.read_csv, which returns the labelled Sample",
        "create_from_parquet": "svy.io.read_parquet, which returns the labelled Sample",
        "scan_csv": "polars.scan_csv, then svy.Sample(...)",
        "scan_parquet": "polars.scan_parquet, then svy.Sample(...)",
    },
    "svy.errors": {
        "SvyUserWarning": "svy.errors.SvyWarning, its name since 0.36.0",
        "WarnCode": "svy.errors.Code, which lists every error and warning code since 0.36.0",
        # Split by area in 0.36.0; the builtin kind (ValueError, ...) catches across areas.
        "MethodError": "the error of the part of svy you called (EstimationError, "
        "WeightingError, DataError, ...), or the builtin it also is (ValueError, TypeError)",
        "DimensionError": "the error of the part of svy you called (DataError, "
        "EstimationError, ...); a missing column is also a KeyError",
    },
    "GLMMargins": {
        "values": "at (the values each variable was set to) or contrast (effect labels)",
        "value": "at (the values each variable was set to) or contrast (effect labels)",
        "margin": "est",
        "conf_level": "1 - alpha",
        "to_dict": "to_polars()",
    },
    "GLMFit": {
        "fitted": "the fit itself: sample.glm.continuous(...), binary(...) or count(...) returns it",
        "cov_matrix": "covariance",
        "feature_names": "keys()",
        "to_dict": "to_polars(), or svy.serialize.to_dict(fit)",
        "summary": "print(fit) or fit.to_polars()",
        "params": "fit.to_polars()",
    },
    "GLMPred": {
        "yhat": "est",
        "conf_level": "1 - alpha",
        "to_dict": "to_polars(), or svy.serialize.to_dict(pred)",
    },
    "Design": {
        "specified_fields": "design.columns()",
        "fill_missing": "design.update(...)",
        "method": "design.variance",
        "show": "print(design)",
    },
    "Sample": {
        "regression": "sample.glm",
        "model": "sample.glm",
        "estimate": "sample.estimation",
        "tables": "sample.categorical",
        "weights": "sample.weighting",
        "selection": "sample.sampling",
        "head": "sample.show_data() or sample.data.head()",
        "filter": f"sample.{_FILTER}",
        "subset": f"sample.{_FILTER}",
        "set_data": "sample.update_data(data)",
        "use_weight": "sample.update_design(wgt=...)",
        "rep_wgts": "sample.design.rep_wgts",
        "n_reps": "sample.design.n_reps",
        "dtypes": "sample.data.schema",
        "n_columns": "sample.data.width",
        "internal_columns": "the columns svy wrote are named in sample.design.wgt_adjustment",
        # DataFrame methods with a svy counterpart that keeps the design.
        "with_columns": "sample.wrangling.mutate(...), which keeps the design",
        "select": "sample.wrangling.keep_columns(...), which keeps the design",
        "drop": "sample.wrangling.remove_columns(...), which keeps the design",
        "rename": "sample.wrangling.rename_columns(...), which keeps the design",
        "write_parquet": "svy.io.write_parquet(sample, path), which keeps the design and labels",
        "write_csv": "svy.io.write_csv(sample, path)",
    },
    "Estimation": {
        "proportion": "prop",
        "proportions": "prop",
        "percent": "prop",
        "average": "mean",
        "sum": "total",
        "quantiles": "quantile",
        "percentile": "quantile",
        "correlation": "corr",
        "covariance": "cov",
        "freq": "sample.categorical.tabulate",
        "crosstab": "sample.categorical.tabulate(row, col)",
        "regression": "sample.glm.continuous, binary or count",
        "contrast": "the result's contrast: sample.estimation.mean(...).contrast(...)",
    },
    "Categorical": {
        "crosstab": "tabulate(row, col)",
        "freq": "tabulate",
        "table": "tabulate",
        "chisq": "tabulate(row, col); its Rao-Scott tests are in .stats",
        "chi2": "tabulate(row, col); its Rao-Scott tests are in .stats",
        "t_test": "ttest",
        "wilcoxon": "ranktest",
        "kruskal": "ranktest",
    },
    "Weighting": {
        "calibration": "calibrate",
        "raking": "rake",
        "poststratification": "poststratify",
        "nonresponse": "adjust",
        "jackknife": "create_jk_wgts",
        "bootstrap": "create_bs_wgts",
        "brr": "create_brr_wgts",
    },
    "Wrangling": {
        "drop": "remove_columns",
        "select": "keep_columns",
        "filter": _FILTER,
        "subset": _FILTER,
        "query": _FILTER,
        "rename": "rename_columns",
        "with_columns": "mutate",
        "merge": "join",
        "cut": "categorize",
        "replace": "recode",
        "apply_labels": "sample.meta.set_var_labels(...) and sample.meta.set_value_labels(...)",
    },
    "Sampling": {
        "pps": "pps_sys (or pps_brewer, pps_rs, pps_wr)",
        "sample": "srs",
    },
    "GLM": {
        "summary": "print(fit) or fit.to_polars(), with fit = sample.glm.continuous(...)",
        "params": "fit.to_polars(), with fit = sample.glm.continuous(...)",
        "fitted": "the fit: sample.glm.continuous(...), binary(...) or count(...) returns it",
        "predict": "fit = sample.glm.continuous(...), then fit.predict(...)",
        "margins": "fit = sample.glm.continuous(...), then fit.margins(...)",
        "coefs": "fit = sample.glm.continuous(...), then fit.coefs",
        "stats": "fit = sample.glm.continuous(...), then fit.stats",
        "contrast": "fit = sample.glm.continuous(...), then fit.contrast(...)",
        "term_test": "fit = sample.glm.continuous(...), then fit.term_test(...)",
        "keys": "fit = sample.glm.continuous(...), then fit.keys()",
        "to_polars": "fit = sample.glm.continuous(...), then fit.to_polars()",
    },
}

_GLOBAL_PRINT = {
    "set_print_width": "svy.set_print_options(width=...)",
    "set_default_print_width": "svy.set_print_options(width=...)",
    "set_default_use_labels": "svy.set_print_options(use_labels=...)",
    "PRINT_WIDTH": "svy.set_print_options(width=...)",
    "DECIMALS": "svy.set_print_options(decimals=...)",
    "USE_LABELS": "svy.set_print_options(use_labels=...)",
    "show": "print(...)",
}
_STYLED = {
    "set_print_width": "style(print_width=...), or svy.set_print_options(width=...) for every object",
}
for _owner in (
    "Sample", "Design", "Estimate", "Table", "GLMFit", "GLMPred", "GLMMargins", "ResultList",
    "TTest", "RankTest",
):  # fmt: skip
    _names = _ALIASES.setdefault(_owner, {})
    for _name, _use in _GLOBAL_PRINT.items():
        _names.setdefault(_name, _use)
for _owner in ("Estimate", "Table", "GLMFit"):
    _ALIASES[_owner].update(_STYLED)
_ALIASES["Table"]["set_decimals"] = "style(decimals=...)"
for _owner in ("Estimate", "GLMFit", "TTest", "RankTest"):
    _ALIASES.setdefault(_owner, {})["where_clause"] = "where"
for _owner in ("Estimate", "Contrast"):
    _ALIASES.setdefault(_owner, {})["method"] = "variance"
_TABLE_AXES = {"rowvar": "row", "colvar": "col"}
_ALIASES.setdefault("CellEst", {}).update(_TABLE_AXES)
_ALIASES["Table"].update(
    _TABLE_AXES,
    rowvals="row_levels",
    colvals="col_levels",
    type="col, which is None for a one-way table",
)
_ALIASES["GLMFit"]["show"] = "print(fit), or print(fit.style(exponentiate=True)) for ratios"
# The parallel-lines assumption is an ordinal model's alone.
for _owner in ("GLMFit", "MultinomialFit"):
    _ALIASES.setdefault(_owner, {})["parallel_test"] = (
        "sample.glm.ordinal(...).parallel_test(): only an ordinal fit has parallel lines to test"
    )

# Owners that are results: their columns come from to_polars().
_RESULTS = frozenset(
    {
        "Estimate",
        "ResultList",
        "Table",
        "TTest",
        "RankTest",
        "Contrast",
    }
)


@cache
def _namespace_index() -> dict[str, tuple[str, ...]]:
    from svy.categorical.base import Categorical
    from svy.estimation.base import Estimation
    from svy.glm.base import GLM
    from svy.sampling.base import Sampling
    from svy.weighting.base import Weighting
    from svy.wrangling.base import Wrangling

    classes = dict(
        zip(_NAMESPACES, (Wrangling, Estimation, Categorical, GLM, Weighting, Sampling))
    )
    index: dict[str, list[str]] = {}
    for ns, cls in classes.items():
        for name in public_names(cls):
            if name not in _NOT_INDEXED and callable(getattr(cls, name, None)):
                index.setdefault(name, []).append(ns)
    return {k: tuple(v) for k, v in index.items()}


def public_names(obj: Any) -> list[str]:
    return [n for n in dir(obj) if not n.startswith("_")]


@dataclass(eq=False)
class UsageError(SvyError):
    """svy's API used in a way it does not take: an unknown or removed name or
    argument, data of the wrong kind. Says what to use instead."""

    _DEFAULT_CODE: ClassVar[str] = Code.USAGE_ERROR

    @classmethod
    def data_in_design(cls, *, got: Any) -> "UsageError":
        return cls.TypeError(
            title="Design does not take data",
            detail="A Design names the design columns; the data goes to Sample.",
            code=Code.DESIGN_GIVEN_DATA,
            where="svy.Design",
            got=type(got).__name__,
            hint=f"Use {_SAMPLE_AND_DESIGN}.",
        )

    @classmethod
    def unknown_arguments(
        cls, *, where: str, unknown: Iterable[str], known: Iterable[str]
    ) -> "UsageError":
        unknown, known = list(unknown), sorted(known)
        fixes = []
        for name in unknown:
            if name in ("data", "df"):
                fixes.append(f"{name}: the data goes to svy.Sample(data, design)")
            elif name == "nest":
                fixes.append("nest: PSU codes are always taken within stratum; drop it")
            elif name in _DESIGN_ARGS:
                fixes.append(f"{name}: use {_DESIGN_ARGS[name]}=")
            elif close := difflib.get_close_matches(name, known, n=1, cutoff=0.7):
                fixes.append(f"{name}: did you mean {close[0]}=?")
        return cls.TypeError(
            title="Unknown argument",
            detail=f"{where} got unexpected keyword argument(s): {', '.join(unknown)}"
            + ("; " + "; ".join(fixes) if fixes else "")
            + ".",
            code=Code.UNKNOWN_ARGUMENT,
            where=where,
            got=unknown,
            expected=known,
        )

    @classmethod
    def not_polars(cls, *, where: str, got: Any) -> "UsageError":
        from svy.core.sample import Sample

        if isinstance(got, Sample):
            hint = (
                "It is a Sample already: use it as it is, sample.set_design(...) for another "
                "design, or sample.data for its frame."
            )
        elif type(got).__module__.split(".")[0] == "pandas":
            hint = "Convert with polars.from_pandas(df), or read with svy.io.read_csv and the other svy readers."
        else:
            hint = "Read files with svy.io.read_csv, svy.io.read_parquet, svy.io.read_stata, ..."
        return cls.TypeError(
            title="Data must be a polars DataFrame",
            detail=f"{where} takes a polars DataFrame or LazyFrame.",
            code=Code.DATA_NOT_POLARS,
            where=where,
            got=f"{type(got).__module__}.{type(got).__name__}",
            hint=hint,
        )


@dataclass(eq=False)
class UnknownNameError(UsageError, AttributeError):
    """A name that does not exist; says what to use instead.

    Also an ``AttributeError``, so ``hasattr`` stays False.
    """

    _IS_KIND: ClassVar[bool] = True

    @classmethod
    def unknown(
        cls, *, owner: str, label: str, name: str, available: Iterable[str]
    ) -> "UnknownNameError":
        available = sorted(set(available))
        alias = _ALIASES.get(owner, {}).get(name)
        homes = [] if owner in _RESULTS else _namespace_index().get(name, ())
        close = difflib.get_close_matches(name, available, n=3, cutoff=0.7)
        did_you_mean = "Did you mean " + ", ".join(close) + "?" if close else ""
        if alias:
            detail = f"Use {alias}."
        elif owner in _RESULTS:
            detail = (
                f"Results are not DataFrames: {_TO_POLARS} returns every column "
                f"(est, se, lci, uci, df, n, ...) at full precision. {did_you_mean}"
            ).strip()
        elif homes:
            detail = "It is " + " or ".join(f"sample.{ns}.{name}" for ns in homes) + "."
        elif owner == "Sample" and hasattr(pl.DataFrame, name):
            detail = f"A Sample is not a DataFrame: use sample.data.{name}."
        else:
            detail = did_you_mean or f"{label} has no {name!r}."
        if owner == "svy":
            hint = "help(svy) shows where to start; data and design meet in svy.Sample."
        elif owner == "Sample":
            hint = "Analyses are in the namespaces: " + ", ".join(
                f"sample.{ns}" for ns in _NAMESPACES
            )
        else:
            hint = "Available: " + ", ".join(available) if len(available) <= 40 else None
        return cls(
            title=f"{label}.{name} does not exist",
            detail=detail,
            code=Code.UNKNOWN_NAME,
            where=label,
            got=name,
            hint=hint,
        )

    @classmethod
    def moved(cls, *, label: str, name: str, home: str, since: str) -> "UnknownNameError":
        return cls(
            title=f"{label}.{name} moved",
            detail=f"{label}.{name} moved to {home}.{name} in {since}.",
            code=Code.NAME_MOVED,
            where=label,
            got=name,
            expected=f"{home}.{name}",
            hint=f"Use {home}.{name}, or `from {home} import {name}`."
            + (" It returns a Sample: the frame is .data." if name in _READERS else ""),
        )

    @classmethod
    def renamed(cls, *, label: str, name: str, new: str, since: str) -> "UnknownNameError":
        return cls(
            title=f"{label}.{name} moved",
            detail=f"{label}.{name} moved to {new} in {since}.",
            code=Code.NAME_MOVED,
            where=label,
            got=name,
            expected=new,
            hint=f"Use {new}.",
        )


def guided_getattr(owner: str, label: str) -> Callable[[Any, str], Any]:
    """A ``__getattr__`` raising UnknownNameError for public names a class lacks."""

    def __getattr__(self: Any, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        raise UnknownNameError.unknown(
            owner=owner, label=label, name=name, available=public_names(type(self))
        )

    return __getattr__


_DESIGN_ARGS = {
    "strata": "stratum",
    "weights": "wgt",
    "weight": "wgt",
    "cluster": "psu",
    "clusters": "psu",
    "ids": "psu",
    "id": "psu",
    "fpc": "pop_size",
    "repweights": "rep_wgts",
    "rep_weights": "rep_wgts",
    "probs": "prob",
}


@dataclass(eq=False)
class UsageWarning(SvyWarning):
    pass


@dataclass(eq=False)
class ExperimentalWarning(SvyWarning):
    """A feature that may change in any release, without a deprecation period."""
