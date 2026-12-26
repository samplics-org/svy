"""Case-insensitive normalisation, with aliases, for the string options in the public API.

- Plain lowercase strings, as in svy; enums stay internal.
- Unrecognised values raise with the accepted spellings listed.
"""

from __future__ import annotations


#: Estimation method for the variance components. Canonical form is upper case
#: because the kernels take it as a static jit argument in that form.
METHOD: dict[str, str] = {
    "reml": "REML",
    "ml": "ML",
    "maximum-likelihood": "ML",
    "maximum_likelihood": "ML",
    "restricted-maximum-likelihood": "REML",
    "restricted_maximum_likelihood": "REML",
}

#: Mean squared error estimator. "analytical" is Prasad-Rao for Fay-Herriot and the
#: closed form for the nested-error model.
MSE: dict[str, str] = {
    "analytical": "analytical",
    "prasad_rao": "analytical",
    "prasad-rao": "analytical",
    "prasadrao": "analytical",
    "bootstrap": "bootstrap",
    "boot": "bootstrap",
    "parametric-bootstrap": "bootstrap",
    "parametric_bootstrap": "bootstrap",
    "double_bootstrap": "double_bootstrap",
    "double-bootstrap": "double_bootstrap",
}


def is_bootstrap(mse: str) -> bool:
    return mse in ("bootstrap", "double_bootstrap")


#: Population parameter the direct estimates target. Values match svy's PopParam
#: lower-cased; "prop" is accepted because svy's own method is `estimation.prop`.
STATISTIC: dict[str, str] = {
    "mean": "mean",
    "total": "total",
    "sum": "total",
    "proportion": "proportion",
    "prop": "proportion",
    "ratio": "ratio",
}

#: Transformation applied before fitting, inverted per simulated unit afterwards.
TRANSFORMATION: dict[str, str] = {
    "boxcox": "boxcox",
    "box-cox": "boxcox",
    "box_cox": "boxcox",
    "log": "log",
    "logarithm": "log",
    "none": "none",
    "identity": "none",
}


#: EBP predictor: Molina-Rao EB keeps the observed sample; census EB simulates every
#: census unit (Corral, Molina and Nguyen 2021).
PREDICTOR: dict[str, str] = {
    "eb": "eb",
    "ceb": "ceb",
    "census_eb": "ceb",
    "censuseb": "ceb",
}


#: Generalized variance function model.
SMOOTHING: dict[str, str] = {
    "gamma": "gamma",
    "loglinear": "loglinear",
    "log-linear": "loglinear",
    "log_linear": "loglinear",
    "loglinear_ratio": "loglinear_ratio",
    "loglinear-ratio": "loglinear_ratio",
    "log_linear_ratio": "loglinear_ratio",
}


def normalize(value: str, table: dict[str, str], param: str) -> str:
    """Resolve `value` against `table`, ignoring case and surrounding space."""
    if not isinstance(value, str):
        value = str(value)
    key = value.strip().lower().replace(" ", "_")
    try:
        return table[key]
    except KeyError:
        canonical = sorted(set(table.values()))
        raise ValueError(
            f"{param}={value!r} is not recognised. Expected one of {canonical} (case-insensitive)."
        ) from None


#: Indicators for EBP. Keys are what a user types; values are the Indicator enum's values.
INDICATOR: dict[str, str] = {
    "mean": "Mean",
    "median": "Median",
    "headcount": "Poverty Headcount",
    "poverty_headcount": "Poverty Headcount",
    "poverty-headcount": "Poverty Headcount",
    "fgt0": "Poverty Headcount",
    "gap": "Poverty Gap",
    "poverty_gap": "Poverty Gap",
    "poverty-gap": "Poverty Gap",
    "fgt1": "Poverty Gap",
    "severity": "Poverty Severity",
    "poverty_severity": "Poverty Severity",
    "poverty-severity": "Poverty Severity",
    "fgt2": "Poverty Severity",
    "gini": "Gini Coefficient",
    "gini_coefficient": "Gini Coefficient",
    "qsr": "Quintile Share Ratio",
    "quintile_share_ratio": "Quintile Share Ratio",
}

#: Names of the FGT measures that have one, by alpha.
FGT_NAME: dict[float, str] = {
    0.0: "Poverty Headcount",
    1.0: "Poverty Gap",
    2.0: "Poverty Severity",
}

#: Their alpha, by the spellings of `INDICATOR`.
FGT_ALPHA: dict[str, float] = {
    key: alpha
    for key, name in INDICATOR.items()
    for alpha, fgt_name in FGT_NAME.items()
    if name == fgt_name
}
