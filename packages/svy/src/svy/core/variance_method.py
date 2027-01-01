# src/svy/core/variance_method.py
"""The variance method an analysis uses: Taylor linearization or replication.

One rule for estimation, categorical analysis and regression: replication is
never selected implicitly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from svy.core.missing_codes import refuse_missing_codes
from svy.errors import Code, DataError, DesignError, DesignWarning, UsageError
from svy.utils.checks import any_missing


if TYPE_CHECKING:
    from svy.core.repwgts import RepWgts
    from svy.core.sample import Sample


def normalize_variance_method(method: str) -> Literal["taylor", "replication"]:
    """
    Normalize user-facing method string to canonical form.

    Accepts case-insensitive variants:
      - Taylor: "taylor", "Taylor", "TAYLOR", "linearization", "lin"
      - Replication: "replication", "replicate", "rep",
        "bootstrap", "brr", "jackknife", "jk", "sdr"
    """
    if not isinstance(method, str):
        raise UsageError.invalid_type(
            where=None,
            param="method",
            got=method,
            expected="'taylor' or 'replication'",
            hint="Use method='taylor' or method='replication'.",
        )
    m = method.strip().lower()
    if m in ("taylor", "linearization", "lin"):
        return "taylor"
    if m in ("replication", "replicate", "rep", "bootstrap", "brr", "jackknife", "jk", "sdr"):
        return "replication"
    raise UsageError.ValueError(
        title="Unknown estimation method",
        detail=f"Unknown estimation method {method!r}.",
        code=Code.INVALID_CHOICE,
        param="method",
        expected=["taylor", "replication"],
        got=method,
        hint="Use 'taylor' or 'replication'.",
    )


def require_complete_replicates(sample: Sample, *, where: str, otherwise: str) -> None:
    """Refuse missing or infinite replicate weights.

    ``otherwise`` ends the hint: how to do without replicate weights.
    """
    # Once per version of the data: the scan costs about as much as a mean.
    version = sample._data_version
    if getattr(sample, "_replicates_checked_at", None) == version:
        return
    data, wgt = sample._data, sample._design.wgt
    if wgt is not None and any_missing(data, [wgt], infinite=True):
        return  # The replicates are missing with it: the design check names the cause.
    cols = [c for c in sample.rep_columns if c in data.columns]
    bad = [c for c in cols if any_missing(data, [c], infinite=True)]
    if bad:
        more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
        raise DataError.ValueError(
            title="Missing values",
            detail=f"{len(bad)} of {len(cols)} replicate weights hold missing or infinite "
            f"values: {', '.join(bad[:5])}{more}.",
            code=Code.MISSING_VALUES,
            where=where,
            param="rep_wgts",
            got=bad,
            hint="Fill them in the data before creating the Sample, with 0 where a blank "
            f"means that the row is not in that replicate. {otherwise}",
        )
    sample._replicates_checked_at = version


def resolve_variance_method(sample: Sample, method: str, *, where: str) -> RepWgts | None:
    """Resolve to the replicate-weight variant, or None for Taylor.

    Replication is never selected implicitly: the estimator must not depend
    on which design columns happen to be declared (JKn needs stratum and psu
    to derive its coefficients, so inferring the method from them would turn
    it off exactly when it becomes usable).
    """
    normalized = normalize_variance_method(method)
    design = sample._design
    refuse_missing_codes(sample, where=where, replicates=normalized == "replication")

    if normalized == "replication":
        if design.rep_wgts is None:
            raise DesignError.ValueError(
                title="No replicate weights",
                detail="Replication requires rep_wgts in the design.",
                code=Code.REP_WGTS_MISSING,
                where=where,
                param="method",
                hint="Create replicate weights with sample.weighting.create_*_wgts, "
                "or use method='taylor'.",
            )
        require_complete_replicates(
            sample, where=where, otherwise="method='taylor' does not use replicate weights."
        )
        return design.rep_wgts

    # Linearization needs design structure. Without stratum or psu every
    # row is its own PSU in a single stratum, so the variance is SRS-like
    # and df is n-1 rather than n_reps-1 -- on a 200-row file with 8
    # replicates, df=199 against a true 7. Replicate weights sitting on the
    # design is strong evidence that is not the intended estimator, but
    # choosing one is the caller's to make, so this warns and proceeds
    # rather than switching.
    if design.rep_wgts is not None and design.stratum is None and design.variance_psu is None:
        sample.warn(
            DesignWarning(
                code=Code.TAYLOR_WITHOUT_DESIGN,
                title="Taylor variance on a design with no stratum or psu",
                detail=(
                    "The design carries replicate weights "
                    f"({design.rep_wgts.method}, n_reps={design.rep_wgts.n_reps}) but no "
                    "stratum or psu, so linearization has no clustering or "
                    "stratification to work from and the variance is SRS-like."
                ),
                where=where,
                param="method",
                hint=(
                    "Pass method='replication' to use the replicate weights, or "
                    "declare stratum/psu if the frame carries them. Pass "
                    "method='taylor' explicitly to keep this variance."
                ),
            )
        )
    return None
