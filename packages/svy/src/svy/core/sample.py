# src/svy/core/sample.py
from __future__ import annotations

import copy
import itertools
import logging
import os
import warnings

from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Self, Sequence, cast

import msgspec
import numpy as np
import polars as pl

from svy.core import design_parts as _dp
from svy.core._check import kish_deff
from svy.core.constants import BOOKKEEPING_COLUMNS, SVY_OWN_PREFIX, SVY_ROW_INDEX, key_col
from svy.core.describe import DescribeResult
from svy.core.describe_runtime import run_describe
from svy.core.design import Design, PopSize, RepWeights
from svy.core.enumerations import MeasurementType
from svy.core.expr import to_polars_expr
from svy.core.panel import (
    case_id_cols,
    design_varies_within_case,
    duplicate_case_ids,
    wave_overlap,
)
from svy.core.repwgts import JackknifeWgts, RepWgts, unit_columns
from svy.core.types import (
    _MISSING,
    DF,
    Category,
    ColumnsArg,
    DomainScalarMap,
    Number,
    OrderByArg,
    WhereArg,
    _MissingType,
)
from svy.errors import Code, DataError, DesignError, DesignWarning, SvyError
from svy.errors._findings import (
    Severity,
    SvyWarning,
    WarningStore,
    collect_finding,
    findings_to,
)
from svy.metadata import MetadataStore
from svy.utils.helpers import _colspec_to_list, _normalize_columns_arg
from svy.utils.random_state import advance_generator, seed_from_random_state
from svy.utils.trace import log_step


if TYPE_CHECKING:
    from svy.categorical import Categorical
    from svy.core.check import SampleCheck
    from svy.estimation import Estimation
    from svy.glm import GLM
    from svy.metadata import LabellingCatalog
    from svy.sampling import Sampling
    from svy.weighting import Weighting
    from svy.wrangling import Wrangling

log = logging.getLogger(__name__)

# Width at which sample.to_code() puts one design argument per line.
_CODE_WIDTH = 88

# The state a call run on a fork may change; `_data` and `_design` go last so the
# adopting sample gets a fresh data version.
_ADOPTED_STATE = (
    "_metadata",
    "_schema",
    "_singletons",
    "_singleton_result",
    "_internal_design",
    "_warnings",
    "_fpc",
    "_print_width",
    "_design_history",
    "_design",
    "_data",
)

INTEGER_DTYPES = {pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64}
FLOAT_DTYPES = {pl.Float32, pl.Float64}

# Globally monotonic data-version counter. Every Sample (and every fork or
# in-place mutation of one) draws a fresh value, so a version stamp is unique
# across ALL Sample instances for the process lifetime. Caches that key on the
# data version (estimation design caches, prepared-fields cache, and the
# Phase-C design code columns) can therefore never serve a stale cross-object
# hit — a mismatch always means "rebuild". This replaces the previous
# ``id(df)``-based cache keys, which CPython id-reuse could alias after an
# in-place mutation freed and reallocated the underlying frame.
_DATA_VERSION_COUNTER = itertools.count(1)


def _next_data_version() -> int:
    return next(_DATA_VERSION_COUNTER)


_REMOVED_LABEL_API = {
    "labels": "sample.meta.value_labels",
    "resolve_labels": "sample.meta.var_labels[var] and sample.meta.value_labels[var]",
}


def _missing_column(*missing: str, param: str, detail: str) -> DataError:
    # A ValueError, as these checks always were; MISSING_COLUMNS elsewhere is a KeyError.
    return DataError.ValueError(
        title="Column(s) not found",
        detail=detail,
        code=Code.MISSING_COLUMNS,
        where="Sample",
        param=param,
        got=list(missing),
        hint="Check spelling or inspect sample.data.columns.",
    )


def _print_width(width: Any, *, where: str) -> int:
    try:
        w = int(width)
    except Exception as ex:
        raise DesignError.invalid_type(
            where=where, param="width", got=width, expected="int or None"
        ) from ex
    if w <= 20:
        raise DesignError.invalid_range(
            where=where, param="width", got=width, min_=20, hint="Use more than 20 characters."
        )
    return w


class Sample:
    """A sample class for survey data."""

    # ════════════════════════════════════════════════════════════════════════
    # Class-level printing style (private; runtime-tunable)
    # ════════════════════════════════════════════════════════════════════════
    _PRINT_PANEL: bool = True
    _PANEL_TITLE: str = "Sample"
    _PANEL_BORDER: str = "cyan"

    # Optional class-level width override.
    PRINT_WIDTH: int | None = None

    # ════════════════════════════════════════════════════════════════════════
    # Slots (private state)
    # ════════════════════════════════════════════════════════════════════════
    __slots__ = (
        "_data",
        "_data_version",
        "_design_history",
        "_fpc",
        "_design",
        "_metadata",
        "_schema",
        "_singletons",
        "_internal_design",
        "_warnings",
        "_print_width",
        "_singleton_result",
        "__dict__",
    )

    # ════════════════════════════════════════════════════════════════════════
    # DUNDER METHODS (lifecycle & identity)
    # ════════════════════════════════════════════════════════════════════════

    def __init__(
        self,
        data: pl.DataFrame | pl.LazyFrame,
        design: Design | None = None,
        *,
        catalog: LabellingCatalog | None = None,
    ) -> None:
        if isinstance(data, pl.LazyFrame):
            data = data.collect()
        elif not isinstance(data, pl.DataFrame):
            from svy.errors._api import UsageError

            raise UsageError.not_polars(where="svy.Sample", got=data)
        if design is not None and not isinstance(design, Design):
            raise DesignError.invalid_type(
                where="svy.Sample",
                param="design",
                got=design,
                expected="a svy.Design or None",
                hint='e.g. svy.Sample(df, svy.Design(stratum="region", psu="ea", wgt="w")).',
            )
        local_design = Design() if design is None else copy.deepcopy(design)
        # FPC is computed in the estimation layer from pop_size column(s).
        # _fpc is kept for backward compatibility but is not used by the
        # Rust-backed estimation path.
        self._fpc = 1
        self._design = local_design
        if local_design.psu is None and local_design.variance_psu is not None:
            log.info("no PSU declared; using case_id %r as the variance PSU", local_design.case_id)

        self._refuse_bookkeeping(data.columns, where="Sample")
        local_data = data.clone().fill_nan(None).with_row_index(name=SVY_ROW_INDEX)

        if design is not None:
            local_data, (_, stratum_cols, psu_cols, ssu_cols) = (
                self._create_concatenated_cols_from_lists(
                    data=local_data,
                    design=design,
                    by=None,
                    null_token="__Null__",
                )
            )
            self._internal_design = self._key_names(stratum_cols, psu_cols, ssu_cols)
        else:
            self._internal_design = self._key_names()

        self._design_history: tuple[Design, ...] = ()
        self._warnings: WarningStore = WarningStore()
        self._singleton_result = None
        self._data = local_data
        self._data_version = _next_data_version()

        # Initialize MetadataStore (replaces _labels)
        self._metadata = MetadataStore(catalog=catalog)
        # The caller's columns: bookkeeping was refused above, and NaN filling
        # touches only floats, which carry no categories.
        self._metadata.infer_from_dataframe(data)

        self._print_width = None
        self._singletons = None

        self._validate_design()
        self._resolve_jackknife_kind()
        # Detects the singletons (the singleton part's derive).
        self._sync_parts(force=True)

    def _sync_parts(self, *, force: bool = False) -> None:
        """Rebuild the state this sample derives from its design parts.

        Once per data/design version: every rebind of ``_data`` or ``_design``
        (wrangling, weighting, set_data, a fork) bumps ``_data_version``, and
        whatever reads derived state (estimation, ``sample.singletons``,
        ``sample.design``) calls this first. A part's ``derive`` may rebind the
        data or design itself; the stamp is taken after it.
        """
        state = self.__dict__
        if state.get("_parts_syncing"):
            return
        stamp = state.get("_parts_stamp")
        if (
            not force
            and stamp is not None
            and stamp[0] == self._data_version
            and stamp[1] is self._design
        ):
            return
        state["_parts_syncing"] = True
        try:
            if self._design is not None:
                for part in _dp.registered():
                    part.derive(self)
        finally:
            state["_parts_syncing"] = False
        state["_parts_stamp"] = (self._data_version, self._design)

    def _resolve_jackknife_kind(self) -> None:
        """Check a declared jackknife ``kind`` against the design, and derive the
        JKn coefficients when the design makes them derivable.

        Only jackknife needs this. Every other method's standard coefficient is
        closed-form in ``n_reps`` -- bootstrap 1/R, BRR 1/(R(1-f)^2), SDR 4/R,
        JK1 (R-1)/R, JK2 1.0 -- so nothing else can learn anything from strata
        and PSUs. JKn's (n_h-1)/n_h is the sole exception, and it is why this
        lives here, where the frame is, rather than on the struct.

        Producers who withhold design variables and publish replicate weights
        instead usually ship bootstrap, BRR or SDR; the large jackknife files
        that arrive without strata (NAEP, TIMSS) are JK2, whose coefficient is
        closed-form. The common paths do not depend on any of this.
        """
        design = cast("Design", self._design)
        rw = design.rep_wgts
        if not isinstance(rw, JackknifeWgts):
            return

        # The units the *replicates* were built from, never the Design's. See
        # the field comment on _RepWgtsBase: borrowing Design.stratum counts the
        # wrong n_h whenever a producer collapsed strata for variance estimation,
        # and returns a plausible wrong coefficient rather than an error.
        stratum_col = rw.stratum
        psu_col = rw.psu
        stratum_keys = unit_columns(stratum_col)
        psu_keys = unit_columns(psu_col)
        data = cast(pl.DataFrame, self._data)
        if not psu_keys or any(c not in data.columns for c in psu_keys):
            # Nothing to check against and nothing to derive from. Harmless for
            # jk1/jk2, whose coefficients are closed-form -- but a declared JKn
            # that still has no `scale` is now certain to fail at estimation, and
            # staying silent defers that to a call site far from the cause.
            if rw.kind == "jkn" and rw.scale is None and rw.rep_coefs is None:
                self._warn_jkn_not_derivable(
                    reason=(
                        "the replicate weights do not name the psu they were built "
                        "from, so svy cannot count the PSUs per stratum that "
                        "(n_h-1)/n_h is built from"
                    )
                )
            return

        if stratum_keys and all(c in data.columns for c in stratum_keys):
            counts = (
                data.select(list(dict.fromkeys(stratum_keys + psu_keys)))
                .unique()
                .group_by(stratum_keys)
                .len()
                .get_column("len")
                .to_list()
            )
        else:
            counts = [data.select(psu_keys).unique().height]
        n_strata = len(counts)
        n_psus = sum(counts)

        # What each kind implies about the replicate count, given these units.
        implied = {"jk1": n_psus, "jkn": n_psus, "jk2": n_strata}

        # jk1 and jkn imply the same replicate count -- one per PSU -- and differ
        # only in stratification, which the count comparison below never looks
        # at. So the one mismatch it structurally cannot catch is exactly the
        # expensive one: jk1 on stratified units returns (R-1)/R where
        # (n_h-1)/n_h is correct, overstating SEs by sqrt(R/n_h) -- 32% on a
        # 4-strata x 2-PSU design -- in silence. Naming a stratum unit says the
        # replicates were drawn within those strata; jk1 says they were not.
        if rw.kind == "jk1" and n_strata > 1:
            raise DesignError.invalid_choice(
                where="Sample",
                param="rep_wgts.kind",
                got="jk1",
                allowed=["jkn"],
                hint=(
                    f"kind='jk1' is the *unstratified* delete-one-PSU jackknife, but "
                    f"the units declared on these weights have {n_strata} strata. Use "
                    f"kind='jkn' (or drop 'kind' and let svy read it off the units); if "
                    f"the replicates really were drawn without regard to strata, say so "
                    f"by naming only psu on the weights and leaving stratum unset."
                ),
            )

        # A declared kind is otherwise an assertion svy has to trust; with the
        # units named it becomes checkable arithmetic.
        expected = implied.get(rw.kind or "")
        if expected is not None and expected != rw.n_reps:
            # Two very different mismatches. If n_reps lands exactly on another
            # kind's count, the label is simply wrong and svy can say which it
            # should be -- that is not something to warn about and carry on
            # from, because the coefficient it selects is wrong by a known
            # factor. If it matches nothing, the likeliest explanation is a
            # frame subset to fewer PSUs than the weights were built from,
            # which is not a mislabelling at all.
            alternatives = [k for k, v in implied.items() if v == rw.n_reps]
            if alternatives:
                raise DesignError.invalid_choice(
                    where="Sample",
                    param="rep_wgts.kind",
                    got=rw.kind,
                    allowed=sorted(alternatives),
                    hint=(
                        f"kind={rw.kind!r} implies {expected} replicates "
                        f"({'one per stratum' if rw.kind == 'jk2' else 'one per PSU'}), "
                        f"but n_reps is {rw.n_reps} -- which is exactly "
                        f"{' or '.join(sorted(alternatives))} for these units "
                        f"({n_psus} PSUs across {n_strata} strata). Drop 'kind' to let "
                        f"svy read it off the units, or correct it."
                    ),
                )
            self.warn(
                DesignWarning(
                    code=Code.JACKKNIFE_KIND_UNSPECIFIED,
                    title=f"Jackknife kind {rw.kind!r} does not match the units",
                    detail=(
                        f"kind={rw.kind!r} implies {expected} replicates "
                        f"({'one per stratum' if rw.kind == 'jk2' else 'one per PSU'}), "
                        f"but n_reps is {rw.n_reps}. The frame has {n_psus} PSUs "
                        f"across {n_strata} strata."
                    ),
                    where="Sample",
                    param="rep_wgts.kind",
                    expected=expected,
                    got=rw.n_reps,
                    hint=(
                        "Expected when the frame is a subset of what the replicate "
                        "weights were built from. Otherwise the kind is probably wrong."
                    ),
                )
            )
            return

        if rw.kind is None:
            # The units say which scheme these are, so there is nothing to guess
            # at: one replicate per PSU across several strata is JKn, per PSU in
            # one stratum is JK1, one per stratum is JK2. This used to refuse on
            # the grounds that deriving a kind would turn "the producer withheld
            # the design" into "these weights are unstratified" -- true when the
            # counts came from Design.stratum, which says nothing about how the
            # replicates were drawn. They now come from the units declared on the
            # weights themselves, which is exactly that statement.
            #
            # jk1/jkn/jk2 is expert vocabulary; naming the columns the replicates
            # were built from is not. Requiring the label when the columns are
            # already there would be asking for the same fact twice, in the
            # harder of the two languages.
            inferred: str | None = None
            if rw.n_reps == n_psus and rw.n_reps != n_strata:
                inferred = "jkn" if n_strata > 1 else "jk1"
            elif rw.n_reps == n_strata and rw.n_reps != n_psus:
                inferred = "jk2"
            if inferred is not None:
                rw = msgspec.structs.replace(rw, kind=inferred)
                self._design = design = design.update(rep_wgts=rw)
                self.warn(
                    DesignWarning(
                        code=Code.JACKKNIFE_KIND_UNSPECIFIED,
                        level=Severity.INFO,
                        title=f"Jackknife kind read as {inferred!r} from the declared units",
                        detail=(
                            f"n_reps is {rw.n_reps} against {n_psus} PSUs across "
                            f"{n_strata} strata, which is {inferred}. Set kind "
                            f"explicitly to assert it yourself."
                        ),
                        where="Sample",
                        param="rep_wgts.kind",
                    )
                )
            elif n_strata > 1 and rw.scale is None and rw.rep_coefs is None:
                self.warn(
                    DesignWarning(
                        code=Code.JACKKNIFE_KIND_UNSPECIFIED,
                        title="Stratified design with an unspecified jackknife kind",
                        detail=(
                            f"The design has {n_strata} strata, but the replicate "
                            f"weights do not say which jackknife they are, so the "
                            f"unstratified JK1 coefficient (R-1)/R is being used."
                        ),
                        where="Sample",
                        param="rep_wgts.kind",
                        hint=(
                            "Set kind='jkn' for the stratified delete-one-PSU "
                            "jackknife, 'jk2' for the paired one-replicate-per-stratum "
                            "scheme, or 'jk1' if these really are unstratified."
                        ),
                    )
                )
            if rw.kind is None:
                return  # nothing was inferable; the JK1 global still applies
            # An inferred kind falls through: reading it off the units is the
            # whole point, and a JKn that stopped here would never get its
            # per-stratum coefficients derived.

        if rw.kind != "jkn":
            return  # jk1 and jk2 are closed-form; nothing to derive
        if rw.scale is not None or rw.rep_coefs is not None:
            return  # already answered, by the user or by whoever generated these

        # No stratum named. `counts` above fell back to a single group holding
        # every PSU, which is the right shape for the jk1/jk2 replicate-count
        # check but not for this: deriving from it yields (R-1)/R -- the JK1
        # global -- and hands it back under a JKn label. An unmet claim fails.
        if not stratum_keys or any(c not in data.columns for c in stratum_keys):
            self._warn_jkn_not_derivable(
                reason=(
                    "the replicate weights name a psu but no stratum, and "
                    "(n_h-1)/n_h is a per-stratum quantity -- counting every PSU "
                    "as one stratum would silently reproduce the JK1 global"
                )
            )
            return

        # (n_h-1)/n_h is indexed by *replicate*, so it needs to know which
        # replicate deletes a PSU from which stratum. Balanced strata make the
        # question moot -- every replicate carries the same number, so any
        # ordering gives the same vector -- which is the cheap path and the one
        # the paired-PSU designs that dominate real JKn files take.
        if len(set(counts)) == 1 and counts[0] >= 2:
            n_h = counts[0]
            derived = (float(n_h - 1) / float(n_h),) * rw.n_reps
            self._design = design.update(rep_wgts=msgspec.structs.replace(rw, rep_coefs=derived))
            return

        # Unbalanced is not a different method, it is the same JKn with a
        # coefficient that varies by stratum -- so the only thing missing is the
        # mapping, and a delete-one-PSU replicate says which PSU it dropped by
        # zeroing it. Recovering the mapping from that is exact where it applies,
        # and only replicate -> stratum is needed: the coefficient is constant
        # within a stratum, so which PSU of the stratum was dropped never matters.
        recovered = self._jkn_coefs_from_deleted_psus(rw, data, stratum_keys, psu_keys, counts)
        if recovered is not None:
            self._design = design.update(rep_wgts=msgspec.structs.replace(rw, rep_coefs=recovered))
            return

        self._warn_jkn_not_derivable(
            reason=(
                f"the strata are unbalanced (PSUs per stratum: "
                f"{sorted(set(counts))}), so (n_h-1)/n_h differs by replicate, and "
                f"the replicate columns do not identify which PSU each one deletes "
                f"(a delete-one-PSU replicate zeroes it) so the mapping cannot be "
                f"recovered either"
            ),
            can_use_psu=False,
        )
        return

    def _jkn_coefs_from_deleted_psus(
        self,
        rw: JackknifeWgts,
        data: pl.DataFrame,
        stratum_keys: list[str],
        psu_keys: list[str],
        counts: list[int],
    ) -> tuple[float, ...] | None:
        """Recover per-replicate (n_h-1)/n_h by reading which PSU each drops.

        A delete-one-PSU replicate zeroes the PSU it deletes, so the mapping
        svy is missing is written in the weights themselves. Only replicate ->
        *stratum* is needed: the coefficient is constant within a stratum, so
        which PSU of that stratum was dropped never matters.

        Returns None unless the signature is unambiguous -- every replicate
        column zeroing exactly one otherwise-nonzero PSU, and no PSU dropped
        twice. That is what a delete-one jackknife looks like and what a
        bootstrap, a BRR or a Fay-style variant does not, so a file that is not
        what it claims falls back to refusing rather than being given a
        confidently wrong vector.
        """
        design = cast("Design", self._design)
        wgt_col = design.wgt
        if not isinstance(wgt_col, str) or wgt_col not in data.columns:
            return None
        rep_cols = rw.columns_from_data(list(data.columns))
        if len(rep_cols) != rw.n_reps or any(c not in data.columns for c in rep_cols):
            return None

        # One pass to PSU level: a PSU is deleted by a replicate when every one
        # of its rows is zero there, which max(abs(.)) says directly. A PSU
        # carrying no weight to begin with is zero everywhere and is not
        # evidence of anything.
        keys = list(dict.fromkeys(psu_keys + stratum_keys))
        agg = data.group_by(keys).agg(
            [pl.col(c).abs().max().alias(c) for c in rep_cols]
            + [pl.col(wgt_col).abs().max().alias("__base__")]
        )
        # n_h counts every PSU in the stratum, including any now carrying no
        # weight: the replicate weights were built from all of them, so that is
        # the n_h their coefficient was computed with. Taking it after the
        # filter below would silently shrink it.
        n_by_stratum = agg.group_by(stratum_keys).len().rename({"len": "__n_h__"})

        # A PSU with no weight at all is zero in every replicate column and can
        # never be identified as the one a given replicate deleted. Dropping it
        # here means the column that deletes it finds nothing, which the
        # delete-one signature check below catches -- a clean refusal rather
        # than a vector built from six identified columns and one guess.
        agg = agg.filter(pl.col("__base__") > 0.0).drop("__base__")
        if agg.height < 2:
            return None

        # Long form, then keep only the zeros: one row per (replicate, deleted
        # PSU). Vectorized rather than a pass per replicate, which matters at the
        # replicate counts these files actually ship -- R is commonly 100-1000.
        dropped = agg.unpivot(
            index=keys, on=rep_cols, variable_name="__rep__", value_name="__v__"
        ).filter(pl.col("__v__") == 0.0)

        # The delete-one signature: every replicate drops exactly one PSU and no
        # PSU is dropped twice. A bootstrap, a BRR or a Fay-style variant fails
        # this, so a file that is not what it claims falls back to refusing
        # rather than being handed a confidently wrong vector.
        n_reps = len(rep_cols)
        if dropped.height != n_reps:
            return None
        if dropped.get_column("__rep__").n_unique() != n_reps:
            return None
        if dropped.select(psu_keys).unique().height != n_reps:
            return None

        # Replicate order is positional, not lexical: "jk10" sorts before "jk2".
        order = pl.DataFrame(
            {"__rep__": rep_cols, "__i__": list(range(n_reps))},
            schema={"__rep__": pl.String, "__i__": pl.Int64},
        )
        out = (
            dropped.join(n_by_stratum, on=stratum_keys, how="left")
            .join(order, on="__rep__", how="left")
            .sort("__i__")
        )
        n_h = out.get_column("__n_h__")
        if n_h.null_count() or n_h.min() < 2:
            return None  # a singleton stratum has no jackknife variance
        return tuple(((n_h - 1) / n_h).cast(pl.Float64).to_list())

    def _warn_jkn_not_derivable(self, *, reason: str, can_use_psu: bool = True) -> None:
        """Say at construction what ``coefficients()`` would only say later.

        The failure itself stays lazy -- a Sample whose JKn coefficients are
        unavailable is still perfectly usable for Taylor, for wrangling and for
        ``where=``, so raising here would block work that never touches
        replication. What was missing is the early signal, not the error.
        """
        fixes = ["pass scale= with the per-replicate coefficients your file documents"]
        if can_use_psu:
            fixes.insert(
                0,
                "name the units the replicates were built from, e.g. "
                "JackknifeWgts(..., stratum='VARSTRAT', psu='VARUNIT')",
            )
        self.warn(
            DesignWarning(
                code=Code.JACKKNIFE_COEFS_UNAVAILABLE,
                title="JKn coefficients cannot be derived",
                detail=(
                    f"rep_wgts declares kind='jkn' but {reason}. Replication "
                    f"estimates will raise until the coefficients are supplied."
                ),
                where="Sample",
                param="rep_wgts.scale",
                hint=(
                    f"{fixes[0].capitalize()}."
                    if len(fixes) == 1
                    else "; ".join(f"{i}) {f}" for i, f in enumerate(fixes, start=1)) + "."
                ),
            )
        )

    def __setattr__(self, name: str, value: Any) -> None:
        # Any rebind of the data or design invalidates every version-keyed
        # cache (estimation design caches, the prepared-fields cache, and the
        # Phase-C design code columns). Enforcing the bump here — rather than at
        # each of the ~40 call sites in wrangling/weighting/selection — makes
        # the invariant impossible to miss for current and future code. Only
        # *writes* are intercepted; reads of ``self._data`` remain direct slot
        # access with zero overhead. Forks that must diverge deterministically
        # (see ``_replace_data``) reassign ``_data_version`` explicitly after
        # copying, so this hook's copy-time ordering does not matter there.
        object.__setattr__(self, name, value)
        if name == "_data" or name == "_design":
            object.__setattr__(self, "_data_version", _next_data_version())

    def _contiguous_data(self) -> pl.DataFrame:
        """``_data`` with one chunk per column, which kernels read in place."""
        data = cast(pl.DataFrame, self._data)
        # Here, on the way to a kernel, not on every rebind: each wrangling step would copy.
        if max(data.n_chunks("all"), default=1) > 1:
            data = data.rechunk()
            # Same rows, so the data version and every cache keyed on it stand.
            object.__setattr__(self, "_data", data)
        return data

    # ════════════════════════════════════════════════════════════════════════
    # INITIALIZATION HELPERS
    # ════════════════════════════════════════════════════════════════════════

    # ════════════════════════════════════════════════════════════════════════
    # PRIVATE HELPERS FOR DUNDERS
    # ════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _pad_and_surround(text: str, *, indent: int = 2, surround: bool = False) -> str:
        if text is None:
            return ""
        text = str(text).rstrip("\n")
        if indent > 0:
            pad_str = " " * indent
            text = "\n".join(pad_str + line if line else pad_str for line in text.splitlines())
        if surround:
            return f"\n{text}\n"
        return text

    @staticmethod
    def _fmt_tuple_names(x) -> str:
        if x is None:
            return "None"
        if isinstance(x, (tuple, list)):
            inner = ", ".join(str(v) for v in x)
            if len(x) == 1:
                inner += ","
            return f"({inner})"
        return str(x)

    @staticmethod
    def _fmt_ident(x) -> str:
        if x is None:
            return "None"
        name = getattr(x, "name", None)
        if isinstance(name, str):
            return name
        if isinstance(x, str):
            return x
        return repr(x)

    def _design_summary(self) -> list[tuple[str, str]]:
        design = self._design
        wgt = getattr(design, "wgt", None) or getattr(design, "weight", None)
        # Use RepWeights.__plain_str__ so the sub-fields render consistently
        # with how Design.__plain_str__ displays them.
        fn = getattr(design.rep_wgts, "__plain_str__", None)
        rw_lines = fn().splitlines() if callable(fn) else None

        rows = [
            ("Case id", self._fmt_tuple_names(getattr(design, "case_id", None))),
            ("Wave", str(getattr(design, "wave", None))),
            ("Stratum", self._fmt_tuple_names(getattr(design, "stratum", None))),
            ("PSU", design._fmt_psu()),
            ("SSU", self._fmt_tuple_names(getattr(design, "ssu", None))),
            ("Weight", str(wgt)),
            ("With replacement", str(bool(getattr(design, "wr", False)))),
            ("Prob", str(getattr(design, "prob", None))),
            ("Hit", str(getattr(design, "hit", None))),
            ("MOS", str(getattr(design, "mos", None))),
            ("Population size", str(getattr(design, "pop_size", None))),
        ]
        if design.singleton is not None:
            rows.append(("Singleton", repr(design.singleton)))
        if rw_lines:
            rows.append(("Replicate weights", ""))
            for sub_line in rw_lines[1:]:
                rows.append((None, f"    {sub_line}"))
        else:
            rows.append(("Replicate weights", "None"))
        if design.is_panel:
            for ov in wave_overlap(cast(pl.DataFrame, self._data), design.case_id, design.wave):
                rows.append(("Waves", str(ov)))
        return rows

    # ════════════════════════════════════════════════════════════════════════
    # PRETTY STRING REPRESENTATION
    # ════════════════════════════════════════════════════════════════════════
    def __rich_console__(self, console, options):
        from rich.console import Group
        from rich.padding import Padding
        from rich.table import Table
        from rich.text import Text

        from svy.ui.printing import make_panel

        try:
            n_rows = int(self._data.height)
            n_cols = self.n_columns
        except Exception:
            n_rows, n_cols = 0, 0

        try:
            strata_df = self.strata
            n_strata = None if strata_df.is_empty() else strata_df.height
        except Exception:
            n_strata = None

        try:
            psus_df = self.psus
            n_psus = None if psus_df.is_empty() else psus_df.height
        except Exception:
            n_psus = None

        design_rows = self._design_summary()

        # Design table — no header, field names not bold
        t = Table(
            show_header=False,
            box=None,
            show_edge=False,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        t.add_column("Field", justify="left", no_wrap=True)
        t.add_column("Value", justify="left", no_wrap=False, overflow="fold")
        for k, v in design_rows:
            if k is None:
                t.add_row(v, "")
            else:
                t.add_row(k, v)

        content = Group(
            Text("Survey Data", style="bold"),
            Text(
                f"  Rows     : {n_rows}\n"
                f"  Columns  : {n_cols}\n"
                f"  Strata   : {n_strata if n_strata is not None else 'None'}\n"
                f"  PSUs     : {n_psus if n_psus is not None else 'None'}"
            ),
            Text(""),
            Text("Survey Design", style="bold"),
            Padding(t, (0, 0, 0, 2)),
        )
        yield make_panel([content], title="Sample", obj=self, kind="sample")

    def __plain_str__(self) -> str:
        """Plain-text fallback when rich is not installed."""
        try:
            n_rows = int(self._data.height)
            n_cols = self.n_columns
        except Exception:
            n_rows, n_cols = 0, 0

        try:
            strata_df = self.strata
            n_strata = None if strata_df.is_empty() else strata_df.height
        except Exception:
            n_strata = None

        try:
            psus_df = self.psus
            n_psus = None if psus_df.is_empty() else psus_df.height
        except Exception:
            n_psus = None

        design_rows = self._design_summary()

        lines = [
            "Survey Data",
            f"  Rows     : {n_rows}",
            f"  Columns  : {n_cols}",
            f"  Strata   : {n_strata if n_strata is not None else 'None'}",
            f"  PSUs     : {n_psus if n_psus is not None else 'None'}",
            "",
            "Survey Design",
        ]

        # Align field labels
        k_width = max((len(k) for k, v in design_rows if k), default=0)
        for k, v in design_rows:
            if k is None:
                # Sub-field row (rep weight details)
                lines.append(f"  {v}")
            elif v:
                lines.append(f"  {k.ljust(k_width)} : {v}".rstrip())
            else:
                lines.append(f"  {k}")
        return "\n".join(lines)

    def __str__(self) -> str:
        from svy.ui.printing import render_rich_to_str, resolve_width

        try:
            w = resolve_width(self, default=65)
            result = render_rich_to_str(self, width=w)
        except Exception:
            result = self.__plain_str__()

        return self._pad_and_surround(result, indent=2, surround=False)

    # ───────────────────────────────
    # Print-width configuration
    # ───────────────────────────────
    def set_print_width(self, width: int | None) -> "Sample":
        if width is None:
            self._print_width = None
            return self
        self._print_width = _print_width(width, where="Sample.set_print_width")
        return self

    @classmethod
    def set_default_print_width(cls, width: int | None) -> None:
        if width is None:
            cls.PRINT_WIDTH = None
            return
        cls.PRINT_WIDTH = _print_width(width, where="Sample.set_default_print_width")

    # ════════════════════════════════════════════════════════════════════════
    # DESIGN DIAGNOSTICS
    # ════════════════════════════════════════════════════════════════════════
    def _check_for_singletons(self):
        stratum = self._internal_design["stratum"]
        psu = self._internal_design["psu"]
        stratum_cols = [stratum] if isinstance(stratum, str) else (stratum if stratum else None)
        psu_cols = [psu] if isinstance(psu, str) else (psu if psu else None)

        if stratum_cols is not None and psu_cols is not None:
            group_cols = stratum_cols
            n = (pl.col(psu_cols[0]) if len(psu_cols) == 1 else pl.struct(psu_cols)).n_unique()
        elif stratum_cols is not None or psu_cols is not None:
            group_cols = cast(list, stratum_cols or psu_cols)
            n = pl.len()
        else:
            self._singletons = None
            return
        counts = cast(pl.DataFrame, self._data).group_by(group_cols).agg(n_psus=n)
        single = counts.get_column("n_psus") == 1
        self._singletons = (
            counts.filter(single).select(group_cols).to_dicts() if single.any() else None
        )

    # ════════════════════════════════════════════════════════════════════════
    # SCHEMA & COLUMN HELPERS
    # ════════════════════════════════════════════════════════════════════════
    @staticmethod
    def _schema_names(data: DF) -> set[str]:
        if isinstance(data, pl.DataFrame):
            return set(data.columns)
        return set(data.collect_schema().names())

    def _clean_subset(self, data: DF, cols: Iterable[str | None]) -> list[str]:
        names = self._schema_names(data)
        out = [c for c in cols if c and c in names]
        return out

    # ════════════════════════════════════════════════════════════════════════
    # DESIGN CONCATENATION HELPERS
    # ════════════════════════════════════════════════════════════════════════
    def _concatenate_cols(
        self,
        data: DF,
        *,
        sep: str = "__by__",
        null_token: str = "∅",
        categorical: bool = True,
        drop_original: bool = False,
        **groups: Sequence[str],
    ) -> DF:
        if not groups:
            return data

        names = self._schema_names(data)
        key_exprs: list[pl.Expr] = []
        used_inputs: set[str] = set()

        for group_name, cols in groups.items():
            if not cols:
                continue
            out_col = key_col(group_name)
            # Skip if the concatenated column already exists (e.g. stratum/psu/ssu
            # built at Sample.__init__ and still present in the data).
            if out_col in names:
                continue
            missing = [c for c in cols if c not in names]
            if missing:
                raise DataError.missing_columns(
                    where="Sample",
                    param=group_name,
                    missing=missing,
                    available=[c for c in sorted(names) if not c.startswith(SVY_OWN_PREFIX)],
                )
            parts = [pl.col(c).cast(pl.Utf8).fill_null(null_token) for c in cols]
            expr = pl.concat_str(parts, separator=sep)
            if categorical:
                expr = expr.cast(pl.Categorical)
            key_exprs.append(expr.alias(out_col))
            used_inputs.update(cols)

        out = data.with_columns(key_exprs)
        if drop_original and used_inputs:
            drop_cols = [c for c in used_inputs if c in self._schema_names(out)]
            if drop_cols:
                out = out.drop(drop_cols)
        return out

    @staticmethod
    def _to_cols(spec: str | Sequence[str] | None) -> list[str]:
        if spec is None:
            return []
        if isinstance(spec, str):
            if spec == "":
                raise DataError.invalid_value(
                    where="Sample",
                    param="columns",
                    got=spec,
                    detail="column names must not be empty strings",
                )
            return [spec]
        if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes, bytearray)):
            out: list[str] = []
            for i, x in enumerate(spec):
                if not isinstance(x, str):
                    raise DataError.invalid_type(
                        where="Sample",
                        param="columns",
                        got=x,
                        expected="str",
                        detail=f"column names must be str; item {i} has type {type(x).__name__}",
                    )
                if x == "":
                    raise DataError.invalid_value(
                        where="Sample",
                        param="columns",
                        got=spec,
                        detail="column names must not be empty strings",
                    )
                out.append(x)
            return out
        raise DataError.invalid_type(
            where="Sample",
            param="columns",
            got=spec,
            expected="str | Sequence[str] | None",
            detail=f"invalid column spec: {spec!r}",
        )

    def _create_concatenated_cols_from_lists(
        self,
        data: DF,
        design: Design,
        *,
        by: str | tuple[str, ...] | None = None,
        null_token: str = "__Null__",
        categorical: bool = True,
        drop_original: bool = False,
        include_design: bool = True,
    ) -> tuple[DF, tuple[list[str], list[str], list[str], list[str]]]:
        by_cols = self._to_cols(by)
        # ``include_design=False`` builds only the ``by`` concat and skips the
        # stratum/psu/ssu string columns — used by the Phase C estimation path,
        # which passes integer design *codes* to Rust instead of string concats.
        if include_design:
            stratum_cols = self._to_cols(design.stratum)
            psu_cols = self._to_cols(design.variance_psu)
            ssu_cols = self._to_cols(design.ssu)
        else:
            stratum_cols = []
            psu_cols = []
            ssu_cols = []

        out = self._concatenate_cols(
            data=data,
            null_token=null_token,
            categorical=categorical,
            drop_original=drop_original,
            by=by_cols,
            stratum=stratum_cols,
            psu=psu_cols,
            ssu=ssu_cols,
        )
        concat_data = cast(pl.DataFrame, out)
        return concat_data, (by_cols, stratum_cols, psu_cols, ssu_cols)

    @staticmethod
    def _key_names(
        stratum_cols: Sequence[str] = (),
        psu_cols: Sequence[str] = (),
        ssu_cols: Sequence[str] = (),
    ) -> dict[str, str | None]:
        """``_internal_design``: the key column of each design group present."""
        return {
            "stratum": key_col("stratum") if stratum_cols else None,
            "psu": key_col("psu") if psu_cols else None,
            "ssu": key_col("ssu") if ssu_cols else None,
        }

    @staticmethod
    def _refuse_bookkeeping(
        columns: Iterable[str], *, where: str, error: type[SvyError] = DesignError
    ) -> None:
        """Refuse user columns named like svy's bookkeeping; ``error`` is the caller's area."""
        taken = [c for c in columns if c in BOOKKEEPING_COLUMNS]
        if taken:
            raise error.reserved_columns(where=where, columns=taken)

    @staticmethod
    def _without_bookkeeping(data: pl.DataFrame) -> pl.DataFrame:
        """``data`` without svy's bookkeeping columns: what ``sample.data`` shows."""
        derived = [c for c in data.columns if c in BOOKKEEPING_COLUMNS]
        return data.drop(derived) if derived else data

    def _ensure_internal_concat(self) -> None:
        """Rebuild the row index and the internal key columns ``_internal_design``
        names when a rebind of the data dropped them (a frame built from
        ``sample.data``, which leaves them out)."""
        idict = self._internal_design or {}
        data = cast(pl.DataFrame, self._data)
        if SVY_ROW_INDEX not in data.columns:
            data = data.with_row_index(name=SVY_ROW_INDEX)
            self._data = data
        names = set(data.columns)
        if all(idict.get(k) in (None, *names) for k in ("stratum", "psu", "ssu")):
            return
        data, (_, stratum_cols, psu_cols, ssu_cols) = self._create_concatenated_cols_from_lists(
            data=data,
            design=self._design,
            by=None,
            null_token="__Null__",
        )
        self._internal_design = self._key_names(stratum_cols, psu_cols, ssu_cols)
        self._data = data

    @staticmethod
    def _drop_internal_concat(data: pl.DataFrame) -> pl.DataFrame:
        """``data`` without the internal stratum/PSU/SSU concat columns."""
        names = [key_col(k) for k in ("stratum", "psu", "ssu")]
        stale = [c for c in names if c in data.columns]
        return data.drop(stale) if stale else data

    @staticmethod
    def _dedup_preserve_order(cols: list[str]) -> list[str]:
        return list(dict.fromkeys(cols))

    def _design_arrays_from_concat(
        self,
        *,
        data: pl.DataFrame,
        design: Design,
        by: str | tuple[str, ...] | None = None,
        null_token: str = "__Null__",
    ) -> tuple[pl.DataFrame, dict[str, np.ndarray | None]]:
        _raw_concat, (_by_cols, _stratum_cols, _psu_cols, _ssu_cols) = (
            self._create_concatenated_cols_from_lists(
                data=data,
                design=design,
                by=by,
                null_token=null_token,
                categorical=True,
                drop_original=False,
            )
        )
        concat_data = cast(pl.DataFrame, _raw_concat)
        arrays: dict[str, np.ndarray | None] = {
            "stratum": (concat_data[key_col("stratum")].to_numpy() if design.stratum else None),
            "psu": (
                concat_data[key_col("psu")].to_numpy()
                if design.variance_psu
                else np.arange(concat_data.height, dtype=int)
            ),
            "ssu": (concat_data[key_col("ssu")].to_numpy() if design.ssu else None),
            "by": (concat_data[key_col("by")].to_numpy() if by is not None else None),
        }
        return concat_data, arrays

    # ════════════════════════════════════════════════════════════════════════
    # VALIDATION OF DESIGN
    # ════════════════════════════════════════════════════════════════════════
    def _validate_design(self) -> None:
        data: pl.DataFrame = self._data
        design = cast("Design", self._design)

        schema: dict[str, pl.DataType] = data.schema

        def _is_integer_dtype(dt: pl.DataType) -> bool:
            return dt in INTEGER_DTYPES

        def _is_numeric_dtype(dt: pl.DataType) -> bool:
            return dt in INTEGER_DTYPES or dt in FLOAT_DTYPES

        # 1. Every column the design needs: design fields, replicate weights and
        # the units they were built from, and the weight-adjustment record's
        # columns. A frame missing any of them is not the frame this design
        # describes (a stale version, a column subset), so it fails here rather
        # than as a silent fallback at estimation.
        err = self._missing_columns_error(design, data.columns)
        if err is not None:
            raise err

        # 1b. Validate pop_size columns are numeric
        if design.pop_size is not None:
            if isinstance(design.pop_size, PopSize):
                for col_name in (design.pop_size.psu, design.pop_size.ssu):
                    if col_name in schema and not _is_numeric_dtype(schema[col_name]):
                        raise DataError.TypeError(
                            title="Column is not numeric",
                            detail=f"Population size column {col_name!r} must be numeric.",
                            code=Code.COLUMN_NOT_NUMERIC,
                            where="Sample",
                            param="pop_size",
                            got=str(schema[col_name]),
                        )
            elif isinstance(design.pop_size, str):
                if design.pop_size in schema and not _is_numeric_dtype(schema[design.pop_size]):
                    raise DataError.TypeError(
                        title="Column is not numeric",
                        detail=f"Population size column {design.pop_size!r} must be numeric.",
                        code=Code.COLUMN_NOT_NUMERIC,
                        where="Sample",
                        param="pop_size",
                        got=str(schema[design.pop_size]),
                    )

        # 2. What each design part checks against the frame (replicate weights:
        # present, as many as declared, numeric).
        for part, value in design._part_items():
            part.check_data(value, data)

        # 3. Validate types for standard design variables
        if design.wgt is not None:
            if design.wgt not in schema:
                raise _missing_column(
                    design.wgt,
                    param="wgt",
                    detail=f"Weight column {design.wgt!r} not found in data.",
                )
            if not _is_numeric_dtype(schema[design.wgt]):
                raise DataError.TypeError(
                    title="Column is not numeric",
                    detail=f"Weight column {design.wgt!r} must be numeric.",
                    code=Code.WEIGHT_NOT_NUMERIC,
                    where="Sample",
                    param="wgt",
                    got=str(schema[design.wgt]),
                )

        if design.prob is not None:
            if not _is_numeric_dtype(schema[design.prob]):
                raise DataError.TypeError(
                    title="Column is not numeric",
                    detail=f"'prob' column {design.prob!r} must be numeric.",
                    code=Code.COLUMN_NOT_NUMERIC,
                    where="Sample",
                    param="prob",
                    got=str(schema[design.prob]),
                )
        if design.mos is not None:
            if not _is_numeric_dtype(schema[design.mos]):
                raise DataError.TypeError(
                    title="Column is not numeric",
                    detail=f"'mos' column {design.mos!r} must be numeric.",
                    code=Code.COLUMN_NOT_NUMERIC,
                    where="Sample",
                    param="mos",
                    got=str(schema[design.mos]),
                )
        if design.hit is not None:
            if not _is_integer_dtype(schema[design.hit]):
                raise DataError.TypeError(
                    title="Column is not numeric",
                    detail=f"'hit' column {design.hit!r} must be an integer dtype.",
                    code=Code.COLUMN_NOT_NUMERIC,
                    where="Sample",
                    param="hit",
                    got=str(schema[design.hit]),
                )

        # 4. Case id and wave: the record identifier, unique within wave on a
        # panel and unique overall on a cross-section.
        self._validate_case_id(data, design)

    def _validate_case_id(self, data: pl.DataFrame, design: Design) -> None:
        if design.wave is not None and design.wave not in data.columns:
            raise _missing_column(
                design.wave,
                param="wave",
                detail=f"Design.wave {design.wave!r} not found in data columns.",
            )
        if design.case_id is None:
            return
        cid = design.case_id
        cid_cols = case_id_cols(cid)
        absent = [c for c in cid_cols if c not in data.columns]
        if absent:
            raise _missing_column(
                *absent,
                param="case_id",
                detail=f"Design.case_id {cid!r}: {absent} not found in data columns.",
            )
        with_nulls = [c for c in cid_cols if data.get_column(c).null_count() > 0]
        if with_nulls:
            raise DesignError.ValueError(
                title="Invalid case_id",
                detail=f"Design.case_id {cid!r} contains nulls in {with_nulls}.",
                code=Code.CASE_ID_INVALID,
                where="Sample",
                param="case_id",
            )
        dups = duplicate_case_ids(data, cid, design.wave)
        if dups:
            scope = f"within wave {design.wave!r}" if design.wave else "across rows"
            raise DesignError.ValueError(
                title="Invalid case_id",
                detail=f"Design.case_id {cid!r} must be unique {scope}; duplicated: {dups}.",
                code=Code.CASE_ID_INVALID,
                where="Sample",
                param="case_id",
                hint="A case is one row per wave: if these are household rows, the "
                "person-level file needs a person id.",
            )
        if design.wave is None:
            return
        design_cols = (
            _colspec_to_list(design.stratum)
            + _colspec_to_list(design.psu)
            + _colspec_to_list(design.ssu)
            + self._pop_size_cols(design)
        )
        varies = design_varies_within_case(data, cid, design_cols)
        if varies:
            detail = "; ".join(f"{c}: {ids}" for c, ids in varies.items())
            raise DesignError.ValueError(
                title="Invalid case_id",
                detail=f"Design columns must be constant within case_id {cid!r} across waves "
                f"(the case is nested in its PSU); violators: {detail}.",
                code=Code.CASE_ID_INVALID,
                where="Sample",
                param="case_id",
                hint="Movers keep their base-wave stratum and PSU.",
            )
        # Stacked cross-sections may keep a unique case_id next to the wave
        # column; only a frame where some case repeats is a panel to pair.
        if data.select(cid_cols).n_unique() == data.height:
            return
        for ov in wave_overlap(data, cid, design.wave):
            if ov.common == 0:
                raise DesignError.ValueError(
                    title="Invalid case_id",
                    detail=f"No case of wave {ov.prev!r} appears in wave {ov.wave!r}: these look "
                    "like two unrelated cross-sections stacked as a panel.",
                    code=Code.CASE_ID_INVALID,
                    where="Sample",
                    param="case_id",
                    hint="Check case_id.",
                )

    @staticmethod
    def _missing_columns_error(design: Design, data_columns: Sequence[str]) -> DataError | None:
        present = set(data_columns)
        missing = [c for c in design.columns(data_columns=data_columns) if c not in present]
        if not missing:
            return None
        shown = missing[:10]
        more = "..." if len(missing) > 10 else ""
        missing_set = set(missing)
        notes = [
            note
            for part, value in design._part_items()
            if (note := part.missing_note(value, missing_set)) is not None
        ]
        return _missing_column(
            *missing,
            param="design",
            detail=f"Design references columns not found in data: {shown}{more}"
            + ("" if not notes else " " + " ".join(notes)),
        )

    def _check_data_lineage(self, data: pl.DataFrame, *, where: str) -> None:
        """Refuse a frame that rewrites the weights the design or its history read.

        Same rows: every protected column (the weights, replicate weights and
        record columns of the current and earlier designs) must keep its values,
        compared positionally; an exact widening cast is fine. Different rows:
        refused when the sample has lineage (a record, replicates or history),
        since the weights can no longer be checked against it.
        """
        from svy.wrangling._helpers import _unchanged, _weight_lineage_columns

        old = self._data
        design = self._design
        history = getattr(self, "_design_history", ())
        if data.height != old.height:
            if history or (
                design is not None
                and any(part.has_lineage(value) for part, value in design._part_items())
            ):
                raise DesignError.data_rows_changed(
                    where=where, n_old=old.height, n_new=data.height
                )
            return
        roles = _weight_lineage_columns(self)
        bad = {
            c: why
            for c, why in roles.items()
            if c in data.columns and not _unchanged(old.get_column(c), data.get_column(c))
        }
        if bad:
            raise DesignError.weight_overwrite(where=where, columns=bad)

    def _install_data(self, data: pl.DataFrame, *, where: str, align: bool) -> None:
        """Checks run before anything is rebound; a later failure restores the
        sample, so a refused frame leaves it untouched."""
        self._refuse_bookkeeping(data.columns, where=where)
        data = data.with_row_index(name=SVY_ROW_INDEX)
        self._check_data_lineage(data, where=where)
        if self._design is not None:
            err = self._missing_columns_error(self._design, data.columns)
            if err is not None:
                raise err
        saved = (
            self._data,
            self._design,
            self._internal_design,
            getattr(self, "_singletons", None),
            getattr(self, "_singleton_result", None),
            copy.deepcopy(self._metadata),
            copy.deepcopy(self._warnings),
        )
        try:
            self._data = data
            if align:
                self._metadata.align_to_dataframe(self._without_bookkeeping(data))
            else:
                # Infer metadata for new columns (don't overwrite existing)
                self._metadata.infer_from_dataframe(
                    self._without_bookkeeping(data), overwrite=False
                )
            # New data can change the design's validity and singleton
            # structure; rebuild internal state exactly as __init__ does.
            self._refresh_internal_state()
        except Exception:
            (
                self._data,
                self._design,
                self._internal_design,
                self._singletons,
                self._singleton_result,
                self._metadata,
                self._warnings,
            ) = saved
            raise

    @staticmethod
    def _pop_size_cols(design: Design) -> list[str]:
        ps = design.pop_size
        if ps is None:
            return []
        if isinstance(ps, PopSize):
            return [c for c in (ps.psu, ps.ssu) if c is not None]
        return [ps]

    def _check_rep_wgts_against_df(self, rw: RepWeights | None) -> None:
        if rw is None:
            return
        data_columns = cast(pl.DataFrame, self._data).columns
        expected = rw.columns_from_data(data_columns)
        missing = [c for c in expected if c not in data_columns]
        if missing:
            raise _missing_column(
                *missing,
                param="rep_wgts",
                detail=f"Replicate weight columns not in data: {missing}",
            )

    # ════════════════════════════════════════════════════════════════════════
    # COPYING / REPLACEMENT (internal)
    # ════════════════════════════════════════════════════════════════════════
    def _replace_data(self, data: pl.DataFrame) -> "Sample":
        """Return a shallow copy of this Sample with new data.

        The Design is frozen/immutable so sharing it is fine, but mutable
        per-sample stores (metadata, warnings, internal design map) are
        deep-copied so edits on the derived sample never leak back into
        the original (and vice versa).
        """
        new = copy.copy(self)
        # This assignment runs *after* copy.copy completes, so ``__setattr__``
        # deterministically stamps the fork with a fresh, globally-unique data
        # version. That matters: a fork carries different (or independently
        # mutable) data, and without a distinct version a cache populated by
        # the parent could be served to the fork through a shared design object.
        new._data = data
        new._metadata = copy.deepcopy(self._metadata)
        new._internal_design = copy.deepcopy(self._internal_design)
        new._warnings = copy.deepcopy(self._warnings)
        return new

    def _fork(self) -> "Sample":
        """Return an independent copy carrying the same data, for callers that
        build their result by rebinding ``_data``/``_design`` as they go.

        ``_replace_data`` covers the case where the new frame is already in
        hand. The weighting operations are the other shape: each one rebinds
        ``sample._data`` and ``sample._design`` several times over the course of
        a single call, so the copy has to exist *before* the work starts for
        those rebinds to land somewhere private. Sharing the frame object is
        safe because nothing in ``weighting/`` mutates a frame in place -- every
        step goes through ``with_columns``/``hstack``/``filter``, which return
        new frames -- and the Design is frozen.
        """
        return self._replace_data(self._data)

    def _adopt(self, other: "Sample") -> "Sample":
        """Take on the state of ``other``, a fork this sample's work ran on."""
        for name in _ADOPTED_STATE:
            if hasattr(other, name):
                setattr(self, name, getattr(other, name))
        return self

    def _remove_invalid_weight(
        self, *, df: pl.DataFrame | None = None, wgt_col: str | None = None
    ) -> tuple[pl.DataFrame, dict[str, int]]:
        # NOTE: 'df' argument name preserved for API compatibility
        if df is None:
            df = self._data
        if wgt_col is None:
            n = int(df.height)
            return df, {"n_in": n, "n_out": n, "n_removed": 0}
        if wgt_col not in df.collect_schema().names():
            raise _missing_column(
                wgt_col, param="wgt", detail=f"Weight column {wgt_col!r} not found in data."
            )

        n_in = int(df.height)
        w_expr = pl.col(wgt_col).cast(pl.Float64, strict=False)
        cond = w_expr.is_finite() & (w_expr > 0)
        df_clean = df.filter(cond)
        n_out = int(df_clean.height)
        n_removed = n_in - n_out

        if n_removed > 0:
            try:
                self.warn(
                    DesignWarning(
                        code=Code.INVALID_WEIGHT_ROWS_REMOVED,
                        title="Rows removed due to invalid weights",
                        detail=(f"Removed {n_removed} row(s) where {wgt_col!r} was NaN/inf/<=0."),
                        where="sample._remove_invalid_weight",
                        level=Severity.INFO,
                        param=wgt_col,
                        extra={"n_in": n_in, "n_out": n_out, "n_removed": n_removed},
                    )
                )
            except Exception:
                pass
        return df_clean, {"n_in": n_in, "n_out": n_out, "n_removed": n_removed}

    # ════════════════════════════════════════════════════════════════════════
    # FACET ACCESSORS (subsystems)
    # ════════════════════════════════════════════════════════════════════════
    @property
    def weighting(self) -> Weighting:
        from svy.weighting import Weighting

        return Weighting(self)

    @property
    def wrangling(self) -> Wrangling:
        from svy.wrangling import Wrangling

        return Wrangling(self)

    @property
    def sampling(self) -> Sampling:
        from svy.sampling import Sampling

        return Sampling(self)

    @property
    def estimation(self) -> Estimation:
        from svy.estimation import Estimation

        # Retain the instance. `Estimation` carries caches of the factorized
        # design (stratum/PSU code arrays, unique-label metadata, prepared design
        # info) that are already guarded on `_data_version`, but handing out a
        # fresh object per attribute access threw them away before they could
        # ever be reused — so every `sample.estimation.mean(...)` re-derived the
        # whole design. Those caches invalidate themselves whenever
        # `__setattr__` bumps `_data_version` on a data/design rebind, so a
        # retained instance can never serve stale arrays.
        #
        # The identity check is what makes this safe across forks: `_replace_data`
        # builds a derived Sample with `copy.copy`, which carries this `__dict__`
        # entry over verbatim. Without the check the fork would answer with an
        # `Estimation` still bound to its parent, and estimate the parent's data.
        est = self.__dict__.get("_estimation_api")
        if est is None or est._sample is not self:
            est = Estimation(self)
            self.__dict__["_estimation_api"] = est
        return est

    @property
    def categorical(self) -> Categorical:
        from svy.categorical import Categorical

        return Categorical(self)

    @property
    def glm(self) -> GLM:
        from svy.glm import GLM

        return GLM(self)

    # ════════════════════════════════════════════════════════════════════════
    # CORE PROPERTIES (data, design, metadata)
    # ════════════════════════════════════════════════════════════════════════
    @property
    def data(self) -> DF:
        """The user's columns and the design's (``design.columns()``), as a copy.

        svy's derived bookkeeping (the row index, the design keys and the
        singleton variance columns) is rebuilt from these and is not shown.
        """
        return self._without_bookkeeping(self._data.clone())

    @property
    def design(self) -> Design:
        """Return a defensive copy to avoid external mutation of internal design."""
        self._sync_parts()
        return copy.deepcopy(self._design)

    @property
    def rep_wgts(self) -> RepWgts | None:
        """The replicate-weight specification, or None for a Taylor design.

        The same object as ``sample.design.rep_wgts`` -- prefix, n_reps, kind,
        units, coefficients -- not the weights themselves, which are columns in
        the frame (``sample.data[sample.rep_columns]``).

        Returned directly rather than deep-copied. The copy predated the
        variants being frozen structs and was defending against a mutation the
        type now refuses outright, at ~100us per access on a 1000-replicate
        design -- while ``sample.design.rep_wgts`` handed out the original
        uncopied anyway, so it guarded one of two routes to the same object and
        made ``sample.rep_wgts is sample.design.rep_wgts`` surprisingly False.
        """
        return cast("Design", self._design).rep_wgts

    @property
    def fpc(self) -> dict[Category, Number] | Number:
        return self._fpc

    @property
    def n_records(self) -> int:
        return cast(pl.DataFrame, self._data).shape[0]

    @property
    def n_columns(self) -> int:
        names = cast(pl.DataFrame, self._data).columns
        return sum(c not in BOOKKEEPING_COLUMNS for c in names)

    @property
    def n_strata(self) -> int | None:
        if self._design.stratum is None:
            return None
        return len(self.strata)

    @property
    def n_psus(self) -> int:
        if self._design.variance_psu is None:
            return 0
        return len(self.psus)

    @property
    def singletons(self) -> pl.DataFrame:
        """The strata with a single PSU in the current data, one row each.

        Columns: the stratum and PSU columns' values, ``n`` (the stratum's
        rows) and ``handled``, how the design's rule (``svy.Singleton``)
        handles it (``center``, ``collapse -> Center``, ``pool -> __pooled__``,
        ...), null without a rule or when the rule cannot handle it (the next
        Taylor analysis then raises, naming the fix). Empty when there are none.
        """
        from svy.core.singleton import singletons_frame

        return singletons_frame(self)

    @property
    def n_singletons(self) -> int:
        """How many strata have a single PSU in the current data."""
        return self.singletons.height

    def check(self, *, limit: int = 10) -> SampleCheck:
        """Check the data against its design, one report section per design part.

        - ``weights``: null, non-finite, negative and zero weights; min, max,
          max/min, sum, Kish design effect and effective sample size.
        - ``case_id``: whether the case id is unique (within wave on a
          panel), with null ids and examples of repeated ones.
        - ``nesting``: PSU codes found in more than one stratum. svy treats a
          PSU as the (stratum, PSU) pair, as R's ``nest=TRUE`` does, so such a
          code is several clusters; the data cannot tell a reused code from a
          PSU split across strata, so this is reported, not refused.
        - ``singletons``: strata with one PSU and whether the design's
          singleton rule handles them.

        A section is None when the design does not declare that part. Nothing
        is raised on the data's content; take the sections you need.

        Parameters
        ----------
        limit : int
            How many examples a section lists.
        """
        from svy.core._check import (
            check_key,
            check_nesting,
            check_weights,
            key_values,
        )
        from svy.core.check import SampleCheck, SingletonCheck
        from svy.core.panel import case_id_cols

        data = cast(pl.DataFrame, self._data)
        if isinstance(data, pl.LazyFrame):
            data = cast(pl.DataFrame, data.collect())
        design = self._design

        weights = check_weights(data, design.wgt) if design.wgt is not None else None
        case_id = None
        if design.case_id is not None:
            keys = case_id_cols(design.case_id)
            if design.wave is not None:
                keys = [*keys, design.wave]
            case_id = check_key(data, keys, limit=limit)
        nesting = None
        singletons = None
        if design.stratum is not None and design.psu is not None:
            nesting = check_nesting(data, design.stratum, design.psu, limit=limit)
        if design.stratum is not None:
            frame = self.singletons
            singletons = SingletonCheck(
                n_singletons=frame.height,
                n_unhandled=frame.get_column("handled").null_count() if frame.height else 0,
                examples=key_values(frame.head(limit), _colspec_to_list(design.stratum)),
            )
        return SampleCheck(
            weights=weights, case_id=case_id, nesting=nesting, singletons=singletons
        )

    def domain_singletons(
        self, by: str | Sequence[str] | None = None, *, where: WhereArg = None
    ) -> pl.DataFrame:
        """Strata with several PSUs of which one holds the rows of a domain.

        A domain is a ``by`` level (the ``by`` columns' combination) within
        ``where``. These are the strata an estimate over those domains reports in
        its ``DOMAIN_SINGLETON_PSU`` finding: the rule's ``domains="standard"``
        gives them the usual domain variance, ``domains="apply"`` handles them
        as singletons. A row counts whatever its weight, as R's ``subset()``
        keeps zero-weight rows.

        Returns one row per (domain, stratum): the ``by``, stratum and PSU
        columns (the PSU holding the domain's rows), ``n`` (the domain's rows in
        the stratum) and ``n_psus`` (the stratum's PSUs in the sample).
        """
        from svy.core.singleton import domain_singletons_frame

        return domain_singletons_frame(self, by, where)

    def __getattr__(self, name: str) -> Any:
        # Reached only for names that are not attributes.
        if name == "singleton":
            from svy.errors._singleton import SingletonAPIRemoved

            raise SingletonAPIRemoved.accessor()
        if name in _REMOVED_LABEL_API:
            from svy.errors._label import LabelAPIRemoved

            raise LabelAPIRemoved.replaced(where=f"Sample.{name}", use=_REMOVED_LABEL_API[name])
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        from svy.errors._api import UnknownNameError, public_names

        raise UnknownNameError.unknown(
            owner="Sample", label="sample", name=name, available=public_names(type(self))
        )

    @property
    def deff_w(self) -> DomainScalarMap | Number:
        _dw = self._data
        if self._design.wgt is None:
            w = np.ones(_dw.shape[0])
        else:
            w = _dw[self._design.wgt].to_numpy()
        return kish_deff(w)

    @property
    def strata(self):
        if self._design.stratum is None:
            return pl.DataFrame()
        else:
            strata = _colspec_to_list(self._design.stratum)
            return self._data.select(strata).unique().sort(by=strata)

    @property
    def psus(self):
        if self._design.variance_psu is None:
            return pl.DataFrame()
        else:
            strata = _colspec_to_list(self._design.stratum)
            psus = _colspec_to_list(self._design.variance_psu)
            strata_psus = strata + psus
            return self._data.select(strata_psus).unique().sort(by=strata_psus)

    @property
    def ssus(self):
        if self._design.ssu is None:
            return pl.DataFrame()
        else:
            strata = _colspec_to_list(self._design.stratum)
            psus = _colspec_to_list(self._design.psu)
            ssus = _colspec_to_list(self._design.ssu)
            strata_psus_ssus = strata + psus + ssus
            return self._data.select(strata_psus_ssus).unique().sort(by=strata_psus_ssus)

    @property
    def dtypes(self) -> dict[str, str]:
        """
        Column data types as simplified strings.

        Returns a dict mapping column names to type strings:
        - "int" for integers
        - "float" for floats
        - "str" for strings
        - "bool" for booleans
        - "datetime" for temporal types
        - "categorical" for categorical/enum types

        Examples
        --------
        >>> sample.dtypes
        {'age': 'int', 'income': 'float', 'name': 'str', 'employed': 'bool'}
        """
        import polars as pl

        type_map = {}
        for col, dtype in self._data.schema.items():
            if col in BOOKKEEPING_COLUMNS:
                continue
            base = dtype.base_type()
            if base.is_integer():
                type_map[col] = "int"
            elif base.is_float():
                type_map[col] = "float"
            elif base == pl.Boolean:
                type_map[col] = "bool"
            elif base == pl.String:
                type_map[col] = "str"
            elif base == pl.Categorical or base == pl.Enum:
                type_map[col] = "categorical"
            elif base.is_temporal():
                type_map[col] = "datetime"
            else:
                type_map[col] = str(dtype)
        return type_map

    @property
    def warnings(self) -> WarningStore:
        # Findings of derived state (the singleton rule applied to the data)
        # are recorded when it is derived.
        self._sync_parts()
        return self._warnings

    # ════════════════════════════════════════════════════════════════════════
    # METADATA ACCESS (MetadataStore)
    # ════════════════════════════════════════════════════════════════════════

    @property
    def n_reps(self) -> int | None:
        """Replicate count, or None for a Taylor design.

        Sits alongside ``n_strata`` and ``n_psus``, which lift the same kind of
        design fact onto the sample.
        """
        return cast("Design", self._design).n_reps

    @property
    def rep_columns(self) -> list[str]:
        """The replicate weight columns, resolved against this frame.

        ``rep_wgts.columns`` generates names from ``prefix`` and ``n_reps``
        alone, so it answers ``REP1`` for a file holding ``REP001`` -- it cannot
        see the zero-padding without the data. This resolves padding and casing
        from the frame, and is the same key order as :attr:`rep_coefs`.

        Empty when the design carries no replicate weights.
        """
        rw = cast("Design", self._design).rep_wgts
        if rw is None:
            return []
        return rw.columns_from_data(list(cast(pl.DataFrame, self._data).columns))

    @property
    def rep_coefs(self) -> dict[str, float]:
        """The variance coefficient applied to each replicate, by column name.

        >>> sample.rep_coefs
        {'jk1': 0.6667, 'jk2': 0.6667, 'jk3': 0.6667, 'jk4': 0.5, ...}

        Keyed by the actual column, not the replicate index, because the index
        alone is what a reader has to trust rather than check -- and for an
        unbalanced JKn the assignment is the whole answer: the same coefficients
        against a different order give a different standard error.

        This lives on ``Sample`` rather than on ``rep_wgts`` because only the
        frame resolves the column names. A design declaring ``prefix="REP"``
        against a file shipping ``REP001..REP200`` knows the count but not the
        padding, so the struct alone would key this on ``REP1`` and be
        confidently wrong.

        Empty when the design carries no replicate weights. Raises whatever
        ``coefficients()`` raises -- a declared JKn with nothing to derive from
        refuses here too, rather than reporting a number it does not have.
        """
        rw = cast("Design", self._design).rep_wgts
        if rw is None:
            return {}
        cols = rw.columns_from_data(list(cast(pl.DataFrame, self._data).columns))
        return dict(zip(cols, rw.coefficients()))

    @property
    def meta(self) -> MetadataStore:
        """Access variable metadata registry."""
        return self._metadata

    # ════════════════════════════════════════════════════════════════════════
    # METADATA CONVENIENCE METHODS
    # ════════════════════════════════════════════════════════════════════════

    def set_var_label(self, var: str, label: str) -> Self:
        """
        Set the variable label (question text) for a variable.

        Parameters
        ----------
        var : str
            Variable name.
        label : str
            The label text.

        Returns
        -------
        Self
            For method chaining.

        Examples
        --------
        >>> svy.set_var_label("q1", "How satisfied are you with our service?")
        """
        self._metadata.set_var_label(var, label)
        return self

    def set_var_labels(self, **labels: str) -> Self:
        """
        Set variable labels for multiple variables.

        Parameters
        ----------
        **labels : str
            Mapping of variable name to label text.

        Returns
        -------
        Self
            For method chaining.

        Examples
        --------
        >>> svy.set_var_labels(
        ...     q1="How satisfied are you?",
        ...     q2="Would you recommend us?",
        ...     age="What is your age?",
        ... )
        """
        self._metadata.set_var_labels(**labels)
        return self

    def set_value_labels(self, var: str, labels: dict[Category, str]) -> Self:
        """
        Set value labels (code → display text) for a variable.

        Parameters
        ----------
        var : str
            Variable name.
        labels : dict[Category, str]
            Mapping of codes to display labels.

        Returns
        -------
        Self
            For method chaining.

        Examples
        --------
        >>> svy.set_value_labels("gender", {1: "Male", 2: "Female", 3: "Other"})
        """
        self._metadata.set_value_labels(var, labels)
        return self

    def use_scheme(self, var: str, concept: str) -> Self:
        """
        Link a variable to a label scheme in the catalog.

        Parameters
        ----------
        var : str
            Variable name.
        concept : str
            The concept identifier in the catalog (e.g., "agreement", "yes_no").

        Returns
        -------
        Self
            For method chaining.

        Examples
        --------
        >>> svy.use_scheme("q1", "satisfaction")
        """
        self._metadata.set_scheme(var, concept)
        return self

    # ════════════════════════════════════════════════════════════════════════
    # MUTATOR / ACCESSOR METHODS (schema, data, design)
    # ════════════════════════════════════════════════════════════════════════
    def set_type(self, col: str, mtype: MeasurementType) -> "Sample":
        """Set the measurement type for a column."""
        self._metadata.set_type(col, mtype)
        return self

    def set_categories(
        self, col: str, categories: Sequence, *, ordered: bool | None = None
    ) -> "Sample":
        """Set valid categories for a column."""
        self._metadata.set_categories(col, categories, ordered=ordered)
        return self

    def _refresh_internal_state(self) -> None:
        """Rebuild the internal concat columns, singleton detection and
        design validation after the data or design is replaced.

        Mirrors the tail of ``__init__``: without this, mutators left the
        stale (or missing) design key columns and skipped singleton/validity
        checks entirely.
        """
        # Built afresh: _concatenate_cols keeps a concat column that already
        # exists, which after a design edit would describe the old strata.
        local_data = self._drop_internal_concat(cast(pl.DataFrame, self._data))
        if local_data is not self._data:
            self._data = local_data
        if self._design is not None and any(
            getattr(self._design, f, None) for f in ("stratum", "variance_psu", "ssu")
        ):
            local_data, (_, stratum_cols, psu_cols, ssu_cols) = (
                self._create_concatenated_cols_from_lists(
                    data=local_data,
                    design=self._design,
                    by=None,
                    null_token="__Null__",
                )
            )
            self._internal_design = self._key_names(stratum_cols, psu_cols, ssu_cols)
            self._data = local_data
        else:
            self._internal_design = self._key_names()
        self._validate_design()
        self._sync_parts(force=True)

    def set_data(self, data: pl.DataFrame) -> Self:
        """Replace the data, keeping existing metadata and inferring new columns'.

        The weights, replicate weights and record columns of the design and
        its history must keep their values (``WEIGHT_OVERWRITE``), and the rows
        must stay the same when the sample has lineage (``DATA_ROWS_CHANGED``).
        """
        self._install_data(data, where="set_data", align=False)
        return self

    def update_data(self, data: pl.DataFrame) -> Self:
        """Replace the data and align metadata to it; checked as ``set_data``."""
        self._install_data(data, where="update_data", align=True)
        return self

    # ════════════════════════════════════════════════════════════════════════
    # DESIGN HISTORY
    # ════════════════════════════════════════════════════════════════════════
    def _push_design(self, previous: Design | None = None) -> None:
        """Record the design being replaced.

        Called once per user-visible replacement -- a weighting method that
        updates the design weights, ``set_design``, ``update_design``,
        ``use_weight`` -- and deliberately NOT from ``__setattr__``, which sees
        every internal rebind: a single ``poststratify()`` writes ``_design``
        twice (weight, then replicate weights) on top of the internal-state
        refreshes, so hooking there would record bookkeeping as lineage.

        The tuple is immutable, so ``_replace_data``'s ``copy.copy`` propagates
        it correctly without the deep copies the mutable stores need, and a
        fork diverges from its parent on its own.
        """
        design = self._design if previous is None else previous
        if design is not None:
            # Tolerant read: history is descriptive and never computed from, so
            # a Sample built by a path that bypasses __init__ should lose its
            # lineage rather than break the operation.
            self._design_history = (*getattr(self, "_design_history", ()), design)

    @property
    def design_history(self) -> tuple[Design, ...]:
        """Every design this sample has had, oldest first, current last.

        Each snapshot carries its own ``wgt_adjustment``, so the chain of
        designs is the chain of adjustments -- which is what makes keeping a
        single record on ``Design`` lossless rather than lossy.
        """
        self._sync_parts()
        return (*getattr(self, "_design_history", ()), self._design)

    def set_design(self, design: Design) -> Self:
        """Replace the entire Design."""
        self._replace_design(design)
        return self

    def _replace_design(self, design: Design) -> None:
        """Install ``design`` and rebuild internal state, or leave the sample
        exactly as it was when the new design does not fit the data."""
        saved = (
            self._design,
            self._data,
            self._internal_design,
            getattr(self, "_design_history", ()),
            getattr(self, "_singletons", None),
            getattr(self, "_singleton_result", None),
        )
        self._push_design()
        self._design = design
        try:
            self._refresh_internal_state()
        except Exception:
            (
                self._design,
                self._data,
                self._internal_design,
                self._design_history,
                self._singletons,
                self._singleton_result,
            ) = saved
            raise

    def update_design(self, **kwargs) -> Self:
        """Update selected Design fields in place.

        ``wgt=X`` points the design at X and keeps what depends on the weight
        consistent with it, for whatever is not passed explicitly: on the
        current weight the record and replicate weights are kept; on a weight an
        earlier design produced (still in the data) that design's record and
        replicates come back; on any other column there is no record, and the
        replicate weights are dropped with a warning unless ``rep_wgts=`` is
        passed. The singleton rule stays and applies to the new strata;
        ``singleton=`` declares or replaces it.
        """
        # A weight the data does not have fails before anything, the
        # replicate-reset warning included, is acted on.
        wgt = kwargs.get("wgt")
        if isinstance(wgt, str) and wgt not in cast(pl.DataFrame, self._data).columns:
            raise _missing_column(
                wgt, param="wgt", detail=f"Design references columns not found in data: [{wgt!r}]"
            )
        with findings_to(self):
            new = self._design.update(**self._with_restored_record(kwargs))
        self._replace_design(new)
        return self

    def _with_restored_record(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Fill the parts that go with a weight from an earlier design on ``kwargs["wgt"]``.

        Weighting never overwrites a column, so a weight this sample produced
        earlier is still described by the record and replicates it was made
        with, provided their columns are all still in the data. The most recent
        such design wins. Explicit arguments are never overridden.
        """
        if "wgt" not in kwargs or kwargs["wgt"] == self._design.wgt:
            return kwargs
        follows = [p.name for p in _dp.registered() if p.follows_weight]
        if all(name in kwargs for name in follows):
            return kwargs
        wgt = kwargs["wgt"]
        data_columns = cast(pl.DataFrame, self._data).columns
        present = set(data_columns)
        for prior in reversed(getattr(self, "_design_history", ())):
            if prior.wgt != wgt:
                continue
            if all(c in present for c in prior.columns(data_columns=data_columns)):
                return {**{name: prior._parts.get(name) for name in follows}, **kwargs}
        return kwargs

    # ════════════════════════════════════════════════════════════════════════
    # USE (public) to facilitate experimentation
    # ════════════════════════════════════════════════════════════════════════

    def use_weight(self, wgt: str) -> "Sample":
        """
        Return a new Sample instance using the specified weight column.

        This method creates a lightweight copy (view) of the Sample. The underlying
        data is shared, but the active design is updated to use the new weight.
        This is useful for sensitivity analysis or comparing different weights
        without mutating the original sample.

        Args:
            weight_column: The name of the column to use as the new weight.

        Returns:
            A new Sample instance with the updated weight.

        Raises:
            ValueError: If the weight column is not found in the data.
            TypeError: If the weight column is not numeric.
        """
        # 1. Validate the new weight column
        if wgt not in self._data.columns:
            raise _missing_column(
                wgt, param="wgt", detail=f"Weight column {wgt!r} not found in data."
            )

        # Check if it is numeric (using the schema or dtypes)
        dtype = self._data.schema[wgt]
        if dtype not in INTEGER_DTYPES and dtype not in FLOAT_DTYPES:
            raise DataError.TypeError(
                title="Column is not numeric",
                detail=f"Weight column {wgt!r} must be numeric; got {dtype}.",
                code=Code.WEIGHT_NOT_NUMERIC,
                where="Sample",
                param="wgt",
                got=str(dtype),
            )

        # 2. Create a lightweight copy of the current sample
        # _replace_data duplicates the Sample shell without duplicating the
        # heavy _data DataFrame, while isolating mutable state (metadata,
        # warnings, internal design map) so edits on the derived sample do
        # not mutate the original.
        new_sample = self._replace_data(self._data)

        # 3. Update the design in the new sample
        # We must deepcopy the design so we don't mutate the original sample's design
        if new_sample._design is not None:
            new_sample._push_design()
            with findings_to(new_sample):
                new_sample._design = new_sample._design.update(
                    **new_sample._with_restored_record({"wgt": wgt})
                )
        else:
            # If no design existed, create a minimal one with the weight
            new_sample._design = Design(wgt=wgt)

        # 4. Return the new instance
        return new_sample

    # ════════════════════════════════════════════════════════════════════════
    # CLONE (public)
    # ════════════════════════════════════════════════════════════════════════

    def to_code(self, data: str | os.PathLike[str] | None = None) -> str:
        """
        Python source that rebuilds this sample: its design, with every setting
        that changes the estimates (replicate weights, the weight-adjustment
        record, singleton handling).

        The data is the caller's: ``data`` only points to it. A ``.parquet`` path
        adds ``data = svy.io.read_parquet(path).data``, the pair of
        ``svy.io.write_parquet(sample, path)``; without it the script expects a
        ``data`` frame. Metadata (labels) is not included.

        Examples
        --------
        >>> svy.io.write_parquet(sample, "survey.parquet")
        >>> print(sample.to_code(data="survey.parquet"))
        import svy
        <BLANKLINE>
        data = svy.io.read_parquet('survey.parquet').data
        sample = svy.Sample(data, svy.Design(stratum='region', psu='ea', wgt='w'))
        """
        lines = ["import svy", ""]
        if data is not None:
            path = os.fspath(data)
            if not path.lower().endswith(".parquet"):
                raise DesignError.ValueError(
                    title="to_code reads parquet only",
                    detail=f"data= points to {path!r}, which is not a .parquet file.",
                    code=Code.TO_CODE_DATA_NOT_PARQUET,
                    where="Sample.to_code",
                    param="data",
                    got=path,
                    hint="Save the data with svy.io.write_parquet(sample, 'survey.parquet') "
                    "and pass that path, or pass nothing and define `data` yourself.",
                )
            lines.append(f"data = svy.io.read_parquet({path!r}).data")
        args = self.design._code_args()
        if any("datetime." in a for a in args):
            lines.insert(0, "import datetime")
        one_line = f"sample = svy.Sample(data, svy.Design({', '.join(args)}))"
        if len(one_line) <= _CODE_WIDTH:
            lines.append(one_line)
        else:
            lines += ["sample = svy.Sample(", "    data,", "    svy.Design("]
            lines += [f"        {a}," for a in args]
            lines += ["    ),", ")"]
        return "\n".join(lines) + "\n"

    def clone(
        self: Self,
        *,
        data: pl.DataFrame | None | _MissingType = _MISSING,
        design: Design | None | _MissingType = _MISSING,
        rep_wgts: RepWeights | None | _MissingType = _MISSING,
        catalog: LabellingCatalog | None | _MissingType = _MISSING,
    ) -> Sample:
        if data is _MISSING:
            src_data: pl.DataFrame | None = self._data
        else:
            src_data = cast(pl.DataFrame | None, data)

        if design is _MISSING:
            src_design: Design | None = self._design
        else:
            src_design = cast(Design | None, design)

        if catalog is _MISSING:
            src_catalog = self._metadata.catalog
        else:
            src_catalog = cast("LabellingCatalog | None", catalog)

        _fallback = self._data
        if src_data is None:
            src_data = self._without_bookkeeping(_fallback)
        elif data is _MISSING:
            src_data = self._without_bookkeeping(src_data)
        new_data: pl.DataFrame = src_data.clone()
        new_design: Design | None = copy.deepcopy(src_design) if src_design is not None else None
        if data is not _MISSING and data is not None:
            # The clone carries this sample's history, so a new frame is held
            # to the same weight lineage as set_data.
            self._refuse_bookkeeping(new_data.columns, where="clone")
            self._check_data_lineage(new_data, where="clone")

        s = Sample(new_data, new_design, catalog=src_catalog)

        if rep_wgts is not _MISSING:
            s._design = s._design.update(rep_wgts=rep_wgts)  # type: ignore[arg-type]

        # Copy metadata from original
        for var in self._metadata:
            meta = self._metadata.get(var)
            if meta is not None and var in s._data.columns:
                s._metadata.set(var, meta)

        s._check_rep_wgts_against_df(s._design.rep_wgts)
        s._fpc = copy.deepcopy(self._fpc)
        # A clone is the same sample with a new frame, so its lineage carries.
        s._design_history = self._design_history
        return s

    # ════════════════════════════════════════════════════════════════════════
    # DISPLAY UTILITIES (data/records)
    # ════════════════════════════════════════════════════════════════════════
    def show_data(
        self,
        columns: ColumnsArg = None,
        *,
        where: WhereArg = None,
        n: int | None = 5,
        offset: int = 0,
        order_by: OrderByArg = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        nulls_last: bool = False,
        rstate: object | None = None,
    ) -> pl.DataFrame:
        """
        Return a slice of the sample data as a plain Polars DataFrame.

        Parameters
        ----------
        columns : str | Sequence[str] | None
            Columns to include. None returns all columns.
        where : filter expression, optional
            Row filter: dict, list of expressions, Polars Expr, or None.
            When provided, only matching rows are considered before
            ordering and slicing.
        n : int | None
            Maximum number of rows to return. None returns all rows.
        offset : int
            Number of rows to skip before returning results.
        order_by : str | Sequence[str] | None
            Column(s) to sort by before slicing.
        order_type : "ascending" | "descending" | "random"
            Controls output order:

            * ``"ascending"`` / ``"descending"`` — sort by ``order_by``.
              Ignored when ``order_by`` is None.
            * ``"random"`` without ``order_by`` — full random shuffle.
            * ``"random"`` with ``order_by`` — sort by ``order_by``, then
              shuffle within each group of equal values.
        nulls_last : bool
            Place null values at the end when sorting. Ignored for "random".
        rstate : random state
            Seed for reproducibility when ``order_type="random"``.

        Returns
        -------
        pl.DataFrame

        Examples
        --------
        >>> sample.show_data(columns=["hid", "tot_exp"], n=10)
        >>> sample.show_data(where=svy.col("urbrur") == "Urban", n=5)
        >>> sample.show_data(order_by="tot_exp", order_type="descending", n=10)
        >>> sample.show_data(order_type="random", n=7, rstate=42)
        """
        with log_step(
            log,
            "show_data",
            n=n,
            offset=offset,
            order_by=order_by,
            order_type=order_type,
            nulls_last=nulls_last,
            columns=columns if isinstance(columns, str) else (len(columns) if columns else None),
        ):
            local_data = self.data

            # ── Validate n and offset ──────────────────────────────────────
            if n is not None and n < 0:
                raise DesignError.ValueError(
                    title="Invalid row count",
                    detail="Parameter 'n' must be a non-negative integer.",
                    code=Code.INVALID_N,
                    where="sample.show_data",
                    param="n",
                    got=n,
                )
            if offset < 0:
                raise DesignError.ValueError(
                    title="Invalid offset",
                    detail="Offset must be non-negative.",
                    code=Code.INVALID_OFFSET,
                    where="sample.show_data",
                    param="offset",
                    got=offset,
                )

            # ── Validate order_type ────────────────────────────────────────
            allowed_order = ("ascending", "descending", "random")
            if order_type not in allowed_order:
                raise DesignError.TypeError(
                    title="Invalid order type",
                    detail=f"'order_type' must be one of {allowed_order}.",
                    code=Code.INVALID_ORDER_TYPE,
                    where="sample.show_data",
                    param="order_type",
                    expected=allowed_order,
                    got=order_type,
                )

            # ── Build filter predicate ─────────────────────────────────────
            predicate_pl: pl.Expr | None = None
            try:
                if where is None:
                    predicate_pl = None
                elif isinstance(where, Mapping):
                    preds = []
                    for k, v in where.items():
                        if k not in local_data.columns:
                            raise DesignError.KeyError(
                                title="Filter column not found",
                                detail=f"Column {k!r} not in data.",
                                code=Code.MISSING_FILTER_COLUMN,
                                where="sample.show_data",
                                got=k,
                            )
                        if isinstance(v, (list, tuple, set)) and not isinstance(v, (str, bytes)):
                            if len(v) == 0:
                                raise DesignError.ValueError(
                                    title="Empty membership filter",
                                    detail=f"Value for {k!r} is empty.",
                                    code=Code.EMPTY_IN_VALUES,
                                    where="sample.show_data",
                                    param=str(k),
                                )
                            preds.append(pl.col(k).is_in(list(v)))
                        else:
                            preds.append(pl.col(k) == v)
                    if preds:
                        acc = preds[0]
                        for p in preds[1:]:
                            acc = acc & p
                        predicate_pl = acc
                elif isinstance(where, (list, tuple)) and not isinstance(where, (str, bytes)):
                    if where:
                        compiled = []
                        for e in where:
                            if hasattr(e, "_e"):
                                compiled.append(to_polars_expr(e))
                            elif isinstance(e, pl.Expr):
                                compiled.append(e)
                            else:
                                raise DesignError.TypeError(
                                    title="Unsupported filter element",
                                    detail=f"Got {type(e)}.",
                                    code=Code.UNSUPPORTED_FILTER_EXPR,
                                    where="sample.show_data",
                                )
                        acc2 = compiled[0]
                        for p in compiled[1:]:
                            acc2 = acc2 & p
                        predicate_pl = acc2
                elif hasattr(where, "_e") or isinstance(where, pl.Expr):
                    predicate_pl = to_polars_expr(where) if hasattr(where, "_e") else where
                else:
                    raise DesignError.TypeError(
                        title="Unsupported filter",
                        detail=f"Type {type(where)} not supported.",
                        code=Code.UNSUPPORTED_WHERE,
                        where="sample.show_data",
                    )
            except SvyError:
                raise
            except Exception as ex:
                raise DesignError.RuntimeError(
                    title="Failed to build filter",
                    detail=str(ex),
                    code=Code.FILTER_BUILD_FAILED,
                    where="sample.show_data",
                ) from ex

            # ── Apply filter ───────────────────────────────────────────────
            out: pl.DataFrame = local_data
            if predicate_pl is not None:
                out = out.filter(predicate_pl)

            # ── Select columns ─────────────────────────────────────────────
            try:
                want_cols = list(_normalize_columns_arg(data=out, columns=columns))
            except ValueError as ex:
                raise DesignError.KeyError(
                    title="Column(s) not found",
                    detail=str(ex),
                    code=Code.MISSING_COLUMNS,
                    where="sample.show_data",
                    param="columns",
                    got=columns,
                ) from ex

            missing = [c for c in want_cols if c not in out.columns]
            if missing:
                raise DesignError.KeyError(
                    title="Column(s) not found",
                    detail=f"Missing: {', '.join(map(repr, missing))}.",
                    code=Code.MISSING_COLUMNS,
                    where="sample.show_data",
                    got=missing,
                )

            out = cast(pl.DataFrame, out.select(want_cols))

            # ── Validate order_by columns ──────────────────────────────────
            sort_cols: list[str] | None = None
            if order_by is not None:
                sort_cols = [order_by] if isinstance(order_by, str) else list(order_by)
                miss_sort = [c for c in sort_cols if c not in out.columns]
                if miss_sort:
                    raise DesignError.KeyError(
                        title="Sort column(s) not found",
                        detail=f"Missing in selection: {', '.join(map(repr, miss_sort))}.",
                        code=Code.MISSING_SORT_COLUMNS,
                        where="sample.show_data",
                        got=miss_sort,
                    )

            if n is None:
                n = out.height

            seed = seed_from_random_state(advance_generator(rstate))  # type: ignore[arg-type]

            # ── Apply ordering ─────────────────────────────────────────────
            if order_type == "random":
                if sort_cols is not None:
                    # Sort by order_by, then shuffle within each group
                    out = (
                        out.with_columns(
                            pl.arange(0, pl.len())
                            .shuffle(seed=seed)
                            .over(sort_cols)
                            .alias("_shuffle_col")
                        )
                        .sort(*sort_cols, "_shuffle_col")
                        .drop("_shuffle_col")
                    )
                else:
                    out = out.sample(fraction=1.0, shuffle=True, seed=seed)
            elif sort_cols is not None:
                out = out.sort(
                    by=sort_cols,
                    descending=(order_type == "descending"),
                    nulls_last=nulls_last,
                    maintain_order=True,
                )

            # ── Apply offset and limit ─────────────────────────────────────
            try:
                if offset:
                    out = out.slice(offset, n)
                else:
                    out = out.head(n)
            except Exception as e:
                msg = str(e).lower()
                if "with_replacement=false" in msg or "not enough rows" in msg:
                    raise DesignError.RuntimeError(
                        title="Slicing failed",
                        detail=str(e),
                        code=Code.SLICE_FAILED,
                        where="sample.show_data",
                        param="n",
                        got=n,
                        hint=("Requested more rows than available after filtering and offset."),
                    ) from e
                raise

            return cast(pl.DataFrame, out)

    # ════════════════════════════════════════════════════════════════════════
    # UI HELPERS (printing/describe hygiene)
    # ════════════════════════════════════════════════════════════════════════
    @property
    def internal_columns(self) -> list[str]:
        """The columns of ``sample.data`` that svy made, not the user.

        Today these are the weight-adjustment record's snapshots (the cells of
        a poststratification or raking, the auxiliaries of a calibration),
        named ``__svy_*``. The design needs them: keep them when saving data
        the design must work with again, and leave them out when showing the
        data. svy's other bookkeeping (the row index, design keys) is never in
        ``sample.data``.
        """
        return [
            c
            for c in cast(pl.DataFrame, self._data).columns
            if c.startswith(SVY_OWN_PREFIX) and c not in BOOKKEEPING_COLUMNS
        ]

    def _hidden_columns_for_ui(self) -> set[str]:
        """Columns that should never appear in user-facing prints (describe, etc.)."""
        return {
            c for c in cast(pl.DataFrame, self._data).columns if c in BOOKKEEPING_COLUMNS
        } | set(self.internal_columns)

    # ════════════════════════════════════════════════════════════════════════
    # DESCRIPTIVE STATISTICS (schema-aware)
    # ════════════════════════════════════════════════════════════════════════
    def describe(
        self,
        columns: Sequence[str] | None = None,
        *,
        by: str | Sequence[str] | None = None,
        weighted: bool = False,
        weight_col: str | None = None,
        drop_nulls: bool = True,
        top_k: int | None = 10,
        percentiles: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    ) -> DescribeResult:
        """
        Compute a typed description of columns based on the current Schema.

        Internal, concatenated design columns (e.g., stratum/psu/ssu with the internal
        suffix) and the synthetic row index are excluded from the description.

        Parameters
        ----------
        by : str | Sequence[str] | None
            Describe each group of these columns (crossed when several): every
            item carries ``by`` and ``by_level``, and ``to_polars()`` has a
            column per ``by`` variable. A null is a group of its own. This is
            where counts per group come from: a categorical column's
            ``levels``, or ``n`` and ``sum`` of a numeric one, per group.
        top_k : int | None
            How many levels a categorical or text column lists; None lists
            them all.
        """
        # Resolve default weight column from the active design if requested
        if weighted and weight_col is None:
            w = getattr(self._design, "wgt", None)
            weight_col = w if isinstance(w, str) else None

        # Build the hidden/internal columns set using the UI helper
        hidden = self._hidden_columns_for_ui()

        by_cols = self._to_cols(by) if by is not None else []
        absent = [c for c in by_cols if c not in self._data.columns]
        if absent:
            raise DesignError.missing_columns(
                where="Sample.describe",
                param="by",
                missing=absent,
                available=[c for c in self._data.columns if c not in hidden],
            )
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise DesignError.invalid_type(
                where="Sample.describe",
                param="top_k",
                got=top_k,
                expected="a positive int or None",
            )

        # Resolve the final column list, excluding hidden/internal ones and by=
        if columns is None:
            cols = [c for c in self._data.columns if c not in hidden and c not in by_cols]
        else:
            cols = [
                c for c in _colspec_to_list(columns) if c in self._data.columns and c not in hidden
            ]

        if not cols:
            raise DataError.invalid_value(
                where="Sample.describe",
                param="columns",
                got=columns,
                detail="No visible columns to describe after excluding internal design columns.",
                hint="columns= names data columns; design and svy's own columns are left out.",
            )

        # Keep schema aligned just in case data changed
        _desc_data = self._data
        self._metadata.infer_from_dataframe(_desc_data, overwrite=False)

        return run_describe(
            df=_desc_data,
            metadata=self._metadata,
            columns=cols,
            weighted=weighted,
            weight_col=weight_col,
            drop_nulls=drop_nulls,
            top_k=top_k,
            percentiles=percentiles,
            by=by_cols or None,
        )

    # ════════════════════════════════════════════════════════════════════════
    # WARNING API (record non-fatal issues)
    # ════════════════════════════════════════════════════════════════════════
    def warn(self, finding: SvyWarning) -> SvyWarning:
        """Record ``finding`` on this sample and raise it, unless it is INFO or a repeat."""
        w = finding
        w.state = getattr(self, "_data_version", None)
        collect_finding(w)
        # One rule for findings: recorded, and raised once at the user's line.
        # A repeat the store suppresses is not raised again, and INFO entries
        # (audit records) are recorded only.
        if self._warnings.add(w) and w.level >= Severity.WARNING:
            from svy.core.design import _user_stacklevel

            warnings.warn(w, stacklevel=_user_stacklevel())
        return w
