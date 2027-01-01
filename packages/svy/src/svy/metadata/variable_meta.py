# src/svy/core/variable_meta.py
"""
Unified variable metadata system for svy.

This module provides a comprehensive metadata model that unifies:
- Variable labels (question text)
- Value labels (code → display text mappings)
- Measurement types (nominal, ordinal, continuous, etc.)
- Missing value definitions (with semantic kinds)

The core types are:
- VariableMeta: Complete metadata for a single variable
- SchemeRef: Lazy reference to a catalog scheme
- ResolvedLabels: Cached, ready-to-use labels for display (internal)
- MetadataStore: Per-Sample registry with resolution and caching
"""

from __future__ import annotations

import logging
import math

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Mapping, Self, TypeVar

import msgspec
import polars as pl

from msgspec.structs import asdict, force_setattr


if TYPE_CHECKING:
    from svy.metadata.labels import CategoryScheme, LabellingCatalog

from svy.core.enumerations import MeasurementType, MetadataSource
from svy.core.types import Category
from svy.errors import Code, LabelError


log = logging.getLogger(__name__)


# =============================================================================
# Helper functions
# =============================================================================


def _is_nan(x: object) -> bool:
    """Check if value is NaN (float or numpy)."""
    try:
        return math.isnan(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _normalize_codes(codes: Iterable[Category] | None) -> frozenset[Category]:
    """Convert codes iterable to frozenset, handling None."""
    if codes is None:
        return frozenset()
    return frozenset(codes)


# =============================================================================
# ValueLabel: one code and its display text
# =============================================================================


class ValueLabel(msgspec.Struct, frozen=True):
    """One code and the text shown for it.

    A *pair*, not an entry in a ``dict[Category, str]``. JSON object keys are
    always strings, so a Category-keyed dict returns ``{"1": "Male"}`` for
    ``{1: "Male"}`` — silently, with no error, and every join against an
    integer-coded column then misses. Holding the code as a value keeps its
    type through serialization by any route.

    This is the same shape, and the same reason, as ``CategoryScheme``'s
    ``SchemeEntry`` and svy-spec's ``ChoiceOption``.
    """

    code: Category
    label: str


def _coerce_labels(value) -> tuple[ValueLabel, ...] | None:
    """Accept a dict, pairs, or ValueLabels; store pairs.

    The dict is authoring sugar — ``{1: "Male"}`` reads better than a list of
    structs — and never reaches serialization, so it carries none of the risk.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        return tuple(ValueLabel(code=c, label=lbl) for c, lbl in value.items())
    return tuple(v if isinstance(v, ValueLabel) else ValueLabel(*v) for v in value)


class UserMissing(msgspec.Struct, frozen=True):
    """The codes a file declares as missing: single values, a range, or both."""

    na_values: tuple[Category, ...] = ()
    na_range: tuple[float, float] | None = None


_StructT = TypeVar("_StructT", bound=msgspec.Struct)


def _clone_struct(struct: _StructT, overrides: dict[str, Any]) -> _StructT:
    """Copy a frozen struct through its constructor, so ``__post_init__`` runs.

    The structs here normalize in ``__post_init__`` — a dict of value labels
    becomes ``ValueLabel`` pairs — so a copy that skips it stores the authoring
    dict verbatim, and every later read of ``.labels`` raises ``AttributeError:
    'int' object has no attribute 'code'``.

    ``msgspec.structs.replace`` did exactly that before msgspec 0.21, which is
    why the floor is pinned there. This does not depend on that pin: the
    constructor runs the normalization by definition, on any version, and
    re-checks the invariants while it is there.
    """
    return type(struct)(**{**asdict(struct), **overrides})


# =============================================================================
# =============================================================================


# =============================================================================
# SchemeRef: Lazy reference to catalog scheme
# =============================================================================


class SchemeRef(msgspec.Struct, frozen=True):
    """
    Pointer to a LabellingCatalog scheme (resolved lazily).

    This allows VariableMeta to reference reusable label schemes
    without copying the actual labels. Resolution happens at display time.

    Parameters
    ----------
    concept : str
        The concept identifier in the catalog (e.g., "agreement", "yes_no").

    Examples
    --------
    >>> ref = SchemeRef(concept="agreement")
    >>> # Later, resolve against a catalog:
    >>> scheme = catalog.get(ref.concept)
    """

    concept: str

    def resolve(self, catalog: LabellingCatalog) -> CategoryScheme:
        """
        Resolve this reference against a catalog.

        Parameters
        ----------
        catalog : LabellingCatalog
            The catalog to resolve against.

        Returns
        -------
        CategoryScheme
            The resolved scheme.

        Raises
        ------
        LabelError
            If the concept is not found in the catalog.
        """
        return catalog.get(self.concept)


# =============================================================================
# VariableMeta: The unified variable metadata
# =============================================================================


class VariableMeta(msgspec.Struct, frozen=True):
    """
    Complete metadata for a single variable.

    This is the unified metadata model that consolidates:
    - Labels (variable label + value labels)
    - Measurement type
    - Categories/valid values
    - Missing value definitions
    - Additional metadata (unit, notes, etc.)

    Labels can be provided either:
    - Directly via `value_labels` dict
    - By reference via `scheme_ref` (resolved from a catalog)

    Parameters
    ----------
    name : str
        Column/variable name (stable identifier).
    label : str | None
        Human-readable variable label (e.g., question text).
    value_labels : dict[Category, str] | None
        Direct mapping of codes to display labels.
    scheme_ref : SchemeRef | None
        Reference to a catalog scheme (alternative to value_labels).
    mtype : MeasurementType
        The measurement level (nominal, ordinal, continuous, etc.).
    categories : tuple[Category, ...] | None
        Valid values for categorical variables (order matters for ordinal).
    unit : str | None
        Unit of measurement (e.g., "kg", "years", "$").
    notes : str | None
        Free-text notes about the variable.
    source : MetadataSource
        Where this metadata came from.
    user_missing : UserMissing | None
        The codes the file declares as missing. A record: estimates ignore it.

    Examples
    --------
    >>> # Variable with direct labels
    >>> meta = VariableMeta(
    ...     name="gender",
    ...     label="What is your gender?",
    ...     value_labels={1: "Male", 2: "Female", 3: "Other", -99: "Prefer not to say"},
    ...     mtype=MeasurementType.NOMINAL,
    ...     categories=(1, 2, 3, -99),
    ... )

    >>> # Variable referencing a catalog scheme
    >>> meta = VariableMeta(
    ...     name="q1",
    ...     label="How satisfied are you with the service?",
    ...     scheme_ref=SchemeRef(concept="satisfaction"),
    ...     mtype=MeasurementType.ORDINAL,
    ... )
    """

    name: str
    label: str | None = None
    #: ``(code, label)`` pairs. A dict is accepted when constructing and
    #: coerced; ``labels`` gives the mapping back for lookup. Pairs because a
    #: Category-keyed dict does not survive JSON — see ``ValueLabel``.
    value_labels: tuple[ValueLabel, ...] | None = None
    scheme_ref: SchemeRef | None = None
    mtype: MeasurementType | None = MeasurementType.STRING  # None: not known without the data
    categories: tuple[Category, ...] | None = None
    unit: str | None = None
    notes: str | None = None
    source: MetadataSource = MetadataSource.INFERRED
    user_missing: UserMissing | None = None

    def __post_init__(self) -> None:
        """Coerce labels to pairs; a variable cannot have both sources."""
        force_setattr(self, "value_labels", _coerce_labels(self.value_labels))
        if self.value_labels is not None and self.scheme_ref is not None:
            raise LabelError.ValueError(
                title="Two sources of value labels",
                detail=f"Variable {self.name!r}: cannot specify both value_labels and scheme_ref",
                code=Code.LABEL_SOURCE_CONFLICT,
                where="VariableMeta",
                param="value_labels",
                hint="Give the labels inline or point to a catalog scheme, not both.",
            )

    @property
    def labels(self) -> dict[Category, str]:
        """The value labels as a mapping, for lookup. Empty when unset."""
        return {vl.code: vl.label for vl in self.value_labels or ()}

    @property
    def has_labels(self) -> bool:
        """Check if this variable has labels (direct or by reference)."""
        return self.value_labels is not None or self.scheme_ref is not None

    @property
    def is_categorical(self) -> bool:
        """Check if this is a categorical variable."""
        return self.mtype in (
            MeasurementType.NOMINAL,
            MeasurementType.ORDINAL,
            MeasurementType.BOOLEAN,
        )

    @property
    def is_numeric(self) -> bool:
        """Check if this is a numeric variable."""
        return self.mtype in (
            MeasurementType.CONTINUOUS,
            MeasurementType.DISCRETE,
        )

    @property
    def is_ordered(self) -> bool:
        """Check if this is an ordered categorical variable."""
        return self.mtype == MeasurementType.ORDINAL

    def _clone(self, **overrides: Any) -> VariableMeta:
        """Create a copy with optional field overrides."""
        return _clone_struct(self, overrides)

    def _with_label(self, label: str) -> VariableMeta:
        """Return a copy with updated variable label."""
        return self._clone(label=label, source=MetadataSource.USER)

    def _with_value_labels(
        self, labels: dict[Category, str], *, clear_scheme: bool = True
    ) -> VariableMeta:
        """Return a copy with updated value labels."""
        if not isinstance(labels, Mapping):
            raise LabelError.invalid_type(
                where="value labels",
                param="labels",
                got=labels,
                expected="a mapping {code: label}",
            )
        return self._clone(
            value_labels=dict(labels),
            scheme_ref=None if clear_scheme else self.scheme_ref,
            source=MetadataSource.USER,
        )

    def _with_scheme_ref(self, concept: str, *, clear_labels: bool = True) -> VariableMeta:
        """Return a copy referencing a catalog scheme."""
        return self._clone(
            scheme_ref=SchemeRef(concept=concept),
            value_labels=None if clear_labels else self.value_labels,
            source=MetadataSource.USER,
        )

    def _with_categories(
        self, categories: Iterable[Category], *, ordered: bool | None = None
    ) -> VariableMeta:
        """Return a copy with updated categories."""
        if isinstance(categories, (str, bytes)) or not isinstance(categories, Iterable):
            raise LabelError.invalid_type(
                where="categories", param="categories", got=categories, expected="a list of codes"
            )
        new_mtype = self.mtype
        if ordered is True:
            new_mtype = MeasurementType.ORDINAL
        elif ordered is False and self.mtype == MeasurementType.ORDINAL:
            new_mtype = MeasurementType.NOMINAL

        return self._clone(
            categories=tuple(categories),
            mtype=new_mtype,
            source=MetadataSource.USER,
        )


# =============================================================================
# ResolvedLabels: Cached, ready-to-use labels
# =============================================================================


def _numeric_variants(value: object) -> tuple[Category, ...]:
    """The same number written the other ways a code is commonly stored."""
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ()
    if f != f:  # NaN
        return ()
    out: list[Category] = [f]
    if f.is_integer():
        out += [int(f), str(int(f))]
    return tuple(v for v in out if v != value)


class ResolvedLabels(msgspec.Struct, frozen=True):
    """
    Fully resolved labels ready for display.

    This is the output of resolving a VariableMeta against a catalog.
    It contains all labels in expanded form for efficient display operations.

    Parameters
    ----------
    var_label : str
        The variable label (empty string if none).
    value_labels : dict[Category, str]
        Mapping of codes to display text (empty dict if none).

    Examples
    --------
    >>> resolved = store._resolve("q1")
    >>> resolved.display(1)  # "Strongly disagree"
    >>> resolved.display(99)  # "99" (no label, falls back to str)
    >>> resolved.display(None)  # ""
    """

    var_label: str = ""
    #: ``(code, label)`` pairs; ``labels`` is the mapping view. See
    #: ``ValueLabel`` for why this is not a dict.
    value_labels: tuple[ValueLabel, ...] = ()

    def __post_init__(self) -> None:
        force_setattr(self, "value_labels", _coerce_labels(self.value_labels) or ())

    @property
    def labels(self) -> dict[Category, str]:
        return {vl.code: vl.label for vl in self.value_labels}

    @property
    def has_var_label(self) -> bool:
        """Check if a variable label is present."""
        return bool(self.var_label)

    @property
    def has_value_labels(self) -> bool:
        """Check if value labels are present."""
        return bool(self.value_labels)

    def display(
        self, value: Category | None, null_text: str = "", *, levels: Collection[Category] = ()
    ) -> str:
        """
        Get display text for a single value.

        Parameters
        ----------
        value : Category | None
            The value to display.
        null_text : str
            Text to show for None/null values.
        levels : Collection[Category]
            The levels shown together. With both "01" and "1" among them, the
            label of "1" is not shown for "01".

        Returns
        -------
        str
            The display label, or str(value) if no label exists.
        """
        if value is None:
            return null_text

        if _is_nan(value):
            return null_text

        labels = self.labels
        if value in labels:
            return labels[value]

        # Codes and values can disagree in *type* without disagreeing in
        # meaning, and it happens in both directions:
        #
        #   - SPSS stores value-label keys as strings, so a `.sav` read back
        #     gives {"1": "Yes"} against a Float64 column;
        #   - a Table's `row_levels` holds stringified codes ("1") while the
        #     labels are keyed by the ints they came from ({1: "Yes"}).
        #
        # A literal lookup misses both. `display_series` never showed it
        # because it stringifies both sides before replacing.
        text = str(value)
        if text in labels:
            return labels[text]
        variants = _numeric_variants(value)
        if isinstance(value, str) and any(key in levels for key in variants):
            return text
        for key in variants:
            if key in labels:
                return labels[key]
        return text

    def display_series(
        self,
        s: pl.Series,
        *,
        null_text: str = "",
        unmapped_to_str: bool = True,
    ) -> pl.Series:
        """
        Apply labels to an entire Polars Series.

        Parameters
        ----------
        s : pl.Series
            The series to label.
        null_text : str
            Text to show for null values.
        unmapped_to_str : bool
            If True, convert unmapped values to strings.
            If False, leave them as-is (may cause type issues).

        Returns
        -------
        pl.Series
            A string series with labels applied.
        """
        if not self.value_labels:
            # No labels, just convert to string
            return s.cast(pl.Utf8).fill_null(null_text)

        # Apply mapping using replace
        # We need to work with a DataFrame context for complex operations
        name = s.name
        df = pl.DataFrame({name: s})

        if unmapped_to_str:
            # Replace known values, keep others as string representation
            # Use map_dict for partial replacement (returns null for unmapped)
            result = df.select(
                pl.col(name)
                .replace_strict(self.labels, default=None)
                .fill_null(pl.col(name).cast(pl.Utf8))
                .fill_null(null_text)
                .alias(name)
            ).to_series()
        else:
            result = df.select(
                pl.col(name).replace_strict(self.labels, default=null_text).alias(name)
            ).to_series()

        return result


# =============================================================================
# MetadataStore: Per-Sample registry
# =============================================================================


_REMOVED = {
    "resolve_labels": "meta.var_labels[var] and meta.value_labels[var]",
    "resolve_all": "meta.var_labels and meta.value_labels",
    "set_label": "meta.set_var_labels({var: label})",
    "set_labels": "meta.set_var_labels({var: label, ...})",
    "set_var_label": "meta.set_var_labels({var: label})",
    "require": "meta.get(var), which returns None for an unknown variable",
    "remove": "sample.wrangling.remove_columns(...); sample.meta follows the data",
    "rename_variables": "sample.wrangling.rename_columns(...); sample.meta follows the data",
    "infer_from_dataframe": "nothing: sample.meta infers new columns itself",
    "align_to_dataframe": "nothing: sample.meta follows the data",
    "import_from_schema": "meta.update(other_store) or meta.set_type(var, mtype)",
    "inspect": "meta.summary(vars)",
    "coverage": "meta.summary()",
    "unlabeled": "meta.summary().filter(pl.col('label').is_null())",
    "orphaned": "nothing: sample.meta holds the data's columns only",
}


def _code_number(code: Category) -> float | None:
    """The number a code stands for, also when stored as text; None for a text code."""
    try:
        number = float(code)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None  # float() reads "nan" and "inf"


def _codes_text(labels: Mapping[Category, str]) -> str:
    """One label per line: numeric codes by value, then text codes in the order given."""
    numbers = {c: n for c in labels if (n := _code_number(c)) is not None}
    codes = [*sorted(numbers, key=numbers.__getitem__), *(c for c in labels if c not in numbers)]
    width = max(len(str(c)) for c in codes)
    return "\n".join(f"{c!s:>{width}}  {labels[c]}" for c in codes)


def _value_labels_text(labels: Mapping[str, Mapping[Category, str]]) -> str:
    """How many variables have value labels, and the first few names."""
    n = len(labels)
    if not n:
        return "No value labels"
    preview = ", ".join(list(labels)[:5])
    if n > 5:
        preview += f", ... (+{n - 5} more)"
    return f"Value labels for {n} variable{'s' if n > 1 else ''}: {preview}"


def _var_labels_text(labels: Mapping[str, str]) -> str:
    """One variable per line, for the first ten."""
    if not labels:
        return "No variable labels"
    shown = list(labels)[:10]
    width = max(map(len, shown))
    lines = [f"{var:<{width}}  {labels[var]}" for var in shown]
    if len(labels) > 10:
        lines.append(f"... (+{len(labels) - 10} more)")
    return "\n".join(lines)


def _declared_text(declared: Mapping[str, Any]) -> str:
    """One variable's declaration, as in ``9, 80 to 90``."""
    values, limits = (
        [str(int(c)) if isinstance(c, float) and c.is_integer() else str(c) for c in codes]
        for codes in (declared["na_values"], declared["na_range"] or ())
    )
    return ", ".join([*values, " to ".join(limits)] if limits else values)


def _user_missing_text(declared: Mapping[str, Mapping[str, Any]]) -> str:
    if not declared:
        return "No declared missing codes"
    return _var_labels_text({var: str(codes) for var, codes in declared.items()})


class _LabelView(dict):
    """A dict that refuses edits: it is a copy, so an edit would silently not stick."""

    __slots__ = ("_where", "_use", "_text")

    def __init__(self, data, *, where: str, use: str, text: Callable[[Any], str]) -> None:
        super().__init__(data)
        self._where = where
        self._use = use
        self._text = text

    def __str__(self) -> str:
        return self._text(self)

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        """Show the printed text as a notebook cell's output, where IPython would use repr()."""
        for i, line in enumerate(str(self).split("\n")):
            if i:
                p.break_()  # unlike "\n" in the text, keeps lines aligned inside a tuple
            p.text(line)

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        from svy.errors._label import LabelsReadOnly

        raise LabelsReadOnly.view(where=self._where, use=self._use)

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self):
        # Copies and pickles are plain dicts; rebuilding through __setitem__ would refuse.
        return (dict, (dict(self),))


class MetadataStore:
    """
    Registry of variable metadata for a Sample.

    Handles:
    - Storage of VariableMeta per variable
    - Resolution of labels (direct or from catalog)
    - Caching of resolved labels
    - Bulk operations (inference, import)

    Parameters
    ----------
    catalog : LabellingCatalog | None
        Optional catalog for resolving scheme references.

    Examples
    --------
    >>> sample.meta.set_var_labels({"q1": "How satisfied are you?"})
    >>> sample.meta.set_scheme({"q1": "satisfaction"})
    >>> sample.meta.var_labels["q1"]
    'How satisfied are you?'
    >>> sample.meta.value_labels["q1"]  # from the "satisfaction" scheme
    """

    __slots__ = ("_vars", "_catalog", "_resolved_cache", "_bound", "_frame")

    def __init__(self, catalog: LabellingCatalog | None = None):
        self._vars: dict[str, VariableMeta] = {}
        self._catalog = catalog
        self._resolved_cache: dict[str, ResolvedLabels] = {}
        # True once aligned to a sample's data: its variables are then the data's columns.
        self._bound = False
        self._frame: pl.DataFrame | None = None  # the data it was last aligned to

    def __deepcopy__(self, memo: dict[int, Any]) -> MetadataStore:
        # Records are frozen, so sharing them isolates the copy; the catalog is
        # shared as Sample.clone shares it (its lock cannot be deep-copied).
        new = MetadataStore(catalog=self._catalog)
        new._vars = dict(self._vars)
        new._resolved_cache = dict(self._resolved_cache)
        new._bound = self._bound
        new._frame = self._frame
        return new

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def catalog(self) -> LabellingCatalog | None:
        """The attached label catalog."""
        return self._catalog

    @catalog.setter
    def catalog(self, value: LabellingCatalog | None) -> None:
        """Set the catalog (clears resolved cache)."""
        self._catalog = value
        self._resolved_cache.clear()

    @property
    def variables(self) -> list[str]:
        """List of all variable names with metadata."""
        return list(self._vars.keys())

    @property
    def var_labels(self) -> Mapping[str, str]:
        """Variable label of every variable that has one. Read-only."""
        return _LabelView(
            {var: meta.label for var, meta in self._vars.items() if meta.label},
            where="meta.var_labels",
            use="meta.set_var_labels({var: label})",
            text=_var_labels_text,
        )

    @property
    def value_labels(self) -> Mapping[str, Mapping[Category, str]]:
        """Code-to-label mapping of every variable that has one, catalog schemes
        resolved. Read-only."""
        use = "meta.set_value_labels({var: {code: label}})"
        out = {}
        for var in self._vars:
            labels = self._resolve(var).labels
            if labels:
                out[var] = _LabelView(
                    labels, where=f"meta.value_labels[{var!r}]", use=use, text=_codes_text
                )
        return _LabelView(out, where="meta.value_labels", use=use, text=_value_labels_text)

    @property
    def user_missing(self) -> Mapping[str, Mapping[str, Any]]:
        """Codes the file declares as missing, of every variable that has some. Read-only.

        A code still in an analysis variable counts as a value; one in a design column raises.
        For dates read from SPSS, the codes are in seconds from 1582-10-14.
        """
        use = "sample.wrangling.mutate() to set the codes to null in the data"
        return _LabelView(
            {
                var: _LabelView(
                    {"na_values": list(m.na_values), "na_range": m.na_range},
                    where=f"meta.user_missing[{var!r}]",
                    use=use,
                    text=_declared_text,
                )
                for var, meta in self._vars.items()
                if (m := meta.user_missing) is not None
            },
            where="meta.user_missing",
            use=use,
            text=_user_missing_text,
        )

    def __getattr__(self, name: str) -> Any:
        # Reached only for names that are not attributes.
        use = _REMOVED.get(name)
        if use is not None:
            from svy.errors._label import LabelAPIRemoved

            raise LabelAPIRemoved.replaced(where=f"MetadataStore.{name}", use=use)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __len__(self) -> int:
        """Number of variables with metadata."""
        return len(self._vars)

    def __contains__(self, var: str) -> bool:
        """Check if variable has metadata."""
        return var in self._vars

    def __iter__(self):
        """Iterate over variable names."""
        return iter(self._vars)

    # =========================================================================
    # Core access
    # =========================================================================

    def get(self, var: str) -> VariableMeta | None:
        """
        Get metadata for a variable.

        Parameters
        ----------
        var : str
            Variable name.

        Returns
        -------
        VariableMeta | None
            The metadata, or None if not found.
        """
        return self._vars.get(var)

    def set(self, var: str, meta: VariableMeta) -> None:
        """
        Set metadata for a variable.

        Parameters
        ----------
        var : str
            Variable name.
        meta : VariableMeta
            The metadata to set.

        Note
        ----
        If meta.name doesn't match var, a new VariableMeta is created
        with the correct name.
        """
        if not isinstance(meta, VariableMeta):
            raise LabelError.invalid_type(
                where="MetadataStore.set", param="meta", got=meta, expected="a VariableMeta"
            )
        if meta.name != var:
            meta = meta._clone(name=var)
        self._vars[var] = meta
        self._invalidate_cache(var)

    def _remove(self, var: str) -> VariableMeta | None:
        """
        Remove metadata for a variable.

        Parameters
        ----------
        var : str
            Variable name.

        Returns
        -------
        VariableMeta | None
            The removed metadata, or None if not found.
        """
        self._invalidate_cache(var)
        return self._vars.pop(var, None)

    def _invalidate_cache(self, var: str) -> None:
        """Invalidate the resolved cache for a variable."""
        self._resolved_cache.pop(var, None)

    # =========================================================================
    # Label resolution
    # =========================================================================

    def _resolve(self, var: str) -> ResolvedLabels:
        """
        Get fully resolved labels for a variable.

        Resolution order:
        1. If value_labels present, use them
        2. Elif scheme_ref present, resolve from catalog
        3. Else return empty labels

        Results are cached until the variable's metadata changes.

        Parameters
        ----------
        var : str
            Variable name.

        Returns
        -------
        ResolvedLabels
            The resolved labels (never None, may be empty).
        """
        # Check cache
        if var in self._resolved_cache:
            return self._resolved_cache[var]

        meta = self._vars.get(var)
        if meta is None:
            # No metadata - return empty
            resolved = ResolvedLabels()
            self._resolved_cache[var] = resolved
            return resolved

        var_label = meta.label or ""
        value_labels: dict[Category, str] = {}

        if meta.value_labels is not None:
            value_labels = meta.labels
        elif meta.scheme_ref is not None and self._catalog is not None:
            try:
                value_labels = meta.scheme_ref.resolve(self._catalog).labels
            except Exception as e:
                log.warning(
                    f"Failed to resolve scheme {meta.scheme_ref.concept!r} "
                    f"for variable {var!r}: {e}"
                )

        resolved = ResolvedLabels(var_label=var_label, value_labels=value_labels)
        self._resolved_cache[var] = resolved
        return resolved

    # =========================================================================
    # Setters: one per kind, a mapping for several variables; the store changes in place
    # =========================================================================

    def _known(self, names: Iterable[str], *, where: str, param: str) -> None:
        """On a sample's store a name must be a column; a standalone store adds it."""
        missing = [n for n in names if n not in self._vars]
        if missing and self._bound:
            raise LabelError.missing_columns(
                where=where, param=param, missing=missing, available=list(self._vars)
            )
        for name in missing:
            self._vars[name] = VariableMeta(name=name, source=MetadataSource.USER)

    @staticmethod
    def _mapping(value: Any, *, where: str, param: str, expected: str) -> Mapping:
        if not isinstance(value, Mapping):
            raise LabelError.invalid_type(where=where, param=param, got=value, expected=expected)
        return value

    def set_var_labels(self, labels: Mapping[str, str]) -> None:
        """Set variable labels (question text): ``{var: label}``."""
        where = "meta.set_var_labels"
        labels = self._mapping(labels, where=where, param="labels", expected="{var: label}")
        self._known(labels, where=where, param="labels")
        for var, label in labels.items():
            if not isinstance(label, str):
                raise LabelError.invalid_type(
                    where=where, param=f"labels[{var!r}]", got=label, expected="str"
                )
        for var, label in labels.items():
            self.set(var, self._vars[var]._with_label(label))

    def set_value_labels(self, labels: Mapping[str, Mapping[Category, str]]) -> None:
        """Set value labels, ``{var: {code: label}}``; they replace a scheme the variable used."""
        where = "meta.set_value_labels"
        labels = self._mapping(
            labels, where=where, param="labels", expected="{var: {code: label}}"
        )
        self._known(labels, where=where, param="labels")
        for var, codes in labels.items():
            self._mapping(codes, where=where, param=f"labels[{var!r}]", expected="{code: label}")
            for code, label in codes.items():
                if isinstance(code, float) and math.isnan(code):
                    raise LabelError.nan_key_forbidden(where=f"{where} ({var})")
                if not isinstance(label, str):
                    raise LabelError.invalid_type(
                        where=where, param=f"labels[{var!r}][{code!r}]", got=label, expected="str"
                    )
        for var, codes in labels.items():
            self.set(var, self._vars[var]._with_value_labels(codes))

    def set_scheme(self, schemes: Mapping[str, str]) -> None:
        """Point variables at catalog schemes: ``{var: concept}``."""
        where = "meta.set_scheme"
        schemes = self._mapping(schemes, where=where, param="schemes", expected="{var: concept}")
        self._known(schemes, where=where, param="schemes")
        for var, concept in schemes.items():
            self.set(var, self._vars[var]._with_scheme_ref(concept))

    def set_type(self, var: str, mtype: MeasurementType) -> None:
        """Set a variable's measurement type."""
        self._known([var], where="meta.set_type", param="var")
        self.set(var, self._vars[var]._clone(mtype=mtype, source=MetadataSource.USER))

    def set_categories(
        self, var: str, categories: Iterable[Category], *, ordered: bool | None = None
    ) -> None:
        """Set a variable's valid categories; ``ordered`` makes it ordinal (True) or nominal (False)."""
        self._known([var], where="meta.set_categories", param="var")
        self.set(var, self._vars[var]._with_categories(categories, ordered=ordered))

    def import_labels(self, meta: Mapping[str, Any]) -> None:
        """Apply ``svy_io.read_*``'s metadata (labels, types, missing codes), as ``svy.io.read_*`` does."""
        from svy.engine.io.core import import_labels_from_svyio_meta

        if not isinstance(meta, Mapping) or not ("vars" in meta or "variables" in meta):
            raise LabelError.invalid_type(
                where="meta.import_labels",
                param="meta",
                got=meta,
                expected="the metadata dict svy_io.read_* returns, with 'vars' and 'value_labels'",
            )
        frame = self._frame if self._frame is not None else pl.DataFrame()
        import_labels_from_svyio_meta(self, dict(meta), frame)
        if self._frame is not None:
            for var in set(self._vars) - set(self._frame.columns):
                self._remove(var)

    def write(self, path: str | Path) -> None:
        """Write the variable and value labels to a CSV file, which ``read`` restores."""
        from svy.engine.io.labels import write_labels

        write_labels(self, path)

    def read(self, path: str | Path) -> None:
        """Set the labels in a CSV file with columns variable, code and label; others are kept."""
        from svy.engine.io.labels import read_labels

        read_labels(self, path)

    def _rename_variables(self, renames: Mapping[str, str]) -> Self:
        """
        Rename variables in the store.

        Updates variable keys and the `name` field in metadata.
        Clears cached resolutions for renamed variables.

        Parameters
        ----------
        renames : Mapping[str, str]
            Mapping from old names to new names.

        Returns
        -------
        Self
            For method chaining.

        Examples
        --------
        >>> store.rename_variables({"old_name": "new_name", "q1": "question_1"})
        """
        if not isinstance(renames, Mapping):
            raise LabelError.invalid_type(
                where="MetadataStore.rename_variables",
                param="renames",
                got=renames,
                expected="a mapping {old_name: new_name}",
            )
        for old_name, new_name in renames.items():
            if old_name in self._vars and old_name != new_name:
                meta = self._vars.pop(old_name)
                # Create updated metadata with new name
                updated = VariableMeta(
                    name=new_name,
                    label=meta.label,
                    value_labels=meta.value_labels,
                    scheme_ref=meta.scheme_ref,
                    mtype=meta.mtype,
                    categories=meta.categories,
                    unit=meta.unit,
                    notes=meta.notes,
                    source=meta.source,
                    user_missing=meta.user_missing,
                )
                self._vars[new_name] = updated
                # Clear cache for old name
                self._resolved_cache.pop(old_name, None)
        return self

    # =========================================================================
    # Bulk operations
    # =========================================================================

    def _infer_from_dataframe(
        self,
        df: pl.DataFrame,
        *,
        overwrite: bool = False,
        max_categories: int = 1000,
    ) -> Self:
        """
        Auto-populate metadata from a Polars DataFrame.

        Infers measurement types and categories from data types and values.

        Parameters
        ----------
        df : pl.DataFrame
            The DataFrame to infer from.
        overwrite : bool
            If True, overwrite existing metadata.
            If False, only add metadata for new variables.
        max_categories : int
            Maximum unique values to store as categories.

        Returns
        -------
        Self
            For method chaining.
        """
        # df.schema rebuilds the whole schema on each access.
        for name, dtype in df.schema.items():
            if not overwrite and name in self._vars:
                continue

            mtype = self._infer_mtype(dtype)
            categories: tuple[Category, ...] | None = None

            # Extract categories for categorical types
            if mtype in (MeasurementType.NOMINAL, MeasurementType.ORDINAL):
                if dtype.base_type() == pl.Enum:
                    try:
                        categories = tuple(dtype.categories)  # type: ignore[union-attr]
                    except Exception:
                        pass
                elif dtype.base_type() == pl.Categorical:
                    try:
                        uniq = df.get_column(name).unique(maintain_order=True)
                        if uniq.len() <= max_categories:
                            categories = tuple(c for c in uniq.to_list() if c is not None)
                    except Exception:
                        pass
            elif mtype == MeasurementType.BOOLEAN:
                categories = (False, True)
            elif mtype == MeasurementType.STRING:
                # Check if low-cardinality string should be treated as nominal
                try:
                    uniq = df.get_column(name).unique(maintain_order=True)
                    if uniq.len() <= max_categories:
                        categories = tuple(c for c in uniq.to_list() if c is not None)
                        # Treat low-cardinality strings as nominal
                        mtype = MeasurementType.NOMINAL
                except Exception:
                    pass

            meta = VariableMeta(
                name=name,
                mtype=mtype,
                categories=categories,
                source=MetadataSource.INFERRED,
            )
            self._vars[name] = meta
            self._invalidate_cache(name)

        return self

    def _infer_mtype(self, dtype: pl.DataType) -> MeasurementType:
        """Infer MeasurementType from Polars dtype."""
        base = dtype.base_type()

        if base.is_float():
            return MeasurementType.CONTINUOUS
        if base.is_integer():
            return MeasurementType.DISCRETE
        if base == pl.Boolean:
            return MeasurementType.BOOLEAN
        if base == pl.String:
            return MeasurementType.STRING
        if base in (pl.Categorical, pl.Enum):
            return MeasurementType.NOMINAL
        if base.is_temporal():
            return MeasurementType.DATETIME

        return MeasurementType.STRING

    def update(self, other: MetadataStore, *, overwrite: bool = False) -> Self:
        """
        Merge another store into this one, field by field.

        Metadata for one variable usually arrives from several places that each
        know a different part of it: types inferred from the data, missing-value
        codes declared by the analyst, question wording carried by an instrument
        spec. ``set`` replaces a whole ``VariableMeta``, so combining sources
        with it drops whatever the incoming record does not model. This merges
        per field instead, which means a source can only ever *add* what it
        knows — never clear what it has no opinion about.

        Parameters
        ----------
        other : MetadataStore
            The store to merge in. Left unmodified.
        overwrite : bool
            How to resolve a field both stores have set. ``False`` (the default)
            keeps this store's value, so the merge only fills gaps. ``True``
            lets `other` win — useful when it is the authority, e.g. applying an
            instrument spec whose question wording should be definitive.

            Either way a field `other` has not set is left alone, so a store
            that does not model missing codes cannot wipe them.

        Returns
        -------
        Self
            For method chaining.

        Notes
        -----
        Merging a store built from an instrument spec wants ``overwrite=True``.
        A `Sample` runs `infer_from_dataframe` at construction, which sets
        `mtype` by guessing from each column's storage type — so under the
        default that guess is already present and the spec's *declared* level
        never lands. An ordered single-select stays `NUMERICAL_DISCRETE` rather
        than becoming `CATEGORICAL_ORDINAL`. Apply the authoritative source
        first and make local adjustments after it.

        Examples
        --------
        >>> store.update(other)                    # fill gaps only
        >>> store.update(other, overwrite=True)    # `other` wins on conflicts
        """
        if not isinstance(other, MetadataStore):
            raise LabelError.invalid_type(
                where="MetadataStore.update", param="other", got=other, expected="a MetadataStore"
            )
        for var in other.variables:
            incoming = other.get(var)
            if incoming is None:  # pragma: no cover - variables() lists real keys
                continue

            existing = self._vars.get(var)
            if existing is None:
                self.set(var, incoming)
                continue

            patch = {}
            for field in msgspec.structs.fields(VariableMeta):
                if field.name == "name":
                    continue
                default = None if field.default is msgspec.NODEFAULT else field.default
                new = getattr(incoming, field.name)
                if new == default:
                    continue  # `other` has nothing to say about this field
                if overwrite or getattr(existing, field.name) == default:
                    patch[field.name] = new

            if patch:
                self._vars[var] = existing._clone(**patch)
                self._invalidate_cache(var)

        return self

    def _align_to_dataframe(self, df: pl.DataFrame) -> Self:
        """
        Sync metadata with DataFrame columns.

        - Removes metadata for columns no longer in df
        - Adds inferred metadata for new columns

        Parameters
        ----------
        df : pl.DataFrame
            The DataFrame to align with.

        Returns
        -------
        Self
            For method chaining.
        """
        self._bound = True
        self._frame = df
        df_cols = set(df.columns)
        existing_cols = set(self._vars.keys())

        # Remove metadata for dropped columns
        for col in existing_cols - df_cols:
            self._remove(col)

        # Add metadata for new columns
        new_cols = df_cols - existing_cols
        if new_cols:
            subset = df.select(list(new_cols))
            self._infer_from_dataframe(subset, overwrite=False)

        return self

    # =========================================================================
    # Representation
    # =========================================================================

    def __repr__(self) -> str:
        n = len(self._vars)
        preview = ", ".join(list(self._vars.keys())[:5])
        if n > 5:
            preview += f", ... (+{n - 5} more)"
        return f"MetadataStore(n={n}, vars=[{preview}])"

    def summary(self, vars: str | list[str] | None = None) -> pl.DataFrame:
        """One row per variable: label, type, value labels, scheme, categories, unit, notes, source."""
        names = (
            list(self._vars) if vars is None else [vars] if isinstance(vars, str) else list(vars)
        )
        missing = [n for n in names if n not in self._vars]
        if missing:
            raise LabelError.missing_columns(
                where="meta.summary", param="vars", missing=missing, available=list(self._vars)
            )
        rows = []
        for name in names:
            meta = self._vars[name]
            labels = self._resolve(name).labels
            rows.append(
                {
                    "name": name,
                    "label": meta.label,
                    "mtype": meta.mtype.value if meta.mtype else None,
                    "value_labels": "; ".join(f"{k}={v}" for k, v in labels.items()) or None,
                    "scheme": meta.scheme_ref.concept if meta.scheme_ref else None,
                    "categories": ", ".join(map(str, meta.categories))
                    if meta.categories
                    else None,
                    "unit": meta.unit,
                    "notes": meta.notes,
                    "source": meta.source.value,
                }
            )
        columns = [
            "name", "label", "mtype", "value_labels", "scheme", "categories", "unit", "notes",
            "source",
        ]  # fmt: skip
        return pl.DataFrame(rows, schema=dict.fromkeys(columns, pl.String))
