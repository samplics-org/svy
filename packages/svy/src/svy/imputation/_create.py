# src/svy/imputation/_create.py
"""What ``sample.imputation.impute()`` accepts, and the columns it writes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, get_args

import msgspec
import polars as pl

from svy.core.constants import SVY_OWN_PREFIX
from svy.core.data_prep import extract_where_cols
from svy.core.enumerations import MeasurementType, MetadataSource
from svy.core.imputed import (
    DONOR_METHODS,
    IMPUTE,
    NUMBER,
    ImputationMethod,
    Imputed,
    forget_dependents,
    missing_expr,
    normalize_imputation_method,
    term_columns,
)
from svy.core.missing_codes import refuse_missing_codes
from svy.core.terms import Cat, Cross, Feature, Ord, Term
from svy.core.types import RNGLike, WhereArg
from svy.errors import Code, DataError, DataWarning
from svy.errors._findings import check_on_finding, finding_level
from svy.glm.base import _ref_from_label
from svy.imputation._impute import Imputer, categorical_terms
from svy.imputation._reimpute import completed, weights, with_dependencies
from svy.utils.random_state import resolve_rng
from svy.utils.where import _compile_where
from svy.wrangling._helpers import _required_columns
from svy.wrangling.columns import remove_columns
from svy.wrangling.mutate import mutate


if TYPE_CHECKING:
    from svy.core.sample import Sample


def imputed(
    sample: Sample,
    y: str,
    *,
    method: ImputationMethod,
    x: Feature | Sequence[Feature] | None,
    cells: str | Sequence[str] | None,
    add_residual: bool | None,
    n_donors: int | None,
    n_imputations: int,
    where: WhereArg,
    y_imputed: str | None,
    y_flag: str | None,
    rng: RNGLike,
    on_existing: str = "warn",
) -> Sample:
    """A copy of ``sample`` with ``y`` imputed, and the record of it."""
    check_on_finding(on_existing, param="on_existing", where=IMPUTE)
    data = sample._without_bookkeeping(sample._data)
    if not isinstance(y, str):
        raise DataError.invalid_type(where=IMPUTE, param="y", got=y, expected="a column name")
    _require(data, [y], param="y")
    _check_count(
        "n_imputations",
        n_imputations,
        "1 is one completed column; 5 is common with Rubin's rules.",
    )
    if n_donors is not None:
        _check_count("n_donors", n_donors, "5 is the default.")
    method = normalize_imputation_method(method)
    if add_residual is None:
        add_residual = method == "regression" and n_imputations > 1
    _check_method(y, data.schema[y], method, add_residual, n_donors, n_imputations)
    terms, cells = _terms(method, x), _names(cells)

    earlier = next((r for r in sample._imputation if r.y == y), None)
    if earlier is not None and on_existing == "error":
        raise DataError.ValueError(
            title="Variable is already imputed",
            detail=f"{y!r} already has an imputation record "
            f"({', '.join(map(repr, earlier.y_imputed))}).",
            code=Code.IMPUTATION_REPLACED,
            where=IMPUTE,
            param="y",
            got=y,
            hint='Pass on_existing="warn" or "ignore" to replace it, or call '
            f"sample.imputation.detach({y!r}) first.",
        )
    others = tuple(r for r in sample._imputation if r.y != y)
    own = _written(earlier) if earlier is not None and earlier.by_svy else set()
    names, flag, draw = _new_names(y, y_imputed, y_flag, n_imputations, set(data.columns) - own)
    record = Imputed(
        y=y,
        y_imputed=names,
        method=method,
        y_flag=flag,
        by_svy=True,
        x=terms,
        cells=cells,
        add_residual=add_residual,
        n_donors=(n_donors or 5) if method in ("knn", "pmm") else None,
        draw=draw,
    )
    # A declared variable need not be a column: completed() adds it under its name.
    recorded = {r.y for r in others}
    _require(data, [c for c in term_columns(terms) if c not in recorded], param="x")
    _require(data, [c for c in cells if c not in recorded], param="cells")
    _check_dependencies(record, sample._imputation)
    scope = _scope(data, where, others)
    missing = missing_expr(y, data.schema[y])
    observed = data.select(pl.when(~missing).then(y)).to_series()
    data = data.with_columns((scope & missing).alias(flag))
    if sample._design.wgt is not None:
        refuse_missing_codes(sample, where=IMPUTE, cols=[sample._design.wgt])
    weight = weights(data, sample._design.wgt)

    sources = [r for r in others if r.y in record._inputs]
    seed = int(resolve_rng(rng).integers(0, 2**63 - 1))
    written: dict[str, pl.Series] = {}
    if len(names) > 1 and not sources:
        _check_values(data.filter(scope), record)
        record = msgspec.structs.replace(record, x=tuple(_coded(t, sample, data) for t in terms))
        cols = Imputer.batch(
            record,
            data,
            observed,
            weight,
            scope=scope,
            n_imputations=len(names),
            seed=seed,
        )
        for name, col in zip(names, cols, strict=True):
            written[name] = col
    else:
        for i, name in enumerate(names):
            run = completed(data, sources, i)
            _check_values(run.filter(scope), record)
            if i == 0:
                record = msgspec.structs.replace(
                    record, x=tuple(_coded(t, sample, run) for t in terms)
                )
            imp = Imputer(
                record,
                run,
                observed,
                weight,
                scope=scope,
                seed=(seed + i) & ((1 << 64) - 1),
                bayesian_bootstrap=len(names) > 1,
            )
            written[name] = imp.column
            draw_series = imp.draw_column(draw) if len(names) == 1 else None
    written[flag] = data.get_column(flag)
    if len(names) == 1:
        assert draw_series is not None
        written[draw] = draw_series
    else:
        record = msgspec.structs.replace(record, draw=None)

    out = sample._fork()
    out._imputation = others
    gone = [c for c in out._data.columns if c in own - set(written) - _required_columns(out)]
    if gone:
        remove_columns(out, gone, inplace=True)
    mutate(out, written, inplace=True)
    if earlier is not None:
        forget_dependents(out, y)
        out.warn(
            DataWarning(
                code=Code.IMPUTATION_REPLACED,
                title="Imputation replaced",
                detail=f"{y!r} was already {'imputed' if earlier.by_svy else 'declared'}; "
                f"the earlier imputation ({', '.join(map(repr, earlier.y_imputed))}) was replaced.",
                where=IMPUTE,
                level=finding_level(on_existing),
                got=y,
                hint='Pass on_existing="ignore" to silence this warning, or "error" to refuse.',
            )
        )
    out._imputation = (*out._imputation, record)
    _label(out, record)
    return out


def _written(record: Imputed) -> set[str]:
    return {c for c in (*record.y_imputed, record.y_flag, record.draw) if c is not None}


def _check_count(param: str, count: Any, hint: str) -> None:
    if isinstance(count, bool) or not isinstance(count, int):
        raise DataError.invalid_type(
            where=IMPUTE, param=param, got=count, expected="an integer >= 1"
        )
    if count < 1:
        raise DataError.invalid_range(where=IMPUTE, param=param, got=count, min_=1, hint=hint)


def _require(data: pl.DataFrame, names: Iterable[str], *, param: str) -> None:
    missing = [c for c in names if c not in data.columns]
    if missing:
        raise DataError.missing_columns(
            where=IMPUTE,
            param=param,
            missing=missing,
            available=[c for c in data.columns if not c.startswith(SVY_OWN_PREFIX)],
        )


def _check_method(
    y: str,
    dtype: pl.DataType,
    method: str,
    add_residual: bool,
    n_donors: int | None,
    n_imputations: int,
) -> None:
    if method not in get_args(ImputationMethod):
        raise DataError.invalid_choice(
            where=IMPUTE, param="method", got=method, allowed=get_args(ImputationMethod)
        )
    if not isinstance(add_residual, bool):
        raise DataError.invalid_type(
            where=IMPUTE, param="add_residual", got=add_residual, expected="True or False"
        )
    if add_residual and method != "regression":
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            param="add_residual",
            reason="add_residual=True adds a respondent's residual to the prediction of a regression",
            hint='Leave it out: method="hotdeck" and method="pmm" always draw at random, and '
            'method="mean" and method="ratio" never do.',
        )
    if n_donors is not None and method not in ("pmm", "knn"):
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            param="n_donors",
            reason="n_donors is how many of the closest respondents k-nearest-neighbour or "
            "predictive mean matching draws from",
            hint='Leave it out, or use method="pmm" or "knn".',
        )
    if n_imputations == 1 and method == "pmm":
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            param="n_imputations",
            reason="matching again under each replicate weight does not give a valid standard "
            "error, so it needs several imputations",
            hint="Pass n_imputations=5.",
        )
    if n_imputations > 1 and method in ("mean", "ratio"):
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            param="n_imputations",
            reason=f"a {method} draws nothing at random, so several imputations would not show how "
            "uncertain the values are",
            hint='Use method="hotdeck", "knn", "regression" or "pmm", or one imputation.',
        )
    if n_imputations > 1 and method == "regression" and not add_residual:
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            param="add_residual",
            reason="without a residual, several imputations would not show how uncertain the "
            "values are",
            hint="Leave add_residual out: several imputations always have one.",
        )
    if dtype.is_nested() or (method not in ("hotdeck", "knn") and not dtype.is_numeric()):
        raise DataError.TypeError(
            title="Column is not numeric",
            detail=f"{y!r} is {dtype}; method={method!r} cannot impute it.",
            code=Code.COLUMN_NOT_NUMERIC,
            where=IMPUTE,
            param="y",
            got=str(dtype),
            hint='method="hotdeck" and method="knn" impute text, categories and dates as well as numbers.',
        )


def _terms(method: str, x: Feature | Sequence[Feature] | None) -> tuple[Any, ...]:
    terms = () if x is None else (x,) if isinstance(x, (str, Term)) else tuple(x)
    if method in ("mean", "hotdeck"):
        if terms:
            raise DataError.not_applicable(
                where=IMPUTE,
                method=method,
                param="x",
                reason="it imputes from the respondents of the same cell",
                hint="Name the variables that define the cells in cells=.",
            )
    elif method == "ratio":
        if len(terms) != 1 or not isinstance(terms[0], str):
            raise DataError.invalid_type(
                where=IMPUTE, param="x", got=x, expected="the name of one numeric variable"
            )
    elif not terms:
        raise DataError.invalid_type(
            where=IMPUTE,
            param="x",
            got=x,
            expected="the predictors: column names, svy.Cat or svy.Cross terms",
        )
    for term in terms:
        _check_term(term)
    return terms


def _check_term(term: Any) -> None:
    if isinstance(term, Cross):
        _check_term(term.left)
        _check_term(term.right)
    elif not isinstance(term, (str, Cat, Ord)):
        raise DataError.invalid_type(
            where=IMPUTE,
            param="x",
            got=term,
            expected="column names, svy.Cat or svy.Cross terms",
        )


def _names(cells: str | Sequence[str] | None) -> tuple[str, ...]:
    names = () if cells is None else (cells,) if isinstance(cells, str) else tuple(cells)
    for name in names:
        if not isinstance(name, str):
            raise DataError.invalid_type(
                where=IMPUTE, param="cells", got=name, expected="column names"
            )
    return tuple(dict.fromkeys(names))


def _new_names(
    y: str, y_imputed: str | None, y_flag: str | None, n: int, taken: set[str]
) -> tuple[tuple[str, ...], str, str]:
    """The columns for the completed values, the flag and the draws."""
    values = _numbered_names(y, y_imputed, n)
    flag = f"{y}_flag" if y_flag is None else y_flag
    for param, name in (*(("y_imputed", v) for v in values), ("y_flag", flag)):
        if not isinstance(name, str) or not name or name.startswith(SVY_OWN_PREFIX):
            raise DataError.invalid_type(
                where=IMPUTE, param=param, got=name, expected="a name for the new column"
            )
        if name in taken or (param == "y_flag" and name in values):
            raise DataError.ValueError(
                title="Output column already exists",
                detail=f"{name!r} is taken; imputing {y!r} adds a column and overwrites none.",
                code=Code.OUTPUT_COLUMN_EXISTS,
                where=IMPUTE,
                param=param,
                got=name,
                hint=f"Pass another name in {param}=.",
            )
    draw = f"{SVY_OWN_PREFIX}draw_{y}"
    while draw in taken:
        draw += "_"
    return values, flag, draw


def _numbered_names(y: str, y_imputed: Any, n: int) -> tuple[Any, ...]:
    if y_imputed is None:
        return (f"{y}_imp",) if n == 1 else tuple(f"{y}_imp{i}" for i in range(1, n + 1))
    holds = y_imputed.count(NUMBER) if isinstance(y_imputed, str) else 0
    if n == 1 and not holds:
        return (y_imputed,)
    if n == 1 or holds != 1:
        raise DataError.invalid_type(
            where=IMPUTE,
            param="y_imputed",
            got=y_imputed,
            expected="one name, without {}"
            if n == 1
            else f"a pattern such as {y + '_{}'!r}, where {{}} stands for the imputation number",
        )
    return tuple(y_imputed.replace(NUMBER, str(i)) for i in range(1, n + 1))


def _check_dependencies(record: Imputed, records: Sequence[Imputed]) -> None:
    """What ``record`` is imputed from may be imputed itself, as many times: first from first."""
    by_name = {r.y: r for r in records}
    categories = {*record.cells, *(t.name for t in categorical_terms(record.x))}
    method, n = str(record.method), len(record.y_imputed)
    for name in record._inputs:
        source = by_name.get(name)
        if source is None:
            continue
        have = len(source.y_imputed)
        if have != n:
            by = "imputed" if source.by_svy else "declared"
            raise DataError.not_applicable(
                where=IMPUTE,
                method=method,
                reason=f"{name!r} was {by} with {have} imputation{'s' * (have > 1)}, and each "
                f"imputation of {record.y!r} uses one of its own",
                hint=f"Impute {name!r} with n_imputations={n} as well."
                if have == 1
                else f"Pass n_imputations={have}, or name one column, e.g. {source.y_imputed[0]!r}.",
            )
        if source.by_svy and name in categories and source.method not in DONOR_METHODS:
            raise DataError.not_applicable(
                where=IMPUTE,
                method=method,
                reason=f"{name!r} was imputed with method={source.method!r}, which does not "
                "give categories",
                hint=f'Impute {name!r} with method="hotdeck".',
            )
    own = [r for r in records if r.by_svy]
    behind = with_dependencies((r for r in own if r.y in record._inputs), own)
    if record.y in {*record._inputs, *(r.y for r in behind)}:
        raise DataError.not_applicable(
            where=IMPUTE,
            method=method,
            reason=f"{record.y!r} would be imputed from itself, or from a variable that was "
            "imputed from it",
            hint="Leave that variable out of x and cells.",
        )


def _scope(data: pl.DataFrame, where: WhereArg, records: Sequence[Imputed]) -> pl.Series:
    names = extract_where_cols(where)
    _require(data, names, param="where")
    used = [r.y for r in records if r.y in names]
    if used:
        raise DataError.not_applicable(
            where=IMPUTE,
            method="impute",
            param="where",
            reason=f"where= names {', '.join(map(repr, used))}, which is imputed: the rows "
            "selected would themselves be uncertain",
            hint="Use an observed variable in where=, or this one in cells=.",
        )
    keep = _compile_where(where)
    scope = data.select(
        pl.repeat(True, pl.len()) if keep is None else keep.fill_null(False)
    ).to_series()
    if scope.dtype != pl.Boolean:
        raise DataError.invalid_type(
            where=IMPUTE, param="where", got=where, expected="a condition, true or false"
        )
    return scope


def _numeric_names(terms: Iterable[Any]) -> set[str]:
    names: set[str] = set()
    for t in terms:
        names |= _numeric_names([t.left, t.right]) if isinstance(t, Cross) else set()
        names |= {t} if isinstance(t, str) else set()
    return names


def _check_values(data: pl.DataFrame, record: Imputed) -> None:
    """The rows in scope need every variable the values are imputed from."""
    numeric = _numeric_names(record.x)
    for name in sorted(numeric):
        dtype = data.schema[name]
        if not (dtype.is_numeric() or dtype == pl.Boolean):
            raise DataError.TypeError(
                title="Column is not numeric",
                detail=f"{name!r} is {dtype}; a predictor without Cat() must be numeric.",
                code=Code.COLUMN_NOT_NUMERIC,
                where=IMPUTE,
                param="x",
                got=str(dtype),
                hint=f"Wrap a categorical predictor in svy.Cat({name!r})."
                if record.method in ("regression", "pmm", "knn")
                else None,
            )
    counts = data.select(
        missing_expr(c, data.schema[c]).sum().alias(c) for c in record._inputs
    ).to_dicts()
    missing = {c: n for c, n in counts[0].items() if n} if counts else {}
    if missing:
        first = next(iter(missing))
        raise DataError.ValueError(
            title="Missing values",
            detail=f"{record.y!r} cannot be imputed from variables with missing values: "
            + ", ".join(f"{c!r} ({n} rows)" for c, n in missing.items())
            + ".",
            code=Code.MISSING_VALUES,
            where=IMPUTE,
            param="x" if first in term_columns(record.x) else "cells",
            got=list(missing),
            hint=f"Impute {first!r} first; svy then uses its completed values. Or leave these "
            "rows out with where=.",
        )
    if record.method == "ratio" and (data.get_column(record.x[0]) < 0).any():
        raise DataError.ValueError(
            title="Negative values",
            detail=f"A ratio needs an x that is zero or more, and {record.x[0]!r} has negative "
            "values.",
            code=Code.INVALID_VALUE,
            where=IMPUTE,
            param="x",
            hint='method="regression" has no such limit.',
        )


def _coded(term: Any, sample: Sample, data: pl.DataFrame) -> Any:
    """``term`` with a reference level given by its value label turned into its code."""
    if isinstance(term, Cross):
        return Cross(_coded(term.left, sample, data), _coded(term.right, sample, data))
    if not isinstance(term, Cat) or term.ref is None:
        return term
    levels = data.get_column(term.name).drop_nulls().unique().to_list()
    labels = sample.meta._resolve(term.name)
    return Cat(term.name, ref=_ref_from_label(term, levels, labels, caller=IMPUTE))


def _label(sample: Sample, record: Imputed) -> None:
    meta = sample.meta
    source = meta.get(record.y)
    if source is None:
        return
    label = source.label or record.y
    changes: dict[str, Any] = {"source": MetadataSource.USER}
    if record.method not in DONOR_METHODS:
        # A mean or a prediction is not one of the codes.
        changes |= {"value_labels": None, "scheme_ref": None, "categories": None}
        changes["mtype"] = MeasurementType.CONTINUOUS
    several = len(record.y_imputed) > 1
    for i, name in enumerate(record.y_imputed, 1):
        says = f"{label} (imputation {i})" if several else f"{label} (imputed)"
        meta.set(name, source._clone(name=name, label=says, **changes))
    meta.set_var_labels({str(record.y_flag): f"{label}: imputed or not"})
