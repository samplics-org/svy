"""Assembling the sampled and out-of-sample frames for an area-level fit."""

import polars as pl

from svy.errors import ModelError


def _raw_columns(x) -> list[str]:
    """Source column of each covariate term, as `resolve_model_features` reads it."""
    items = list(x) if isinstance(x, (list, tuple)) else [x]
    names = [f if isinstance(f, str) else getattr(f, "name", str(f)) for f in items]
    return list(dict.fromkeys(names))


def _format_keys(df: pl.DataFrame, keys: list[str], limit: int = 5) -> str:
    rows = df.select(keys).unique(maintain_order=True).rows()
    shown = [r[0] if len(keys) == 1 else r for r in rows[:limit]]
    more = f" and {len(rows) - limit} more" if len(rows) > limit else ""
    return f"{shown}{more}"


def _check_keys(df: pl.DataFrame, keys: list[str], frame: str) -> None:
    if df.select(pl.any_horizontal(pl.col(keys).is_null()).any()).item():
        raise ModelError(
            title="Null area keys",
            detail=f"{frame} has rows with a null area key; they cannot be matched.",
        )
    dup = df.filter(df.select(keys).is_duplicated())
    if dup.height:
        raise ModelError(
            title="Duplicate area keys",
            detail=f"{frame} must have one row per area; repeated: {_format_keys(dup, keys)}.",
        )


def _align_key_types(pop_lf: pl.LazyFrame, data_schema, pop_schema, keys) -> pl.LazyFrame:
    casts = []
    for k in keys:
        if k not in pop_schema:
            raise ModelError(
                title="Missing columns",
                detail=f"Area key {k!r} is not in pop_data.",
                code="MISSING_COLUMN",
            )
        if k not in data_schema:
            continue  # the select on `data` reports it
        dd, dp = data_schema[k], pop_schema[k]
        if dd == dp:
            continue
        # Integer widths differ between readers (parquet Int32, CSV Int64).
        if dd.is_integer() and dp.is_integer():
            casts.append(pl.col(k).cast(dd))
            continue
        raise ModelError(
            title="Area key types differ",
            detail=(
                f"Area key {k!r} is {dd} in data but {dp} in pop_data, so no area can "
                "match. Cast one of them."
            ),
        )
    return pop_lf.with_columns(casts) if casts else pop_lf


def _assemble_frames(data_lf, pop_data, keys, value_cols, raw_cols, drop_nulls):
    """Split the areas into sampled (`data`) and out-of-sample (`pop_data` only) frames.

    Each covariate is read from `data` when it has the column, otherwise from
    `pop_data`; out-of-sample areas always read `pop_data`. Keys must agree in type;
    values are taken as given.
    """
    data_schema = data_lf.collect_schema()
    if pop_data is None:
        df_in = data_lf.select(keys + value_cols + raw_cols).collect()
        return df_in, df_in.select(keys + raw_cols).clear(), None

    pop_lf = pop_data.lazy()
    pop_schema = pop_lf.collect_schema()
    pop_lf = _align_key_types(pop_lf, data_schema, pop_schema, keys)

    from_data = [c for c in raw_cols if c in data_schema]
    from_pop = [c for c in raw_cols if c not in data_schema]
    absent = [c for c in from_pop if c not in pop_schema]
    if absent:
        raise ModelError(
            title="Missing columns",
            detail=f"Covariates {absent} are in neither data nor pop_data.",
            code="MISSING_COLUMN",
        )

    df_data = data_lf.select(keys + value_cols + from_data).collect()
    df_pop = pop_lf.select(keys + [c for c in raw_cols if c in pop_schema]).collect()
    if drop_nulls:
        df_data = df_data.filter(pl.all_horizontal(pl.col(keys).is_not_null()))
        df_pop = df_pop.filter(pl.all_horizontal(pl.col(keys).is_not_null()))
    _check_keys(df_data, keys, "data")
    _check_keys(df_pop, keys, "pop_data")

    df_in = df_data
    if from_pop:
        missing = df_data.join(df_pop, on=keys, how="anti")
        if missing.height:
            raise ModelError(
                title="Sampled areas missing from pop_data",
                detail=(
                    f"Covariates {from_pop} are read from pop_data, which has no row for "
                    f"sampled areas {_format_keys(missing, keys)}."
                ),
            )
        df_in = df_data.join(
            df_pop.select(keys + from_pop), on=keys, how="left", maintain_order="left"
        )

    df_out = df_pop.join(df_data.select(keys), on=keys, how="anti", maintain_order="left")
    if df_out.height:
        lacking = [c for c in raw_cols if c not in pop_schema]
        if lacking:
            raise ModelError(
                title="Missing columns",
                detail=(
                    f"pop_data has {df_out.height} out-of-sample areas but lacks "
                    f"covariates {lacking} needed to predict them."
                ),
                code="MISSING_COLUMN",
            )
        for c in raw_cols:
            dd, dp = df_in.schema[c], df_out.schema[c]
            if dd != dp and not (dd.is_numeric() and dp.is_numeric()):
                raise ModelError(
                    title="Covariate types differ",
                    detail=f"Covariate {c!r} is {dd} for sampled areas but {dp} in pop_data.",
                )
    else:
        df_out = df_in.select(keys + raw_cols).clear()

    sources = dict(
        n_data=df_data.height,
        n_pop=df_pop.height,
        n_both=df_pop.height - df_pop.join(df_data.select(keys), on=keys, how="anti").height,
        from_data=from_data,
        from_pop=from_pop,
        shadowed=[c for c in from_data if c in pop_schema],
    )
    return df_in, df_out.select(keys + raw_cols), sources
