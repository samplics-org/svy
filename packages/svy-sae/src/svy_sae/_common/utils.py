import math
import warnings

from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np
import polars as pl

from svy.core.terms import Cat, Feature, Ord
from svy.errors import Code, ModelError, ModelWarning, UsageError, UsageWarning
from svy.utils import seed_from_rng
from svy_sae.kernels.bootstrap import dominant_share


_PACKAGE_DIR = str(Path(__file__).parents[1])
_CONVERGENCE_HINT = "Raise max_iter, rescale the outcome, or drop collinear covariates."


def resolve_model_features(
    x: Union[str, Feature, Sequence[Union[str, Feature]]], df_lazy: pl.LazyFrame
) -> Tuple[List[pl.Expr], List[str]]:
    """Expressions and column names for `x`, expanding each Cat or Ord into dummies."""
    if isinstance(x, (str, Cat)):
        x = [x]
    elif not isinstance(x, (list, tuple)):
        x = [x]

    feature_specs = list(x) if x else []
    feature_exprs = []
    feature_names = []

    for feat in feature_specs:
        if isinstance(feat, str):
            feature_names.append(feat)
            feature_exprs.append(pl.col(feat))
        elif hasattr(feat, "name"):
            if isinstance(feat, (Cat, Ord)):
                try:
                    # Sorted by polars, not Python, so an Enum keeps its declared order.
                    levels_df = df_lazy.select(pl.col(feat.name).drop_nulls().unique().sort())
                    levels = levels_df.collect().to_series().to_list()
                except Exception as e:
                    raise ModelError(title="Categorical Resolution Error", detail=str(e))
                if isinstance(feat, Ord):
                    levels = feat._order(levels, where="svy_sae")

                if len(levels) < 2:
                    continue

                ref_val = feat.ref if isinstance(feat, Cat) else None
                if ref_val is not None:
                    if ref_val not in levels:
                        raise _reference_not_found(feat, levels)
                    levels = [ref_val] + [v for v in levels if v != ref_val]

                for level in levels[1:]:
                    dummy_name = f"{feat.name}_{level}"
                    expr = (pl.col(feat.name) == level).cast(pl.Float64).alias(dummy_name)
                    feature_exprs.append(expr)
                    feature_names.append(dummy_name)
            else:
                feature_names.append(feat.name)
                feature_exprs.append(pl.col(feat.name))
        else:
            feature_names.append(str(feat))
            feature_exprs.append(pl.col(str(feat)))

    return feature_exprs, feature_names


def _reference_not_found(term: Cat, levels: list) -> ModelError:
    more = f" and {len(levels) - 5} more" if len(levels) > 5 else ""
    return ModelError.ValueError(
        title="Reference level not found",
        detail=(
            f"{term!r}: the reference level is not among the observed levels "
            f"{levels[:5]}{more}. Every coefficient of {term.name!r} is relative to it."
        ),
        code=Code.CAT_REF_NOT_FOUND,
        param=term.name,
        got=term.ref,
        expected=levels,
        hint="Check the level's value and dtype (e.g. 1 vs '1').",
    )


def population_features(
    x: Union[str, Feature, Sequence[Union[str, Feature]]],
    sample: pl.LazyFrame,
    pop: pl.LazyFrame,
    drop_nulls: bool,
    area_means: bool = False,
) -> List[pl.Expr]:
    """Expressions giving `pop` the columns that `resolve_model_features` gives `sample`.

    A category absent from `sample` raises: its dummies would all be zero, as for the reference.
    """
    pop_cols = pop.collect_schema().names()
    exprs: List[pl.Expr] = []
    expanded = []
    for term in x if isinstance(x, (list, tuple)) else [x]:
        term_exprs, names = resolve_model_features(term, sample)
        if isinstance(term, (Cat, Ord)):
            # Area means hold a category as the shares of its levels, named like the dummies.
            shares = bool(names) and set(names) <= set(pop_cols)
            if term.name in pop_cols and not (area_means and shares):
                hint = "Merge them with a sampled category in both frames, or drop those units."
                if area_means:
                    hint = f"Area means need the share of each category, in columns {names}."
                expanded.append((term.name, hint))
            elif area_means or shares:
                term_exprs = [pl.col(name) for name in names]
        exprs.extend(term_exprs)
    if drop_nulls and exprs:
        pop = pop.filter(pl.all_horizontal([e.is_not_null() for e in exprs]))
    for name, hint in expanded:
        _check_categories(name, sample, pop, hint)
    return exprs


def _check_categories(name: str, sample: pl.LazyFrame, pop: pl.LazyFrame, hint: str) -> None:
    levels, pop_levels = (
        lf.select(pl.col(name).drop_nulls().unique().sort()).collect()[name].to_list()
        for lf in (sample, pop)
    )
    absent = [v for v in pop_levels if v not in levels]
    if absent:
        raise ModelError(
            title="Category absent from the sample",
            detail=(
                f"{name!r} has categories in pop_data that no sampled unit has, so their "
                f"coefficients cannot be estimated: {absent[:5]}"
                + (f" and {len(absent) - 5} more." if len(absent) > 5 else ".")
            ),
            hint=hint,
        )


def covariate_matrix(df: pl.DataFrame, names: Sequence[str]) -> np.ndarray:
    """Columns `names` of `df` as an (n, len(names)) array."""
    # A frame with no columns has height 0, so select([]) alone would lose the rows.
    return df.select(names).to_numpy().reshape(df.height, len(names))


def check_identified(X: np.ndarray, names: Sequence[str]) -> None:
    """Raise if a column of the design is zero or a combination of the columns before it."""
    m, p = X.shape
    norms = np.linalg.norm(X, axis=0)
    # Unit-norm columns, so the tolerance does not depend on the covariates' units; zero rows
    # make R square without changing which columns depend on earlier ones.
    Xn = np.vstack((X / np.where(norms > 0, norms, 1.0), np.zeros((max(p - m, 0), p))))
    r_jj = np.abs(np.diag(np.linalg.qr(Xn, mode="r")))
    redundant = [name for name, r in zip(names, r_jj) if r <= max(m, p) * np.finfo(float).eps]
    if redundant:
        raise ModelError(
            title="Collinear covariates",
            detail=(
                f"{redundant} are zero, constant, or a linear combination of the columns "
                f"before them in {list(names)}, so the fixed effects are not identified. "
                "Drop them; a constant covariate duplicates the intercept."
            ),
        )


def check_unit_level(areas: pl.Series, exact: bool) -> None:
    """Refuse a census of one row per area; the EB may have one unit left in each, so it warns."""
    n_areas = areas.n_unique()
    if n_areas == 0 or n_areas < len(areas):
        return
    detail = (
        f"pop_data has one row for each of its {n_areas} areas. ebp simulates every row as "
        "one population unit, so area means give wrong indicators"
    )
    if not exact:
        raise UsageError(
            title="pop_data is not unit-level",
            detail=f"{detail}, such as a Gini of 0.",
            param="pop_data",
            got=f"{len(areas)} rows, {n_areas} areas",
            expected="one row per population unit",
            hint="Pass unit-level census records, or use eblup(pop_size=) to predict the "
            "mean from area means.",
        )
    warnings.warn(
        UsageWarning(
            title="pop_data may not be unit-level",
            detail=f"{detail}.",
            param="pop_data",
            hint="Ignore this if one unit per area is out of the sample; the full census "
            "with unit_id= avoids the question.",
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def warn_unconverged_refits(n_failed: int, n_reps: int, hint: str = _CONVERGENCE_HINT) -> None:
    if n_failed == 0:
        return
    warnings.warn(
        ModelWarning(
            title="Bootstrap refits did not converge",
            detail=f"{n_failed} of {n_reps} bootstrap refits did not converge; "
            "they are still averaged into the MSE.",
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def warn_dominant_replicate(top_share: dict[str, float], n_reps: int, hint: str) -> None:
    dominated = {k: s for k, s in top_share.items() if s > dominant_share(n_reps)}
    if not dominated:
        return
    shares = ", ".join(f"{share:.0%} for {name}" for name, share in dominated.items())
    warnings.warn(
        ModelWarning(
            title="Bootstrap MSE unreliable: one replicate dominates",
            detail=f"A single one of {n_reps} bootstrap replicates makes up much of the MSE "
            f"summed over areas ({shares}), which is then likely far too big.",
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def warn_uncorrected(names: list[str], n_reps: int, hint: str) -> None:
    if not names:
        return
    warnings.warn(
        ModelWarning(
            title="Double bootstrap left out",
            detail=f"A single one of {n_reps} replicates makes up much of the first or second "
            f"bootstrap for {', '.join(names)}: the MSE there is that of mse='bootstrap'.",
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def _format_areas(areas: Sequence, mask: np.ndarray, limit: int = 5) -> str:
    bad = [a.item() if isinstance(a, np.generic) else a for a, m in zip(areas, mask) if m]
    more = f" and {len(bad) - limit} more" if len(bad) > limit else ""
    label = "area" if len(bad) == 1 else "areas"
    return f"{label} {bad[:limit]}{more}"


def warn_nonfinite_indicators(
    estimates: dict[str, np.ndarray],
    mse: dict[str, np.ndarray],
    areas: Sequence,
    *,
    hint: str,
) -> None:
    """Warn when any indicator has NaN or infinite estimates or bootstrap MSEs."""
    parts = []
    for name, est in estimates.items():
        bad_pred = ~np.isfinite(est)
        bad_mse = ~np.isfinite(mse[name]) if name in mse else np.zeros(len(est), dtype=bool)
        if bad_pred.any() and bad_mse.any():
            if np.array_equal(bad_pred, bad_mse):
                parts.append(f"{name} (estimates and MSE in {_format_areas(areas, bad_pred)})")
            else:
                parts.append(
                    f"{name} (estimates in {_format_areas(areas, bad_pred)}; "
                    f"MSE in {_format_areas(areas, bad_mse)})"
                )
        elif bad_pred.any():
            parts.append(f"{name} (estimates in {_format_areas(areas, bad_pred)})")
        elif bad_mse.any():
            parts.append(f"{name} (MSE in {_format_areas(areas, bad_mse)})")
    if not parts:
        return
    warnings.warn(
        ModelWarning(
            title="Non-finite indicator values",
            detail=(
                f"Some simulated values were NaN or infinite: {', '.join(parts)}. "
                "One non-finite draw makes an area's estimate or MSE non-finite."
            ),
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def optimization_failed() -> ModelError:
    """The error an area-level fit raises when its optimizer does not converge."""
    return ModelError(
        title="Optimization failed",
        detail="The optimizer did not converge, so the variance components are unreliable.",
        hint=_CONVERGENCE_HINT,
    )


def check_control_params(
    *,
    tol: float,
    max_iter: int,
    n_reps: int | None = None,
    min_reps: int = 1,
    n_mc: int | None = None,
) -> None:
    """Validate optimizer and simulation counts before entering compiled kernels."""
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not (math.isfinite(tol) and tol > 0)
    ):
        raise UsageError(
            title="Invalid tolerance",
            detail=f"tol must be positive and finite, got {tol!r}.",
            param="tol",
        )
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0:
        raise UsageError(
            title="Invalid max_iter",
            detail=f"max_iter must be a non-negative integer, got {max_iter!r}.",
            param="max_iter",
        )
    if n_reps is not None and (
        isinstance(n_reps, bool) or not isinstance(n_reps, int) or n_reps < min_reps
    ):
        raise UsageError(
            title="Invalid n_reps",
            detail=f"n_reps must be an integer >= {min_reps}, got {n_reps!r}.",
            param="n_reps",
        )
    if n_mc is not None and (isinstance(n_mc, bool) or not isinstance(n_mc, int) or n_mc < 1):
        raise UsageError(
            title="Invalid n_mc",
            detail=f"n_mc must be a positive integer, got {n_mc!r}.",
            param="n_mc",
        )


def resolve_seed(rng) -> int:
    """Return a 32-bit unsigned seed for JAX, avoiding legacy global NumPy RNG state."""
    if rng is None:
        return int(np.random.default_rng().integers(0, 2**31))
    if isinstance(rng, bool):
        raise UsageError(
            title="Invalid rng",
            detail=f"rng cannot be a bool, got {rng!r}.",
            param="rng",
        )
    seed = seed_from_rng(rng)
    if seed is None or not (0 <= seed < 2**32):
        raise UsageError(
            title="Invalid rng seed",
            detail=f"rng seed must be in [0, 2**32 - 1], got {seed!r}.",
            param="rng",
        )
    return int(seed)


def sort_predictions(predictions):
    """Predictions by area, numerically when every label is a number, then by indicator.

    Input order can vary run to run (`group_by` does not keep it), so output order must not.
    """
    preds = list(predictions)
    try:
        numeric = {p.area: float(p.area) for p in preds}
    except (TypeError, ValueError):
        numeric = None

    def key(pred):
        indicator = getattr(pred, "indicator", "") or ""
        if numeric is None:
            return (str(pred.area), indicator)
        return (numeric[pred.area], indicator)

    return sorted(preds, key=key)


def data_key(keys: Sequence, *columns: np.ndarray) -> str:
    """Hash of the rows the likelihood was evaluated on, independent of their order."""
    import hashlib

    labels, codes = np.unique(np.array([str(k) for k in keys], dtype=object), return_inverse=True)
    values = [np.ascontiguousarray(c, dtype=float) for c in columns]
    order = np.lexsort((*reversed(values), codes))
    digest = hashlib.blake2b(digest_size=16)
    digest.update("\x1f".join(labels).encode())
    digest.update(codes[order].astype(np.int64).tobytes())
    for v in values:
        digest.update(b"\x1e" + v[order].tobytes())
    return digest.hexdigest()


def size_buckets(counts, n_buckets):
    """Index arrays, largest areas first, grouping areas into the fewest padded cells.

    - Equal-count groups pad heavily when a few large areas sit among many small ones.
    - Ties keep fewer groups: each group is another compiled shape.
    """
    from collections import deque

    counts = np.asarray(counts)
    if counts.size == 0:
        return []
    order = np.argsort(-counts, kind="stable")
    s = [int(c) for c in counts[order]]  # Python ints: the hull's cross-products pass 2**53
    n = len(s)
    # best[j]: fewest cells covering the j largest areas. A group [i, j) costs
    # (j - i) * s[i], a line in j with slope s[i], so each layer is a lower
    # envelope query, linear in n because slopes fall while queries rise.
    best = [0] + [None] * n
    starts = []
    for _ in range(max(1, min(int(n_buckets), n))):
        new, start = list(best), list(range(n + 1))
        hull = deque()  # (slope, intercept, i)
        for j in range(1, n + 1):
            i = j - 1
            if best[i] is not None:
                _push(hull, (s[i], best[i] - i * s[i], i))
            while len(hull) >= 2 and _at(hull[1], j) <= _at(hull[0], j):
                hull.popleft()
            if hull and (new[j] is None or _at(hull[0], j) < new[j]):
                new[j], start[j] = _at(hull[0], j), hull[0][2]
        starts.append(start)
        best = new
    groups, j = [], n
    for start in reversed(starts):
        if start[j] != j:
            groups.append(order[start[j] : j])
            j = start[j]
    return groups[::-1]


def _at(line, x):
    return line[0] * x + line[1]


def _push(hull, line):
    if hull and hull[-1][0] == line[0]:
        if hull[-1][1] <= line[1]:
            return
        hull.pop()
    # The last line is never lowest once the new, shallower one is in.
    while len(hull) >= 2:
        (a0, a1, _), (b0, b1, _) = hull[-2], hull[-1]
        if (line[1] - a1) * (a0 - b0) > (b1 - a1) * (a0 - line[0]):
            break
        hull.pop()
    hull.append(line)
