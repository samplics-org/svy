import inspect
import logging

from typing import Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

from polars.exceptions import ColumnNotFoundError

from svy import RE
from svy.errors import ModelError, UsageError
from svy.typing import Feature, RNGLike
from svy_sae._common import options
from svy_sae._common.boundary import USE_ANALYTICAL, warn_zero_area_variance
from svy_sae._common.refit import Call
from svy_sae._common.utils import (
    check_control_params,
    check_identified,
    check_unit_level,
    covariate_matrix,
    data_key,
    population_features,
    resolve_model_features,
    resolve_seed,
    size_buckets,
    sort_predictions,
    warn_dominant_replicate,
    warn_nonfinite_indicators,
    warn_unconverged_refits,
    warn_uncorrected,
)
from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.unit.bootstrap import mse_bootstrap_bhf, mse_bootstrap_ebp
from svy_sae.kernels.unit.boxcox import boxcox_transform
from svy_sae.kernels.unit.boxcox_lambda import estimate_boxcox_lambda
from svy_sae.kernels.unit.ebp import (
    INDICATOR_REGISTRY,
    fgt_measure,
    select_value,
    simulate_ebp_padded,
)
from svy_sae.kernels.unit.lmm import evaluate_lmm_stats, fit_lmm_ml, fit_lmm_reml
from svy_sae.kernels.unit.mse import (
    analytical_mse_bhf,
    variance_components_bias_ml,
    variance_components_cov_bhf,
)
from svy_sae.kernels.unit.pseudo import analytical_mse_pseudo, pseudo_eblup, pseudo_moments
from svy_sae.results import (
    BOUNDARY_TOL,
    DiagTest,
    FitSettings,
    FixedEffect,
    SAEPred,
    SAEResults,
    SAEStats,
    Stepwise,
    VarianceComponent,
)
from svy_sae.specs import Indicator
from svy_sae.unit._diagnostics import unit_diagnostics


log = logging.getLogger(__name__)

#: Size buckets for the simulated population. More buckets cut padding, but each
#: compiles separately and adds peak memory; four balances the two.
_POP_BUCKETS = 4

_LABEL = "_svy_sae_area_label"
_ROW = "_svy_sae_row"
_WEIGHT = "_svy_sae_weight"

_IndicatorLike = str | Indicator | Indicator.FGT | Indicator.Custom | Callable


def _standardize_area_col(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
    return lf.with_columns(
        pl.col(col)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.replace(r"\.0$", "")
        # Strip leading zeros only when a digit follows, so "01" and "1" unify
        # while a legitimate code "0" stays "0" instead of becoming "".
        .str.replace(r"^0+(\d)", "${1}")
    )


def _area_labels(lf: pl.LazyFrame, col: str) -> pl.LazyFrame:
    """Map each standardized area id back to the caller's value, in the caller's dtype."""
    labels = lf.select(pl.col(col).unique().sort()).with_columns(pl.col(col).alias(_LABEL))
    labels = _standardize_area_col(labels, col)
    return labels.unique(subset=col, keep="first", maintain_order=True)


def _label_map(labels: pl.DataFrame, col: str) -> dict:
    return dict(zip(labels[col].to_list(), labels[_LABEL].to_list()))


class UnitLevel:
    """Unit-level small area estimation (Battese-Harter-Fuller and Molina-Rao).

    The population frame is passed to each fit as `pop_data`, since it belongs to
    one estimation rather than to the model.

    Parameters
    ----------
    data
        Survey microdata: one row per sampled unit, with the outcome, the
        covariates and an area identifier. For a svy.Sample, pass its ``.data``.
    """

    __slots__ = ("_data", "fitted")

    def __init__(self, data: pl.DataFrame | pl.LazyFrame):
        if not isinstance(data, (pl.DataFrame, pl.LazyFrame)):
            raise TypeError(
                "UnitLevel takes a Polars DataFrame or LazyFrame of survey microdata. "
                "To start from a svy.Sample, pass its `.data`."
            )
        self._data = data.lazy()
        self.fitted: SAEResults | None = None

    def eblup(
        self,
        y: str,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        pop_data: pl.DataFrame | pl.LazyFrame,
        pop_size: str | None = None,
        method: Literal["reml", "ml"] = "reml",
        intercept: bool = True,
        mse: Literal["analytical", "bootstrap", "double_bootstrap"] = "analytical",
        # Vmapped replicates are nearly free, and fewer leave visible Monte Carlo error.
        n_reps: int = 1000,
        drop_nulls: bool = False,
        rng: int | RNGLike | None = None,
        tol: float = 1e-5,
        max_iter: int = 100,
        progress_bar: bool = True,
        predictor: Literal["ceb", "eb"] = "ceb",
        unit_id: str | None = None,
        weights: str | None = None,
    ) -> SAEResults:
        """Fit the Battese-Harter-Fuller nested-error model and predict area means.

        Sampled areas get the EBLUP; areas only in `pop_data` get the regression
        prediction at their covariate means.

        Parameters
        ----------
        y
            Column of the outcome.
        x
            Covariates: column names or svy terms such as ``Cat("region")``.
        area
            Column of area identifiers, in `data` and `pop_data`.
        pop_data
            The population: one row per unit, or one row per area with its
            covariate means when `pop_size` is given. The means of a category are
            the shares of its levels, in columns named like ``region_north``.
        pop_size
            Column of area population sizes, for `pop_data` given as area means.
        method
            Estimation of the variance components: REML or ML.
        intercept
            Include an intercept.
        mse
            "analytical" (Prasad-Rao) or "bootstrap" (parametric). "double_bootstrap"
            bootstraps each replicate once more to correct part of its bias, which is
            largest with few areas; it refits twice as often and is a little noisier.
        n_reps
            Bootstrap replicates; used with either bootstrap.
        drop_nulls
            Drop rows with nulls in the model's columns. Otherwise a null raises.
        rng
            Seed or generator for the bootstrap.
        tol
            The optimizer stops when the gradient per observation is below this.
        max_iter
            Iteration limit of the optimizer.
        progress_bar
            Show bootstrap progress on stderr once a bootstrap runs past 2 s.
        predictor
            "ceb" predicts every population unit; "eb" keeps the observed outcomes of
            the sampled units and needs population sizes. Under "eb", area means with
            `pop_size` describe the whole population, while unit-level `pop_data`
            without `unit_id` must hold only out-of-sample units.
        unit_id
            Under "eb" with unit-level `pop_data`, a column identifying units in both
            `data` and `pop_data`; the census rows of sampled units are dropped.
        weights
            Column of survey weights for the pseudo-EBLUP of You and Rao (2002), which
            guards against informative sampling; the variance components stay
            unweighted. Under "ceb" with an intercept, weights that add up to each
            area's size make the estimates add up to a survey regression total.
        """
        call = Call("eblup", locals())
        from scipy import stats

        area_col = area.name if hasattr(area, "name") else str(area)
        feature_exprs, feature_names = resolve_model_features(x, self._data)
        if not feature_names and not intercept:
            raise UsageError(
                title="No fixed effects",
                detail="With no covariates and no intercept the model has no fixed part.",
                param="intercept",
                got=False,
                expected=True,
                hint="Pass intercept=True for an intercept-only model, or give covariates in x.",
            )

        method = options.normalize(method, options.METHOD, "method")
        mse_type = options.normalize(mse, options.MSE, "mse")
        check_control_params(
            tol=tol,
            max_iter=max_iter,
            n_reps=n_reps if options.is_bootstrap(mse_type) else None,
            min_reps=2 if mse_type == "double_bootstrap" else 1,
        )
        predictor = options.normalize(predictor, options.PREDICTOR, "predictor")
        if unit_id is not None and predictor == "ceb":
            raise UsageError(
                title="unit_id needs the EB",
                detail=(
                    "The census form predicts every population unit, so it has no use for "
                    "a link to the sample. Pass predictor='eb' to keep the observed outcomes."
                ),
                param="predictor",
                got="ceb",
                expected=["eb"],
            )
        if unit_id is not None and pop_size:
            raise UsageError(
                title="unit_id needs unit-level pop_data",
                detail=(
                    "With pop_size, pop_data holds one row per area, so there are no "
                    "units to link to the sample."
                ),
                param="unit_id",
                got=unit_id,
                expected=None,
                hint="Drop unit_id: area means and sizes already describe the whole population.",
            )
        exact = predictor == "eb"

        try:
            # The row index ties each unit's diagnostics back to the caller's data.
            df_sample_lazy = self._data.with_row_index(_ROW).select(
                [pl.col(area_col), pl.col(y), pl.col(_ROW)]
                + feature_exprs
                + ([pl.col(unit_id)] if unit_id else [])
                + ([pl.col(weights).alias(_WEIGHT)] if weights else [])
            )
            df_sample_lazy = _standardize_area_col(df_sample_lazy, area_col)

            if drop_nulls:
                df_sample_lazy = df_sample_lazy.drop_nulls()

            df_sample = df_sample_lazy.sort(area_col).collect()

        except ColumnNotFoundError as e:
            raise ModelError(title="Missing columns", detail=str(e))

        if df_sample.height == 0:
            raise ModelError(title="Empty dataset", detail="Dataset empty after dropping nulls.")

        w_vec = df_sample[_WEIGHT].to_numpy().astype(float) if weights else None
        if w_vec is not None and not (np.isfinite(w_vec) & (w_vec > 0)).all():
            raise ModelError(
                title="Invalid survey weights",
                detail=f"{weights!r} must be positive and finite for every sampled unit.",
            )
        y_vec = df_sample[y].to_numpy()
        area_vec = df_sample[area_col].to_numpy()
        X_raw = covariate_matrix(df_sample, feature_names)

        if not (np.isfinite(y_vec).all() and np.isfinite(X_raw).all()):
            raise ModelError(
                title="Input data contains non-finite values",
                detail=(
                    "Missing or non-finite values found in 'y' or predictor variables. "
                    "Ensure 'drop_nulls=True' or clean your data manually."
                ),
            )

        unique_areas = np.unique(area_vec)
        n_areas = len(unique_areas)
        area_indices = np.searchsorted(unique_areas, area_vec)

        y_mean, y_std = np.mean(y_vec), np.std(y_vec)
        if y_std == 0:
            y_std = 1.0
        y_scaled = (y_vec - y_mean) / y_std

        X_means, X_stds = np.mean(X_raw, axis=0), np.std(X_raw, axis=0)
        X_stds[X_stds == 0] = 1.0
        X_scaled_raw = (X_raw - X_means) / X_stds

        if intercept:
            X_mat_scaled = np.column_stack((np.ones(len(y_vec)), X_scaled_raw))
            X_mat_raw = np.column_stack((np.ones(len(y_vec)), X_raw))
            final_feature_names = ["Intercept"] + feature_names
        else:
            X_mat_scaled, X_mat_raw = X_scaled_raw, X_raw
            final_feature_names = feature_names

        check_identified(X_mat_raw, final_feature_names)

        try:
            ols_beta, _, _, _ = np.linalg.lstsq(X_mat_scaled, y_scaled, rcond=None)
            ols_resid = y_scaled - X_mat_scaled @ ols_beta
            ols_sigma2 = np.var(ols_resid)
            init_sigma = np.sqrt(ols_sigma2) * 0.5
            init_log_sigma = np.log(max(init_sigma, 1e-3))
            init_params = jnp.array([init_log_sigma, init_log_sigma])
        except Exception:
            init_params = jnp.array([-0.5, -0.5])

        fit_func = fit_lmm_reml if method.upper() == "REML" else fit_lmm_ml

        opt_result = fit_func(
            init_params,
            jnp.array(X_mat_scaled),
            jnp.array(y_scaled),
            jnp.array(area_indices),
            n_areas,
            tol=tol,
            max_iter=max_iter,
        )

        if not opt_result.success:
            raise ModelError(
                title="Optimization failed",
                detail=(
                    "The optimizer did not converge, so the variance components are "
                    "unreliable: sigma_u tends to collapse to zero, reducing the EBLUP "
                    "to a synthetic regression with no borrowing of strength. Try "
                    "rescaling the outcome, dropping collinear covariates, or raising "
                    "max_iter."
                ),
            )

        sigma_e_raw = float(np.exp(opt_result.params[-2])) * y_std
        sigma_u_raw = float(np.exp(opt_result.params[-1])) * y_std

        raw_params = jnp.array([np.log(sigma_e_raw), np.log(sigma_u_raw)])
        neg_2_ll, beta_hat, beta_cov = evaluate_lmm_stats(
            raw_params,
            jnp.array(X_mat_raw),
            jnp.array(y_vec),
            jnp.array(area_indices),
            n_areas,
            method=method.upper(),
        )

        beta_hat, beta_cov = np.array(beta_hat), np.array(beta_cov)

        # Predictions use the weighted beta; diagnostics stay on the unweighted model.
        beta_pred, beta_pred_cov = beta_hat, beta_cov
        if w_vec is not None:
            beta_pred, u_smp, _ = _pseudo(
                y_vec,
                X_mat_raw,
                w_vec,
                area_indices,
                n_areas,
                bucket(X_mat_raw.shape[1], 4),
                sigma_e_raw**2,
                sigma_u_raw**2,
            )
            moments = pseudo_moments(
                X_mat_raw, w_vec, area_indices, n_areas, sigma_e_raw**2, sigma_u_raw**2
            )
            beta_pred_cov = moments.beta_cov
        beta_se = np.sqrt(np.diag(beta_pred_cov))

        try:
            lf_pop = pop_data.lazy().select(
                [pl.col(area_col)]
                + population_features(
                    x, self._data, pop_data.lazy(), drop_nulls, area_means=bool(pop_size)
                )
                + ([pl.col(pop_size)] if pop_size else [])
                + ([pl.col(unit_id)] if unit_id else [])
            )
            lf_pop = _standardize_area_col(lf_pop, area_col)

            if drop_nulls:
                lf_pop = lf_pop.drop_nulls()

            df_pop, labels = pl.collect_all([lf_pop, _area_labels(pop_data.lazy(), area_col)])

        except ColumnNotFoundError as e:
            raise ModelError(title="Missing Population Columns", detail=str(e))

        if not drop_nulls and df_pop.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ModelError(
                title="Null values in pop_data",
                detail="Population data contains nulls. Clean it or pass drop_nulls=True.",
            )
        num_pop_cols = feature_names + ([pop_size] if pop_size else [])
        if num_pop_cols and not np.isfinite(covariate_matrix(df_pop, num_pop_cols)).all():
            raise ModelError(
                title="Non-finite values in pop_data",
                detail="Population covariates and pop_size must be finite.",
            )

        if unit_id is not None:
            df_pop = _drop_sampled(df_pop, df_sample, unit_id, area_col)
        pop_areas = df_pop[area_col].unique().sort().to_numpy()
        n_pop_areas = len(pop_areas)

        if pop_size:
            # pop_size means one row per area; unit-level microdata here would
            # silently misalign area labels and predictions.
            if df_pop.height != n_pop_areas:
                raise ModelError(
                    title="Population data not aggregated",
                    detail=(
                        f"pop_size={pop_size!r} expects one row per area with the "
                        f"area's covariate means, but pop_data has {df_pop.height} "
                        f"rows for {n_pop_areas} areas. Aggregate it first, or drop "
                        "pop_size to pass unit-level microdata."
                    ),
                )
            pop_agg = df_pop.sort(area_col).rename({pop_size: "N_i"})
            N_i_for_boot = pop_agg["N_i"].to_numpy()
        else:
            pop_agg = (
                df_pop.group_by(area_col)
                .agg([pl.len().alias("N_i")] + [pl.mean(f).alias(f) for f in feature_names])
                .sort(area_col)
            )

            N_i_actual = pop_agg["N_i"].to_numpy()
            if np.max(N_i_actual) <= 1:
                N_i_for_boot = np.ones(n_pop_areas)
            else:
                N_i_for_boot = N_i_actual

        samp_agg = (
            df_sample.group_by(area_col)
            .agg(
                [pl.len().alias("n_i"), pl.mean(y).alias("y_bar_s")]
                + [pl.mean(f).alias(f) for f in feature_names]
            )
            .sort(area_col)
        )

        if exact and not pop_size:
            if df_pop.height == n_pop_areas:
                raise UsageError(
                    title="EB needs population sizes",
                    detail=(
                        "pop_data has one row per area and no pop_size, so the area "
                        "sizes the EB weights the observed outcomes by are unknown."
                    ),
                    param="pop_size",
                    got=None,
                    expected="a column of area population sizes",
                    hint="Pass pop_size with area means, or unit-level pop_data.",
                )
            pop_agg = _with_sampled_units(pop_agg, samp_agg, area_col, feature_names)
            N_i_for_boot = pop_agg["N_i"].to_numpy()
            pop_areas = pop_agg[area_col].to_numpy()
            n_pop_areas = len(pop_areas)
            labels = pl.concat(
                [labels, _area_labels(self._data.lazy(), area_col).collect()],
                how="vertical_relaxed",
            ).unique(subset=area_col, keep="first", maintain_order=True)

        df_pred = pop_agg.join(samp_agg, on=area_col, how="left", suffix="_smp")

        N_i = df_pred["N_i"].to_numpy()
        n_i = df_pred["n_i"].fill_null(0).to_numpy()
        y_bar_s = df_pred["y_bar_s"].fill_null(0.0).to_numpy()

        X_pop_means = covariate_matrix(df_pred, feature_names)
        X_smp_means = covariate_matrix(
            df_pred.with_columns(pl.col(f"{f}_smp").fill_null(0.0) for f in feature_names),
            [f"{f}_smp" for f in feature_names],
        )

        if intercept:
            X_pop_means = np.column_stack((np.ones(len(N_i)), X_pop_means))
            X_smp_means = np.column_stack((np.ones(len(N_i)), X_smp_means))

        gamma_i = sigma_u_raw**2 / (sigma_u_raw**2 + sigma_e_raw**2 / np.maximum(n_i, 1.0))
        gamma_i[n_i == 0] = 0.0

        if w_vec is None:
            u_hat = gamma_i * (y_bar_s - X_smp_means @ beta_hat)
        else:
            position = {a: i for i, a in enumerate(unique_areas)}
            area_of = np.array([position.get(a, -1) for a in pop_areas])
            u_hat = np.append(u_smp, 0.0)[area_of]
        if exact:
            if np.any(n_i > N_i):
                raise ModelError(
                    title="Sample larger than the population",
                    detail=(
                        f"{int(np.sum(n_i > N_i))} areas have more sampled units than "
                        f"their {pop_size!r} population size."
                    ),
                )
            f_i = n_i / N_i
            eblup_est = (
                f_i * y_bar_s
                + (X_pop_means - f_i[:, None] * X_smp_means) @ beta_pred
                + (1.0 - f_i) * u_hat
            )
        else:
            eblup_est = X_pop_means @ beta_pred + u_hat

        mse_est = np.zeros(n_pop_areas)

        if options.is_bootstrap(mse_type):
            log.info(f"Computing Parametric Bootstrap MSE (BHF) with {n_reps} reps...")

            seed_val = resolve_seed(rng)
            rng_key = jax.random.PRNGKey(seed_val)

            pop_area_map = {a: i for i, a in enumerate(pop_areas)}
            n_smp = len(unique_areas)
            n_smp_b = bucket(n_smp, 16)
            n_pop_b = bucket(n_pop_areas, 16)
            # Areas missing from the census (and padded areas) index past the population.
            smp_area_idx_in_pop = np.array(
                [pop_area_map.get(a, n_pop_b) for a in unique_areas]
            )
            smp_area_idx_in_pop = pad(smp_area_idx_in_pop, (n_smp_b,), fill=n_pop_b)

            smp_counts = np.bincount(area_indices, minlength=n_smp)
            max_n_smp = int(smp_counts.max()) if n_smp else 0
            width = bucket(max_n_smp, 8) if max_n_smp else 0

            # Vectorized scatter into bucketed padded tensors to reuse compiled executables.
            n_cols_smp = X_mat_raw.shape[1]
            n_cols_b = bucket(n_cols_smp, 4)
            X_smp_padded = np.zeros((n_smp_b, width, n_cols_b))
            mask_smp = np.zeros((n_smp_b, width))
            w_smp = np.zeros((n_smp_b, width)) if weights else None
            if len(area_indices):
                pos = np.arange(len(area_indices)) - np.r_[0, np.cumsum(smp_counts)[:-1]][
                    area_indices
                ]
                X_smp_padded[area_indices, pos, :n_cols_smp] = X_mat_raw
                mask_smp[area_indices, pos] = 1.0
                if w_smp is not None:
                    w_smp[area_indices, pos] = w_vec

            icc = sigma_u_raw**2 / (sigma_u_raw**2 + sigma_e_raw**2)
            # Refits from a zero variance only move up, so correcting would shrink the MSE further.
            double = mse_type == "double_bootstrap" and icc >= BOUNDARY_TOL
            mse_vals, n_failed = mse_bootstrap_bhf(
                rng_key,
                n_reps,
                jnp.array(X_smp_padded),
                jnp.array(mask_smp),
                jnp.array(pad(X_pop_means, (n_pop_b, n_cols_b))),
                jnp.array(pad(N_i_for_boot, (n_pop_b,), fill=1.0)),
                jnp.array(smp_area_idx_in_pop),
                jnp.array(pad(beta_pred, (n_cols_b,))),
                sigma_u_raw,
                sigma_e_raw,
                progress_bar=progress_bar,
                has_intercept=intercept,
                exact=exact,
                w_smp=None if w_smp is None else jnp.array(w_smp),
                double=double,
                method=method,
            )
            mse_est = mse_vals[:n_pop_areas]
            warn_unconverged_refits(n_failed, 2 * n_reps if double else n_reps, USE_ANALYTICAL)
            warn_zero_area_variance(
                icc,
                "The intra-area correlation",
                hint=USE_ANALYTICAL,
                double=mse_type == "double_bootstrap",
            )

        else:
            log.info("Computing Analytical MSE (Prasad-Rao)...")

            # Every fitted area, not only those also in pop_data: all of them
            # inform the variance components.
            var_cov_params = variance_components_cov_bhf(
                sigma_u_raw**2,
                sigma_e_raw**2,
                jnp.array(np.bincount(area_indices, minlength=n_areas)),
            )

            # Under the EB only out-of-sample units are predicted: their covariate means
            # enter g2, and their own errors add (N - n) sigma_e^2 / N^2.
            unsampled = 1.0 - f_i if exact else np.ones(n_pop_areas)
            X_target = X_pop_means
            if exact:
                X_target = np.divide(
                    X_pop_means - f_i[:, None] * X_smp_means,
                    unsampled[:, None],
                    out=np.zeros_like(X_pop_means),
                    where=unsampled[:, None] > 0,
                )
            finite = not exact and np.max(N_i_for_boot) > 1.0
            var_bias = None
            if method == "ML":
                var_bias = variance_components_bias_ml(
                    X_mat_raw,
                    area_indices,
                    n_areas,
                    sigma_e_raw**2,
                    sigma_u_raw**2,
                    beta_cov,
                    var_cov_params,
                )
            if w_vec is None:
                mse_vals = analytical_mse_bhf(
                    sigma_u_raw**2,
                    sigma_e_raw**2,
                    jnp.array(beta_cov),
                    jnp.array(X_target),
                    jnp.array(n_i),
                    var_cov_params=var_cov_params,
                    X_smp_means=jnp.array(X_smp_means),
                    var_bias=var_bias,
                )
            else:
                mse_vals = analytical_mse_pseudo(
                    moments,
                    sigma_e_raw**2,
                    sigma_u_raw**2,
                    var_cov_params,
                    X_target,
                    area_of,
                    N=N_i if finite else None,
                    var_bias=var_bias,
                )
            mse_est = unsampled**2 * np.array(mse_vals)
            if exact:
                mse_est = mse_est + (N_i - n_i) * sigma_e_raw**2 / N_i**2
            elif finite and w_vec is None:
                # With known sizes the target is the finite population mean, as in the
                # bootstrap: its unit errors add sigma_e^2 / N, less what the sample shares.
                f_i = n_i / N_i
                x_gap = X_pop_means - gamma_i[:, None] * X_smp_means
                shared = np.einsum("ij,jk,ik->i", x_gap, beta_cov, X_smp_means)
                mse_est = (
                    mse_est
                    + (1.0 - 2.0 * gamma_i) * sigma_e_raw**2 / N_i
                    - 2.0 * f_i * (1.0 - gamma_i) * shared
                )

        area_label = _label_map(labels, area_col)
        predictions = []
        for i, area_name in enumerate(pop_areas):
            val = float(eblup_est[i])
            m = float(mse_est[i])
            predictions.append(
                SAEPred(
                    area=area_label[area_name],
                    indicator="Mean",
                    pred=val,
                    mse=m,
                    cv=float(np.sqrt(m) / val) if val != 0 else None,
                    lci=float(val - 1.96 * np.sqrt(m)),
                    uci=float(val + 1.96 * np.sqrt(m)),
                    in_sample=bool(n_i[i] > 0),
                )
            )

        n_obs = len(y_vec)
        n_params = len(beta_hat) + 2

        n_params_fixed = X_mat_raw.shape[1]
        # The kernel's deviance omits the 2*pi constant: (n - p)*log(2*pi) for
        # REML, n*log(2*pi) for ML. Using the REML constant for both skews ML
        # AIC/BIC by ~1.84 per covariate — enough to flip a model selection.
        if method.upper() == "REML":
            const_term = (n_obs - n_params_fixed) * np.log(2 * np.pi)
        else:
            const_term = n_obs * np.log(2 * np.pi)

        corrected_neg_2_ll = float(neg_2_ll + const_term)
        log_ll = corrected_neg_2_ll * -0.5
        aic = corrected_neg_2_ll + 2 * n_params
        bic = corrected_neg_2_ll + n_params * np.log(n_obs)
        kic = corrected_neg_2_ll + 3 * n_params

        fe = [
            FixedEffect(
                term=name,
                est=float(beta_pred[i]),
                se=float(beta_se[i]),
                t_score=float(beta_pred[i] / beta_se[i]) if beta_se[i] > 0 else 0.0,
                p_value=float(2 * (1 - stats.norm.cdf(abs(beta_pred[i] / beta_se[i]))))
                if beta_se[i] > 0
                else 1.0,
                lci=float(beta_pred[i] - 1.96 * beta_se[i]),
                uci=float(beta_pred[i] + 1.96 * beta_se[i]),
            )
            for i, name in enumerate(final_feature_names)
        ]

        results = SAEResults(
            level="Unit Level",
            y=y,
            model_type=f"BHF (EBLUP{', weighted' if weights else ''}) - MSE: {mse_type.replace('_', ' ').title()}",
            stats=SAEStats(
                method=method,
                n_obs=n_obs,
                n_areas=n_areas,
                log_likelihood=float(log_ll),
                aic=float(aic),
                bic=float(bic),
                kic=float(kic),
                data_key=data_key(area_vec, y_vec),
            ),
            fixed_effects=fe,
            variance_components=_components(sigma_u_raw, sigma_e_raw),
            prediction=sort_predictions(predictions),
            diagnostics=_diagnostics(
                self._data,
                area_col,
                df_sample,
                unique_areas,
                area_indices,
                pop_areas,
                area_label,
                y=y_vec,
                X=X_mat_raw,
                names=final_feature_names,
                beta=beta_hat,
                sigma_e2=sigma_e_raw**2,
                sigma_u2=sigma_u_raw**2,
                settings=FitSettings(
                    method=method.lower(),
                    mse=mse_type,
                    n_reps=n_reps if options.is_bootstrap(mse_type) else None,
                    seed=int(seed_val) if options.is_bootstrap(mse_type) else None,
                ),
            ),
            _area_dtype=labels.schema[_LABEL],
        )
        return call.attach(results)

    def stepwise(
        self,
        y: str,
        *,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        pop_data: pl.DataFrame | pl.LazyFrame | None = None,
        transformation: Literal["none", "log", "boxcox"] = "none",
        boxcox_param: float | None = None,
        transform_shift: float = 0.0,
        direction: Literal["both", "forward", "backward"] = "both",
        criterion: Literal["aic", "bic", "kic"] = "aic",
        start: str | Sequence[str] | None = None,
        vif_max: float | None = None,
        drop_nulls: bool = False,
        tol: float = 1e-5,
        max_iter: int = 100,
        max_steps: int = 1000,
    ) -> Stepwise:
        """Choose covariates among the terms of `x` by ML nested-error LMM fits.

        Each step drops or adds the one term that lowers the criterion most, and stops
        when none does. Every distinct model evaluated is kept on the returned `Stepwise`;
        call `.eblup(...)` or `.ebp(...)` on it to fit the winner, a model ID, or the top
        candidates.

        Parameters
        ----------
        y, area, pop_data, transformation, boxcox_param, transform_shift, drop_nulls, tol, max_iter
            As for `eblup` / `ebp`. `pop_data` is optional here and forwarded if given.
            Under ``transformation="boxcox"``, pass a fixed `boxcox_param` so ML
            likelihoods compare on the same scale.
        x
            Candidate terms, as for `eblup` / `ebp`.
        direction
            "forward" only adds terms, "backward" only drops them, "both" does either.
        criterion
            Information criterion to minimize; BIC uses `log(n_obs)`.
        start
            Terms of the first model. None starts from all of `x`, or from none with
            ``direction="forward"``.
        vif_max
            A term is added only if every VIF of the new model stays at or below this.
        max_steps
            Most steps taken before stopping.
        """
        from svy_sae.unit._stepwise import stepwise

        result = stepwise(
            self._data,
            y=y,
            x=x,
            area=area,
            transformation=transformation,
            boxcox_param=boxcox_param,
            transform_shift=transform_shift,
            direction=direction,
            criterion=criterion,
            start=start,
            vif_max=vif_max,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            max_steps=max_steps,
        )
        norm_transform = str(transformation).strip().lower()
        shared: dict = {
            "self": self,
            "y": y,
            "x": [],
            "area": area,
            "drop_nulls": drop_nulls,
            "tol": tol,
            "max_iter": max_iter,
        }
        if pop_data is not None:
            shared["pop_data"] = pop_data
        ebp_args = {
            **shared,
            "transformation": norm_transform,
            "boxcox_param": boxcox_param,
            "transform_shift": transform_shift,
        }
        calls = {"ebp": Call("ebp", ebp_args)}
        if norm_transform == "none":
            calls["eblup"] = Call("eblup", shared)
        result._calls = calls
        return result

    def ebp(
        self,
        y: str,
        *,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        pop_data: pl.DataFrame | pl.LazyFrame,
        predictor: Literal["ceb", "eb"] = "ceb",
        unit_id: str | None = None,
        transformation: Literal["boxcox", "log", "none"] = "boxcox",
        boxcox_param: float | None = None,
        boxcox_bounds: tuple[float, float] = (-2.0, 2.0),
        transform_shift: float = 0.0,
        method: Literal["reml", "ml"] = "reml",
        indicators: _IndicatorLike | Sequence[_IndicatorLike],
        # Fewer leave about a percentage point of Monte Carlo error on skewed data.
        n_mc: int = 200,
        # Lower than eblup's: each EBP replicate reruns the whole simulation.
        n_reps: int = 100,
        mse: Literal["bootstrap", "double_bootstrap"] = "bootstrap",
        weights: str | None = None,
        drop_nulls: bool = False,
        rng: int | RNGLike | None = None,
        max_iter: int = 100,
        tol: float = 1e-5,
        progress_bar: bool = True,
    ) -> SAEResults:
        """Molina-Rao empirical best prediction of area indicators.

        Fits the nested-error model on a transformed scale, simulates the outcome of
        every census unit from it, and averages each indicator over `n_mc`
        simulated populations. The MSE is a parametric bootstrap.

        The census EB ("ceb") simulates every unit of `pop_data` and uses the sample
        only to fit the model, so its estimates do not need the survey to belong to
        the census; its bootstrap MSE does (see `n_reps`). The EB ("eb") keeps the
        observed outcomes of sampled units and simulates the rest.

        Parameters
        ----------
        y
            Column of the outcome, on its original scale.
        x
            Covariates: column names or svy terms such as ``Cat("region")``.
        area
            Column of area identifiers, in `data` and `pop_data`.
        pop_data
            The census: one row per population unit, with the covariates. Its areas
            are the ones predicted. One row for every area, as with area means, raises
            under "ceb" and warns under "eb".
        predictor
            "ceb" or "eb". Under "eb" without `unit_id`, `pop_data` must hold only
            out-of-sample units: a full census would count sampled units twice.
        unit_id
            Under "eb", a column identifying units in both `data` and `pop_data`; the
            census rows of sampled units are dropped.
        transformation
            Applied to `y` before fitting: "boxcox", "log" or "none".
        boxcox_param
            Box-Cox lambda. None estimates it within `boxcox_bounds`, again in every
            bootstrap replicate, so the MSE includes its uncertainty.
        boxcox_bounds
            Interval searched for lambda.
        transform_shift
            Added to `y` before the log or Box-Cox transformation, so every value is
            positive.
        method
            Estimation of the variance components and of lambda: REML or ML. Under ML
            the likelihoods of models with different covariates are comparable, for
            Box-Cox at the same `boxcox_param`.
        indicators
            One or several of what `Indicator` offers: `Indicator.MEAN`, `MEDIAN`, `GINI`
            and `QSR`, or "mean", "median", "gini" and "qsr"; `Indicator.FGT`, for poverty
            measures at a given line; and functions of your own. A function receives the
            simulated outcomes of all areas, padded to the largest one, a mask that is 1
            for real units and the number of units per area, and returns one value per
            area using ``jax.numpy``; its name is its label. `Indicator.Custom` gives
            other names, and takes functions that return several values.
            Under "boxcox", unbounded indicators such as the mean can be unstable:
            prefer "log" or "none" for them, or raise `n_mc`. When lambda is estimated
            near 0 or below, a single replicate can make their MSE many times too big;
            a warning says so.
        n_mc
            Simulated populations the indicators are averaged over.
        n_reps
            Bootstrap replicates for the MSE; each reruns the simulation. 0 skips
            the bootstrap, leaving the MSE, CV and interval missing.
            The bootstrap takes the sample to be part of `pop_data`,
            as when the survey was drawn from the census; for a survey drawn apart
            from it, the MSE is too small by a margin that grows with the sampling
            fraction.
        mse
            "double_bootstrap" bootstraps each replicate once more to correct part of the
            bias of "bootstrap", which is largest with few areas. It doubles the time. Use
            it with `n_reps` near 1000: at 100, Monte Carlo error exceeds that bias.
        weights
            Column of survey weights for the pseudo-EBP of Guadarrama, Molina and
            Rao (2018), which guards against informative sampling; the variance
            components stay unweighted. Needs "log" or "none".
        drop_nulls
            Drop rows with nulls in the model's columns. Otherwise a null raises.
        rng
            Seed or generator for the simulation and the bootstrap.
        max_iter
            Iteration limit of the optimizer.
        tol
            The optimizer stops when the gradient per observation is below this.
        progress_bar
            Show bootstrap progress on stderr once a bootstrap runs past 2 s.
        """
        call = Call("ebp", locals())
        from scipy import stats

        area_col = area.name if hasattr(area, "name") else str(area)
        mse = options.normalize(mse, options.MSE, "mse")
        if mse == "analytical":
            raise UsageError(
                title="No analytical MSE for ebp",
                detail="The indicators are not linear in the outcome, so it has only a bootstrap.",
                param="mse",
                got="analytical",
                expected=["bootstrap", "double_bootstrap"],
                hint="Drop mse=, or pass n_reps=0 to skip the MSE.",
            )
        check_control_params(
            tol=tol,
            max_iter=max_iter,
            n_reps=n_reps,
            min_reps=2 if mse == "double_bootstrap" and n_reps != 0 else 0,
            n_mc=n_mc,
        )
        method = options.normalize(method, options.METHOD, "method")
        transformation = options.normalize(
            transformation, options.TRANSFORMATION, "transformation"
        )
        feature_exprs, _ = resolve_model_features(x, self._data)
        if weights is not None and transformation == "boxcox":
            raise UsageError(
                title="No Box-Cox with survey weights",
                detail=(
                    "The weighted EBP is defined for transformation='none' or 'log'; "
                    "the Box-Cox parameter has no weighted estimator here."
                ),
                param="transformation",
                got="boxcox",
                expected=["none", "log"],
            )
        predictor = options.normalize(predictor, options.PREDICTOR, "predictor")
        if unit_id is not None and predictor == "ceb":
            raise UsageError(
                title="unit_id needs the EB",
                detail=(
                    "The census EB simulates every census unit, so it has no use for a "
                    "link to the sample. Pass predictor='eb' to keep the observed outcomes."
                ),
                param="predictor",
                got="ceb",
                expected=["eb"],
            )
        exact = predictor == "eb"

        resolved_names, indicator_fns_tuple, poverty = _resolve_indicators(indicators)

        try:
            # The row index ties each unit's diagnostics back to the caller's data.
            df_sample_lazy = self._data.with_row_index(_ROW).select(
                [pl.col(area_col), pl.col(y), pl.col(_ROW)]
                + ([pl.col(weights)] if weights else [])
                + ([pl.col(unit_id)] if unit_id else [])
                + feature_exprs
            )
            df_sample_lazy = _standardize_area_col(df_sample_lazy, area_col)

            if drop_nulls:
                df_sample_lazy = df_sample_lazy.drop_nulls()

            df_sample = df_sample_lazy.sort(area_col).collect()

        except ColumnNotFoundError as e:
            raise ModelError(title="Missing Sample Columns", detail=str(e))

        if df_sample.height == 0:
            raise ModelError(
                title="Empty Dataset", detail="Sample data is empty after dropping nulls."
            )

        feature_names = [
            f for f in df_sample.columns if f not in (area_col, y, _ROW, weights, unit_id)
        ]
        w_vec = df_sample[weights].to_numpy().astype(float) if weights else None
        if w_vec is not None and not (np.isfinite(w_vec) & (w_vec > 0)).all():
            raise ModelError(
                title="Invalid survey weights",
                detail=f"{weights!r} must be positive and finite for every sampled unit.",
            )
        y_vec = df_sample[y].to_numpy()
        area_vec = df_sample[area_col].to_numpy()
        X_raw = covariate_matrix(df_sample, feature_names)

        if not (np.isfinite(y_vec).all() and np.isfinite(X_raw).all()):
            raise ModelError(
                title="Input data contains non-finite values",
                detail=(
                    "Missing or non-finite values found in 'y' or predictor variables. "
                    "Ensure 'drop_nulls=True' or clean your data manually."
                ),
            )
        check_identified(
            np.column_stack((np.ones(len(y_vec)), X_raw)), ["Intercept"] + feature_names
        )
        lines = tuple(None if p is None else p._line_for(y_vec) for p in poverty)

        unique_sample_areas = np.unique(area_vec)
        n_sample_areas = len(unique_sample_areas)
        area_indices = np.searchsorted(unique_sample_areas, area_vec)

        y_shifted = y_vec + transform_shift
        # Both log and Box-Cox need a strictly positive outcome. Without this
        # check a zero slips through as log(1e-6) ~ -13.8 (Box-Cox clamps) or
        # -inf (log), silently skewing the fit with no diagnostic.
        if transformation in ("boxcox", "log") and np.any(y_shifted <= 0):
            n_bad = int(np.sum(y_shifted <= 0))
            raise ModelError(
                title="Non-positive outcome under log/Box-Cox",
                detail=(
                    f"{n_bad} value(s) of '{y}' are <= 0 after "
                    f"transform_shift={transform_shift}. The '{transformation}' "
                    "transformation needs a strictly positive outcome; raise "
                    "transform_shift or use transformation='none'."
                ),
            )
        est_lambda = boxcox_param
        if transformation == "boxcox" and est_lambda is None:
            # Standardize the covariates but keep the intercept column intact —
            # z-scoring a constant column zeroes it, and lambda would then be
            # profiled under a model with no intercept, unlike the fit below.
            X_est_s = np.column_stack(
                (
                    np.ones(len(y_shifted)),
                    (X_raw - np.mean(X_raw, 0)) / (np.std(X_raw, 0) + 1e-6),
                )
            )

            est_lambda = estimate_boxcox_lambda(
                jnp.array(X_est_s),
                jnp.array(y_shifted),
                jnp.array(area_indices),
                n_sample_areas,
                interval=boxcox_bounds,
                method=method,
            )

        # lambda is traced, so "log" and "none" still need a real float here.
        if est_lambda is None:
            est_lambda = 0.0

        y_trans = (
            np.array(boxcox_transform(jnp.array(y_shifted), est_lambda))
            if transformation == "boxcox"
            else (np.log(y_shifted) if transformation == "log" else y_shifted)
        )

        yt_mean, yt_std = np.mean(y_trans), np.std(y_trans)
        y_fit = (y_trans - yt_mean) / (yt_std if yt_std != 0 else 1.0)
        X_m, X_s = np.mean(X_raw, 0), np.std(X_raw, 0)
        X_s[X_s == 0] = 1.0

        X_fit = np.column_stack((np.ones(len(y_fit)), (X_raw - X_m) / X_s))

        fit_func = fit_lmm_reml if method == "REML" else fit_lmm_ml
        opt = fit_func(
            jnp.array([-0.5, -0.5]),
            jnp.array(X_fit),
            jnp.array(y_fit),
            jnp.array(area_indices),
            n_sample_areas,
            tol=tol,
            max_iter=max_iter,
        )

        if not opt.success:
            raise ModelError(
                title="Optimization failed",
                detail=(
                    "The optimizer did not converge on the transformed outcome, so "
                    "the variance components are unreliable: sigma_u tends to collapse to "
                    "zero, leaving the EBP with no area effects. Try another "
                    "transformation or transform_shift, dropping collinear covariates, "
                    "or raising max_iter."
                ),
            )

        sigma_e_trans = float(np.exp(opt.params[-2])) * yt_std
        sigma_u_trans = float(np.exp(opt.params[-1])) * yt_std
        X_model_trans = np.column_stack((np.ones(len(y_trans)), X_raw))

        neg_2_ll, beta_hat, beta_cov = evaluate_lmm_stats(
            jnp.array([np.log(sigma_e_trans), np.log(sigma_u_trans)]),
            jnp.array(X_model_trans),
            jnp.array(y_trans),
            jnp.array(area_indices),
            n_sample_areas,
            method=method,
        )
        beta_hat = np.array(beta_hat)
        beta_se = np.sqrt(np.diag(np.array(beta_cov)))

        n_obs = len(y_vec)
        n_params = len(beta_hat) + 2

        # As in eblup, the 2*pi constant the kernel omits depends on the method.
        n_eff = n_obs - X_model_trans.shape[1] if method == "REML" else n_obs
        const_term = n_eff * np.log(2 * np.pi)
        corrected_neg_2_ll = float(neg_2_ll + const_term)
        log_ll = corrected_neg_2_ll * -0.5
        aic = corrected_neg_2_ll + 2 * n_params
        bic = corrected_neg_2_ll + n_params * np.log(n_obs)
        kic = corrected_neg_2_ll + 3 * n_params

        try:
            lf_pop = pop_data.lazy().select(
                [pl.col(area_col)]
                + ([pl.col(unit_id)] if unit_id else [])
                + population_features(x, self._data, pop_data.lazy(), drop_nulls)
            )
            lf_pop = _standardize_area_col(lf_pop, area_col)

            if drop_nulls:
                lf_pop = lf_pop.drop_nulls()

            df_pop, labels = pl.collect_all([lf_pop, _area_labels(pop_data.lazy(), area_col)])

        except ColumnNotFoundError as e:
            raise ModelError(
                title="Missing Population Columns",
                detail=f"Population data is missing columns required by the model formula.\nDetails: {str(e)}",
            )

        if not drop_nulls and df_pop.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ModelError(
                title="Null values in pop_data",
                detail="Population data contains nulls. Clean it or pass drop_nulls=True.",
            )
        if feature_names and not np.isfinite(covariate_matrix(df_pop, feature_names)).all():
            raise ModelError(
                title="Non-finite values in pop_data",
                detail="Population covariates must be finite.",
            )

        # With unit_id, pop_data must hold the sampled units, which area means do not.
        if unit_id is None:
            check_unit_level(df_pop[area_col], exact)
        else:
            df_pop = _drop_sampled(df_pop, df_sample, unit_id, area_col)
        pop_area_col = df_pop[area_col]
        if exact:
            pop_area_col = pl.concat([pop_area_col, df_sample[area_col]])
            labels = pl.concat(
                [labels, _area_labels(self._data.lazy(), area_col).collect()],
                how="vertical_relaxed",
            ).unique(subset=area_col, keep="first", maintain_order=True)
        pop_areas = pop_area_col.unique().sort().to_numpy()
        n_pop_areas = len(pop_areas)
        pop_groups = df_pop.partition_by(area_col, as_dict=True)
        sample_groups = df_sample.partition_by(area_col, as_dict=True)

        # Under the EB an area's sampled units come first, so the bootstrap
        # sample is the leading units of each bootstrap population.
        ordered_pop_matrices, counts_list, observed = [], [], []
        for area_val in pop_areas:
            group_key = (area_val,)
            mat = np.zeros((0, len(feature_names)))
            if group_key in pop_groups:
                mat = covariate_matrix(pop_groups[group_key], feature_names)
            y_seen = np.zeros(0)
            if exact and group_key in sample_groups:
                smp_area = sample_groups[group_key]
                mat = np.vstack((covariate_matrix(smp_area, feature_names), mat))
                y_seen = smp_area[y].to_numpy().astype(float)
            ordered_pop_matrices.append(mat)
            counts_list.append(len(mat))
            observed.append(y_seen)

        # One padded tensor per size bucket, so small areas are not padded to the largest.
        n_cols = len(feature_names) + 1
        # Covariate columns are padded (zeros, beta 0) so that changing the model's
        # covariates reuses the compiled simulation and bootstrap.
        n_cols_b = bucket(n_cols, 4)
        # Predictions use the weighted beta; diagnostics stay on the unweighted model.
        beta_pred, u_smp, gamma_smp = beta_hat, None, None
        if w_vec is not None:
            beta_pred, u_smp, gamma_smp = _pseudo(
                y_trans,
                X_model_trans,
                w_vec,
                area_indices,
                n_sample_areas,
                n_cols_b,
                sigma_e_trans**2,
                sigma_u_trans**2,
            )
        beta_sim = jnp.array(pad(beta_pred, (n_cols_b,)))
        buckets = size_buckets(counts_list, _POP_BUCKETS)
        pop_buckets, obs_buckets = [], []
        for idx in buckets:
            b_max = int(max(counts_list[i] for i in idx))
            Xb = np.zeros((len(idx), b_max, n_cols_b))
            mb = np.zeros((len(idx), b_max))
            yb, ob = np.zeros((len(idx), b_max)), np.zeros((len(idx), b_max))
            for row, i in enumerate(idx):
                n_i = counts_list[i]
                if n_i > 0:
                    Xb[row, :n_i, :n_cols] = np.column_stack(
                        (np.ones(n_i), ordered_pop_matrices[i])
                    )
                    mb[row, :n_i] = 1.0
                n_seen = len(observed[i])
                yb[row, :n_seen], ob[row, :n_seen] = observed[i], 1.0
            pop_buckets.append((np.asarray(idx), Xb, mb))
            obs_buckets.append((jnp.array(yb), jnp.array(ob)) if exact else (None, None))

        resid = y_trans - X_model_trans @ beta_hat
        u_eblup_pop, gamma_pop = np.zeros(n_pop_areas), np.zeros(n_pop_areas)

        if u_smp is not None:
            g_smp, u_smp_vals = np.asarray(gamma_smp), np.asarray(u_smp)
        else:
            n_s_arr = np.bincount(area_indices, minlength=n_sample_areas).astype(float)
            r_sum_arr = np.bincount(area_indices, weights=resid, minlength=n_sample_areas)
            g_smp = sigma_u_trans**2 / (sigma_u_trans**2 + sigma_e_trans**2 / np.maximum(n_s_arr, 1.0))
            u_smp_vals = g_smp * (r_sum_arr / np.maximum(n_s_arr, 1.0))

        sample_u_dict = {
            a_val: (g_smp[i], u_smp_vals[i]) for i, a_val in enumerate(unique_sample_areas)
        }

        for i, a_val in enumerate(pop_areas):
            if a_val in sample_u_dict:
                gamma_pop[i], u_eblup_pop[i] = sample_u_dict[a_val]

        seed_val = resolve_seed(rng)
        rng_key = jax.random.PRNGKey(seed_val)

        sim_key, mse_key = jax.random.split(rng_key)

        # Each bucket simulates only its own areas, but the RNG keys are split over
        # every area and indexed — an area's draws must not depend on which bucket
        # it landed in.
        res_sim_tuple = tuple(np.zeros(n_pop_areas) for _ in indicator_fns_tuple)
        for (idx, Xb, mb), (yb, ob) in zip(pop_buckets, obs_buckets):
            out = simulate_ebp_padded(
                sim_key,
                n_mc,
                jnp.array(Xb),
                jnp.array(mb),
                beta_sim,
                jnp.array(u_eblup_pop[idx]),
                jnp.array(gamma_pop[idx]),
                sigma_u_trans,
                sigma_e_trans,
                est_lambda,
                transform_shift,
                lines,
                indicator_fns=indicator_fns_tuple,
                transformation=transformation,
                area_idx=jnp.array(idx),
                n_areas_total=n_pop_areas,
                y_obs=yb,
                obs_mask=ob,
            )
            for k, arr in enumerate(out):
                res_sim_tuple[k][idx] = np.asarray(arr)

        results_map = {}
        for i, name in enumerate(resolved_names):
            results_map[name] = np.array(res_sim_tuple[i])

        # Unbounded indicators can be dominated by back-transformed tail draws; warn rather
        # than clip. Bounded ones (headcount, gap, severity, gini) cannot trip this.
        y_scale = float(np.max(np.abs(y_vec))) if len(y_vec) else 0.0
        for name, est in results_map.items():
            wild = np.isfinite(est) & (np.abs(est) > 10.0 * y_scale)
            if y_scale > 0 and wild.any():
                log.warning(
                    f"Indicator '{name}': {int(wild.sum())} area estimate(s) exceed 10x "
                    f"the largest observed outcome (max {np.abs(est[wild]).max():.3g} vs "
                    f"observed {y_scale:.3g}). The {transformation!r} back-transformation "
                    "amplifies extreme simulated draws, and unbounded indicators have no "
                    "protection against this; their bootstrap MSEs are unreliable too. "
                    "Consider a bounded indicator, transformation='log' or 'none', or "
                    "a larger n_mc. See the `indicators` parameter of UnitLevel.ebp."
                )

        mse_results: dict[str, np.ndarray] = {}

        # Skip the bootstrap entirely when no MSE was asked for: it is the
        # expensive half of an EBP fit.
        if n_reps > 0:
            log.info(f"Running bootstrap with {n_reps} reps...")

            pop_area_map = {a: i for i, a in enumerate(pop_areas)}
            # Areas missing from the census index past it: refit on, never predicted.
            smp_area_idx_in_pop = np.array(
                [pop_area_map.get(a, n_pop_areas) for a in unique_sample_areas]
            )

            n_smp = len(unique_sample_areas)
            smp_counts = np.bincount(area_indices, minlength=n_smp)
            max_n_smp = int(smp_counts.max()) if n_smp else 0

            # Padded so refits reuse the compiled bootstrap; padded areas index past the
            # population, where JAX drops their updates.
            n_smp_b = bucket(n_smp, 16)
            width = bucket(max_n_smp, 8) if max_n_smp else 0
            smp_area_idx_in_pop = pad(smp_area_idx_in_pop, (n_smp_b,), fill=n_pop_areas)

            X_smp_padded = np.zeros((n_smp_b, width, n_cols_b))
            mask_smp = np.zeros((n_smp_b, width))
            w_smp = np.zeros((n_smp_b, width)) if weights else None
            if len(area_indices):
                pos = np.arange(len(area_indices)) - np.r_[0, np.cumsum(smp_counts)[:-1]][
                    area_indices
                ]
                X_smp_padded[area_indices, pos, :n_cols] = X_model_trans
                mask_smp[area_indices, pos] = 1.0
                if w_smp is not None:
                    w_smp[area_indices, pos] = w_vec

            icc = sigma_u_trans**2 / (sigma_u_trans**2 + sigma_e_trans**2)
            # Refits from a zero variance only move up, so correcting would shrink the MSE further.
            double = mse == "double_bootstrap" and icc >= BOUNDARY_TOL
            boot_mse_map, n_failed, top_share, uncorrected = mse_bootstrap_ebp(
                mse_key,
                n_reps,
                n_mc,
                jnp.array(X_smp_padded),
                jnp.array(mask_smp),
                None,
                None,
                jnp.array(smp_area_idx_in_pop),
                beta_sim,
                sigma_u_trans,
                sigma_e_trans,
                est_lambda,
                transform_shift,
                indicators=list(zip(resolved_names, indicator_fns_tuple, lines)),
                progress_bar=progress_bar,
                transformation=transformation,
                pop_buckets=tuple(
                    (jnp.array(i), jnp.array(X), jnp.array(m)) for i, X, m in pop_buckets
                ),
                w_smp=None if w_smp is None else jnp.array(w_smp),
                N_i=jnp.array(counts_list, dtype=jnp.float64),
                obs_buckets=tuple(ob for _, ob in obs_buckets) if exact else None,
                lambda_bounds=(
                    boxcox_bounds if transformation == "boxcox" and boxcox_param is None else None
                ),
                double=double,
                method=method,
            )

            mse_results.update(boot_mse_map)
            n_refits = 2 * n_reps if double else n_reps
            warn_unconverged_refits(n_failed, n_refits, hint="Treat this MSE as unreliable.")
            unstable_hint = (
                'Use transformation="log" for unbounded indicators such as the mean.'
                if transformation == "boxcox"
                else "Raise n_reps."
            )
            warn_dominant_replicate(top_share, n_reps, hint=unstable_hint)
            warn_uncorrected(uncorrected, n_reps, hint=unstable_hint)
            warn_zero_area_variance(
                icc,
                "The intra-area correlation",
                hint="Check the covariates.",
                double=mse == "double_bootstrap",
            )

        area_label = _label_map(labels, area_col)
        nonfinite_hint = (
            "Simulated outcomes can be 0 or negative (draws past the Box-Cox pole map "
            "to 0), and padded entries have mask == 0. Guard logarithms and divisions "
            "with jnp.where, or try transformation='log'."
            if transformation == "boxcox"
            else (
                "Simulated outcomes can be 0 or negative, and padded entries have "
                "mask == 0. Guard logarithms and divisions with jnp.where."
            )
        )
        warn_nonfinite_indicators(
            results_map,
            mse_results,
            [area_label[a] for a in pop_areas],
            hint=nonfinite_hint,
        )
        sampled = set(unique_sample_areas.tolist())
        predictions = []
        for i, area_name in enumerate(pop_areas):
            for name in resolved_names:
                if name in results_map:
                    val = float(results_map[name][i])
                    mse_val = cv = lci = uci = None
                    if name in mse_results:
                        mse_val = float(mse_results[name][i])
                        rmse = np.sqrt(mse_val)
                        cv = float(rmse / val) if val != 0 else None
                        lci, uci = float(val - 1.96 * rmse), float(val + 1.96 * rmse)
                    predictions.append(
                        SAEPred(
                            area=area_label[area_name],
                            indicator=name,
                            pred=val,
                            mse=mse_val,
                            cv=cv,
                            lci=lci,
                            uci=uci,
                            in_sample=area_name in sampled,
                        )
                    )

        fe = []
        for i, name in enumerate(["Intercept"] + feature_names):
            b = float(beta_pred[i])
            se = z = p_value = lci = uci = None
            if w_vec is None:  # the pseudo-EBLUP coefficients have no standard errors here
                se = float(beta_se[i])
                z = b / se if se > 0 else 0.0
                p_value = float(2 * (1 - stats.norm.cdf(abs(z)))) if se > 0 else 1.0
                lci, uci = b - 1.96 * se, b + 1.96 * se
            fe.append(
                FixedEffect(
                    term=name, est=b, se=se, t_score=z, p_value=p_value, lci=lci, uci=uci
                )
            )

        results = SAEResults(
            level="Unit Level",
            y=y,
            model_type=(
                f"EBP ({transformation}"
                f"{f', lambda={est_lambda:.4g}' if transformation == 'boxcox' else ''}"
                f"{', weighted' if weights else ''})"
                f" - MSE: {mse.replace('_', ' ').title() if n_reps > 0 else 'None'}"
            ),
            stats=SAEStats(
                method=method,
                n_obs=len(y_vec),
                n_areas=len(unique_sample_areas),
                log_likelihood=float(log_ll),
                aic=float(aic),
                bic=float(bic),
                kic=float(kic),
                data_key=data_key(area_vec, y_trans),
            ),
            fixed_effects=fe,
            variance_components=_components(sigma_u_trans, sigma_e_trans),
            prediction=sort_predictions(predictions),
            diagnostics=_diagnostics(
                self._data,
                area_col,
                df_sample,
                unique_sample_areas,
                area_indices,
                pop_areas,
                area_label,
                y=y_trans,
                X=X_model_trans,
                names=["Intercept"] + feature_names,
                beta=beta_hat,
                sigma_e2=sigma_e_trans**2,
                sigma_u2=sigma_u_trans**2,
                settings=FitSettings(
                    method=method.lower(),
                    mse=mse if n_reps > 0 else "none",
                    n_reps=n_reps or None,
                    seed=int(seed_val),
                    transformation=None if transformation == "none" else transformation,
                ),
                extra_tests=[
                    DiagTest("boxcox_lambda", "model", float(est_lambda)),
                    DiagTest("boxcox_shift", "model", float(transform_shift)),
                ]
                if transformation == "boxcox"
                else [],
            ),
            _area_dtype=labels.schema[_LABEL],
        )
        return call.attach(results)


def _validate_custom_indicator(
    name: str, fn: Callable, label: Sequence[str] | None = None
) -> None:
    """Trace a custom indicator on abstract arrays so NumPy, indexing and shape bugs fail clearly."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        try:
            sig.bind(None, None, None)
        except TypeError as exc:
            raise UsageError(
                title="Custom indicator has wrong signature",
                detail=f"Indicator {name!r} must accept (y, mask, N_i): {exc}.",
                param="indicators",
                got=name,
                hint="Define the indicator as def fn(y, mask, N_i): ... returning one value per area.",
            ) from exc

    n_areas = 3
    probe_y = jax.ShapeDtypeStruct((n_areas, 5), jnp.float32)
    probe_mask = jax.ShapeDtypeStruct((n_areas, 5), jnp.float32)
    probe_n = jax.ShapeDtypeStruct((n_areas,), jnp.float32)
    try:
        out = jax.eval_shape(fn, probe_y, probe_mask, probe_n)
    except jax.errors.TracerArrayConversionError as exc:
        raise UsageError(
            title="Custom indicator is not compatible with JAX",
            detail=(
                f"Indicator {name!r} called a NumPy or Python operation that requires "
                "concrete array values. ebp compiles indicators with the simulation, where "
                "y, mask and N_i are traced JAX arrays."
            ),
            param="indicators",
            got=name,
            hint="Write the indicator with jax.numpy (e.g. jnp.where, jnp.nanquantile) "
            "or plain operators and array methods.",
        ) from exc
    except jax.errors.NonConcreteBooleanIndexError as exc:
        raise UsageError(
            title="Custom indicator uses boolean indexing",
            detail=(
                f"Indicator {name!r} indexed a traced array with a boolean mask (such as "
                "y[mask > 0]). Compiled simulations require fixed array shapes."
            ),
            param="indicators",
            got=name,
            hint="Use jnp.where(mask > 0, ...) instead of boolean indexing.",
        ) from exc
    except jax.errors.ConcretizationTypeError as exc:
        raise UsageError(
            title="Custom indicator requires concrete array values",
            detail=(
                f"Indicator {name!r} evaluated a traced array as a Python value (such as "
                "in an if statement, loop bound, or int()/float() cast) while compiling."
            ),
            param="indicators",
            got=name,
            hint="Replace Python branches and casts with jax.numpy operations such as jnp.where.",
        ) from exc

    values = out if label is not None and isinstance(out, tuple) else (out,)
    for value in values:
        if isinstance(value, jax.ShapeDtypeStruct) and value.shape == (n_areas,):
            continue
        got_desc = (
            f"shape {value.shape}"
            if isinstance(value, jax.ShapeDtypeStruct)
            else type(value).__name__
        )
        if label is not None:
            hint = "Return one array with one value per area, or a tuple of such arrays."
        elif isinstance(value, tuple):
            hint = "Pass Indicator.Custom(fn, label=[...]) to return several values."
        else:
            hint = "Reduce along axis=1 (units within each area), e.g. jnp.sum(..., axis=1) / N_i."
        raise UsageError(
            title="Custom indicator returned the wrong shape",
            detail=(
                f"Indicator {name!r} must return a 1-D array with one value per area "
                f"(expected shape ({n_areas},) for {n_areas} test areas, got {got_desc})."
            ),
            param="indicators",
            got=got_desc,
            expected="(n_areas,)",
            hint=hint,
        )
    if label is not None and len(values) != len(label):
        raise UsageError(
            title="Indicator.Custom needs one label per value",
            detail=f"{name!r} returns {len(values)} value(s) and has {len(label)} label(s).",
            param="label",
            got=list(label),
            expected=f"{len(values)} name(s)",
        )


def _resolve_indicators(
    indicators: _IndicatorLike | Sequence[_IndicatorLike],
) -> tuple[list[str], tuple[Callable, ...], list[Indicator.FGT | None]]:
    """Result name, function and `Indicator.FGT` (None for the others) of each indicator."""
    given = list(indicators) if isinstance(indicators, (list, tuple)) else [indicators]
    resolved: list[tuple[str, Callable, Indicator.FGT | None]] = []
    custom: list[tuple[str, Callable, Sequence[str] | None]] = []
    unknown = []
    for ind in given:
        if ind is Indicator.FGT:
            raise UsageError(
                title="Poverty indicators need a line",
                detail="Indicator.FGT was given without its arguments.",
                param="indicators",
                got="Indicator.FGT",
                hint="Pass Indicator.FGT(line=...).",
            )
        if isinstance(ind, Indicator.FGT):
            resolved += [(name, fgt_measure(alpha), ind) for name, alpha in ind._measures()]
            continue
        if isinstance(ind, Indicator.Custom):
            resolved += [(v, select_value(ind.fn, i), None) for i, v in enumerate(ind.label)]
            custom.append((getattr(ind.fn, "__name__", ind.label[0]), ind.fn, ind.label))
            continue
        if callable(ind):
            name = getattr(ind, "__name__", f"custom_{len(resolved)}")
            resolved.append((name, ind, None))
            custom.append((name, ind, None))
            continue
        key = str(ind).strip().lower().replace(" ", "_")
        if key in options.FGT_ALPHA:
            raise UsageError(
                title="Poverty indicators need a line",
                detail=f"{str(ind)!r} depends on the poverty line.",
                param="indicators",
                got=str(ind),
                hint=f"Pass Indicator.FGT(line=..., alpha={options.FGT_ALPHA[key]:g}).",
            )
        name = options.INDICATOR.get(key, str(ind))
        if name in INDICATOR_REGISTRY:
            resolved.append((name, INDICATOR_REGISTRY[name], None))
        else:
            unknown.append(ind)

    if unknown or not resolved:
        raise UsageError.ValueError(
            title="Unknown indicator" if unknown else "No indicator",
            detail=(
                f"ebp has no indicator named {', '.join(map(repr, unknown))}."
                if unknown
                else "ebp needs at least one indicator."
            ),
            param="indicators",
            got=unknown,
            expected=list(INDICATOR_REGISTRY),
            hint="Use the members of svy_sae.Indicator, Indicator.FGT(line=...) for the poverty "
            "ones, or a function of your own.",
        )

    names, fns, poverty = zip(*resolved)
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise UsageError(
            title="Indicator names must be unique",
            detail=f"Repeated: {', '.join(repeated)}.",
            param="indicators",
            got=list(names),
            hint="Give the values of Indicator.FGT or Indicator.Custom their own names with label=.",
        )
    for name, fn, label in custom:
        _validate_custom_indicator(name, fn, label)
    return list(names), fns, list(poverty)


def _components(sigma_u, sigma_e) -> list[VarianceComponent]:
    # Standard errors of the variance components are not estimated here.
    return [
        VarianceComponent(name="area", kind="variance", est=float(sigma_u**2)),
        VarianceComponent(name="residual", kind="variance", est=float(sigma_e**2)),
    ]


def _diagnostics(data, area_col, df_sample, sample_areas, area_index, pop_areas, area_label, **kw):
    sample_label = _label_map(_area_labels(data, area_col).collect(), area_col)
    position = {a: i for i, a in enumerate(sample_areas)}
    return unit_diagnostics(
        area_index=area_index,
        rows=df_sample[_ROW].to_numpy(),
        unit_areas=[sample_label[a] for a in df_sample[area_col].to_list()],
        areas=[area_label[a] for a in pop_areas],
        sampled=np.array([position.get(a, -1) for a in pop_areas]),
        **kw,
    )


def _with_sampled_units(
    rest: pl.DataFrame, samp_agg: pl.DataFrame, area_col: str, features: list[str]
) -> pl.DataFrame:
    """Area sizes and covariate means of the out-of-sample units and the sampled ones together."""
    both = rest.join(
        samp_agg.select(area_col, "n_i", *features),
        on=area_col,
        how="full",
        coalesce=True,
        suffix="_s",
    )
    n_rest, n_smp = pl.col("N_i").fill_null(0), pl.col("n_i").fill_null(0)
    return both.select(
        area_col,
        (n_rest + n_smp).alias("N_i"),
        *[
            (
                (pl.col(f).fill_null(0.0) * n_rest + pl.col(f"{f}_s").fill_null(0.0) * n_smp)
                / (n_rest + n_smp)
            ).alias(f)
            for f in features
        ],
    ).sort(area_col)


def _drop_sampled(
    df_pop: pl.DataFrame, df_sample: pl.DataFrame, unit_id: str, area_col: str
) -> pl.DataFrame:
    """The census without its sampled units, once each sampled unit links to one row."""
    for name, df in (("data", df_sample), ("pop_data", df_pop)):
        n_dup = int(df[unit_id].is_duplicated().sum())
        if n_dup:
            raise ModelError(
                title="Duplicate unit ids",
                detail=f"{n_dup} rows of {name} share a {unit_id!r} value with another row.",
            )
    linked = df_sample.select(unit_id, area_col).join(
        df_pop.select(unit_id, pl.col(area_col).alias("_pop_area")), on=unit_id, how="left"
    )
    n_missing = int(linked["_pop_area"].is_null().sum())
    if n_missing:
        raise ModelError(
            title="Sampled units missing from the census",
            detail=(
                f"{n_missing} sampled {unit_id!r} values are not in pop_data, so the "
                "observed and simulated units cannot be told apart."
            ),
        )
    n_moved = int((linked[area_col] != linked["_pop_area"]).sum())
    if n_moved:
        raise ModelError(
            title="Sampled units in another area",
            detail=f"{n_moved} sampled units have a different {area_col!r} in pop_data.",
        )
    return df_pop.join(df_sample.select(unit_id), on=unit_id, how="anti")


def _pseudo(y, X, w, area_index, m, n_cols_b, sigma_e2, sigma_u2):
    """Pseudo-EBLUP on the padded (areas, units) layout, bucketed as in the bootstrap."""
    n = np.bincount(area_index, minlength=m)
    order = np.argsort(area_index, kind="stable")
    pos = np.empty(len(y), dtype=int)
    pos[order] = np.arange(len(y)) - np.r_[0, np.cumsum(n)[:-1]][area_index[order]]
    shape = (bucket(m, 16), bucket(int(n.max()), 8))
    Y, M, W = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    Xp = np.zeros(shape + (n_cols_b,))
    Y[area_index, pos], M[area_index, pos], W[area_index, pos] = y, 1.0, w
    Xp[area_index, pos, : X.shape[1]] = X
    beta, u, gamma = pseudo_eblup(Y, Xp, M, W, sigma_e2, sigma_u2)
    return np.asarray(beta)[: X.shape[1]], np.asarray(u)[:m], np.asarray(gamma)[:m]
