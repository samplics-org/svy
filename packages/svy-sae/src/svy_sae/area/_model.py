import logging

from typing import Literal, Sequence

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import polars as pl

from polars.exceptions import ColumnNotFoundError

from svy import RE
from svy.errors import ModelError, UsageError
from svy.typing import Feature, RNGLike
from svy_sae._common import options
from svy_sae._common.benchmark import resolve_benchmark
from svy_sae._common.boundary import USE_ANALYTICAL, warn_zero_area_variance
from svy_sae._common.refit import Call
from svy_sae._common.utils import (
    check_control_params,
    check_identified,
    covariate_matrix,
    data_key,
    optimization_failed,
    resolve_model_features,
    resolve_seed,
    sort_predictions,
    warn_unconverged_refits,
)
from svy_sae.area import _results, _spatial, _temporal
from svy_sae.area._data import _assemble_frames, _format_keys, _raw_columns
from svy_sae.area._diagnostics import area_diagnostics
from svy_sae.area._scale import (
    _benchmark_points,
    _bootstrap_benchmark,
    _check_transform_mse,
    _has_second_order_mse,
    _to_model_scale,
    _to_original_scale,
    _warn_unreliable_mse,
)
from svy_sae.kernels.area.fit import fit_fay_herriot_ml, fit_fay_herriot_reml
from svy_sae.kernels.area.mse import estimate_mse_prasad_rao, estimate_mse_synthetic
from svy_sae.kernels.area.mse_transformed import estimate_mse_transformed
from svy_sae.results import (
    BOUNDARY_TOL,
    AreaMatch,
    FitSettings,
    SAEResults,
    SAEStats,
    Stepwise,
    VarianceComponent,
)
from svy_sae.specs import (
    AR1,
    SAR,
    Benchmark,
    Dynamic,
    FHTransform,
    Independent,
    resolve_fh_transform,
)


log = logging.getLogger(__name__)


class AreaLevel:
    """Area-level small area estimation (Fay-Herriot).

    Direct estimates and their variances come from survey estimation, e.g. svy's
    ``sample.estimation.mean(y=..., by=<area>)``, joined to the area covariates.

    Parameters
    ----------
    data
        One row per area: the direct estimate, its sampling variance and the
        covariates. A svy.Sample is refused: aggregate it to areas first.
    """

    __slots__ = ("_data", "fitted")

    def __init__(self, data: pl.DataFrame | pl.LazyFrame):
        if not isinstance(data, (pl.DataFrame, pl.LazyFrame)):
            raise TypeError(
                "AreaLevel takes a Polars DataFrame or LazyFrame with one row per "
                "area. To start from a svy.Sample, aggregate it first with "
                "sample.estimation.<statistic>(y=..., by=<area>) and pass the result."
            )
        self._data = data.lazy()
        self.fitted: SAEResults | None = None

    def fh(
        self,
        y: str,
        *,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        variance: str,
        random: Independent | SAR | AR1 | Dynamic = Independent(),
        time: str | None = None,
        pop_data: pl.DataFrame | pl.LazyFrame | None = None,
        transformation: Literal["none", "log", "arcsin", "logit"] | FHTransform = "none",
        benchmark: Benchmark | None = None,
        method: Literal["reml", "ml"] = "reml",
        mse: Literal["analytical", "bootstrap", "double_bootstrap"] = "analytical",
        n_reps: int = 1000,  # 100 leaves visible Monte Carlo error in the MSE
        drop_nulls: bool = False,
        rng: int | RNGLike | None = None,
        tol: float = 1e-5,
        max_iter: int = 100,
        progress_bar: bool = True,
    ) -> SAEResults:
        """Fit the Fay-Herriot model and predict every area.

        Sampled areas get the EBLUP, which shrinks the direct estimate toward the
        regression prediction; areas only in `pop_data` get the regression prediction.

        Parameters
        ----------
        y
            Column of direct estimates.
        x
            Covariates: column names or svy terms such as ``Cat("region")``; ``[]``
            fits an intercept only.
        area
            Column of area identifiers.
        variance
            Column of the direct estimates' sampling variances, on the original scale.
        random
            Structure of the area effects: `Independent`, `SAR` for spatial
            correlation, `AR1` for the Rao-Yu panel model, or `Dynamic` for the dynamic
            panel model, which includes the random walk (experimental).
        time
            Period column for panel data, one row per area and period; needs
            ``random=AR1()`` or ``Dynamic()``.
        pop_data
            One row per area to predict, with its covariates. Areas absent from
            `data` get the regression prediction; covariate columns missing from
            `data` are read from here.
        transformation
            Applied to the direct estimates before fitting: a name, or a
            `LogTransform`, `ArcsinTransform` or `LogitTransform` to choose the
            back-transformation. Predictions and MSEs come back on the original scale.
        benchmark
            Adjusts the predictions so each group's size-weighted mean equals its
            target; needs a bootstrap MSE.
        method
            Estimation of the area-effect variance: REML or ML.
        mse
            "analytical" is the Prasad-Rao MSE and, with a transformation, its
            second-order counterpart for the "bc" back-transformation (Slud-Maiti for
            the log). It warns for areas where the approximation is poor. With SAR
            effects estimated near their limits it warns and uses a simpler formula.
            "bootstrap" is a parametric bootstrap, which the "naive"
            back-transformation needs. "double_bootstrap" bootstraps each replicate once
            more to correct part of its bias, which is largest with few areas; it refits
            twice as often and is a little noisier.
            AR1 and Dynamic fits have only the analytical MSE.
        n_reps
            Bootstrap replicates; used with either bootstrap.
        drop_nulls
            Drop rows with nulls in the model's columns. Otherwise a null raises.
        rng
            Seed or generator for the bootstrap.
        tol
            The optimizer stops when the gradient per area is below this.
        max_iter
            Iteration limit of the optimizer.
        progress_bar
            Show bootstrap progress on stderr once a bootstrap runs past 2 s.
        """
        call = Call("fh", locals())
        area_col = area.name if hasattr(area, "name") else str(area)
        method = options.normalize(method, options.METHOD, "method")
        mse = options.normalize(mse, options.MSE, "mse")
        check_control_params(
            tol=tol,
            max_iter=max_iter,
            n_reps=n_reps if options.is_bootstrap(mse) else None,
            min_reps=2 if mse == "double_bootstrap" else 1,
        )
        spec = resolve_fh_transform(transformation)
        _check_transform_mse(spec, mse, spatial=isinstance(random, SAR))
        if benchmark is not None and mse == "analytical":
            raise UsageError(
                title="No analytical MSE for benchmarked estimates",
                detail=(
                    "Benchmarking moves every estimate in a group, and the Prasad-Rao MSE "
                    "is for the estimates before that. The bootstrap benchmarks each "
                    "replicate, so its MSE is for the estimates returned."
                ),
                param="mse",
                got="analytical",
                expected="bootstrap",
                hint="Pass mse='bootstrap'.",
            )

        if isinstance(random, (AR1, Dynamic)):
            _temporal.check_options(random, time, spec, benchmark, mse)
        elif time is not None:
            raise UsageError(
                title="time= needs a temporal model",
                detail="A period column is only used by random=AR1() and Dynamic().",
                param="time",
                hint="Pass random=AR1(), or drop time= to fit the areas cross-sectionally.",
            )
        if isinstance(random, SAR):
            _spatial.check_options(spec, mse)
        elif not isinstance(random, (Independent, AR1, Dynamic)):
            raise UsageError(
                title="Unknown area-effect structure",
                detail=(
                    "random= takes Independent(), SAR(...), AR1() or Dynamic(), got "
                    f"{type(random).__name__}."
                ),
                param="random",
            )

        results = self._fit_fh_core(
            df_lazy=self._data,
            random=random,
            time=time,
            pop_data=pop_data,
            spec=spec,
            benchmark=benchmark,
            y=y,
            x=x,
            variance=variance,
            area_id_col=area_col,
            method=method,
            mse_method=mse,
            B=n_reps,
            drop_nulls=drop_nulls,
            rng=rng,
            tol=tol,
            max_iter=max_iter,
            progress_bar=progress_bar,
        )
        return call.attach(results)

    def stepwise(
        self,
        y: str,
        *,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        variance: str,
        pop_data: pl.DataFrame | pl.LazyFrame | None = None,
        transformation: Literal["none", "log", "arcsin", "logit"] | FHTransform = "none",
        random: Independent | SAR = Independent(),
        direction: Literal["both", "forward", "backward"] = "both",
        criterion: Literal["aic", "bic", "kic"] = "aic",
        start: str | Sequence[str] | None = None,
        vif_max: float | None = None,
        drop_nulls: bool = False,
        tol: float = 1e-5,
        max_iter: int = 100,
        max_steps: int = 1000,
    ) -> Stepwise:
        """Choose covariates among the terms of `x` by ML fits.

        Each step drops or adds the one term that lowers the criterion most, and stops
        when none does. Fits are on the transformed scale, without an MSE. Every distinct
        model evaluated is kept on the returned `Stepwise`; call `.fh(...)` on it to fit
        the winner, a specific model ID, or the top candidates.

        Parameters
        ----------
        y, area, variance, pop_data, transformation, drop_nulls, tol, max_iter
            As for `fh`.
        x
            Candidate terms, as for `fh`.
        random
            `Independent` or `SAR` area effects.
        direction
            "forward" only adds terms, "backward" only drops them, "both" does either.
        criterion
            Information criterion to minimize.
        start
            Terms of the first model. None starts from all of `x`, or from none with
            ``direction="forward"``.
        vif_max
            A term is added only if every VIF of the new model stays at or below this.
        max_steps
            Most steps taken before stopping.
        """
        from svy_sae.area._stepwise import stepwise

        fh_call = Call(
            "fh",
            {
                "self": self,
                "y": y,
                "x": [],
                "area": area,
                "variance": variance,
                "pop_data": pop_data,
                "transformation": transformation,
                "random": random,
                "drop_nulls": drop_nulls,
                "tol": tol,
                "max_iter": max_iter,
            },
        )
        result = stepwise(
            self._data,
            y=y,
            x=x,
            area=area,
            variance=variance,
            pop_data=pop_data,
            transformation=transformation,
            random=random,
            direction=direction,
            criterion=criterion,
            start=start,
            vif_max=vif_max,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            max_steps=max_steps,
        )
        result._calls = {"fh": fh_call}
        return result

    def influence(
        self,
        y: str,
        *,
        x: str | Feature | Sequence[str | Feature],
        area: str | Feature | RE,
        variance: str,
        pop_data: pl.DataFrame | pl.LazyFrame | None = None,
        transformation: Literal["none", "log", "arcsin", "logit"] | FHTransform = "none",
        method: Literal["reml", "ml"] = "reml",
        areas: Sequence | None = None,
        drop_nulls: bool = False,
        tol: float = 1e-5,
        max_iter: int = 100,
    ) -> pl.DataFrame:
        """Refit the Fay-Herriot model without each area in turn, re-estimating sigma_u^2.

        One row per deleted area: its Cook's distance (sigma_u^2 held) and from the refit
        (`cooks_d_refit`), the change in sigma_u^2 and in each coefficient in standard
        errors (`dfbetas_<term>`), and the largest change in another area's estimate on
        the original scale, before benchmarking. Point estimates only, without an MSE.

        Parameters
        ----------
        y, x, area, variance, pop_data, transformation, method, drop_nulls, tol, max_iter
            As for `fh`.
        areas
            Areas to delete. None takes those `findings` flags as influential: Cook's
            distance above 4 / number of sampled areas.
        """
        from svy_sae.area._influence import influence

        return influence(
            self._data,
            y=y,
            x=x,
            area=area,
            variance=variance,
            pop_data=pop_data,
            transformation=transformation,
            method=method,
            areas=areas,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
        )

    def _fit_fh_core(
        self,
        df_lazy,
        random,
        time,
        pop_data,
        spec,
        benchmark,
        y,
        x,
        variance,
        area_id_col,
        method,
        mse_method,
        B,
        drop_nulls,
        rng,
        tol,
        max_iter,
        progress_bar,
    ) -> SAEResults:
        keys = [area_id_col] + ([time] if time else [])
        raw_cols = _raw_columns(x)
        try:
            eff_cols = [spec.eff_size] if getattr(spec, "eff_size", None) else []
            df_in, df_out, sources = _assemble_frames(
                df_lazy, pop_data, keys, [y, variance] + eff_cols, raw_cols, drop_nulls
            )
        except ColumnNotFoundError as e:
            raise ModelError(title="Missing columns", detail=str(e), code="MISSING_COLUMN")

        # Levels from both frames: resolved from the sample alone, a category seen only
        # out of sample would get no column and silently predict as the reference.
        combined = pl.concat(
            [df_in.select(raw_cols), df_out.select(raw_cols)], how="vertical_relaxed"
        )
        feature_exprs, feature_names = resolve_model_features(x, combined.lazy())

        df_clean = df_in.select(
            keys + [pl.col(y)] + feature_exprs + [pl.col(variance)] + [pl.col(c) for c in eff_cols]
        )
        df_oos = df_out.select(keys + feature_exprs)
        if drop_nulls:
            df_clean = df_clean.drop_nulls()
            df_oos = df_oos.drop_nulls()
        else:
            if df_clean.select(pl.any_horizontal(pl.all().is_null()).any()).item():
                raise ModelError(
                    title="Nulls in the model columns",
                    detail="Some sampled areas have a null outcome, variance or covariate.",
                    hint="Fill them, or pass drop_nulls=True to leave those areas out.",
                )
            if df_oos.select(pl.any_horizontal(pl.all().is_null()).any()).item():
                bad = df_oos.filter(pl.any_horizontal(pl.all().is_null()))
                raise ModelError(
                    title="Null covariates in pop_data",
                    detail=(
                        f"Out-of-sample areas {_format_keys(bad, keys)} have null covariates. "
                        "Fill them, or pass drop_nulls=True to leave those areas out."
                    ),
                )

        area_match = None
        if sources is not None:
            area_match = AreaMatch(keys=keys, n_out_of_sample=df_oos.height, **sources)
            log.info(str(area_match))

        if df_clean.height == 0:
            raise ModelError(title="Empty dataset", detail="Dataset empty.")

        y_vec = df_clean[y].to_numpy().astype(float, copy=False)
        D_vec = df_clean[variance].to_numpy().astype(float, copy=False)
        if not (np.isfinite(y_vec).all() and np.isfinite(D_vec).all()):
            raise ModelError(
                title="Non-finite outcome or variance",
                detail=f"{y!r} and {variance!r} must be finite for every sampled area.",
            )
        if (D_vec < 0).any():
            raise ModelError(
                title="Negative sampling variance",
                detail=f"{variance!r} must be non-negative for every sampled area.",
            )
        area_ids = df_clean[area_id_col].to_list()
        y_orig, D_orig = y_vec, D_vec
        if spec is not None:
            eff_vec = df_clean[eff_cols[0]].to_numpy() if eff_cols else None
            y_vec, D_vec = _to_model_scale(spec, y_vec, D_vec, eff_vec, area_ids)
        X_mat = np.column_stack((np.ones(len(y_vec)), covariate_matrix(df_clean, feature_names)))
        X_out_mat = np.column_stack(
            (np.ones(df_oos.height), covariate_matrix(df_oos, feature_names))
        )
        if not (np.isfinite(X_mat).all() and np.isfinite(X_out_mat).all()):
            raise ModelError(
                title="Non-finite covariates",
                detail="Covariates must be finite for every area.",
            )
        # A column that is zero over the sample has no estimable coefficient, so
        # out-of-sample areas that need it would silently get the reference level.
        unestimable = [
            name
            for j, name in enumerate(feature_names, start=1)
            if not X_mat[:, j].any() and X_out_mat[:, j].any()
        ]
        if unestimable:
            raise ModelError(
                title="Covariate not identified by the sample",
                detail=(
                    f"{unestimable} are zero in every sampled area but not in some "
                    "out-of-sample areas, so their effect cannot be estimated. Typically a "
                    "category present only out of sample; merge it or drop those areas."
                ),
            )
        final_feature_names = ["Intercept"] + feature_names
        check_identified(X_mat, final_feature_names)
        row_keys = list(zip(area_ids, df_clean[time].to_list())) if time else area_ids
        key = data_key(row_keys, y_vec, D_vec)

        if isinstance(random, (AR1, Dynamic)):
            results = _temporal.fit(
                random,
                y=y,
                area_ids=area_ids,
                periods=df_clean[time].to_list(),
                area_dtype=df_clean.schema[area_id_col],
                n_out_of_sample=df_oos.height,
                area_match=area_match,
                y_vec=y_vec,
                D_vec=D_vec,
                X_mat=X_mat,
                names=final_feature_names,
                method=method.upper().strip(),
                tol=tol,
                max_iter=max_iter,
            )
            self.fitted = _with_key(results, key)
            return self.fitted
        if isinstance(random, SAR):
            results = _spatial.fit(
                random,
                data=df_lazy.join(df_clean.lazy().select(area_id_col), on=area_id_col, how="semi"),
                area=area_id_col,
                y=y,
                area_ids=area_ids,
                area_dtype=df_clean.schema[area_id_col],
                n_out_of_sample=df_oos.height,
                area_match=area_match,
                y_vec=y_vec,
                D_vec=D_vec,
                y_orig=y_orig,
                X_mat=X_mat,
                names=final_feature_names,
                spec=spec,
                benchmark=benchmark,
                pop_data=pop_data,
                method=method.upper().strip(),
                mse_method=mse_method,
                B=B,
                rng=rng,
                tol=tol,
                max_iter=max_iter,
            )
            self.fitted = _with_key(results, key)
            return self.fitted

        y_scale = np.std(y_vec)
        if y_scale == 0:
            y_scale = 1.0
        y_scaled = y_vec / y_scale
        D_scaled = D_vec / (y_scale**2)

        X_scales = np.ones(X_mat.shape[1])
        X_mat_scaled = X_mat.copy()
        for j in range(1, X_mat.shape[1]):
            std_x = np.std(X_mat[:, j])
            if std_x > 1e-8:
                X_scales[j] = std_x
                X_mat_scaled[:, j] = X_mat[:, j] / std_x

        init_params = jnp.zeros(X_mat.shape[1] + 1)
        method_upper = method.upper().strip()

        fit_func = fit_fay_herriot_reml if method_upper == "REML" else fit_fay_herriot_ml

        opt_result = fit_func(
            init_params,
            jnp.array(X_mat_scaled),
            jnp.array(y_scaled),
            jnp.array(D_scaled),
            tol=tol,
            max_iter=max_iter,
        )

        if not opt_result.success:
            raise optimization_failed()

        beta_hat_scaled = np.array(opt_result.params[:-1])
        sigma_u_scaled = float(np.exp(opt_result.params[-1]))
        sigma_u = float(sigma_u_scaled * y_scale)
        beta_hat = (beta_hat_scaled / X_scales) * y_scale

        fisher_info_scaled = np.array(opt_result.hessian_inv)
        beta_cov_scaled = fisher_info_scaled[: len(beta_hat), : len(beta_hat)]
        T = np.diag(y_scale / X_scales)
        beta_cov = T @ beta_cov_scaled @ T
        beta_se = np.sqrt(np.diag(beta_cov))
        var_log_sigma = fisher_info_scaled[-1, -1]

        est, mse_pr = estimate_mse_prasad_rao(
            X_mat, y_vec, D_vec, beta_hat, sigma_u**2, beta_cov, method_upper
        )
        mse_final = mse_pr
        est_t = np.asarray(est)
        est_out = X_out_mat @ beta_hat
        mse_out = estimate_mse_synthetic(
            X_out_mat, X_mat, D_vec, sigma_u**2, beta_cov, method_upper
        )
        if spec is not None:
            est, est_out, mse_final, mse_out = _to_original_scale(
                spec,
                est,
                est_out,
                mse_final,
                mse_out,
                sigma_u**2 * D_vec / (sigma_u**2 + D_vec),
                np.full(len(est_out), sigma_u**2),
            )
            if _has_second_order_mse(spec, mse_method):
                mse_all, reliable = estimate_mse_transformed(
                    spec.kind,
                    X_mat,
                    D_vec,
                    beta_hat,
                    sigma_u**2,
                    beta_cov,
                    method_upper,
                    X_out_mat,
                )
                mse_final, mse_out = np.split(mse_all, [len(area_ids)])
                _warn_unreliable_mse(area_ids + df_oos[area_id_col].to_list(), ~reliable)

        resolved, bench_report, pred_unbenchmarked = None, None, None
        if benchmark is not None:
            pred_unbenchmarked = np.concatenate([est, est_out])
            area_all = area_ids + df_oos[area_id_col].to_list()
            resolved = resolve_benchmark(
                benchmark,
                area_all,
                df_clean.schema[area_id_col],
                n_sampled=len(area_ids),
                area_col=area_id_col,
                data_lf=df_lazy,
                pop_data=pop_data,
            )
            est, est_out, bench_report = _benchmark_points(resolved, est, est_out, area_all)

        seed_val = None
        if options.is_bootstrap(mse_method):
            from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh

            seed_val = resolve_seed(rng)
            rng_key = jax.random.PRNGKey(seed_val)
            ratio = sigma_u**2 / np.median(D_vec)
            # Refits from a zero variance only move up, so correcting would shrink the MSE further.
            double = mse_method == "double_bootstrap" and ratio >= BOUNDARY_TOL

            mse_boot_scaled, n_failed = mse_bootstrap_area_fh(
                X=jnp.array(X_mat_scaled),
                D=jnp.array(D_scaled),
                beta_hat=jnp.array(beta_hat_scaled),
                sigma_u=sigma_u_scaled,
                method=method_upper,
                B=B,
                rng_key=rng_key,
                progress_bar=progress_bar,
                X_out=jnp.array(X_out_mat / X_scales) if df_oos.height else None,
                y_scale=float(y_scale),
                kind=spec.kind if spec is not None else "none",
                bt=spec.backtransform if spec is not None else "naive",
                benchmark=_bootstrap_benchmark(resolved, y_orig),
                tol=tol,
                max_iter=max_iter,
                double=double,
            )
            # Transformed or benchmarked, the kernel already reports the original scale.
            on_model_scale = spec is None and resolved is None
            mse_boot = np.array(mse_boot_scaled) * (y_scale**2 if on_model_scale else 1.0)
            warn_unconverged_refits(n_failed, 2 * B if double else B)
            warn_zero_area_variance(
                ratio,
                "sigma_u^2 over the median sampling variance",
                # Transformed, the analytical MSE is unreliable here too and points back.
                hint=USE_ANALYTICAL
                if spec is None and benchmark is None
                else "Check the covariates and the sampling variances.",
                double=mse_method == "double_bootstrap",
            )
            mse_final, mse_out = mse_boot[: len(y_vec)], mse_boot[len(y_vec) :]
            log.info(f"Computed MSE using Parametric Bootstrap (B={B})")

        fixed_effects = _results.fixed_effects(final_feature_names, beta_hat, beta_se)

        # The fit is in log sigma_u; d(sigma_u^2)/d(log sigma_u) = 2 sigma_u^2. On the model
        # scale when the estimates are transformed.
        variance_components = [
            VarianceComponent(
                name="area",
                kind="variance",
                est=float(sigma_u**2),
                se=float(2 * sigma_u**2 * np.sqrt(var_log_sigma)) if var_log_sigma > 0 else None,
            )
        ]

        rows = [(a, e, m, True) for a, e, m in zip(area_ids, est, mse_final)]
        rows += [
            (a, e, m, False) for a, e, m in zip(df_oos[area_id_col].to_list(), est_out, mse_out)
        ]
        predictions = _results.predictions(rows)

        resid = y_vec - (X_mat @ beta_hat)
        V_i = sigma_u**2 + D_vec
        ll_final = -0.5 * np.sum(np.log(2 * np.pi * V_i) + (resid**2 / V_i))
        N = len(y_vec)
        k = len(beta_hat) + 1

        # Name the estimator that ran: analytical is Prasad-Rao here.
        mse_label = (
            "Prasad-Rao" if mse_method == "analytical" else mse_method.replace("_", " ").title()
        )
        if _has_second_order_mse(spec, mse_method):
            mse_label = "Slud-Maiti" if spec.kind == "log" else "second-order"
        elif spec is not None and mse_method == "analytical":
            mse_label = "Prasad-Rao, delta method"
        transform_str = f", {spec.kind} ({spec.backtransform})" if spec is not None else ""
        if benchmark is not None:
            transform_str += f", benchmarked ({benchmark.method})"
        model_type_str = f"Fay-Herriot{transform_str} (MSE: {mse_label})"

        stats_obj = SAEStats(
            method=method_upper,
            n_obs=N,
            n_areas=N,
            log_likelihood=float(ll_final),
            aic=float(-2 * ll_final + 2 * k),
            bic=float(-2 * ll_final + k * np.log(N)),
            kic=float(-2 * ll_final + 3 * k),
            data_key=key,
        )

        sorted_preds = sort_predictions(predictions)
        position = {id(pr): i for i, pr in enumerate(predictions)}
        diagnostics = area_diagnostics(
            areas=[r[0] for r in rows],
            order=[position[id(pr)] for pr in sorted_preds],
            n_in=len(area_ids),
            y_t=y_vec,
            D_t=D_vec,
            est_t=est_t,
            X=X_mat,
            X_out=X_out_mat,
            names=feature_names,
            beta=beta_hat,
            sigma_u2=float(sigma_u**2),
            pred=np.concatenate([est, est_out]),
            mse=np.concatenate([mse_final, mse_out]),
            y=y_orig,
            D=D_orig,
            transformed=spec is not None,
            pred_unbenchmarked=pred_unbenchmarked,
            benchmark=bench_report,
            settings=FitSettings(
                method=method_upper.lower(),
                mse=mse_method,
                n_reps=B if options.is_bootstrap(mse_method) else None,
                seed=int(seed_val) if seed_val is not None else None,
                transformation=spec.kind if spec is not None else None,
                backtransform=spec.backtransform if spec is not None else None,
                eff_size=getattr(spec, "eff_size", None),
                benchmark=benchmark.method if benchmark is not None else None,
            ),
        )

        results = SAEResults(
            level="Area Level",
            y=y,
            model_type=model_type_str,
            stats=stats_obj,
            fixed_effects=fixed_effects,
            variance_components=variance_components,
            prediction=sorted_preds,
            area_match=area_match,
            benchmark=bench_report,
            diagnostics=diagnostics,
            _area_dtype=df_clean.schema[area_id_col],
        )
        self.fitted = results
        return results


def _with_key(results: SAEResults, key: str) -> SAEResults:
    results.stats = msgspec.structs.replace(results.stats, data_key=key)
    return results
