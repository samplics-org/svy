//! PyO3 wrappers for the multinomial fits in `svy_core::regression::multinomial`.

use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use rayon::prelude::*;
use svy_core::estimation::calib_sweep::make_calib;
use svy_core::estimation::taylor::SingletonRule;
use svy_core::regression::error::RegressionError;
use svy_core::regression::multinomial::{fit_multinomial, fit_multinomial_reps};

use super::api::{column_to_series, optional_column_to_series};
use super::ordinal::{SeparationTuple, columns, domain_mask};
use crate::errors::to_py_err;
use crate::estimation::into_contiguous;

/// (params: by non-base level, intercept then x; row-major covariance, deviance, iterations, n_obs, converged, separation).
type MultinomialTuple = (Vec<f64>, Vec<f64>, f64, u32, usize, bool, SeparationTuple);

/// One replicate refit: its parameters, whether it converged and its separation, or the error.
type MultinomialRepFit = (Option<Vec<f64>>, bool, SeparationTuple, Option<String>);

/// Fit a baseline-category logit; `y_name` holds level codes 0..n_levels, `base` is the base level's code.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    base,
    weight_name,
    data,
    intercept=true,
    stratum_name=None,
    psu_name=None,
    fpc_name=None,
    where_col=None,
    tol=1e-8,
    max_iter=100,
    calib_kind=None,
    calib_cells=None,
    calib_aux=None,
    calib_prev_wgt=None,
    calib_pins_total=None,
    calib_new_wgt=None,
    singleton_method=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_multinomial_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    base: usize,
    weight_name: String,
    data: PyDataFrame,
    intercept: bool,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    fpc_name: Option<String>,
    where_col: Option<String>,
    tol: f64,
    max_iter: usize,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    singleton_method: Option<String>,
) -> PyResult<MultinomialTuple> {
    let singleton = SingletonRule::parse(singleton_method.as_deref()).map_err(|e| to_py_err(&e))?;
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let weights = column_to_series(&df, &weight_name)?;
    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let fpc = optional_column_to_series(&df, &fpc_name)?;
    let mask = domain_mask(&df, &where_col)?;
    let calib = make_calib(
        &df,
        &weight_name,
        calib_kind,
        calib_cells,
        calib_aux,
        calib_prev_wgt,
        calib_pins_total,
        calib_new_wgt,
    )
    .map_err(|e| to_py_err(&e))?;

    let r = py
        .detach(|| {
            fit_multinomial(
                &y,
                &x_cols,
                n_levels,
                base,
                intercept,
                &weights,
                stratum.as_ref(),
                psu.as_ref(),
                fpc.as_ref(),
                mask.as_deref(),
                tol,
                max_iter,
                calib.as_ref(),
                singleton,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok((
        r.params,
        r.cov_params,
        r.deviance,
        r.iterations,
        r.n_obs,
        r.converged,
        r.separation.map(|s| (s.boundary_rows, s.gram)),
    ))
}

/// Refit under each replicate weight, in parallel, from `start` (the full-sample parameters).
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    base,
    rep_weight_names,
    data,
    start,
    intercept=true,
    where_col=None,
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_multinomial_reps_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    base: usize,
    rep_weight_names: Vec<String>,
    data: PyDataFrame,
    start: Vec<f64>,
    intercept: bool,
    where_col: Option<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<MultinomialRepFit>> {
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let reps = columns(&df, &rep_weight_names)?;
    let mask = domain_mask(&df, &where_col)?;

    let fits = py
        .detach(|| {
            fit_multinomial_reps(
                &y,
                &x_cols,
                n_levels,
                base,
                intercept,
                &reps,
                mask.as_deref(),
                &start,
                tol,
                max_iter,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok(fits
        .into_iter()
        .map(|f| match f {
            Ok(r) => (
                Some(r.params),
                r.converged,
                r.separation.map(|s| (s.boundary_rows, s.gram)),
                None,
            ),
            Err(e) => (None, false, None, Some(e.to_string())),
        })
        .collect())
}

/// Refit a multinomial model in parallel across distinct per-replicate DataFrames.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    base,
    weight_name,
    frames,
    start,
    intercept=true,
    where_col=None,
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_multinomial_reps_frames_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    base: usize,
    weight_name: String,
    frames: Vec<PyDataFrame>,
    start: Vec<f64>,
    intercept: bool,
    where_col: Option<String>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<MultinomialRepFit>> {
    let dfs: Vec<DataFrame> = frames.into_iter().map(into_contiguous).collect();
    let fits: Vec<MultinomialRepFit> = py.detach(|| {
        dfs.par_iter()
            .map(|df| {
                let run = (|| -> Result<_, RegressionError> {
                    let y = df
                        .column(&y_name)
                        .map_err(RegressionError::InputColumn)?
                        .as_materialized_series()
                        .clone();
                    let w = df
                        .column(&weight_name)
                        .map_err(RegressionError::InputColumn)?
                        .as_materialized_series()
                        .clone();
                    let x_cols = x_names
                        .iter()
                        .map(|n| {
                            df.column(n)
                                .map_err(RegressionError::InputColumn)
                                .map(|c| c.as_materialized_series().clone())
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let mask: Option<Vec<bool>> = match &where_col {
                        Some(n) => {
                            let cast = df
                                .column(n)
                                .map_err(RegressionError::InputColumn)?
                                .as_materialized_series()
                                .cast(&DataType::Boolean)
                                .map_err(RegressionError::InputColumn)?;
                            let ca = cast.bool().map_err(RegressionError::InputColumn)?;
                            Some(ca.iter().map(|v| v.unwrap_or(false)).collect())
                        }
                        None => None,
                    };
                    let mut single = fit_multinomial_reps(
                        &y,
                        &x_cols,
                        n_levels,
                        base,
                        intercept,
                        &[w],
                        mask.as_deref(),
                        &start,
                        tol,
                        max_iter,
                    )?;
                    single.pop().unwrap_or(Err(RegressionError::MissingData))
                })();
                match run {
                    Ok(r) => (
                        Some(r.params),
                        r.converged,
                        r.separation.map(|s| (s.boundary_rows, s.gram)),
                        None,
                    ),
                    Err(e) => (None, false, None, Some(e.to_string())),
                }
            })
            .collect()
    });
    Ok(fits)
}
