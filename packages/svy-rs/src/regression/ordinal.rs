//! PyO3 wrappers for the ordinal fits in `svy_core::regression::ordinal`.

use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use rayon::prelude::*;
use svy_core::estimation::calib_sweep::make_calib;
use svy_core::estimation::taylor::SingletonRule;
use svy_core::regression::error::RegressionError;
use svy_core::regression::glm::Separation;
use svy_core::regression::ordinal::{
    fit_ordinal, fit_ordinal_parallel, fit_ordinal_parallel_reps, fit_ordinal_reps,
};

use super::api::{column_to_series, optional_column_to_series};
use crate::errors::to_py_err;
use crate::estimation::into_contiguous;

/// The fit's (boundary rows, row-major Gram of the other rows), as the GLM's.
pub(super) type SeparationTuple = Option<(usize, Vec<f64>)>;

/// (params: beta then cut points, row-major covariance, deviance, iterations, n_obs, converged, separation).
type OrdinalTuple = (Vec<f64>, Vec<f64>, f64, u32, usize, bool, SeparationTuple);

/// One replicate refit: its parameters, whether it converged and its separation, or the error.
type OrdinalRepFit = (Option<Vec<f64>>, bool, SeparationTuple, Option<String>);

/// (params: beta then kappa per cut, row-major joint covariance, then per cut: iterations, n_obs, converged, separation).
type ParallelTuple = (
    Vec<f64>,
    Vec<f64>,
    Vec<u32>,
    usize,
    Vec<bool>,
    Vec<SeparationTuple>,
);

/// One replicate's cut refits: their parameters, and per cut whether it converged and its separation; or the error.
type ParallelRepFit = (
    Option<Vec<f64>>,
    Vec<bool>,
    Vec<SeparationTuple>,
    Option<String>,
);

fn separation_tuples(seps: Vec<Option<Separation>>) -> Vec<SeparationTuple> {
    seps.into_iter()
        .map(|s| s.map(|s| (s.boundary_rows, s.gram)))
        .collect()
}

pub(super) fn domain_mask(
    df: &DataFrame,
    where_col: &Option<String>,
) -> PyResult<Option<Vec<bool>>> {
    let Some(name) = where_col else {
        return Ok(None);
    };
    let cast = column_to_series(df, name)?
        .cast(&DataType::Boolean)
        .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
    let ca = cast
        .bool()
        .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
    Ok(Some(ca.iter().map(|v| v.unwrap_or(false)).collect()))
}

pub(super) fn columns(df: &DataFrame, names: &[String]) -> PyResult<Vec<Series>> {
    names.iter().map(|n| column_to_series(df, n)).collect()
}

/// Fit a cumulative-link model; `y_name` holds level codes 0..n_levels.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    weight_name,
    data,
    stratum_name=None,
    psu_name=None,
    fpc_name=None,
    offset_name=None,
    where_col=None,
    link="logit".to_string(),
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
pub(crate) fn fit_ordinal_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    weight_name: String,
    data: PyDataFrame,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    fpc_name: Option<String>,
    offset_name: Option<String>,
    where_col: Option<String>,
    link: String,
    tol: f64,
    max_iter: usize,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    singleton_method: Option<String>,
) -> PyResult<OrdinalTuple> {
    let singleton = SingletonRule::parse(singleton_method.as_deref()).map_err(|e| to_py_err(&e))?;
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let weights = column_to_series(&df, &weight_name)?;
    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let fpc = optional_column_to_series(&df, &fpc_name)?;
    let offset = optional_column_to_series(&df, &offset_name)?;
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
            fit_ordinal(
                &y,
                &x_cols,
                n_levels,
                &weights,
                stratum.as_ref(),
                psu.as_ref(),
                fpc.as_ref(),
                offset.as_ref(),
                mask.as_deref(),
                &link,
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
    rep_weight_names,
    data,
    start,
    offset_name=None,
    where_col=None,
    link="logit".to_string(),
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ordinal_reps_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    rep_weight_names: Vec<String>,
    data: PyDataFrame,
    start: Vec<f64>,
    offset_name: Option<String>,
    where_col: Option<String>,
    link: String,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<OrdinalRepFit>> {
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let reps = columns(&df, &rep_weight_names)?;
    let offset = optional_column_to_series(&df, &offset_name)?;
    let mask = domain_mask(&df, &where_col)?;

    let fits = py
        .detach(|| {
            fit_ordinal_reps(
                &y,
                &x_cols,
                n_levels,
                &reps,
                offset.as_ref(),
                mask.as_deref(),
                &link,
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

/// Refit an ordinal model in parallel across distinct per-replicate DataFrames.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    weight_name,
    frames,
    start,
    offset_name=None,
    where_col=None,
    link="logit".to_string(),
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ordinal_reps_frames_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    weight_name: String,
    frames: Vec<PyDataFrame>,
    start: Vec<f64>,
    offset_name: Option<String>,
    where_col: Option<String>,
    link: String,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<OrdinalRepFit>> {
    let dfs: Vec<DataFrame> = frames.into_iter().map(into_contiguous).collect();
    let fits: Vec<OrdinalRepFit> = py.detach(|| {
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
                    let offset = match &offset_name {
                        Some(n) => Some(
                            df.column(n)
                                .map_err(RegressionError::InputColumn)?
                                .as_materialized_series()
                                .clone(),
                        ),
                        None => None,
                    };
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
                    let mut single = fit_ordinal_reps(
                        &y,
                        &x_cols,
                        n_levels,
                        &[w],
                        offset.as_ref(),
                        mask.as_deref(),
                        &link,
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

/// Fit the parallel-lines test's binary model at each cut, with their joint design-based covariance.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    weight_name,
    data,
    stratum_name=None,
    psu_name=None,
    fpc_name=None,
    offset_name=None,
    where_col=None,
    link="logit".to_string(),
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
pub(crate) fn fit_ordinal_parallel_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    weight_name: String,
    data: PyDataFrame,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    fpc_name: Option<String>,
    offset_name: Option<String>,
    where_col: Option<String>,
    link: String,
    tol: f64,
    max_iter: usize,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    singleton_method: Option<String>,
) -> PyResult<ParallelTuple> {
    let singleton = SingletonRule::parse(singleton_method.as_deref()).map_err(|e| to_py_err(&e))?;
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let weights = column_to_series(&df, &weight_name)?;
    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let fpc = optional_column_to_series(&df, &fpc_name)?;
    let offset = optional_column_to_series(&df, &offset_name)?;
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
            fit_ordinal_parallel(
                &y,
                &x_cols,
                n_levels,
                &weights,
                stratum.as_ref(),
                psu.as_ref(),
                fpc.as_ref(),
                offset.as_ref(),
                mask.as_deref(),
                &link,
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
        r.iterations,
        r.n_obs,
        r.converged,
        separation_tuples(r.separation),
    ))
}

/// Refit each cut's binary model under each replicate weight, in parallel, from `start` (the full-sample fits).
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    n_levels,
    rep_weight_names,
    data,
    start,
    offset_name=None,
    where_col=None,
    link="logit".to_string(),
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ordinal_parallel_reps_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    n_levels: usize,
    rep_weight_names: Vec<String>,
    data: PyDataFrame,
    start: Vec<f64>,
    offset_name: Option<String>,
    where_col: Option<String>,
    link: String,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<ParallelRepFit>> {
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = columns(&df, &x_names)?;
    let reps = columns(&df, &rep_weight_names)?;
    let offset = optional_column_to_series(&df, &offset_name)?;
    let mask = domain_mask(&df, &where_col)?;

    let fits = py
        .detach(|| {
            fit_ordinal_parallel_reps(
                &y,
                &x_cols,
                n_levels,
                &reps,
                offset.as_ref(),
                mask.as_deref(),
                &link,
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
                separation_tuples(r.separation),
                None,
            ),
            Err(e) => (None, Vec::new(), Vec::new(), Some(e.to_string())),
        })
        .collect())
}
