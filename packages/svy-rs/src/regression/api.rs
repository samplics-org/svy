//! PyO3 wrappers for the GLM fits in `glm.rs`.
//!
//! - Without `by_col` or `where_col` the result is one element with level "", so Python handles every case alike.

use std::sync::Arc;

use crate::errors::to_py_err;
use crate::imputation::{ImputerKernel, to_usize_vec, to_vec_1d};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use rayon::prelude::*;
use svy_core::imputation::reimpute_est::ImputerRef;
use svy_core::regression::error::RegressionError;

use crate::estimation::into_contiguous;
use svy_core::estimation::calib_sweep::make_calib;
use svy_core::estimation::taylor::SingletonRule;
use svy_core::regression::glm::{
    GlmResult, design_codes, design_vcov_of_totals, fit_glm_by, fit_glm_reps, fit_glm_reps_imputed,
    fit_glm_where, fit_one,
};

type GlmTuple = (
    String,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    f64,
    f64,
    u32,
    usize,
    bool,
    // (theta, theta_se: None when supplied) and the separation record; nested as pyo3 tuples stop at 12.
    (Option<(f64, Option<f64>)>, Option<(usize, Vec<f64>)>),
);

fn to_tuple(level: String, r: GlmResult) -> GlmTuple {
    (
        level,
        r.params,
        r.cov_params,
        r.naive_cov,
        r.scale,
        r.df_resid,
        r.deviance,
        r.null_deviance,
        r.iterations,
        r.n_obs,
        r.converged,
        (
            r.theta.map(|t| (t, r.theta_se)),
            r.separation.map(|s| (s.boundary_rows, s.gram)),
        ),
    )
}

pub(super) fn column_to_series(df: &DataFrame, name: &str) -> PyResult<Series> {
    df.column(name)
        .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))
        .map(|c| c.as_materialized_series().clone())
}

pub(super) fn optional_column_to_series(
    df: &DataFrame,
    name: &Option<String>,
) -> PyResult<Option<Series>> {
    match name {
        Some(n) => column_to_series(df, n).map(Some),
        None => Ok(None),
    }
}

/// One replicate refit: coefficients and separation record, or the error.
type RepFit = (Option<Vec<f64>>, Option<(usize, Vec<f64>)>, Option<String>);

type ImputedGlmRepsPyOut = (Vec<RepFit>, Vec<bool>, Vec<Vec<bool>>, Vec<bool>);

fn rep_fit_tuple(f: Result<GlmResult, RegressionError>) -> RepFit {
    match f {
        Ok(r) => (
            Some(r.params),
            r.separation.map(|s| (s.boundary_rows, s.gram)),
            None,
        ),
        Err(e) => (None, None, Some(e.to_string())),
    }
}

/// Fused replicate reimputation and GLM refits in parallel over replicates.
#[pyfunction]
#[pyo3(signature = (
    y_base,
    y_name,
    x_base,
    x_names,
    offset_base,
    base_valid,
    rep_weights,
    redraw,
    domain_mask=None,
    y_kernel=None,
    y_scope=None,
    x_imputers=vec![],
    offset_kernel=None,
    offset_scope=None,
    family="gaussian".to_string(),
    link="identity".to_string(),
    theta=None,
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_glm_reps_imputed_rs<'py>(
    py: Python<'py>,
    y_base: PyReadonlyArray1<'py, f64>,
    y_name: String,
    x_base: PyReadonlyArray2<'py, f64>,
    x_names: Vec<String>,
    offset_base: PyReadonlyArray1<'py, f64>,
    base_valid: PyReadonlyArray1<'py, bool>,
    rep_weights: PyReadonlyArray2<'py, f64>,
    redraw: bool,
    domain_mask: Option<PyReadonlyArray1<'py, bool>>,
    y_kernel: Option<PyRef<'py, ImputerKernel>>,
    y_scope: Option<PyReadonlyArray1<'py, i64>>,
    x_imputers: Vec<(usize, PyRef<'py, ImputerKernel>, PyReadonlyArray1<'py, i64>)>,
    offset_kernel: Option<PyRef<'py, ImputerKernel>>,
    offset_scope: Option<PyReadonlyArray1<'py, i64>>,
    family: String,
    link: String,
    theta: Option<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<ImputedGlmRepsPyOut> {
    let yb = to_vec_1d(y_base);
    let x_view = x_base.as_array();
    let n = x_view.nrows();
    let k = x_view.ncols();
    // Convert (n, k) row-major numpy matrix into column-major n * k slice for IRLS.
    let mut xb = vec![0.0f64; n * k];
    for j in 0..k {
        let col = &mut xb[j * n..(j + 1) * n];
        for i in 0..n {
            col[i] = x_view[(i, j)];
        }
    }
    let off = to_vec_1d(offset_base);
    let valid = to_vec_1d(base_valid);
    let dom = domain_mask.map(to_vec_1d);
    let rw = rep_weights.as_array().to_owned();

    let y_pair = match (y_kernel, y_scope) {
        (Some(krn), Some(sc)) => Some((Arc::clone(&krn.inner), to_usize_vec(sc, "y_scope")?)),
        (None, None) => None,
        _ => {
            return Err(to_py_err(&RegressionError::DimensionMismatch {
                what: "y_kernel/y_scope",
                expected: 1,
                got: 0,
            }));
        }
    };
    let mut x_pairs = Vec::with_capacity(x_imputers.len());
    for (col_j, krn, sc) in x_imputers {
        x_pairs.push((col_j, Arc::clone(&krn.inner), to_usize_vec(sc, "x_scope")?));
    }
    let off_pair = match (offset_kernel, offset_scope) {
        (Some(krn), Some(sc)) => Some((Arc::clone(&krn.inner), to_usize_vec(sc, "offset_scope")?)),
        (None, None) => None,
        _ => {
            return Err(to_py_err(&RegressionError::DimensionMismatch {
                what: "offset_kernel/offset_scope",
                expected: 1,
                got: 0,
            }));
        }
    };

    let out = py
        .detach(|| {
            let yr = y_pair.as_ref().map(|(st, sc)| ImputerRef {
                state: st,
                scope: sc,
            });
            let xr: Vec<(usize, ImputerRef<'_>)> = x_pairs
                .iter()
                .map(|(j, st, sc)| {
                    (
                        *j,
                        ImputerRef {
                            state: st,
                            scope: sc,
                        },
                    )
                })
                .collect();
            let or_ = off_pair.as_ref().map(|(st, sc)| ImputerRef {
                state: st,
                scope: sc,
            });
            fit_glm_reps_imputed(
                &yb,
                &y_name,
                &xb,
                &x_names,
                &off,
                &valid,
                dom.as_deref(),
                rw.view(),
                yr,
                &xr,
                or_,
                redraw,
                &family,
                &link,
                theta,
                tol,
                max_iter,
            )
        })
        .map_err(|e| to_py_err(&e))?;

    let fits = out.fits.into_iter().map(rep_fit_tuple).collect();
    Ok((fits, out.lost_y, out.lost_x, out.lost_offset))
}

/// Refit a GLM in parallel across distinct per-replicate DataFrames.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    weight_name,
    frames,
    offset_name=None,
    where_col=None,
    family="gaussian".to_string(),
    link="identity".to_string(),
    theta=None,
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_glm_reps_frames_rs(
    py: Python,
    y_name: String,
    x_names: Vec<String>,
    weight_name: String,
    frames: Vec<PyDataFrame>,
    offset_name: Option<String>,
    where_col: Option<String>,
    family: String,
    link: String,
    theta: Option<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<RepFit>> {
    let dfs: Vec<DataFrame> = frames.into_iter().map(into_contiguous).collect();
    let fits: Vec<RepFit> = py.detach(|| {
        dfs.par_iter()
            .map(|df| {
                let run = (|| -> Result<GlmResult, RegressionError> {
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
                    let mut single = fit_glm_reps(
                        &y,
                        &x_cols,
                        &[w],
                        None,
                        None,
                        offset.as_ref(),
                        mask.as_deref(),
                        &family,
                        &link,
                        theta,
                        tol,
                        max_iter,
                    );
                    single.pop().unwrap_or(Err(RegressionError::MissingData))
                })();
                rep_fit_tuple(run)
            })
            .collect()
    });
    Ok(fits)
}

/// Refit the coefficients under each replicate weight, in parallel, skipping each fit's sandwich.
#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    rep_weight_names,
    data,
    stratum_name=None,
    psu_name=None,
    offset_name=None,
    where_col=None,
    family="gaussian".to_string(),
    link="identity".to_string(),
    theta=None,
    tol=1e-8,
    max_iter=100,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_glm_reps_rs(
    _py: Python,
    y_name: String,
    x_names: Vec<String>,
    rep_weight_names: Vec<String>,
    data: PyDataFrame,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    offset_name: Option<String>,
    where_col: Option<String>,
    family: String,
    link: String,
    theta: Option<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<RepFit>> {
    let df = into_contiguous(data);
    let y = column_to_series(&df, &y_name)?;
    let x_cols = x_names
        .iter()
        .map(|n| column_to_series(&df, n))
        .collect::<PyResult<Vec<_>>>()?;
    let reps = rep_weight_names
        .iter()
        .map(|n| column_to_series(&df, n))
        .collect::<PyResult<Vec<_>>>()?;
    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let offset = optional_column_to_series(&df, &offset_name)?;
    let mask: Option<Vec<bool>> = match where_col {
        Some(name) => {
            let cast = column_to_series(&df, &name)?
                .cast(&DataType::Boolean)
                .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
            let ca = cast
                .bool()
                .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
            Some(ca.iter().map(|v| v.unwrap_or(false)).collect())
        }
        None => None,
    };
    let fits = _py.detach(|| {
        fit_glm_reps(
            &y,
            &x_cols,
            &reps,
            stratum.as_ref(),
            psu.as_ref(),
            offset.as_ref(),
            mask.as_deref(),
            &family,
            &link,
            theta,
            tol,
            max_iter,
        )
    });
    Ok(fits
        .into_iter()
        .map(|f| match f {
            Ok(r) => (
                Some(r.params),
                r.separation.map(|s| (s.boundary_rows, s.gram)),
                None,
            ),
            Err(e) => (None, None, Some(e.to_string())),
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (
    y_name,
    x_names,
    weight_name,
    stratum_name=None,
    psu_name=None,
    fpc_name=None,
    offset_name=None,
    by_col=None,
    where_col=None,
    family="gaussian".to_string(),
    link="identity".to_string(),
    theta=None,
    tol=1e-8,
    max_iter=100,
    data=None,
    calib_kind=None,
    calib_cells=None,
    calib_aux=None,
    calib_prev_wgt=None,
    calib_pins_total=None,
    calib_new_wgt=None,
    singleton_method=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_glm_rs(
    _py: Python,
    y_name: String,
    x_names: Vec<String>,
    weight_name: String,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    fpc_name: Option<String>,
    offset_name: Option<String>,
    by_col: Option<String>,
    where_col: Option<String>,
    family: String,
    link: String,
    theta: Option<f64>,
    tol: f64,
    max_iter: usize,
    data: Option<PyDataFrame>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    singleton_method: Option<String>,
) -> PyResult<Vec<GlmTuple>> {
    let singleton = SingletonRule::parse(singleton_method.as_deref()).map_err(|e| to_py_err(&e))?;
    let df: DataFrame = data
        .ok_or_else(|| to_py_err(&RegressionError::MissingData))?
        .into();

    let y = column_to_series(&df, &y_name)?;
    let weights = column_to_series(&df, &weight_name)?;

    let mut x_cols = Vec::with_capacity(x_names.len());
    for name in &x_names {
        x_cols.push(column_to_series(&df, name)?);
    }

    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let fpc = optional_column_to_series(&df, &fpc_name)?;
    let offset = optional_column_to_series(&df, &offset_name)?;

    // `new_wgt` names a snapshot: a subpopulation filter zeroes the active weight column in place.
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
    let calib = calib.as_ref();

    // A `where=` domain is one fit; going through `fit_glm_by` would also fit the complement.
    if let Some(name) = where_col {
        let mask = column_to_series(&df, &name)?;
        let result = _py
            .detach(|| {
                fit_glm_where(
                    &y,
                    x_cols,
                    &weights,
                    stratum.as_ref(),
                    psu.as_ref(),
                    fpc.as_ref(),
                    offset.as_ref(),
                    &mask,
                    &family,
                    &link,
                    theta,
                    tol,
                    max_iter,
                    calib,
                    singleton,
                )
            })
            .map_err(|e| to_py_err(&e))?;

        return Ok(vec![to_tuple(String::new(), result)]);
    }

    let Some(by_col) = by_col else {
        let result = _py
            .detach(|| {
                fit_one(
                    &y,
                    x_cols,
                    &weights,
                    stratum.as_ref(),
                    psu.as_ref(),
                    fpc.as_ref(),
                    offset.as_ref(),
                    None,
                    &family,
                    &link,
                    theta,
                    tol,
                    max_iter,
                    calib,
                    singleton,
                )
            })
            .map_err(|e| to_py_err(&e))?;

        return Ok(vec![to_tuple(String::new(), result)]);
    };

    let by_series = column_to_series(&df, &by_col)?;

    let results = _py
        .detach(|| {
            fit_glm_by(
                &y,
                x_cols,
                &weights,
                stratum.as_ref(),
                psu.as_ref(),
                fpc.as_ref(),
                offset.as_ref(),
                &by_series,
                &family,
                &link,
                theta,
                tol,
                max_iter,
                calib,
                singleton,
            )
        })
        .map_err(|e| to_py_err(&e))?;

    Ok(results
        .into_iter()
        .map(|(level, r)| to_tuple(level, r))
        .collect())
}

type GlmBatchItem = (GlmTuple, Option<Vec<RepFit>>);

/// Fit M multiple-imputation GLMs (and optional replicate refits) in parallel on one shared frame.
#[pyfunction]
#[pyo3(signature = (
    y_names,
    x_names_per_imp,
    weight_name,
    data,
    stratum_name=None,
    psu_name=None,
    fpc_name=None,
    offset_names=None,
    where_col=None,
    rep_weight_names=None,
    family="gaussian".to_string(),
    link="identity".to_string(),
    theta=None,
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
pub(crate) fn fit_glm_batch_rs(
    py: Python,
    y_names: Vec<String>,
    x_names_per_imp: Vec<Vec<String>>,
    weight_name: String,
    data: PyDataFrame,
    stratum_name: Option<String>,
    psu_name: Option<String>,
    fpc_name: Option<String>,
    offset_names: Option<Vec<String>>,
    where_col: Option<String>,
    rep_weight_names: Option<Vec<String>>,
    family: String,
    link: String,
    theta: Option<f64>,
    tol: f64,
    max_iter: usize,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    singleton_method: Option<String>,
) -> PyResult<Vec<GlmBatchItem>> {
    let m = y_names.len();
    if x_names_per_imp.len() != m {
        return Err(to_py_err(&RegressionError::DimensionMismatch {
            what: "x_names_per_imp",
            expected: m,
            got: x_names_per_imp.len(),
        }));
    }
    if let Some(ref offs) = offset_names
        && offs.len() != m
    {
        return Err(to_py_err(&RegressionError::DimensionMismatch {
            what: "offset_names",
            expected: m,
            got: offs.len(),
        }));
    }
    let singleton = SingletonRule::parse(singleton_method.as_deref()).map_err(|e| to_py_err(&e))?;
    let df = into_contiguous(data);
    let weights = column_to_series(&df, &weight_name)?;
    let stratum = optional_column_to_series(&df, &stratum_name)?;
    let psu = optional_column_to_series(&df, &psu_name)?;
    let fpc = optional_column_to_series(&df, &fpc_name)?;
    let reps = match rep_weight_names {
        Some(names) if !names.is_empty() => Some(
            names
                .iter()
                .map(|n| column_to_series(&df, n))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        _ => None,
    };
    let mask: Option<Vec<bool>> = match where_col {
        Some(name) => {
            let cast = column_to_series(&df, &name)?
                .cast(&DataType::Boolean)
                .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
            let ca = cast
                .bool()
                .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
            Some(ca.iter().map(|v| v.unwrap_or(false)).collect())
        }
        None => None,
    };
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

    let mut y_cols = Vec::with_capacity(m);
    let mut x_sets = Vec::with_capacity(m);
    let mut off_cols = Vec::with_capacity(m);
    for i in 0..m {
        y_cols.push(column_to_series(&df, &y_names[i])?);
        let xs = x_names_per_imp[i]
            .iter()
            .map(|n| column_to_series(&df, n))
            .collect::<PyResult<Vec<_>>>()?;
        x_sets.push(xs);
        off_cols.push(match &offset_names {
            Some(offs) => Some(column_to_series(&df, &offs[i])?),
            None => None,
        });
    }

    let out = py
        .detach(|| {
            (0..m)
                .into_par_iter()
                .map(|i| {
                    let chosen = fit_one(
                        &y_cols[i],
                        x_sets[i].clone(),
                        &weights,
                        stratum.as_ref(),
                        psu.as_ref(),
                        fpc.as_ref(),
                        off_cols[i].as_ref(),
                        mask.as_deref(),
                        &family,
                        &link,
                        theta,
                        tol,
                        max_iter,
                        calib.as_ref(),
                        singleton,
                    )?;
                    let rep_fits = reps.as_ref().map(|rep_list| {
                        fit_glm_reps(
                            &y_cols[i],
                            &x_sets[i],
                            rep_list,
                            stratum.as_ref(),
                            psu.as_ref(),
                            off_cols[i].as_ref(),
                            mask.as_deref(),
                            &family,
                            &link,
                            theta,
                            tol,
                            max_iter,
                        )
                    });
                    Ok((chosen, rep_fits))
                })
                .collect::<Result<Vec<_>, RegressionError>>()
        })
        .map_err(|e| to_py_err(&e))?;

    Ok(out
        .into_iter()
        .map(|(r, rf)| {
            (
                to_tuple(String::new(), r),
                rf.map(|list| list.into_iter().map(rep_fit_tuple).collect()),
            )
        })
        .collect())
}

/// Design covariance (`p x p`, row-major) of totals of already-weighted influence columns: R's `svyrecvar`.
#[pyfunction]
#[pyo3(signature = (data, value_cols, strata_col=None, psu_col=None, fpc_col=None))]
pub(crate) fn design_vcov_rs(
    _py: Python,
    data: PyDataFrame,
    value_cols: Vec<String>,
    strata_col: Option<String>,
    psu_col: Option<String>,
    fpc_col: Option<String>,
) -> PyResult<Vec<f64>> {
    let df = into_contiguous(data);
    let n = df.height();
    let p = value_cols.len();
    if p == 0 {
        return Ok(Vec::new());
    }

    let mut cols = vec![0.0f64; n * p];
    for (j, name) in value_cols.iter().enumerate() {
        let s = column_to_series(&df, name)?;
        let cast = s
            .cast(&DataType::Float64)
            .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
        let ca = cast
            .f64()
            .map_err(|e| to_py_err(&RegressionError::InputColumn(e)))?;
        for (i, v) in ca.iter().enumerate() {
            cols[j * n + i] = v.unwrap_or(0.0);
        }
    }

    let strata = optional_column_to_series(&df, &strata_col)?;
    let psu = optional_column_to_series(&df, &psu_col)?;
    let fpc = optional_column_to_series(&df, &fpc_col)?;

    _py.detach(|| {
        let (strata_idx, n_strata) = match strata {
            Some(ref s) => design_codes(Some(s), None, n)?,
            None => (vec![0usize; n], 1usize),
        };
        let (psu_idx, n_psu_levels) = match psu {
            Some(ref pcol) => design_codes(strata.as_ref(), Some(pcol), n)?,
            None => ((0..n).collect::<Vec<_>>(), n),
        };

        let mut strata_obs: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
        for i in 0..n {
            strata_obs[strata_idx[i]].push(i);
        }

        let fpc_rows: Option<Vec<f64>> = match fpc {
            Some(ref s) => {
                let cast = s.cast(&DataType::Float64)?;
                let ca = cast.f64()?;
                Some(ca.iter().map(|v| v.unwrap_or(1.0)).collect())
            }
            None => None,
        };

        let psu_opt = if psu.is_some() {
            Some(psu_idx.as_slice())
        } else {
            None
        };

        Ok(design_vcov_of_totals(
            &cols,
            n,
            p,
            &strata_idx,
            &strata_obs,
            psu_opt,
            n_psu_levels,
            fpc_rows.as_deref(),
            SingletonRule::NONE,
            None,
        ))
    })
    .map_err(|e: RegressionError| to_py_err(&e))
}
