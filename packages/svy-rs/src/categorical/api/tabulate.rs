use super::*;

#[pyfunction]
#[pyo3(signature = (
    data, rowvar_col, weight_col,
    colvar_col=None, strata_col=None, psu_col=None, ssu_col=None,
    fpc_col=None, fpc_ssu_col=None, singleton_method=None,
    compute_totals=false,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None,
    calib_pins_total=None, calib_new_wgt=None, domain_col=None,
    rep_weight_cols=None, rep_coefs=None, rep_df=None, variance_center="rep_mean",
    return_cov=false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tabulate_rs(
    _py: Python,
    data: PyDataFrame,
    rowvar_col: String,
    weight_col: String,
    colvar_col: Option<String>,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    singleton_method: Option<String>,
    compute_totals: bool,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    domain_col: Option<String>,
    rep_weight_cols: Option<Vec<String>>,
    rep_coefs: Option<Vec<f64>>,
    rep_df: Option<f64>,
    variance_center: &str,
    return_cov: bool,
) -> PyResult<(PyDataFrame, PyDataFrame)> {
    let df = into_contiguous(data);
    let rep = rep_spec(&df, rep_weight_cols, rep_coefs, rep_df, variance_center)?;
    let calib = make_calib(
        &df,
        &weight_col,
        calib_kind,
        calib_cells,
        calib_aux,
        calib_prev_wgt,
        calib_pins_total,
        calib_new_wgt,
    )
    .map_err(|e| to_py_err(&e))?;
    let result = compute_tabulate(
        &df,
        &rowvar_col,
        &weight_col,
        colvar_col.as_deref(),
        strata_col.as_deref(),
        psu_col.as_deref(),
        ssu_col.as_deref(),
        fpc_col.as_deref(),
        fpc_ssu_col.as_deref(),
        singleton_method.as_deref(),
        compute_totals,
        calib.as_ref(),
        domain_col.as_deref(),
        rep.as_ref(),
        return_cov,
    )
    .map_err(|e| to_py_err(&e))?;
    Ok((PyDataFrame(result.0), PyDataFrame(result.1)))
}

type TabulateBatchItem = (Option<(PyDataFrame, PyDataFrame)>, Option<(String, String)>);

/// Run `tabulate` across M multiple-imputation column pairs in parallel on one shared frame.
#[pyfunction]
#[pyo3(signature = (
    data, rowvar_cols, weight_col,
    colvar_cols=None, strata_col=None, psu_col=None, ssu_col=None,
    fpc_col=None, fpc_ssu_col=None, singleton_method=None,
    compute_totals=false,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None,
    calib_pins_total=None, calib_new_wgt=None, domain_col=None,
    rep_weight_cols=None, rep_coefs=None, rep_df=None, variance_center="rep_mean",
    return_cov=false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tabulate_batch_rs(
    py: Python,
    data: PyDataFrame,
    rowvar_cols: Vec<String>,
    weight_col: String,
    colvar_cols: Option<Vec<String>>,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    singleton_method: Option<String>,
    compute_totals: bool,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    domain_col: Option<String>,
    rep_weight_cols: Option<Vec<String>>,
    rep_coefs: Option<Vec<f64>>,
    rep_df: Option<f64>,
    variance_center: &str,
    return_cov: bool,
) -> PyResult<Vec<TabulateBatchItem>> {
    use rayon::prelude::*;
    use svy_core::errors::Coded;

    let m = rowvar_cols.len();
    if let Some(ref cols) = colvar_cols
        && cols.len() != m
    {
        return Err(to_py_err(&CategoricalError::MissingInput(
            "colvar_cols length must match rowvar_cols",
        )));
    }
    let df = into_contiguous(data);
    let rep = rep_spec(&df, rep_weight_cols, rep_coefs, rep_df, variance_center)?;
    let calib = make_calib(
        &df,
        &weight_col,
        calib_kind,
        calib_cells,
        calib_aux,
        calib_prev_wgt,
        calib_pins_total,
        calib_new_wgt,
    )
    .map_err(|e| to_py_err(&e))?;

    let results: Vec<Result<(DataFrame, DataFrame), CategoricalError>> = py.detach(|| {
        (0..m)
            .into_par_iter()
            .map(|i| {
                compute_tabulate(
                    &df,
                    &rowvar_cols[i],
                    &weight_col,
                    colvar_cols.as_ref().map(|c| c[i].as_str()),
                    strata_col.as_deref(),
                    psu_col.as_deref(),
                    ssu_col.as_deref(),
                    fpc_col.as_deref(),
                    fpc_ssu_col.as_deref(),
                    singleton_method.as_deref(),
                    compute_totals,
                    calib.as_ref(),
                    domain_col.as_deref(),
                    rep.as_ref(),
                    return_cov,
                )
            })
            .collect()
    });
    Ok(results
        .into_iter()
        .map(|r| match r {
            Ok((c, s)) => (Some((PyDataFrame(c), PyDataFrame(s))), None),
            Err(e) => (None, Some((e.code().to_string(), e.to_string()))),
        })
        .collect())
}

/// The Rao-Scott test of a table from its cell proportions (row-major) and their covariance.
/// Returns `((chisq, df, p, F, df1, df2, p_F), trace)`; the trace is linear in the covariance.
#[pyfunction]
pub(crate) fn rao_scott_rs(
    proportions: Vec<f64>,
    cov: PyReadonlyArray2<f64>,
    n_rows: usize,
    n_cols: usize,
    n_obs: usize,
    nu: f64,
) -> PyResult<(RaoScott, f64)> {
    let k = proportions.len();
    let cov = cov.as_array();
    if k != n_rows * n_cols || cov.dim() != (k, k) {
        return Err(to_py_err(&CategoricalError::MissingInput(
            "the table needs n_rows * n_cols proportions and their square covariance",
        )));
    }
    let cov: Vec<Vec<f64>> = cov.outer_iter().map(|r| r.to_vec()).collect();
    Ok(rao_scott_trace(
        &proportions,
        &cov,
        n_rows,
        n_cols,
        n_obs,
        nu,
    ))
}
