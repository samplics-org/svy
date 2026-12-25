use super::*;
use numpy::IntoPyArray;
use pyo3::types::PyList;

/// Batched means (ungrouped or grouped, with calibration and per-column covariance).
#[pyfunction]
#[pyo3(signature = (
    data, value_cols, weight_col,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, deff_ref=None, deff_pop_total=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_mean_batch(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Vec<(PyDataFrame, Option<Vec<f64>>)>> {
    let df = into_contiguous(data);
    let srs = parse_srs_ref(deff_ref.as_deref(), deff_pop_total).map_err(|e| to_py_err(&e))?;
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
    let res = py
        .detach(|| {
            compute_mean_batch(
                &df,
                &value_cols,
                &weight_col,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                by_col.as_deref(),
                singleton_method.as_deref(),
                domain_rows_col.as_deref(),
                srs,
                calib,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok(res.into_iter().map(|(f, c)| (PyDataFrame(f), c)).collect())
}

/// Batched totals (ungrouped or grouped, with calibration and per-column covariance).
#[pyfunction]
#[pyo3(signature = (
    data, value_cols, weight_col,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, deff_ref=None, deff_pop_total=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_total_batch(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Vec<(PyDataFrame, Option<Vec<f64>>)>> {
    let df = into_contiguous(data);
    let srs = parse_srs_ref(deff_ref.as_deref(), deff_pop_total).map_err(|e| to_py_err(&e))?;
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
    let res = py
        .detach(|| {
            compute_total_batch(
                &df,
                &value_cols,
                &weight_col,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                by_col.as_deref(),
                singleton_method.as_deref(),
                domain_rows_col.as_deref(),
                srs,
                calib,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok(res.into_iter().map(|(f, c)| (PyDataFrame(f), c)).collect())
}

/// Batched ratios (ungrouped or grouped, with calibration and per-column covariance).
#[pyfunction]
#[pyo3(signature = (
    data, numerator_cols, denominator_cols, weight_col,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, deff_ref=None, deff_pop_total=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_ratio_batch(
    py: Python<'_>,
    data: PyDataFrame,
    numerator_cols: Vec<String>,
    denominator_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Vec<(PyDataFrame, Option<Vec<f64>>)>> {
    let df = into_contiguous(data);
    let srs = parse_srs_ref(deff_ref.as_deref(), deff_pop_total).map_err(|e| to_py_err(&e))?;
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
    let res = py
        .detach(|| {
            compute_ratio_batch(
                &df,
                &numerator_cols,
                &denominator_cols,
                &weight_col,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                by_col.as_deref(),
                singleton_method.as_deref(),
                domain_rows_col.as_deref(),
                srs,
                calib,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok(res.into_iter().map(|(f, c)| (PyDataFrame(f), c)).collect())
}

#[allow(clippy::too_many_arguments)]
fn levels_batch_call(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
    scale: LevelScale,
) -> PyResult<Vec<(PyDataFrame, Vec<f64>)>> {
    let df = into_contiguous(data);
    let srs = parse_srs_ref(deff_ref.as_deref(), deff_pop_total).map_err(|e| to_py_err(&e))?;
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
    let res = py
        .detach(|| {
            compute_levels_batch(
                &df,
                &value_cols,
                &weight_col,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                by_col.as_deref(),
                singleton_method.as_deref(),
                domain_rows_col.as_deref(),
                srs,
                calib,
                scale,
            )
        })
        .map_err(|e| to_py_err(&e))?;
    Ok(res.into_iter().map(|(f, c)| (PyDataFrame(f), c)).collect())
}

/// Batched proportions (ungrouped or grouped, with full covariance and calibration).
#[pyfunction]
#[pyo3(signature = (
    data, value_cols, weight_col,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, deff_ref=None, deff_pop_total=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_prop_batch(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Vec<(PyDataFrame, Vec<f64>)>> {
    levels_batch_call(
        py,
        data,
        value_cols,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        deff_ref,
        deff_pop_total,
        calib_kind,
        calib_cells,
        calib_aux,
        calib_prev_wgt,
        calib_pins_total,
        calib_new_wgt,
        LevelScale::Share,
    )
}

/// Batched factor totals (ungrouped or grouped, with full covariance and calibration).
#[pyfunction]
#[pyo3(signature = (
    data, value_cols, weight_col,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, deff_ref=None, deff_pop_total=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_factor_total_batch(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    deff_ref: Option<String>,
    deff_pop_total: Option<f64>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Vec<(PyDataFrame, Vec<f64>)>> {
    levels_batch_call(
        py,
        data,
        value_cols,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        deff_ref,
        deff_pop_total,
        calib_kind,
        calib_cells,
        calib_aux,
        calib_prev_wgt,
        calib_pins_total,
        calib_new_wgt,
        LevelScale::Count,
    )
}

/// Batched quantiles or medians (ungrouped or grouped, with calibration and per-domain CDFs).
#[pyfunction]
#[pyo3(signature = (
    data, value_cols, weight_col, probs,
    strata_col=None, psu_col=None, ssu_col=None, fpc_col=None, fpc_ssu_col=None,
    by_col=None, singleton_method=None, domain_rows_col=None, quantile_method=None,
    calib_kind=None, calib_cells=None, calib_aux=None, calib_prev_wgt=None, calib_pins_total=None, calib_new_wgt=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn taylor_quantile_batch(
    py: Python<'_>,
    data: PyDataFrame,
    value_cols: Vec<String>,
    weight_col: String,
    probs: Vec<f64>,
    strata_col: Option<String>,
    psu_col: Option<String>,
    ssu_col: Option<String>,
    fpc_col: Option<String>,
    fpc_ssu_col: Option<String>,
    by_col: Option<String>,
    singleton_method: Option<String>,
    domain_rows_col: Option<String>,
    quantile_method: Option<String>,
    calib_kind: Option<String>,
    calib_cells: Option<Vec<String>>,
    calib_aux: Option<Vec<String>>,
    calib_prev_wgt: Option<String>,
    calib_pins_total: Option<bool>,
    calib_new_wgt: Option<String>,
) -> PyResult<Py<PyAny>> {
    let df = into_contiguous(data);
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
    let q_method = quantile_method
        .as_deref()
        .map(SvyQuantileMethod::parse)
        .transpose()
        .map_err(|e| to_py_err(&e))?
        .unwrap_or(SvyQuantileMethod::Higher);
    let rows = py
        .detach(|| {
            compute_quantile_batch(
                &df,
                &value_cols,
                &weight_col,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                by_col.as_deref(),
                singleton_method.as_deref(),
                domain_rows_col.as_deref(),
                calib,
                &probs,
                q_method,
            )
        })
        .map_err(|e| to_py_err(&e))?;

    let out = PyList::empty(py);
    for (frame, cdfs) in rows {
        let cdf_list = PyList::empty(py);
        for (label, cdf) in cdfs {
            let arrays = cdf.map(|(y, c)| (y.into_pyarray(py), c.into_pyarray(py)));
            cdf_list.append((label, arrays))?;
        }
        out.append((PyDataFrame(frame), cdf_list))?;
    }
    Ok(out.into_any().unbind())
}
