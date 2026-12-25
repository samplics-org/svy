//! PyO3 bindings for the survey imputation kernels.

use std::sync::Arc;

use ndarray::{Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;

use crate::errors::to_py_err;
use crate::estimation::into_contiguous;
use svy_core::estimation::calib_sweep::make_calib;
use svy_core::estimation::taylor::SvyQuantileMethod;
use svy_core::imputation::ImputerMethod;
use svy_core::imputation::error::ImputationError;
use svy_core::imputation::imputer::ImputerState;
use svy_core::imputation::linearize::{
    DonorCellInfo, LinearizedAccumulator, StatisticSpec, donor_cells,
};
use svy_core::imputation::reimpute_est::{ImputerRef, ReimputeEstKind, reimpute_estimate};

type ReimputeOneOutput = (Py<PyArray1<f64>>, Py<PyArray1<i64>>, bool, bool);
type ReimputeBatchOutput = (
    Option<Py<PyArray2<f64>>>,
    Option<Py<PyArray2<i64>>>,
    bool,
    Vec<bool>,
);
type ImputeBatchOutput = (Option<Py<PyArray2<f64>>>, Option<Py<PyArray2<i64>>>, bool);
type MembersCellPairs = Vec<(Py<PyArray1<i64>>, Py<PyArray1<i64>>)>;

fn imputation_err(e: &ImputationError) -> PyErr {
    let err = to_py_err(e);
    if let ImputationError::Undetermined { cell, takers } = *e {
        Python::attach(|py| {
            let _ = err.value(py).setattr("cell", cell);
            let _ = err.value(py).setattr("takers", takers);
        });
    }
    err
}

pub(crate) fn to_vec_1d<T: Element + Copy>(arr: PyReadonlyArray1<'_, T>) -> Vec<T> {
    arr.as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| arr.as_array().iter().copied().collect())
}

fn usize_to_i64_1d(py: Python<'_>, values: &[usize]) -> Py<PyArray1<i64>> {
    let out: Vec<i64> = values.iter().map(|&v| v as i64).collect();
    out.into_pyarray(py).unbind()
}

/// Immutable fitted full-sample imputation state held in Rust.
#[pyclass(frozen, name = "ImputerKernel")]
pub(crate) struct ImputerKernel {
    pub(crate) inner: Arc<ImputerState>,
}

#[pymethods]
impl ImputerKernel {
    /// Fit and impute using explicit per-row uniform `draw` values.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        method: &str,
        add_residual: bool,
        n_donors: usize,
        numeric: bool,
        x: PyReadonlyArray2<'_, f64>,
        y_num: PyReadonlyArray1<'_, f64>,
        order: PyReadonlyArray1<'_, i64>,
        cell: PyReadonlyArray1<'_, i64>,
        n_cells: usize,
        taker: PyReadonlyArray1<'_, bool>,
        w: PyReadonlyArray1<'_, f64>,
        draw: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let method = ImputerMethod::parse(method).map_err(|e| imputation_err(&e))?;
        let x_arr = x.as_array().to_owned();
        let y_vec = to_vec_1d(y_num);
        let order_vec = to_vec_1d(order);
        let cell_vec = to_vec_1d(cell);
        let taker_vec = to_vec_1d(taker);
        let w_vec = to_vec_1d(w);
        let draw_vec = to_vec_1d(draw);
        let state = py
            .detach(|| {
                ImputerState::fit(
                    method,
                    add_residual,
                    n_donors,
                    numeric,
                    x_arr,
                    y_vec,
                    order_vec,
                    &cell_vec,
                    n_cells,
                    taker_vec,
                    &w_vec,
                    draw_vec,
                )
            })
            .map_err(|e| imputation_err(&e))?;
        Ok(Self {
            inner: Arc::new(state),
        })
    }

    /// Generate uniform draws (and optional Bayesian bootstrap weights) from `seed`, then fit.
    #[staticmethod]
    #[pyo3(signature = (method, add_residual, n_donors, numeric, x, y_num, order, cell, n_cells, taker, w, seed, bayesian_bootstrap=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_seed(
        py: Python<'_>,
        method: &str,
        add_residual: bool,
        n_donors: usize,
        numeric: bool,
        x: PyReadonlyArray2<'_, f64>,
        y_num: PyReadonlyArray1<'_, f64>,
        order: PyReadonlyArray1<'_, i64>,
        cell: PyReadonlyArray1<'_, i64>,
        n_cells: usize,
        taker: PyReadonlyArray1<'_, bool>,
        w: PyReadonlyArray1<'_, f64>,
        seed: u64,
        bayesian_bootstrap: bool,
    ) -> PyResult<Self> {
        let method = ImputerMethod::parse(method).map_err(|e| imputation_err(&e))?;
        let x_arr = x.as_array().to_owned();
        let y_vec = to_vec_1d(y_num);
        let order_vec = to_vec_1d(order);
        let cell_vec = to_vec_1d(cell);
        let taker_vec = to_vec_1d(taker);
        let w_vec = to_vec_1d(w);
        let state = py
            .detach(|| {
                ImputerState::fit_from_seed(
                    method,
                    add_residual,
                    n_donors,
                    numeric,
                    x_arr,
                    y_vec,
                    order_vec,
                    &cell_vec,
                    n_cells,
                    taker_vec,
                    &w_vec,
                    seed,
                    bayesian_bootstrap,
                )
            })
            .map_err(|e| imputation_err(&e))?;
        Ok(Self {
            inner: Arc::new(state),
        })
    }

    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.inner.value.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn noise(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.inner.noise.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn draw(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.inner.draw.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn source(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.source)
    }

    #[getter]
    fn donors(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.donors)
    }

    #[getter]
    fn donor_cell(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.donor_cell)
    }

    #[getter]
    fn takers(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.takers)
    }

    #[getter]
    fn taker_cell(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.taker_cell)
    }

    #[getter]
    fn rank(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        usize_to_i64_1d(py, &self.inner.models.rank)
    }

    #[getter]
    fn coef(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        let m = &self.inner.models;
        let arr =
            ndarray::Array2::from_shape_vec((m.n_cells, m.k), m.coef.clone()).map_err(|e| {
                imputation_err(&ImputationError::ShapeMismatch {
                    detail: e.to_string(),
                })
            })?;
        Ok(arr.into_pyarray(py).unbind())
    }

    #[getter]
    fn basis(&self, py: Python<'_>) -> PyResult<Py<PyArray3<f64>>> {
        let m = &self.inner.models;
        let arr = Array3::from_shape_vec((m.n_cells, m.k, m.k), m.basis.clone()).map_err(|e| {
            imputation_err(&ImputationError::ShapeMismatch {
                detail: e.to_string(),
            })
        })?;
        Ok(arr.into_pyarray(py).unbind())
    }

    #[getter]
    fn z(&self, py: Python<'_>) -> Py<PyArray2<f64>> {
        self.inner.z.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn residual(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.inner.residual.clone().into_pyarray(py).unbind()
    }

    /// Reimpute under one replicate weight vector, optionally with moved `x` and `cell`.
    #[pyo3(signature = (w, redraw, moved_x=None, moved_cell=None))]
    fn reimpute_one(
        &self,
        py: Python<'_>,
        w: PyReadonlyArray1<'_, f64>,
        redraw: bool,
        moved_x: Option<PyReadonlyArray2<'_, f64>>,
        moved_cell: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<ReimputeOneOutput> {
        let w_vec = to_vec_1d(w);
        let moved = match (moved_x, moved_cell) {
            (Some(mx), Some(mc)) => Some((mx.as_array().to_owned(), to_vec_1d(mc))),
            (None, None) => None,
            _ => {
                return Err(imputation_err(&ImputationError::InvalidParam {
                    name: "moved_x",
                    detail: "provide both moved_x and moved_cell, or neither".into(),
                }));
            }
        };
        let state = Arc::clone(&self.inner);
        let out = py
            .detach(|| {
                let moved_ref = moved.as_ref().map(|(x, c)| (x.view(), c.as_slice()));
                state.reimpute_one(&w_vec, moved_ref, redraw)
            })
            .map_err(|e| imputation_err(&e))?;
        let vals = out.values.into_pyarray(py).unbind();
        let src = usize_to_i64_1d(py, &out.source);
        Ok((vals, src, out.as_donors, out.lost))
    }

    /// Reimpute under `weights_2d` of shape `(n_reps, n_scope)` in parallel.
    fn reimpute_batch(
        &self,
        py: Python<'_>,
        weights_2d: PyReadonlyArray2<'_, f64>,
        redraw: bool,
    ) -> PyResult<ReimputeBatchOutput> {
        let w_mat = weights_2d.as_array().to_owned();
        let state = Arc::clone(&self.inner);
        let out = py
            .detach(|| state.reimpute_batch(w_mat.view(), redraw))
            .map_err(|e| imputation_err(&e))?;
        let vals = out.values.map(|a| a.into_pyarray(py).unbind());
        let src = out
            .source
            .map(|a| a.mapv(|v| v as i64).into_pyarray(py).unbind());
        Ok((vals, src, out.as_donors, out.lost))
    }
}

/// Run `n_imputations` Bayesian-bootstrap imputations in parallel on shared scope inputs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn impute_batch_rs(
    py: Python<'_>,
    method: &str,
    add_residual: bool,
    n_donors: usize,
    numeric: bool,
    x: PyReadonlyArray2<'_, f64>,
    y_num: PyReadonlyArray1<'_, f64>,
    order: PyReadonlyArray1<'_, i64>,
    cell: PyReadonlyArray1<'_, i64>,
    n_cells: usize,
    taker: PyReadonlyArray1<'_, bool>,
    w: PyReadonlyArray1<'_, f64>,
    n_imputations: usize,
    seed: u64,
) -> PyResult<ImputeBatchOutput> {
    let method = ImputerMethod::parse(method).map_err(|e| imputation_err(&e))?;
    let x_arr = x.as_array().to_owned();
    let y_vec = to_vec_1d(y_num);
    let order_vec = to_vec_1d(order);
    let cell_vec = to_vec_1d(cell);
    let taker_vec = to_vec_1d(taker);
    let w_vec = to_vec_1d(w);
    let out = py
        .detach(|| {
            ImputerState::impute_batch(
                method,
                add_residual,
                n_donors,
                numeric,
                x_arr.view(),
                &y_vec,
                &order_vec,
                &cell_vec,
                n_cells,
                &taker_vec,
                &w_vec,
                n_imputations,
                seed,
            )
        })
        .map_err(|e| imputation_err(&e))?;
    let vals = out.values.map(|a| a.into_pyarray(py).unbind());
    let src = out
        .source
        .map(|a| a.mapv(|v| v as i64).into_pyarray(py).unbind());
    Ok((vals, src, out.as_donors))
}

pub(crate) fn to_usize_vec(
    arr: PyReadonlyArray1<'_, i64>,
    name: &'static str,
) -> PyResult<Vec<usize>> {
    let raw = to_vec_1d(arr);
    raw.into_iter()
        .map(|v| {
            usize::try_from(v).map_err(|_| {
                imputation_err(&ImputationError::InvalidParam {
                    name,
                    detail: format!("negative index {v}"),
                })
            })
        })
        .collect()
}

struct ActiveMembers {
    state: Arc<ImputerState>,
    scope: Vec<usize>,
    rows_out: Vec<usize>,
    cells: Vec<DonorCellInfo>,
    moved: Vec<Array2<f64>>,
}

/// Stateful Rust accumulator for Taylor variance addition of variables imputed once.
#[pyclass(name = "LinearizedVariance")]
pub(crate) struct LinearizedVariance {
    acc: LinearizedAccumulator,
    members: Option<ActiveMembers>,
}

#[pymethods]
impl LinearizedVariance {
    #[new]
    #[pyo3(signature = (n_rows, k, weight, fraction=None))]
    fn new(
        n_rows: usize,
        k: usize,
        weight: PyReadonlyArray1<'_, f64>,
        fraction: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let w = to_vec_1d(weight);
        let frac = fraction.map(to_vec_1d);
        let acc = LinearizedAccumulator::new(n_rows, k, w, frac).map_err(|e| imputation_err(&e))?;
        Ok(Self { acc, members: None })
    }

    #[pyo3(signature = (rows_out, y_f64, y_codes, x, coef, stat_group, group, levels=0, origin=(0.0, 0.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_base_scores(
        &mut self,
        py: Python<'_>,
        rows_out: PyReadonlyArray1<'_, i64>,
        y_f64: Option<PyReadonlyArray1<'_, f64>>,
        y_codes: Option<PyReadonlyArray1<'_, i64>>,
        x: Option<PyReadonlyArray1<'_, f64>>,
        coef: PyReadonlyArray2<'_, f64>,
        stat_group: PyReadonlyArray1<'_, i64>,
        group: PyReadonlyArray1<'_, i64>,
        levels: usize,
        origin: (f64, f64),
    ) -> PyResult<()> {
        let rows_u = to_usize_vec(rows_out, "rows_out")?;
        let y_f = y_f64.map(to_vec_1d);
        let y_c = y_codes.map(to_vec_1d);
        let x_v = x.map(to_vec_1d);
        let coef_arr = coef.as_array().to_owned();
        let sg = to_vec_1d(stat_group);
        let grp = to_vec_1d(group);
        let acc = &mut self.acc;
        py.detach(|| {
            let spec = StatisticSpec {
                y_f64: y_f.as_deref(),
                y_codes: y_c.as_deref(),
                x: x_v.as_deref(),
                coef: coef_arr.view(),
                stat_group: &sg,
                levels,
                origin,
            };
            acc.add_base_scores(&rows_u, &spec, &grp)
        })
        .map_err(|e| imputation_err(&e))
    }

    #[pyo3(signature = (kernel, scope, rows_out, y_f64, y_codes, x, coef, stat_group, group, role_y, role_x, levels=0, origin=(0.0, 0.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_donor_contribution(
        &mut self,
        py: Python<'_>,
        kernel: &ImputerKernel,
        scope: PyReadonlyArray1<'_, i64>,
        rows_out: PyReadonlyArray1<'_, i64>,
        y_f64: Option<PyReadonlyArray1<'_, f64>>,
        y_codes: Option<PyReadonlyArray1<'_, i64>>,
        x: Option<PyReadonlyArray1<'_, f64>>,
        coef: PyReadonlyArray2<'_, f64>,
        stat_group: PyReadonlyArray1<'_, i64>,
        group: PyReadonlyArray1<'_, i64>,
        role_y: bool,
        role_x: bool,
        levels: usize,
        origin: (f64, f64),
    ) -> PyResult<()> {
        let scope_u = to_usize_vec(scope, "scope")?;
        let rows_u = to_usize_vec(rows_out, "rows_out")?;
        let y_f = y_f64.map(to_vec_1d);
        let y_c = y_codes.map(to_vec_1d);
        let x_v = x.map(to_vec_1d);
        let coef_arr = coef.as_array().to_owned();
        let sg = to_vec_1d(stat_group);
        let grp = to_vec_1d(group);
        let state = Arc::clone(&kernel.inner);
        let acc = &mut self.acc;
        py.detach(|| {
            let spec = StatisticSpec {
                y_f64: y_f.as_deref(),
                y_codes: y_c.as_deref(),
                x: x_v.as_deref(),
                coef: coef_arr.view(),
                stat_group: &sg,
                levels,
                origin,
            };
            acc.add_donor_contribution(&state, &scope_u, &rows_u, &spec, &grp, role_y, role_x)
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Prepare per-cell distinct donor tables for a domain-defining hotdeck variable.
    fn begin_members(
        &mut self,
        py: Python<'_>,
        kernel: &ImputerKernel,
        scope: PyReadonlyArray1<'_, i64>,
        rows_out: PyReadonlyArray1<'_, i64>,
        weight: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<MembersCellPairs> {
        let scope_u = to_usize_vec(scope, "scope")?;
        let rows_u = to_usize_vec(rows_out, "rows_out")?;
        let w = to_vec_1d(weight);
        let state = Arc::clone(&kernel.inner);
        let cells = py.detach(|| donor_cells(&state, &scope_u, &w));
        let k_stat = rows_u.len();
        let pairs: MembersCellPairs = cells
            .iter()
            .map(|c| {
                (
                    usize_to_i64_1d(py, &c.taker_global_rows),
                    usize_to_i64_1d(py, &c.first_global_rows),
                )
            })
            .collect();
        let moved: Vec<Array2<f64>> = cells
            .iter()
            .map(|c| Array2::zeros((c.first_donors.len(), k_stat)))
            .collect();
        self.members = Some(ActiveMembers {
            state,
            scope: scope_u,
            rows_out: rows_u,
            cells,
            moved,
        });
        Ok(pairs)
    }

    /// Accumulate one chunk of takers for cell `cell_idx` in the active `members` pass.
    #[pyo3(signature = (cell_idx, y_f64, y_codes, x, coef, stat_group, role_y, role_x, some, number, groups_2d, levels=0, origin=(0.0, 0.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_members_block(
        &mut self,
        py: Python<'_>,
        cell_idx: usize,
        y_f64: Option<PyReadonlyArray1<'_, f64>>,
        y_codes: Option<PyReadonlyArray1<'_, i64>>,
        x: Option<PyReadonlyArray1<'_, f64>>,
        coef: PyReadonlyArray2<'_, f64>,
        stat_group: PyReadonlyArray1<'_, i64>,
        role_y: bool,
        role_x: bool,
        some: PyReadonlyArray1<'_, i64>,
        number: PyReadonlyArray1<'_, i64>,
        groups_2d: PyReadonlyArray2<'_, i64>,
        levels: usize,
        origin: (f64, f64),
    ) -> PyResult<()> {
        let y_f = y_f64.map(to_vec_1d);
        let y_c = y_codes.map(to_vec_1d);
        let x_v = x.map(to_vec_1d);
        let coef_arr = coef.as_array().to_owned();
        let sg = to_vec_1d(stat_group);
        let some_u = to_usize_vec(some, "some")?;
        let number_u = to_usize_vec(number, "number")?;
        let groups_arr = groups_2d.as_array().to_owned();
        let Some(active) = self.members.as_mut() else {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "members",
                detail: "begin_members must be called first".into(),
            }));
        };
        if cell_idx >= active.cells.len() {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "cell_idx",
                detail: format!("cell index {cell_idx} out of range"),
            }));
        }
        let acc = &mut self.acc;
        let state = &active.state;
        let scope = &active.scope;
        let rows_out = &active.rows_out;
        let cell_info = &active.cells[cell_idx];
        let cell_moved = &mut active.moved[cell_idx];
        py.detach(|| {
            let spec = StatisticSpec {
                y_f64: y_f.as_deref(),
                y_codes: y_c.as_deref(),
                x: x_v.as_deref(),
                coef: coef_arr.view(),
                stat_group: &sg,
                levels,
                origin,
            };
            acc.add_donor_members_block(
                state,
                scope,
                cell_info,
                rows_out,
                &spec,
                role_y,
                role_x,
                &some_u,
                &number_u,
                groups_arr.view(),
                cell_moved,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Finalize cell `cell_idx` into the donor score buffer.
    fn finish_members_cell(&mut self, py: Python<'_>, cell_idx: usize) -> PyResult<()> {
        let Some(active) = self.members.as_mut() else {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "members",
                detail: "begin_members must be called first".into(),
            }));
        };
        if cell_idx >= active.cells.len() {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "cell_idx",
                detail: format!("cell index {cell_idx} out of range"),
            }));
        }
        let acc = &mut self.acc;
        let state = &active.state;
        let scope = &active.scope;
        let rows_out = &active.rows_out;
        let cell_info = &active.cells[cell_idx];
        let cell_moved = &active.moved[cell_idx];
        py.detach(|| {
            acc.finish_donor_members_cell(state, scope, cell_info, rows_out, cell_moved.view())
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Compute unweighted GLM score matrix `(n_rows, k)` on active rows.
    #[pyo3(signature = (family, link, beta, y, x, offset, active, theta=None))]
    #[allow(clippy::too_many_arguments)]
    fn glm_unit_scores(
        &self,
        py: Python<'_>,
        family: &str,
        link: &str,
        beta: PyReadonlyArray1<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        x: PyReadonlyArray2<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        active: PyReadonlyArray1<'_, bool>,
        theta: Option<f64>,
    ) -> PyResult<Py<PyArray2<f64>>> {
        let beta_v = to_vec_1d(beta);
        let y_v = to_vec_1d(y);
        let x_arr = x.as_array().to_owned();
        let off_v = to_vec_1d(offset);
        let act_v = to_vec_1d(active);
        let acc = &self.acc;
        let out = py
            .detach(|| {
                acc.glm_unit_scores(
                    family,
                    link,
                    theta,
                    &beta_v,
                    &y_v,
                    x_arr.view(),
                    &off_v,
                    &act_v,
                )
            })
            .map_err(|e| imputation_err(&e))?;
        Ok(out.into_pyarray(py).unbind())
    }

    /// Populate base GLM estimating-equation scores.
    #[pyo3(signature = (family, link, beta, y, x, offset, active, theta=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_glm_base_scores(
        &mut self,
        py: Python<'_>,
        family: &str,
        link: &str,
        beta: PyReadonlyArray1<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        x: PyReadonlyArray2<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        active: PyReadonlyArray1<'_, bool>,
        theta: Option<f64>,
    ) -> PyResult<()> {
        let beta_v = to_vec_1d(beta);
        let y_v = to_vec_1d(y);
        let x_arr = x.as_array().to_owned();
        let off_v = to_vec_1d(offset);
        let act_v = to_vec_1d(active);
        let acc = &mut self.acc;
        py.detach(|| {
            acc.add_glm_base_scores(
                family,
                link,
                theta,
                &beta_v,
                &y_v,
                x_arr.view(),
                &off_v,
                &act_v,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Add donor contribution and FPC `V_2` for an imputed GLM outcome.
    #[pyo3(signature = (kernel, scope, family, link, beta, y, x, offset, active, theta=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_glm_outcome_contribution(
        &mut self,
        py: Python<'_>,
        kernel: &ImputerKernel,
        scope: PyReadonlyArray1<'_, i64>,
        family: &str,
        link: &str,
        beta: PyReadonlyArray1<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        x: PyReadonlyArray2<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        active: PyReadonlyArray1<'_, bool>,
        theta: Option<f64>,
    ) -> PyResult<()> {
        let scope_u = to_usize_vec(scope, "scope")?;
        let beta_v = to_vec_1d(beta);
        let y_v = to_vec_1d(y);
        let x_arr = x.as_array().to_owned();
        let off_v = to_vec_1d(offset);
        let act_v = to_vec_1d(active);
        let state = Arc::clone(&kernel.inner);
        let acc = &mut self.acc;
        py.detach(|| {
            acc.add_glm_outcome_contribution(
                &state,
                &scope_u,
                family,
                link,
                theta,
                &beta_v,
                &y_v,
                x_arr.view(),
                &off_v,
                &act_v,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Add donor contribution and FPC `V_2` for an imputed continuous GLM predictor, `Cross`, or `offset`.
    #[pyo3(signature = (kernel, scope, family, link, beta, y, x, offset, active, dx_dv, d_offset_dv, dy_dv, base_v, theta=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_glm_predictor_contribution(
        &mut self,
        py: Python<'_>,
        kernel: &ImputerKernel,
        scope: PyReadonlyArray1<'_, i64>,
        family: &str,
        link: &str,
        beta: PyReadonlyArray1<'_, f64>,
        y: PyReadonlyArray1<'_, f64>,
        x: PyReadonlyArray2<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        active: PyReadonlyArray1<'_, bool>,
        dx_dv: PyReadonlyArray2<'_, f64>,
        d_offset_dv: f64,
        dy_dv: f64,
        base_v: PyReadonlyArray1<'_, f64>,
        theta: Option<f64>,
    ) -> PyResult<()> {
        let scope_u = to_usize_vec(scope, "scope")?;
        let beta_v = to_vec_1d(beta);
        let y_v = to_vec_1d(y);
        let x_arr = x.as_array().to_owned();
        let off_v = to_vec_1d(offset);
        let act_v = to_vec_1d(active);
        let dx_arr = dx_dv.as_array().to_owned();
        let bv = to_vec_1d(base_v);
        let state = Arc::clone(&kernel.inner);
        let acc = &mut self.acc;
        py.detach(|| {
            acc.add_glm_predictor_contribution(
                &state,
                &scope_u,
                family,
                link,
                theta,
                &beta_v,
                &y_v,
                x_arr.view(),
                &off_v,
                &act_v,
                dx_arr.view(),
                d_offset_dv,
                dy_dv,
                &bv,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Accumulate a chunk of takers when a hotdeck-imputed variable enters only GLM `where=`.
    #[allow(clippy::too_many_arguments)]
    fn add_glm_where_only_block(
        &mut self,
        py: Python<'_>,
        cell_idx: usize,
        ready_scores: PyReadonlyArray2<'_, f64>,
        some: PyReadonlyArray1<'_, i64>,
        number: PyReadonlyArray1<'_, i64>,
        keep_2d: PyReadonlyArray2<'_, bool>,
    ) -> PyResult<()> {
        let rs_arr = ready_scores.as_array().to_owned();
        let some_u = to_usize_vec(some, "some")?;
        let number_u = to_usize_vec(number, "number")?;
        let keep_arr = keep_2d.as_array().to_owned();
        let Some(active) = self.members.as_mut() else {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "members",
                detail: "begin_members must be called first".into(),
            }));
        };
        if cell_idx >= active.cells.len() {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "cell_idx",
                detail: format!("cell index {cell_idx} out of range"),
            }));
        }
        let acc = &mut self.acc;
        let cell_info = &active.cells[cell_idx];
        let cell_moved = &mut active.moved[cell_idx];
        py.detach(|| {
            acc.add_glm_where_only_block(
                cell_info,
                rs_arr.view(),
                &some_u,
                &number_u,
                keep_arr.view(),
                cell_moved,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Accumulate a chunk of takers when a hotdeck-imputed variable changes GLM `Cat`/`Cross`/`where=`.
    #[pyo3(signature = (cell_idx, family, link, beta, taker_local, active_bu, y_bu, offset_bu, x_bup, theta=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_glm_members_block(
        &mut self,
        py: Python<'_>,
        cell_idx: usize,
        family: &str,
        link: &str,
        beta: PyReadonlyArray1<'_, f64>,
        taker_local: PyReadonlyArray1<'_, i64>,
        active_bu: PyReadonlyArray2<'_, bool>,
        y_bu: PyReadonlyArray2<'_, f64>,
        offset_bu: PyReadonlyArray2<'_, f64>,
        x_bup: PyReadonlyArray3<'_, f64>,
        theta: Option<f64>,
    ) -> PyResult<()> {
        let beta_v = to_vec_1d(beta);
        let taker_u = to_usize_vec(taker_local, "taker_local")?;
        let act_arr = active_bu.as_array().to_owned();
        let y_arr = y_bu.as_array().to_owned();
        let off_arr = offset_bu.as_array().to_owned();
        let x_arr = x_bup.as_array().to_owned();
        let Some(active) = self.members.as_mut() else {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "members",
                detail: "begin_members must be called first".into(),
            }));
        };
        if cell_idx >= active.cells.len() {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "cell_idx",
                detail: format!("cell index {cell_idx} out of range"),
            }));
        }
        let acc = &mut self.acc;
        let cell_info = &active.cells[cell_idx];
        let cell_moved = &mut active.moved[cell_idx];
        py.detach(|| {
            acc.add_glm_members_block(
                cell_info,
                family,
                link,
                theta,
                &beta_v,
                &taker_u,
                act_arr.view(),
                y_arr.view(),
                off_arr.view(),
                x_arr.view(),
                cell_moved,
            )
        })
        .map_err(|e| imputation_err(&e))
    }

    /// Combine scores, apply Taylor design variance/covariance, and return `(var, flat_cov)`.
    #[pyo3(signature = (
        data,
        weight_col,
        group,
        strata_col=None,
        psu_col=None,
        ssu_col=None,
        fpc_col=None,
        fpc_ssu_col=None,
        singleton_method=None,
        scale_singletons=false,
        est_groups=None,
        calib_kind=None,
        calib_cells=None,
        calib_aux=None,
        calib_prev_wgt=None,
        calib_pins_total=None,
        calib_new_wgt=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn finalize(
        &mut self,
        py: Python<'_>,
        data: PyDataFrame,
        weight_col: String,
        group: PyReadonlyArray1<'_, i64>,
        strata_col: Option<String>,
        psu_col: Option<String>,
        ssu_col: Option<String>,
        fpc_col: Option<String>,
        fpc_ssu_col: Option<String>,
        singleton_method: Option<String>,
        scale_singletons: bool,
        est_groups: Option<PyReadonlyArray1<'_, i64>>,
        calib_kind: Option<String>,
        calib_cells: Option<Vec<String>>,
        calib_aux: Option<Vec<String>>,
        calib_prev_wgt: Option<String>,
        calib_pins_total: Option<bool>,
        calib_new_wgt: Option<String>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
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
        let grp = to_vec_1d(group);
        let eg = est_groups.map(to_vec_1d);
        self.members = None;
        let acc = &mut self.acc;
        py.detach(|| {
            acc.finalize(
                &df,
                strata_col.as_deref(),
                psu_col.as_deref(),
                ssu_col.as_deref(),
                fpc_col.as_deref(),
                fpc_ssu_col.as_deref(),
                singleton_method.as_deref(),
                scale_singletons,
                &grp,
                eg.as_deref(),
                calib,
            )
        })
        .map_err(|e| imputation_err(&e))
    }
}

type ReimputeEstOutput = (Py<PyArray2<f64>>, Vec<bool>, Vec<bool>, Vec<bool>);

/// Fused replicate reimputation + point estimation in one parallel Rust pass.
#[pyfunction]
#[pyo3(signature = (
    kind,
    n_groups,
    group_base,
    in_domain,
    rep_weights,
    redraw,
    y_f64=None,
    y_codes=None,
    x_f64=None,
    y_kernel=None,
    y_scope=None,
    x_kernel=None,
    x_scope=None,
    g_kernel=None,
    g_scope=None,
    same_yx=false,
    same_yg=false,
    n_levels=0,
    probs=None,
    quantile_method=None,
    full_n=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn reimpute_estimate_rs(
    py: Python<'_>,
    kind: &str,
    n_groups: usize,
    group_base: PyReadonlyArray1<'_, i64>,
    in_domain: PyReadonlyArray1<'_, bool>,
    rep_weights: PyReadonlyArray2<'_, f64>,
    redraw: bool,
    y_f64: Option<PyReadonlyArray1<'_, f64>>,
    y_codes: Option<PyReadonlyArray1<'_, i64>>,
    x_f64: Option<PyReadonlyArray1<'_, f64>>,
    y_kernel: Option<&ImputerKernel>,
    y_scope: Option<PyReadonlyArray1<'_, i64>>,
    x_kernel: Option<&ImputerKernel>,
    x_scope: Option<PyReadonlyArray1<'_, i64>>,
    g_kernel: Option<&ImputerKernel>,
    g_scope: Option<PyReadonlyArray1<'_, i64>>,
    same_yx: bool,
    same_yg: bool,
    n_levels: usize,
    probs: Option<Vec<f64>>,
    quantile_method: Option<&str>,
    full_n: Option<Vec<f64>>,
) -> PyResult<ReimputeEstOutput> {
    let est_kind = match kind {
        "mean" => ReimputeEstKind::Mean,
        "total" => ReimputeEstKind::Total,
        "ratio" => ReimputeEstKind::Ratio,
        "prop" => ReimputeEstKind::Prop { n_levels },
        "factor_total" => ReimputeEstKind::FactorTotal { n_levels },
        "quantile" => {
            let p = probs.ok_or_else(|| {
                imputation_err(&ImputationError::InvalidParam {
                    name: "probs",
                    detail: "required for quantile".into(),
                })
            })?;
            let qm = quantile_method
                .map(SvyQuantileMethod::parse)
                .transpose()
                .map_err(|e| to_py_err(&e))?
                .unwrap_or(SvyQuantileMethod::Higher);
            ReimputeEstKind::Quantile {
                probs: p,
                method: qm,
            }
        }
        "cov" => {
            let fn_vec = full_n.ok_or_else(|| {
                imputation_err(&ImputationError::InvalidParam {
                    name: "full_n",
                    detail: "required for cov".into(),
                })
            })?;
            ReimputeEstKind::Cov { full_n: fn_vec }
        }
        "corr" => ReimputeEstKind::Corr,
        other => {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "kind",
                detail: format!("unknown reimpute estimate kind '{other}'"),
            }));
        }
    };

    let grp = to_vec_1d(group_base);
    let dom = to_vec_1d(in_domain);
    let rw = rep_weights.as_array().to_owned();
    let yf = y_f64.map(to_vec_1d);
    let yc = y_codes.map(to_vec_1d);
    let xf = x_f64.map(to_vec_1d);

    let y_pair = match (y_kernel, y_scope) {
        (Some(k), Some(s)) => Some((Arc::clone(&k.inner), to_usize_vec(s, "y_scope")?)),
        (None, None) => None,
        _ => {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "y_kernel",
                detail: "provide both y_kernel and y_scope".into(),
            }));
        }
    };
    let x_pair = match (x_kernel, x_scope) {
        (Some(k), Some(s)) => Some((Arc::clone(&k.inner), to_usize_vec(s, "x_scope")?)),
        (None, None) => None,
        _ => {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "x_kernel",
                detail: "provide both x_kernel and x_scope".into(),
            }));
        }
    };
    let g_pair = match (g_kernel, g_scope) {
        (Some(k), Some(s)) => Some((Arc::clone(&k.inner), to_usize_vec(s, "g_scope")?)),
        (None, None) => None,
        _ => {
            return Err(imputation_err(&ImputationError::InvalidParam {
                name: "g_kernel",
                detail: "provide both g_kernel and g_scope".into(),
            }));
        }
    };

    let out = py
        .detach(|| {
            let yr = y_pair.as_ref().map(|(st, sc)| ImputerRef {
                state: st,
                scope: sc,
            });
            let xr = x_pair.as_ref().map(|(st, sc)| ImputerRef {
                state: st,
                scope: sc,
            });
            let gr = g_pair.as_ref().map(|(st, sc)| ImputerRef {
                state: st,
                scope: sc,
            });
            reimpute_estimate(
                &est_kind,
                n_groups,
                yf.as_deref(),
                yc.as_deref(),
                xf.as_deref(),
                &grp,
                &dom,
                rw.view(),
                yr,
                xr,
                gr,
                same_yx,
                same_yg,
                redraw,
            )
        })
        .map_err(|e| imputation_err(&e))?;

    Ok((
        out.theta.into_pyarray(py).unbind(),
        out.lost_y,
        out.lost_x,
        out.lost_g,
    ))
}
