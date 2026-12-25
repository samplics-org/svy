//! Taylor variance addition for variables imputed once (Fay 1991, Shao & Steel 1999, Haziza & Rao 2006).

use ndarray::{Array2, ArrayView2};
use polars::prelude::DataFrame;
use rayon::prelude::*;

use crate::estimation::calib_sweep::CalibSweep;
use crate::estimation::error::EstimationError;
use crate::estimation::taylor::{
    build_taylor_design, taylor_covariance_apply_in, taylor_variance_apply_in,
};

use super::ImputerMethod;
use super::draw::cell_bounds;
use super::error::{IResult, ImputationError};
use super::imputer::ImputerState;

/// Linearized score specification for a block of estimates sharing `(y, x, levels, origin)`.
pub struct StatisticSpec<'a> {
    pub y_f64: Option<&'a [f64]>,
    pub y_codes: Option<&'a [i64]>,
    pub x: Option<&'a [f64]>,
    /// Shape `(k_stat, n_terms)`: `[1, y]` (no `x`), `[1, y, x, xy, y^2, x^2]` (`x`), or indicators (`levels`).
    pub coef: ArrayView2<'a, f64>,
    pub stat_group: &'a [i64],
    pub levels: usize,
    pub origin: (f64, f64),
}

impl<'a> StatisticSpec<'a> {
    #[inline]
    fn eval_one(
        &self,
        row: usize,
        est: usize,
        override_y: Option<f64>,
        override_x: Option<f64>,
    ) -> f64 {
        if self.levels > 0 {
            let code = match override_y {
                Some(v) => v as i64,
                None => self.y_codes.expect("y_codes required when levels > 0")[row],
            };
            return if code >= 0 && (code as usize) < self.levels {
                self.coef[[est, code as usize]]
            } else {
                0.0
            };
        }
        let yv =
            override_y.unwrap_or_else(|| self.y_f64.expect("y_f64 required")[row]) - self.origin.0;
        let c0 = self.coef[[est, 0]];
        let c1 = self.coef[[est, 1]];
        match self.x {
            None => c0 + yv * c1,
            Some(x_arr) => {
                let xv = override_x.unwrap_or(x_arr[row]) - self.origin.1;
                c0 + yv * c1
                    + xv * self.coef[[est, 2]]
                    + (xv * yv) * self.coef[[est, 3]]
                    + (yv * yv) * self.coef[[est, 4]]
                    + (xv * xv) * self.coef[[est, 5]]
            }
        }
    }

    /// Exact first derivative and half second derivative wrt the imputed variable at `expected`.
    #[inline]
    fn slope_and_half_curve(
        &self,
        row: usize,
        est: usize,
        expected: f64,
        role_y: bool,
        role_x: bool,
    ) -> (f64, f64) {
        let c1 = self.coef[[est, 1]];
        match self.x {
            None => {
                if role_y {
                    (c1, 0.0)
                } else {
                    (0.0, 0.0)
                }
            }
            Some(x_arr) => {
                let c2 = self.coef[[est, 2]];
                let c3 = self.coef[[est, 3]];
                let c4 = self.coef[[est, 4]];
                let c5 = self.coef[[est, 5]];
                match (role_y, role_x) {
                    (true, false) => {
                        let ey = expected - self.origin.0;
                        let xv = x_arr[row] - self.origin.1;
                        (c1 + c3 * xv + 2.0 * c4 * ey, c4)
                    }
                    (false, true) => {
                        let ex = expected - self.origin.1;
                        let yv = self.y_f64.expect("y_f64 required")[row] - self.origin.0;
                        (c2 + c3 * yv + 2.0 * c5 * ex, c5)
                    }
                    (true, true) => {
                        let ey = expected - self.origin.0;
                        let ex = expected - self.origin.1;
                        (
                            c1 + c2 + c3 * (ex + ey) + 2.0 * c4 * ey + 2.0 * c5 * ex,
                            c3 + c4 + c5,
                        )
                    }
                    (false, false) => (0.0, 0.0),
                }
            }
        }
    }
}

/// Distinct donor values and taker indices for one cell when an imputed variable defines domains.
#[derive(Debug, Clone)]
pub struct DonorCellInfo {
    pub cell: usize,
    /// Indices into `state.donors` for this cell.
    pub donor_indices: Vec<usize>,
    /// Indices into `state.takers` for this cell.
    pub taker_indices: Vec<usize>,
    /// Representative index into `state.donors` for each distinct donor value.
    pub first_donors: Vec<usize>,
    /// Global row index `scope[state.donors[d]]` for each representative donor.
    pub first_global_rows: Vec<usize>,
    /// Global row index `scope[state.takers[t]]` for each taker in this cell.
    pub taker_global_rows: Vec<usize>,
    /// Which distinct value `0..n_unique` each donor in `donor_indices` has.
    pub inverse_at: Vec<usize>,
    /// Share of cell weight carried by each distinct donor value.
    pub share: Vec<f64>,
    pub total_weight: f64,
}

/// Compute per-cell distinct donor value tables for domain-defining hotdeck variables.
pub fn donor_cells(state: &ImputerState, scope: &[usize], weight: &[f64]) -> Vec<DonorCellInfo> {
    let n_cells = state.n_cells;
    let d_ends = cell_bounds(&state.donor_cell, n_cells);
    let mut takers_by_cell: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    for (ti, &c) in state.taker_cell.iter().enumerate() {
        takers_by_cell[c].push(ti);
    }
    let mut out = Vec::new();
    for c in 0..n_cells {
        let t_idx = std::mem::take(&mut takers_by_cell[c]);
        if t_idx.is_empty() {
            continue;
        }
        let a = d_ends[c];
        let b = d_ends[c + 1];
        let donor_indices: Vec<usize> = (a..b).collect();
        let mut total_w = 0.0;
        for &d in &donor_indices {
            total_w += weight[scope[state.donors[d]]];
        }
        let total = if total_w > 0.0 { total_w } else { 1.0 };

        // `state.donors[a..b]` is already sorted by `state.order`, so distinct values are contiguous.
        let mut first_donors = Vec::new();
        let mut first_global_rows = Vec::new();
        let mut inverse_at = Vec::with_capacity(donor_indices.len());
        let mut share: Vec<f64> = Vec::new();
        let mut prev_order: Option<i64> = None;
        for &d in &donor_indices {
            let ord = state.order[state.donors[d]];
            let wd = weight[scope[state.donors[d]]];
            if prev_order != Some(ord) {
                prev_order = Some(ord);
                first_donors.push(d);
                first_global_rows.push(scope[state.donors[d]]);
                share.push(wd / total);
            } else if let Some(last) = share.last_mut() {
                *last += wd / total;
            }
            inverse_at.push(first_donors.len() - 1);
        }
        let taker_global_rows: Vec<usize> =
            t_idx.iter().map(|&ti| scope[state.takers[ti]]).collect();
        out.push(DonorCellInfo {
            cell: c,
            donor_indices,
            taker_indices: t_idx,
            first_donors,
            first_global_rows,
            taker_global_rows,
            inverse_at,
            share,
            total_weight: total,
        });
    }
    out
}

/// Nodes and per-donor basis `(n_donors, n_basis)` combining node scores into donor scores.
fn donor_nodes_basis(
    state: &ImputerState,
    scope: &[usize],
    stat: &StatisticSpec<'_>,
    role_y: bool,
    role_x: bool,
) -> (Vec<f64>, Array2<f64>) {
    let n_d = state.donors.len();
    if !role_y && !role_x {
        return (vec![0.0], Array2::ones((n_d, 1)));
    }
    if stat.levels > 0 {
        let codes = stat.y_codes.expect("y_codes required when levels > 0");
        let nodes: Vec<f64> = (0..stat.levels).map(|l| l as f64).collect();
        let mut basis = Array2::<f64>::zeros((n_d, stat.levels));
        for (i, &d_sc) in state.donors.iter().enumerate() {
            let code = codes[scope[d_sc]];
            if code >= 0 && (code as usize) < stat.levels {
                basis[[i, code as usize]] = 1.0;
            }
        }
        return (nodes, basis);
    }
    let vals_col = if role_y {
        stat.y_f64.expect("y_f64 required")
    } else {
        stat.x.expect("x required when role_x is true")
    };
    let mut sum = 0.0;
    for &d_sc in &state.donors {
        sum += vals_col[scope[d_sc]];
    }
    let middle = if n_d > 0 { sum / n_d as f64 } else { 0.0 };
    let mut max_dev = 0.0f64;
    for &d_sc in &state.donors {
        max_dev = max_dev.max((vals_col[scope[d_sc]] - middle).abs());
    }
    let unit = if max_dev > 0.0 { max_dev } else { 1.0 };
    let mut basis = Array2::<f64>::zeros((n_d, 3));
    for (i, &d_sc) in state.donors.iter().enumerate() {
        let t = (vals_col[scope[d_sc]] - middle) / unit;
        basis[[i, 0]] = 0.5 * t * (t - 1.0);
        basis[[i, 1]] = 1.0 - t * t;
        basis[[i, 2]] = 0.5 * t * (t + 1.0);
    }
    (vec![middle - unit, middle, middle + unit], basis)
}

#[inline]
pub(super) fn responding(fraction: f64, weight: f64) -> f64 {
    if weight > 0.0 {
        fraction.min(1.0 / weight)
    } else {
        fraction
    }
}

/// Weighted covariance of `cols` (`n_donors x p`) within each cell `0..n_cells`.
pub(super) fn cell_spread(
    cols: ArrayView2<'_, f64>,
    donor_cell: &[usize],
    w_d: &[f64],
    total: &[f64],
    n_cells: usize,
) -> Vec<Array2<f64>> {
    let p = cols.ncols();
    let mut means = vec![vec![0.0; p]; n_cells];
    let mut prods = vec![Array2::<f64>::zeros((p, p)); n_cells];
    for (i, &c) in donor_cell.iter().enumerate() {
        let wi = w_d[i];
        let inv_t = wi / total[c];
        for a in 0..p {
            let ca = cols[[i, a]];
            means[c][a] += inv_t * ca;
            for b in a..p {
                prods[c][[a, b]] += inv_t * ca * cols[[i, b]];
            }
        }
    }
    for c in 0..n_cells {
        for a in 0..p {
            for b in a..p {
                let v = prods[c][[a, b]] - means[c][a] * means[c][b];
                prods[c][[a, b]] = v;
                prods[c][[b, a]] = v;
            }
        }
    }
    prods
}

/// Accumulates base scores, donor score additions, and FPC `V_2`, then computes Taylor covariance.
pub struct LinearizedAccumulator {
    pub(super) n_rows: usize,
    pub(super) k: usize,
    pub(super) weight: Vec<f64>,
    pub(super) fraction: Option<Vec<f64>>,
    pub(super) scores: Vec<Vec<f64>>,
    pub(super) added: Vec<Vec<f64>>,
    pub(super) extra: Array2<f64>,
}

impl LinearizedAccumulator {
    pub fn new(
        n_rows: usize,
        k: usize,
        weight: Vec<f64>,
        fraction: Option<Vec<f64>>,
    ) -> IResult<Self> {
        if weight.len() != n_rows || fraction.as_ref().is_some_and(|f| f.len() != n_rows) {
            return Err(ImputationError::ShapeMismatch {
                detail: format!("weight/fraction length must match n_rows ({n_rows})"),
            });
        }
        Ok(Self {
            n_rows,
            k,
            weight,
            fraction,
            scores: (0..k).map(|_| vec![0.0; n_rows]).collect(),
            added: (0..k).map(|_| vec![0.0; n_rows]).collect(),
            extra: Array2::zeros((k, k)),
        })
    }

    fn validate_rows(&self, rows_out: &[usize], stat: &StatisticSpec<'_>) -> IResult<()> {
        if rows_out.len() != stat.coef.nrows() || rows_out.len() != stat.stat_group.len() {
            return Err(ImputationError::ShapeMismatch {
                detail: "rows_out, coef, and stat_group lengths must match".into(),
            });
        }
        if rows_out.iter().any(|&r| r >= self.k) {
            return Err(ImputationError::InvalidParam {
                name: "rows_out",
                detail: format!("estimate index out of range 0..{}", self.k),
            });
        }
        Ok(())
    }

    /// Populate base linearized scores `weight * terms @ coef` for `rows_out`.
    pub fn add_base_scores(
        &mut self,
        rows_out: &[usize],
        stat: &StatisticSpec<'_>,
        group: &[i64],
    ) -> IResult<()> {
        self.validate_rows(rows_out, stat)?;
        if group.len() != self.n_rows {
            return Err(ImputationError::ShapeMismatch {
                detail: format!("group length {} != n_rows {}", group.len(), self.n_rows),
            });
        }
        let max_g = stat.stat_group.iter().copied().max().unwrap_or(-1);
        if max_g < 0 {
            return Ok(());
        }
        let n_groups = (max_g + 1) as usize;
        let mut rows_by_g: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for (r, &g) in group.iter().enumerate() {
            if g >= 0 && (g as usize) < n_groups {
                rows_by_g[g as usize].push(r);
            }
        }
        for (est, &j_global) in rows_out.iter().enumerate() {
            let g = stat.stat_group[est];
            if g < 0 {
                continue;
            }
            let col = &mut self.scores[j_global];
            for &r in &rows_by_g[g as usize] {
                col[r] = self.weight[r] * stat.eval_one(r, est, None, None);
            }
        }
        Ok(())
    }

    /// Add donor score contributions and FPC `unseen` covariance when `members` is not needed.
    #[allow(clippy::too_many_arguments)]
    pub fn add_donor_contribution(
        &mut self,
        state: &ImputerState,
        scope: &[usize],
        rows_out: &[usize],
        stat: &StatisticSpec<'_>,
        group: &[i64],
        role_y: bool,
        role_x: bool,
    ) -> IResult<()> {
        self.validate_rows(rows_out, stat)?;
        let n_cells = state.n_cells;
        let n_d = state.donors.len();
        let n_t = state.takers.len();
        let donor_rows: Vec<usize> = state.donors.iter().map(|&i| scope[i]).collect();
        let taker_rows: Vec<usize> = state.takers.iter().map(|&i| scope[i]).collect();
        let w_d: Vec<f64> = donor_rows.iter().map(|&r| self.weight[r]).collect();
        let w_t: Vec<f64> = taker_rows.iter().map(|&r| self.weight[r]).collect();
        let mut total = vec![0.0; n_cells];
        for (i, &c) in state.donor_cell.iter().enumerate() {
            total[c] += w_d[i];
        }
        for t in &mut total {
            if *t <= 0.0 {
                *t = 1.0;
            }
        }

        let max_g = stat.stat_group.iter().copied().max().unwrap_or(-1);
        if max_g < 0 {
            return Ok(());
        }
        let n_groups = (max_g + 1) as usize;
        let mut takers_by_g: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for (ti, &tr) in taker_rows.iter().enumerate() {
            let g = group[tr];
            if g >= 0 && (g as usize) < n_groups {
                takers_by_g[g as usize].push(ti);
            }
        }
        let mut ests_by_g: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for (est, &g) in stat.stat_group.iter().enumerate() {
            if g >= 0 && (g as usize) < n_groups {
                ests_by_g[g as usize].push(est);
            }
        }

        let smooth = !state.method.from_donors();
        let stochastic = state.method.is_stochastic(state.add_residual);
        let is_ratio = state.method == ImputerMethod::Ratio;

        if smooth {
            let k_imp = state.k;
            // taker_z[ti, p] = sum_j x[takers[ti], j] * basis[taker_cell[ti], j, p]
            let mut taker_z = Array2::<f64>::zeros((n_t, k_imp));
            for (ti, (&t_sc, &c)) in state.takers.iter().zip(&state.taker_cell).enumerate() {
                let basis_c = state.models.basis_slice(c);
                for j in 0..k_imp {
                    let xj = state.x[[t_sc, j]];
                    let b_row = &basis_c[j * k_imp..(j + 1) * k_imp];
                    for p in 0..k_imp {
                        taker_z[[ti, p]] += xj * b_row[p];
                    }
                }
            }
            let spread_resid: Vec<f64> = if state.add_residual {
                let mut mean_r2 = vec![0.0; n_cells];
                for (i, &c) in state.donor_cell.iter().enumerate() {
                    mean_r2[c] += w_d[i] * state.residual[i] * state.residual[i] / total[c];
                }
                state
                    .donor_cell
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| state.residual[i] * state.residual[i] - mean_r2[c])
                    .collect()
            } else {
                Vec::new()
            };

            let spread_fpc = self.fraction.as_ref().map(|_| {
                let mut r_mat = Array2::<f64>::zeros((n_d, 2));
                for i in 0..n_d {
                    let r = state.residual[i];
                    r_mat[[i, 0]] = r;
                    r_mat[[i, 1]] = r * r;
                }
                let mut sp = cell_spread(r_mat.view(), &state.donor_cell, &w_d, &total, n_cells);
                if is_ratio {
                    let mut mean_x = vec![0.0; n_cells];
                    for (i, &c) in state.donor_cell.iter().enumerate() {
                        mean_x[c] += w_d[i] * state.x[[state.donors[i], 0]] / total[c];
                    }
                    for c in 0..n_cells {
                        let scale = if mean_x[c] > 0.0 {
                            1.0 / mean_x[c]
                        } else {
                            1.0
                        };
                        let v00 = sp[c][[0, 0]] * scale;
                        sp[c].fill(0.0);
                        sp[c][[0, 0]] = v00;
                    }
                }
                sp
            });

            for g in 0..n_groups {
                let t_in_g = &takers_by_g[g];
                let e_in_g = &ests_by_g[g];
                if e_in_g.is_empty() {
                    continue;
                }
                let m_e = e_in_g.len();
                let mut slopes = vec![vec![0.0; m_e]; t_in_g.len()];
                let mut curves = vec![vec![0.0; m_e]; t_in_g.len()];
                for (loc_t, &ti) in t_in_g.iter().enumerate() {
                    let t_sc = state.takers[ti];
                    let tr = taker_rows[ti];
                    let expected = state.value[t_sc] - state.noise[t_sc];
                    for (loc_e, &est) in e_in_g.iter().enumerate() {
                        let (s, c2) = stat.slope_and_half_curve(tr, est, expected, role_y, role_x);
                        slopes[loc_t][loc_e] = s;
                        curves[loc_t][loc_e] = c2;
                    }
                }

                for (loc_e, &est) in e_in_g.iter().enumerate() {
                    let j_global = rows_out[est];
                    let mut slope_c = Array2::<f64>::zeros((n_cells, k_imp));
                    let mut curve_c = vec![0.0; n_cells];
                    for (loc_t, &ti) in t_in_g.iter().enumerate() {
                        let c = state.taker_cell[ti];
                        let wt = w_t[ti];
                        let ws = wt * slopes[loc_t][loc_e];
                        for p in 0..k_imp {
                            slope_c[[c, p]] += ws * taker_z[[ti, p]];
                        }
                        if state.add_residual {
                            curve_c[c] += wt * curves[loc_t][loc_e];
                        }
                    }
                    if state.add_residual {
                        for c in 0..n_cells {
                            curve_c[c] /= total[c];
                        }
                    }
                    let added_col = &mut self.added[j_global];
                    for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                        let mut dot = 0.0;
                        if is_ratio {
                            dot = slope_c[[c, 0]];
                        } else {
                            for p in 0..k_imp {
                                dot += state.z[[di, p]] * slope_c[[c, p]];
                            }
                        }
                        let mut val = state.residual[di] * dot;
                        if state.add_residual {
                            val += spread_resid[di] * curve_c[c];
                        }
                        added_col[dr] += w_d[di] * val;
                    }
                }

                if let (Some(frac), Some(sp)) = (&self.fraction, &spread_fpc) {
                    for (loc_t, &ti) in t_in_g.iter().enumerate() {
                        let tr = taker_rows[ti];
                        let c = state.taker_cell[ti];
                        let f_eff = responding(frac[tr], self.weight[tr])
                            + if stochastic { frac[tr] } else { 0.0 };
                        let mut sz = w_t[ti] * w_t[ti] * f_eff;
                        if is_ratio {
                            sz *= state.x[[state.takers[ti], 0]];
                        }
                        if sz == 0.0 {
                            continue;
                        }
                        let s00 = sp[c][[0, 0]];
                        let s01 = sp[c][[0, 1]];
                        let s11 = sp[c][[1, 1]];
                        for a in 0..m_e {
                            let ga = rows_out[e_in_g[a]];
                            let sa = slopes[loc_t][a];
                            let ca = curves[loc_t][a];
                            let q0 = s00 * sa + s01 * ca;
                            let q1 = s01 * sa + s11 * ca;
                            for b in a..m_e {
                                let gb = rows_out[e_in_g[b]];
                                let add = sz * (q0 * slopes[loc_t][b] + q1 * curves[loc_t][b]);
                                self.extra[[ga, gb]] += add;
                                if ga != gb {
                                    self.extra[[gb, ga]] += add;
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        // Donor-based (hotdeck) path without `members`.
        let (nodes, basis) = donor_nodes_basis(state, scope, stat, role_y, role_x);
        let n_b = nodes.len();
        let spread_fpc = self
            .fraction
            .as_ref()
            .map(|_| cell_spread(basis.view(), &state.donor_cell, &w_d, &total, n_cells));

        for g in 0..n_groups {
            let t_in_g = &takers_by_g[g];
            let e_in_g = &ests_by_g[g];
            if e_in_g.is_empty() {
                continue;
            }
            let m_e = e_in_g.len();
            // parts[loc_t * n_b * m_e + b * m_e + loc_e]
            let mut parts = vec![0.0; t_in_g.len() * n_b * m_e];
            for (loc_t, &ti) in t_in_g.iter().enumerate() {
                let tr = taker_rows[ti];
                let base_t = loc_t * n_b * m_e;
                for (bi, &node) in nodes.iter().enumerate() {
                    let oy = role_y.then_some(node);
                    let ox = role_x.then_some(node);
                    let base_b = base_t + bi * m_e;
                    for (loc_e, &est) in e_in_g.iter().enumerate() {
                        parts[base_b + loc_e] = stat.eval_one(tr, est, oy, ox);
                    }
                }
            }

            let mut moved = vec![0.0; n_d];
            let mut mean_moved = vec![0.0; n_cells];
            for (loc_e, &est) in e_in_g.iter().enumerate() {
                let j_global = rows_out[est];
                let mut sums = Array2::<f64>::zeros((n_cells, n_b));
                for (loc_t, &ti) in t_in_g.iter().enumerate() {
                    let c = state.taker_cell[ti];
                    let wt = w_t[ti];
                    let base_t = loc_t * n_b * m_e;
                    for bi in 0..n_b {
                        sums[[c, bi]] += wt * parts[base_t + bi * m_e + loc_e];
                    }
                }
                mean_moved.fill(0.0);
                for (di, &c) in state.donor_cell.iter().enumerate() {
                    let mut mv = 0.0;
                    for bi in 0..n_b {
                        mv += basis[[di, bi]] * sums[[c, bi]];
                    }
                    moved[di] = mv;
                    mean_moved[c] += w_d[di] * mv;
                }
                for c in 0..n_cells {
                    mean_moved[c] /= total[c];
                }
                let added_col = &mut self.added[j_global];
                for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                    added_col[dr] += (w_d[di] / total[c]) * (moved[di] - mean_moved[c]);
                }
            }

            if let (Some(frac), Some(sp)) = (&self.fraction, &spread_fpc) {
                let mut tmp = vec![0.0; n_b];
                for (loc_t, &ti) in t_in_g.iter().enumerate() {
                    let tr = taker_rows[ti];
                    let c = state.taker_cell[ti];
                    let f_eff = responding(frac[tr], self.weight[tr])
                        + if stochastic { frac[tr] } else { 0.0 };
                    let sz = w_t[ti] * w_t[ti] * f_eff;
                    if sz == 0.0 {
                        continue;
                    }
                    let base_t = loc_t * n_b * m_e;
                    let sp_c = &sp[c];
                    for a in 0..m_e {
                        let ga = rows_out[e_in_g[a]];
                        for bi in 0..n_b {
                            let mut s = 0.0;
                            for bj in 0..n_b {
                                s += sp_c[[bi, bj]] * parts[base_t + bj * m_e + a];
                            }
                            tmp[bi] = s;
                        }
                        for b in a..m_e {
                            let gb = rows_out[e_in_g[b]];
                            let mut dot = 0.0;
                            for bi in 0..n_b {
                                dot += tmp[bi] * parts[base_t + bi * m_e + b];
                            }
                            let add = sz * dot;
                            self.extra[[ga, gb]] += add;
                            if ga != gb {
                                self.extra[[gb, ga]] += add;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Accumulate one block of takers for a domain-defining hotdeck cell (`members` path).
    #[allow(clippy::too_many_arguments)]
    pub fn add_donor_members_block(
        &mut self,
        state: &ImputerState,
        scope: &[usize],
        cell_info: &DonorCellInfo,
        rows_out: &[usize],
        stat: &StatisticSpec<'_>,
        role_y: bool,
        role_x: bool,
        some: &[usize],
        number: &[usize],
        groups_2d: ArrayView2<'_, i64>,
        cell_moved: &mut Array2<f64>,
    ) -> IResult<()> {
        self.validate_rows(rows_out, stat)?;
        let n_kinds = groups_2d.nrows();
        let n_unique = cell_info.first_donors.len();
        let k_stat = rows_out.len();
        if groups_2d.ncols() != n_unique || cell_moved.dim() != (n_unique, k_stat) {
            return Err(ImputationError::ShapeMismatch {
                detail: "groups_2d / cell_moved shape mismatch with cell unique donors".into(),
            });
        }
        if some.len() != number.len() {
            return Err(ImputationError::ShapeMismatch {
                detail: "some and number must have the same length".into(),
            });
        }
        let (nodes, basis) = donor_nodes_basis(state, scope, stat, role_y, role_x);
        let n_b = nodes.len();

        // Evaluate parts for the takers in `some`: shape (some.len(), n_b, k_stat).
        let mut parts = vec![0.0; some.len() * n_b * k_stat];
        let mut sums = vec![0.0; n_kinds * n_b * k_stat];
        for (loc, (&s_idx, &u)) in some.iter().zip(number).enumerate() {
            let tr = cell_info.taker_global_rows[s_idx];
            let wt = self.weight[tr];
            let p_base = loc * n_b * k_stat;
            let s_base = u * n_b * k_stat;
            for (bi, &node) in nodes.iter().enumerate() {
                let oy = role_y.then_some(node);
                let ox = role_x.then_some(node);
                let pb = p_base + bi * k_stat;
                let sb = s_base + bi * k_stat;
                for est in 0..k_stat {
                    let val = stat.eval_one(tr, est, oy, ox);
                    parts[pb + est] = val;
                    sums[sb + est] += wt * val;
                }
            }
        }

        // Group estimates by `stat.stat_group` so each `(u, v)` visits only matching estimates.
        let max_g = stat.stat_group.iter().copied().max().unwrap_or(-1);
        let n_groups = if max_g >= 0 { (max_g + 1) as usize } else { 0 };
        let mut ests_by_g: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for (est, &g) in stat.stat_group.iter().enumerate() {
            if g >= 0 && (g as usize) < n_groups {
                ests_by_g[g as usize].push(est);
            }
        }

        // Accumulate `cell_moved[v, est] += sum_{u: groups[u, v] == g_est} sum_b basis[first[v], b] * sums[u, b, est]`.
        for u in 0..n_kinds {
            let s_base = u * n_b * k_stat;
            for v in 0..n_unique {
                let g_uv = groups_2d[[u, v]];
                if g_uv < 0 || (g_uv as usize) >= n_groups {
                    continue;
                }
                let d_idx = cell_info.first_donors[v];
                for &est in &ests_by_g[g_uv as usize] {
                    let mut acc = 0.0;
                    for bi in 0..n_b {
                        acc += basis[[d_idx, bi]] * sums[s_base + bi * k_stat + est];
                    }
                    cell_moved[[v, est]] += acc;
                }
            }
        }

        // FPC `unseen` for this block of takers, zero 3D tensor allocation.
        if let Some(frac) = &self.fraction {
            let stochastic = state.method.is_stochastic(state.add_residual);
            let mut mean = vec![0.0; k_stat];
            let mut score_v = vec![0.0; k_stat];
            for (loc, (&s_idx, &u)) in some.iter().zip(number).enumerate() {
                let tr = cell_info.taker_global_rows[s_idx];
                let wt = self.weight[tr];
                let f_eff = responding(frac[tr], wt) + if stochastic { frac[tr] } else { 0.0 };
                let sz = wt * wt * f_eff;
                if sz == 0.0 {
                    continue;
                }
                let p_base = loc * n_b * k_stat;
                mean.fill(0.0);
                for v in 0..n_unique {
                    let g_uv = groups_2d[[u, v]];
                    if g_uv < 0 || (g_uv as usize) >= n_groups {
                        continue;
                    }
                    let ests = &ests_by_g[g_uv as usize];
                    if ests.is_empty() {
                        continue;
                    }
                    let d_idx = cell_info.first_donors[v];
                    let sh = cell_info.share[v];
                    let sz_sh = sz * sh;
                    for &est in ests {
                        let mut val = 0.0;
                        for bi in 0..n_b {
                            val += basis[[d_idx, bi]] * parts[p_base + bi * k_stat + est];
                        }
                        score_v[est] = val;
                        mean[est] += sh * val;
                    }
                    for (ia, &ea) in ests.iter().enumerate() {
                        let ga = rows_out[ea];
                        let va = sz_sh * score_v[ea];
                        for &eb in &ests[ia..] {
                            let gb = rows_out[eb];
                            let add = va * score_v[eb];
                            self.extra[[ga, gb]] += add;
                            if ga != gb {
                                self.extra[[gb, ga]] += add;
                            }
                        }
                    }
                }
                for a in 0..k_stat {
                    let ma = mean[a];
                    if ma == 0.0 {
                        continue;
                    }
                    let ga = rows_out[a];
                    let sma = sz * ma;
                    for b in a..k_stat {
                        let mb = mean[b];
                        if mb == 0.0 {
                            continue;
                        }
                        let gb = rows_out[b];
                        let sub = sma * mb;
                        self.extra[[ga, gb]] -= sub;
                        if ga != gb {
                            self.extra[[gb, ga]] -= sub;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Finalize one cell's accumulated `cell_moved` into `self.added`.
    pub fn finish_donor_members_cell(
        &mut self,
        state: &ImputerState,
        scope: &[usize],
        cell_info: &DonorCellInfo,
        rows_out: &[usize],
        cell_moved: ArrayView2<'_, f64>,
    ) -> IResult<()> {
        let n_unique = cell_info.first_donors.len();
        let k_stat = rows_out.len();
        if cell_moved.dim() != (n_unique, k_stat) {
            return Err(ImputationError::ShapeMismatch {
                detail: "cell_moved shape mismatch".into(),
            });
        }
        let inv_total = 1.0 / cell_info.total_weight;
        for (est, &j_global) in rows_out.iter().enumerate() {
            let mut mean_j = 0.0;
            for v in 0..n_unique {
                mean_j += cell_info.share[v] * cell_moved[[v, est]];
            }
            let added_col = &mut self.added[j_global];
            for (&d_idx, &v) in cell_info.donor_indices.iter().zip(&cell_info.inverse_at) {
                let dr = scope[state.donors[d_idx]];
                added_col[dr] += (self.weight[dr] * inv_total) * (cell_moved[[v, est]] - mean_j);
            }
        }
        Ok(())
    }

    /// Add respondent FPC term, combine `scores + added`, and run Taylor design covariance in Rust.
    #[allow(clippy::too_many_arguments)]
    pub fn finalize(
        &mut self,
        df: &DataFrame,
        strata_col: Option<&str>,
        psu_col: Option<&str>,
        ssu_col: Option<&str>,
        fpc_col: Option<&str>,
        fpc_ssu_col: Option<&str>,
        singleton_method: Option<&str>,
        scale_singletons: bool,
        group: &[i64],
        est_groups: Option<&[i64]>,
        calib: Option<CalibSweep>,
    ) -> IResult<(Vec<f64>, Vec<f64>)> {
        if group.len() != self.n_rows {
            return Err(ImputationError::ShapeMismatch {
                detail: format!("group length {} != n_rows {}", group.len(), self.n_rows),
            });
        }
        if let Some(eg) = est_groups
            && eg.len() != self.k
        {
            return Err(ImputationError::ShapeMismatch {
                detail: format!("est_groups length {} != k {}", eg.len(), self.k),
            });
        }

        // Respondent second-phase FPC term: extra += (seen * added)^T @ added.
        if let Some(frac) = &self.fraction {
            let seen: Vec<f64> = frac
                .iter()
                .zip(&self.weight)
                .map(|(&f, &w)| responding(f, w))
                .collect();
            for a in 0..self.k {
                for b in a..self.k {
                    let mut dot = 0.0;
                    let aa = &self.added[a];
                    let ab = &self.added[b];
                    for r in 0..self.n_rows {
                        dot += seen[r] * aa[r] * ab[r];
                    }
                    self.extra[[a, b]] += dot;
                    if a != b {
                        self.extra[[b, a]] += dot;
                    }
                }
            }
        }

        let strata = strata_col
            .map(|c| df.column(c).map_err(EstimationError::from))
            .transpose()?;
        let psu = psu_col
            .map(|c| df.column(c).map_err(EstimationError::from))
            .transpose()?;
        let ssu = ssu_col
            .map(|c| df.column(c).map_err(EstimationError::from))
            .transpose()?;
        let fpc = fpc_col
            .map(|c| {
                df.column(c)
                    .and_then(|s| s.f64())
                    .map_err(EstimationError::from)
            })
            .transpose()?;
        let fpc_ssu = fpc_ssu_col
            .map(|c| {
                df.column(c)
                    .and_then(|s| s.f64())
                    .map_err(EstimationError::from)
            })
            .transpose()?;

        let design = build_taylor_design(strata, psu, ssu, fpc, fpc_ssu, singleton_method)?
            .with_calib(calib.clone());

        let scale_design = if scale_singletons {
            let scale_rule = match singleton_method {
                Some(m) if m.contains(':') => "scale:domains",
                _ => "scale",
            };
            Some(
                build_taylor_design(strata, psu, ssu, fpc, fpc_ssu, Some(scale_rule))?
                    .with_calib(calib),
            )
        } else {
            None
        };

        // Build per-estimate reached masks only when singleton rules need them.
        let need_masks = design.needs_domain_rows()
            || scale_design.as_ref().is_some_and(|d| d.needs_domain_rows());
        let (masks, mask_of_est, shared_mask): (Vec<Vec<bool>>, Vec<usize>, bool) = if need_masks {
            match est_groups {
                None => {
                    let mut mask = vec![false; self.n_rows];
                    for (r, slot) in mask.iter_mut().enumerate() {
                        *slot = group[r] >= 0 || (0..self.k).any(|j| self.added[j][r] != 0.0);
                    }
                    (vec![mask], vec![0; self.k], true)
                }
                Some(eg) => {
                    let mut uniq: Vec<i64> = Vec::new();
                    for &g in eg {
                        if !uniq.contains(&g) {
                            uniq.push(g);
                        }
                    }
                    let mut masks = Vec::with_capacity(uniq.len());
                    let mut mask_of = vec![0usize; self.k];
                    for (mi, &g) in uniq.iter().enumerate() {
                        let which: Vec<usize> = (0..self.k).filter(|&j| eg[j] == g).collect();
                        for &j in &which {
                            mask_of[j] = mi;
                        }
                        let mut mask = vec![false; self.n_rows];
                        for (r, slot) in mask.iter_mut().enumerate() {
                            *slot = group[r] == g || which.iter().any(|&j| self.added[j][r] != 0.0);
                        }
                        masks.push(mask);
                    }
                    let shared = masks.len() <= 1;
                    (masks, mask_of, shared)
                }
            }
        } else {
            (Vec::new(), Vec::new(), true)
        };

        // Sum `scores += added` in-place.
        for j in 0..self.k {
            let sc = &mut self.scores[j];
            let ad = &self.added[j];
            for r in 0..self.n_rows {
                sc[r] += ad[r];
            }
        }

        let mut var: Vec<f64> = (0..self.k)
            .into_par_iter()
            .map(|j| {
                let active = design
                    .needs_domain_rows()
                    .then(|| masks[mask_of_est[j]].as_slice());
                taylor_variance_apply_in(&self.scores[j], &design, active)
            })
            .collect();
        let cov_active = (design.needs_domain_rows() && shared_mask)
            .then(|| masks.first().map(|m| m.as_slice()))
            .flatten();
        let mut cov = taylor_covariance_apply_in(&self.scores, &design, cov_active);

        if let Some(sd) = &scale_design {
            let scaled: Vec<f64> = (0..self.k)
                .into_par_iter()
                .map(|j| {
                    let active = sd
                        .needs_domain_rows()
                        .then(|| masks[mask_of_est[j]].as_slice());
                    taylor_variance_apply_in(&self.scores[j], sd, active)
                })
                .collect();
            let root: Vec<f64> = var
                .iter()
                .zip(&scaled)
                .map(|(&v, &s)| {
                    if v == 0.0 && s == 0.0 {
                        1.0
                    } else {
                        (s / v).sqrt()
                    }
                })
                .collect();
            for a in 0..self.k {
                for b in 0..self.k {
                    cov[a][b] *= root[a] * root[b];
                }
            }
            var = scaled;
        }

        let mut flat_cov = Vec::with_capacity(self.k * self.k);
        for (a, row) in cov.iter().enumerate() {
            var[a] += self.extra[[a, a]];
            for (b, &c_ab) in row.iter().enumerate() {
                flat_cov.push(c_ab + self.extra[[a, b]]);
            }
        }
        Ok((var, flat_cov))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn mean_imputation_donor_scores_sum_to_zero_and_scale_with_taker_weight() {
        // 2 donors (y=10, w=1; y=30, w=3 -> mean=25) and 1 taker (w=2).
        // Total score for mean: y_bar = 25, sum_w = 6 -> coef = [-25/6, 1/6].
        // Donor score addition for cell mean: w_d * (y_d - 25) * (sum_t w_t / 6) / sum_d w_d.
        // For donor 0: 1 * (-15) * (2/6) / 4 = -5/4 = -1.25.
        // For donor 1: 3 * (+5) * (2/6) / 4 = +5/4 = +1.25.
        let x = array![[1.0], [1.0], [1.0]];
        let y_obs = vec![10.0, 30.0, 0.0];
        let w = vec![1.0, 3.0, 2.0];
        let st = ImputerState::fit(
            ImputerMethod::Mean,
            false,
            0,
            true,
            x,
            y_obs,
            vec![1, 2, 0],
            &[0, 0, 0],
            1,
            vec![false, false, true],
            &w,
            vec![0.0; 3],
        )
        .unwrap();
        let y_comp = [10.0, 30.0, 25.0];
        let coef = array![[-25.0 / 6.0, 1.0 / 6.0]];
        let stat = StatisticSpec {
            y_f64: Some(&y_comp),
            y_codes: None,
            x: None,
            coef: coef.view(),
            stat_group: &[0],
            levels: 0,
            origin: (0.0, 0.0),
        };
        let mut acc = LinearizedAccumulator::new(3, 1, w, None).unwrap();
        acc.add_base_scores(&[0], &stat, &[0, 0, 0]).unwrap();
        acc.add_donor_contribution(&st, &[0, 1, 2], &[0], &stat, &[0, 0, 0], true, false)
            .unwrap();
        assert_relative_eq!(acc.added[0][0], -1.25, max_relative = 1e-12);
        assert_relative_eq!(acc.added[0][1], 1.25, max_relative = 1e-12);
        assert_relative_eq!(acc.added[0][2], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn hotdeck_donor_scores_match_cell_mean_linearization_for_linear_statistic() {
        // For a linear statistic, hotdeck's expected value is the cell mean, so donor scores match.
        let x = array![[1.0], [1.0], [1.0]];
        let y_obs = vec![10.0, 30.0, 0.0];
        let w = vec![1.0, 3.0, 2.0];
        let st = ImputerState::fit(
            ImputerMethod::Hotdeck,
            false,
            0,
            true,
            x,
            y_obs,
            vec![1, 2, 0],
            &[0, 0, 0],
            1,
            vec![false, false, true],
            &w,
            vec![0.0, 0.0, 0.1],
        )
        .unwrap();
        let y_comp = [10.0, 30.0, 10.0];
        let coef = array![[0.0, 1.0]]; // total of y
        let stat = StatisticSpec {
            y_f64: Some(&y_comp),
            y_codes: None,
            x: None,
            coef: coef.view(),
            stat_group: &[0],
            levels: 0,
            origin: (0.0, 0.0),
        };
        let mut acc = LinearizedAccumulator::new(3, 1, w, None).unwrap();
        acc.add_donor_contribution(&st, &[0, 1, 2], &[0], &stat, &[0, 0, 0], true, false)
            .unwrap();
        // Donor 0: (1/4) * 2 * (10 - 25) = -7.5; Donor 1: (3/4) * 2 * (30 - 25) = +7.5.
        assert_relative_eq!(acc.added[0][0], -7.5, max_relative = 1e-12);
        assert_relative_eq!(acc.added[0][1], 7.5, max_relative = 1e-12);
    }
}
