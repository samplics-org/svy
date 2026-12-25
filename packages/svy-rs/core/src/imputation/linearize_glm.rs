//! Taylor variance addition for GLMs with variables imputed once.

use ndarray::{Array2, ArrayView2, ArrayView3};
use rayon::prelude::*;

use crate::regression::glm::{Family, Link};

use super::ImputerMethod;
use super::draw::cell_bounds;
use super::error::{IResult, ImputationError};
use super::imputer::ImputerState;
use super::linearize::{
    DonorCellInfo, LinearizedAccumulator, cell_spread, donor_cells, responding,
};

fn parse_glm_family_link(family: &str, link: &str, theta: Option<f64>) -> IResult<(Family, Link)> {
    let fam = Family::from_str(family, theta).map_err(|e| ImputationError::InvalidParam {
        name: "family",
        detail: e.to_string(),
    })?;
    let lnk = Link::from_str(link).map_err(|e| ImputationError::InvalidParam {
        name: "link",
        detail: e.to_string(),
    })?;
    Ok((fam, lnk))
}

#[inline]
fn variance_deriv(family: Family, mu: f64) -> f64 {
    match family {
        Family::Gaussian => 0.0,
        Family::Binomial => 1.0 - 2.0 * mu,
        Family::Poisson => 1.0,
        Family::Gamma => 2.0 * mu,
        Family::InverseGaussian => 3.0 * mu * mu,
        Family::NegativeBinomial(theta) => 1.0 + 2.0 * mu / theta,
    }
}

#[inline]
fn glm_score_scalar(family: Family, link: Link, y: f64, eta: f64) -> f64 {
    let mu = link.inverse(eta);
    let d = link.mu_eta(mu, eta);
    let v = family.variance(mu).max(1e-12);
    (y - mu) * d / v
}

#[inline]
fn glm_score_and_deriv_scalar(
    family: Family,
    link: Link,
    y: f64,
    eta: f64,
    dy_dv: f64,
    deta_dv: f64,
) -> (f64, f64) {
    let mu = link.inverse(eta);
    let d = link.mu_eta(mu, eta);
    let raw_v = family.variance(mu);
    let v = raw_v.max(1e-12);
    let resid = y - mu;
    let r = resid * d / v;
    let d2 = link.mu_eta2(mu, eta);
    let dv_dv = if raw_v > 1e-12 {
        variance_deriv(family, mu) * d * deta_dv
    } else {
        0.0
    };
    let dr_dv = (dy_dv - d * deta_dv) * d / v + resid * (d2 * deta_dv * v - d * dv_dv) / (v * v);
    (r, dr_dv)
}

struct CellWeights {
    donor_rows: Vec<usize>,
    taker_rows: Vec<usize>,
    w_d: Vec<f64>,
    w_t: Vec<f64>,
    total: Vec<f64>,
}

fn cell_weights_and_totals(state: &ImputerState, scope: &[usize], weight: &[f64]) -> CellWeights {
    let donor_rows: Vec<usize> = state.donors.iter().map(|&i| scope[i]).collect();
    let taker_rows: Vec<usize> = state.takers.iter().map(|&i| scope[i]).collect();
    let w_d: Vec<f64> = donor_rows.iter().map(|&r| weight[r]).collect();
    let w_t: Vec<f64> = taker_rows.iter().map(|&r| weight[r]).collect();
    let mut total = vec![0.0; state.n_cells];
    for (i, &c) in state.donor_cell.iter().enumerate() {
        total[c] += w_d[i];
    }
    for t in &mut total {
        if *t <= 0.0 {
            *t = 1.0;
        }
    }
    CellWeights {
        donor_rows,
        taker_rows,
        w_d,
        w_t,
        total,
    }
}

fn compute_taker_z(state: &ImputerState) -> Array2<f64> {
    let n_t = state.takers.len();
    let k_imp = state.k;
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
    taker_z
}

fn residual_cell_spread(
    state: &ImputerState,
    w_d: &[f64],
    total: &[f64],
    is_ratio: bool,
) -> Vec<Array2<f64>> {
    let n_d = state.donors.len();
    let n_cells = state.n_cells;
    let mut r_mat = Array2::<f64>::zeros((n_d, 2));
    for i in 0..n_d {
        let r = state.residual[i];
        r_mat[[i, 0]] = r;
        r_mat[[i, 1]] = r * r;
    }
    let mut sp = cell_spread(r_mat.view(), &state.donor_cell, w_d, total, n_cells);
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
}

impl LinearizedAccumulator {
    fn validate_glm_inputs(
        &self,
        beta: &[f64],
        y: &[f64],
        x: ArrayView2<'_, f64>,
        offset: &[f64],
        active: &[bool],
    ) -> IResult<()> {
        if beta.len() != self.k || x.dim() != (self.n_rows, self.k) {
            return Err(ImputationError::ShapeMismatch {
                detail: format!(
                    "expected beta len {} and x shape ({}, {}), got {} and {:?}",
                    self.k,
                    self.n_rows,
                    self.k,
                    beta.len(),
                    x.dim()
                ),
            });
        }
        if y.len() != self.n_rows || offset.len() != self.n_rows || active.len() != self.n_rows {
            return Err(ImputationError::ShapeMismatch {
                detail: format!(
                    "y, offset, and active lengths must match n_rows ({})",
                    self.n_rows
                ),
            });
        }
        Ok(())
    }

    /// Compute unweighted GLM score matrix `(n_rows, k)`: `(y_i - mu_i) * d_i / v_i * x_i` on active rows.
    #[allow(clippy::too_many_arguments)]
    pub fn glm_unit_scores(
        &self,
        family: &str,
        link: &str,
        theta: Option<f64>,
        beta: &[f64],
        y: &[f64],
        x: ArrayView2<'_, f64>,
        offset: &[f64],
        active: &[bool],
    ) -> IResult<Array2<f64>> {
        let (fam, lnk) = parse_glm_family_link(family, link, theta)?;
        self.validate_glm_inputs(beta, y, x, offset, active)?;
        let mut out = Array2::<f64>::zeros((self.n_rows, self.k));
        for i in 0..self.n_rows {
            if !active[i] {
                continue;
            }
            let mut eta = offset[i];
            for j in 0..self.k {
                eta += x[[i, j]] * beta[j];
            }
            let r = glm_score_scalar(fam, lnk, y[i], eta);
            for j in 0..self.k {
                out[[i, j]] = r * x[[i, j]];
            }
        }
        Ok(out)
    }

    /// Populate base GLM estimating-equation scores `w_i * (y_i - mu_i) * d_i / v_i * x_i`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_glm_base_scores(
        &mut self,
        family: &str,
        link: &str,
        theta: Option<f64>,
        beta: &[f64],
        y: &[f64],
        x: ArrayView2<'_, f64>,
        offset: &[f64],
        active: &[bool],
    ) -> IResult<()> {
        let (fam, lnk) = parse_glm_family_link(family, link, theta)?;
        self.validate_glm_inputs(beta, y, x, offset, active)?;
        for i in 0..self.n_rows {
            let wi = self.weight[i];
            if !active[i] || wi <= 0.0 {
                continue;
            }
            let mut eta = offset[i];
            for j in 0..self.k {
                eta += x[[i, j]] * beta[j];
            }
            let sc = wi * glm_score_scalar(fam, lnk, y[i], eta);
            for j in 0..self.k {
                self.scores[j][i] += sc * x[[i, j]];
            }
        }
        Ok(())
    }

    /// Exact O(N * p) donor contribution and FPC `V_2` when `y` is the only GLM role of the imputed column.
    #[allow(clippy::too_many_arguments)]
    pub fn add_glm_outcome_contribution(
        &mut self,
        state: &ImputerState,
        scope: &[usize],
        family: &str,
        link: &str,
        theta: Option<f64>,
        beta: &[f64],
        y: &[f64],
        x: ArrayView2<'_, f64>,
        offset: &[f64],
        active: &[bool],
    ) -> IResult<()> {
        let (fam, lnk) = parse_glm_family_link(family, link, theta)?;
        self.validate_glm_inputs(beta, y, x, offset, active)?;
        let n_cells = state.n_cells;
        let n_t = state.takers.len();
        let CellWeights {
            donor_rows,
            taker_rows,
            w_d,
            w_t,
            total,
        } = cell_weights_and_totals(state, scope, &self.weight);

        // Score slope wrt y: a[ti, j] = (d_t / v_t) * x[tr, j].
        let mut a_mat = Array2::<f64>::zeros((n_t, self.k));
        let mut taker_active = vec![false; n_t];
        for (ti, &tr) in taker_rows.iter().enumerate() {
            if !active[tr] || w_t[ti] <= 0.0 {
                continue;
            }
            taker_active[ti] = true;
            let mut eta = offset[tr];
            for j in 0..self.k {
                eta += x[[tr, j]] * beta[j];
            }
            let mu = lnk.inverse(eta);
            let factor = lnk.mu_eta(mu, eta) / fam.variance(mu).max(1e-12);
            for j in 0..self.k {
                a_mat[[ti, j]] = factor * x[[tr, j]];
            }
        }

        let smooth = !state.method.from_donors();
        let stochastic = state.method.is_stochastic(state.add_residual);
        let is_ratio = state.method == ImputerMethod::Ratio;

        if smooth {
            let k_imp = state.k;
            let taker_z = compute_taker_z(state);
            let mut slope_c = vec![Array2::<f64>::zeros((n_cells, k_imp)); self.k];
            for ti in 0..n_t {
                if !taker_active[ti] {
                    continue;
                }
                let c = state.taker_cell[ti];
                let wt = w_t[ti];
                for j in 0..self.k {
                    let ws = wt * a_mat[[ti, j]];
                    for p in 0..k_imp {
                        slope_c[j][[c, p]] += ws * taker_z[[ti, p]];
                    }
                }
            }
            for (j, sc_j) in slope_c.iter().enumerate() {
                let added_col = &mut self.added[j];
                for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                    let dot = if is_ratio {
                        sc_j[[c, 0]]
                    } else {
                        let mut s = 0.0;
                        for p in 0..k_imp {
                            s += state.z[[di, p]] * sc_j[[c, p]];
                        }
                        s
                    };
                    added_col[dr] += w_d[di] * state.residual[di] * dot;
                }
            }
            if let Some(frac) = &self.fraction {
                let sp = residual_cell_spread(state, &w_d, &total, is_ratio);
                for ti in 0..n_t {
                    if !taker_active[ti] {
                        continue;
                    }
                    let tr = taker_rows[ti];
                    let c = state.taker_cell[ti];
                    let f_eff =
                        responding(frac[tr], w_t[ti]) + if stochastic { frac[tr] } else { 0.0 };
                    let mut sz = w_t[ti] * w_t[ti] * f_eff * sp[c][[0, 0]];
                    if is_ratio {
                        sz *= state.x[[state.takers[ti], 0]];
                    }
                    if sz == 0.0 {
                        continue;
                    }
                    for a in 0..self.k {
                        let sa = sz * a_mat[[ti, a]];
                        for b in a..self.k {
                            let add = sa * a_mat[[ti, b]];
                            self.extra[[a, b]] += add;
                            if a != b {
                                self.extra[[b, a]] += add;
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        // Hotdeck: exact O(N * p) since score is strictly linear in y.
        let mut y_bar = vec![0.0; n_cells];
        for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
            y_bar[c] += (w_d[di] / total[c]) * y[dr];
        }
        let mut sum_a = Array2::<f64>::zeros((n_cells, self.k));
        for ti in 0..n_t {
            if !taker_active[ti] {
                continue;
            }
            let c = state.taker_cell[ti];
            let wt = w_t[ti];
            for j in 0..self.k {
                sum_a[[c, j]] += wt * a_mat[[ti, j]];
            }
        }
        for j in 0..self.k {
            let added_col = &mut self.added[j];
            for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                added_col[dr] += (w_d[di] / total[c]) * (y[dr] - y_bar[c]) * sum_a[[c, j]];
            }
        }
        if let Some(frac) = &self.fraction {
            let mut var_y = vec![0.0; n_cells];
            for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                let diff = y[dr] - y_bar[c];
                var_y[c] += (w_d[di] / total[c]) * diff * diff;
            }
            for ti in 0..n_t {
                if !taker_active[ti] {
                    continue;
                }
                let tr = taker_rows[ti];
                let c = state.taker_cell[ti];
                let f_eff = responding(frac[tr], w_t[ti]) + frac[tr];
                let sz = w_t[ti] * w_t[ti] * f_eff * var_y[c];
                if sz == 0.0 {
                    continue;
                }
                for a in 0..self.k {
                    let sa = sz * a_mat[[ti, a]];
                    for b in a..self.k {
                        let add = sa * a_mat[[ti, b]];
                        self.extra[[a, b]] += add;
                        if a != b {
                            self.extra[[b, a]] += add;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Donor contribution and FPC `V_2` for an imputed continuous predictor, `Cross`, or `offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_glm_predictor_contribution(
        &mut self,
        state: &ImputerState,
        scope: &[usize],
        family: &str,
        link: &str,
        theta: Option<f64>,
        beta: &[f64],
        y: &[f64],
        x: ArrayView2<'_, f64>,
        offset: &[f64],
        active: &[bool],
        dx_dv: ArrayView2<'_, f64>,
        d_offset_dv: f64,
        dy_dv: f64,
        base_v: &[f64],
    ) -> IResult<()> {
        let (fam, lnk) = parse_glm_family_link(family, link, theta)?;
        self.validate_glm_inputs(beta, y, x, offset, active)?;
        if dx_dv.dim() != (self.n_rows, self.k) || base_v.len() != self.n_rows {
            return Err(ImputationError::ShapeMismatch {
                detail: "dx_dv and base_v shapes must match (n_rows, k) and n_rows".into(),
            });
        }
        let n_cells = state.n_cells;
        let n_d = state.donors.len();
        let n_t = state.takers.len();
        let k = self.k;
        let CellWeights {
            donor_rows,
            taker_rows,
            w_d,
            w_t,
            total,
        } = cell_weights_and_totals(state, scope, &self.weight);

        let smooth = !state.method.from_donors();
        let stochastic = state.method.is_stochastic(state.add_residual);
        let is_ratio = state.method == ImputerMethod::Ratio;
        let is_gauss_id = fam == Family::Gaussian && lnk == Link::Identity;

        // Precompute per-taker eta_base and deta_dv.
        let mut eta_base = vec![0.0; n_t];
        let mut deta_dv = vec![0.0; n_t];
        let mut taker_active = vec![false; n_t];
        for (ti, &tr) in taker_rows.iter().enumerate() {
            if !active[tr] || w_t[ti] <= 0.0 {
                continue;
            }
            taker_active[ti] = true;
            let mut eb = offset[tr];
            let mut de = d_offset_dv;
            for j in 0..k {
                eb += x[[tr, j]] * beta[j];
                de += dx_dv[[tr, j]] * beta[j];
            }
            eta_base[ti] = eb;
            deta_dv[ti] = de;
        }

        // Fast exact O(N * p) quadratic path for Gaussian + Identity.
        if is_gauss_id {
            if smooth {
                let k_imp = state.k;
                let taker_z = compute_taker_z(state);
                let mut slopes = Array2::<f64>::zeros((n_t, k));
                let mut curves = Array2::<f64>::zeros((n_t, k));
                for ti in 0..n_t {
                    if !taker_active[ti] {
                        continue;
                    }
                    let t_sc = state.takers[ti];
                    let tr = taker_rows[ti];
                    let expected = state.value[t_sc] - state.noise[t_sc];
                    let dv = expected - base_v[tr];
                    let r_exp = (y[tr] + dv * dy_dv) - (eta_base[ti] + dv * deta_dv[ti]);
                    let dr = dy_dv - deta_dv[ti];
                    for j in 0..k {
                        let x_exp = x[[tr, j]] + dv * dx_dv[[tr, j]];
                        slopes[[ti, j]] = dr * x_exp + r_exp * dx_dv[[tr, j]];
                        curves[[ti, j]] = dr * dx_dv[[tr, j]];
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
                for j in 0..k {
                    let mut slope_c = Array2::<f64>::zeros((n_cells, k_imp));
                    let mut curve_c = vec![0.0; n_cells];
                    for ti in 0..n_t {
                        if !taker_active[ti] {
                            continue;
                        }
                        let c = state.taker_cell[ti];
                        let wt = w_t[ti];
                        let ws = wt * slopes[[ti, j]];
                        for p in 0..k_imp {
                            slope_c[[c, p]] += ws * taker_z[[ti, p]];
                        }
                        if state.add_residual {
                            curve_c[c] += wt * curves[[ti, j]];
                        }
                    }
                    if state.add_residual {
                        for c in 0..n_cells {
                            curve_c[c] /= total[c];
                        }
                    }
                    let added_col = &mut self.added[j];
                    for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                        let dot = if is_ratio {
                            slope_c[[c, 0]]
                        } else {
                            let mut s = 0.0;
                            for p in 0..k_imp {
                                s += state.z[[di, p]] * slope_c[[c, p]];
                            }
                            s
                        };
                        let mut val = state.residual[di] * dot;
                        if state.add_residual {
                            val += spread_resid[di] * curve_c[c];
                        }
                        added_col[dr] += w_d[di] * val;
                    }
                }
                if let Some(frac) = &self.fraction {
                    let sp = residual_cell_spread(state, &w_d, &total, is_ratio);
                    for ti in 0..n_t {
                        if !taker_active[ti] {
                            continue;
                        }
                        let tr = taker_rows[ti];
                        let c = state.taker_cell[ti];
                        let f_eff =
                            responding(frac[tr], w_t[ti]) + if stochastic { frac[tr] } else { 0.0 };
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
                        for a in 0..k {
                            let sa = slopes[[ti, a]];
                            let ca = curves[[ti, a]];
                            let q0 = s00 * sa + s01 * ca;
                            let q1 = s01 * sa + s11 * ca;
                            for b in a..k {
                                let add = sz * (q0 * slopes[[ti, b]] + q1 * curves[[ti, b]]);
                                self.extra[[a, b]] += add;
                                if a != b {
                                    self.extra[[b, a]] += add;
                                }
                            }
                        }
                    }
                }
                return Ok(());
            }

            // Gaussian + Identity + Hotdeck: exact 3-node Lagrange basis.
            let mut sum = 0.0;
            for &dr in &donor_rows {
                sum += base_v[dr];
            }
            let middle = if n_d > 0 { sum / n_d as f64 } else { 0.0 };
            let mut max_dev = 0.0f64;
            for &dr in &donor_rows {
                max_dev = max_dev.max((base_v[dr] - middle).abs());
            }
            let unit = if max_dev > 0.0 { max_dev } else { 1.0 };
            let nodes = [middle - unit, middle, middle + unit];
            let mut basis = Array2::<f64>::zeros((n_d, 3));
            for (di, &dr) in donor_rows.iter().enumerate() {
                let t = (base_v[dr] - middle) / unit;
                basis[[di, 0]] = 0.5 * t * (t - 1.0);
                basis[[di, 1]] = 1.0 - t * t;
                basis[[di, 2]] = 0.5 * t * (t + 1.0);
            }
            let mut parts = vec![0.0; n_t * 3 * k];
            for ti in 0..n_t {
                if !taker_active[ti] {
                    continue;
                }
                let tr = taker_rows[ti];
                for (bi, &node) in nodes.iter().enumerate() {
                    let dv = node - base_v[tr];
                    let r = (y[tr] + dv * dy_dv) - (eta_base[ti] + dv * deta_dv[ti]);
                    let base_idx = (ti * 3 + bi) * k;
                    for j in 0..k {
                        parts[base_idx + j] = r * (x[[tr, j]] + dv * dx_dv[[tr, j]]);
                    }
                }
            }
            let mut moved = vec![0.0; n_d];
            let mut mean_moved = vec![0.0; n_cells];
            for j in 0..k {
                let mut sums = Array2::<f64>::zeros((n_cells, 3));
                for ti in 0..n_t {
                    if !taker_active[ti] {
                        continue;
                    }
                    let c = state.taker_cell[ti];
                    let wt = w_t[ti];
                    for bi in 0..3 {
                        sums[[c, bi]] += wt * parts[(ti * 3 + bi) * k + j];
                    }
                }
                mean_moved.fill(0.0);
                for (di, &c) in state.donor_cell.iter().enumerate() {
                    let mv = basis[[di, 0]] * sums[[c, 0]]
                        + basis[[di, 1]] * sums[[c, 1]]
                        + basis[[di, 2]] * sums[[c, 2]];
                    moved[di] = mv;
                    mean_moved[c] += w_d[di] * mv;
                }
                for c in 0..n_cells {
                    mean_moved[c] /= total[c];
                }
                let added_col = &mut self.added[j];
                for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                    added_col[dr] += (w_d[di] / total[c]) * (moved[di] - mean_moved[c]);
                }
            }
            if let Some(frac) = &self.fraction {
                let sp = cell_spread(basis.view(), &state.donor_cell, &w_d, &total, n_cells);
                let mut tmp = [0.0; 3];
                for ti in 0..n_t {
                    if !taker_active[ti] {
                        continue;
                    }
                    let tr = taker_rows[ti];
                    let c = state.taker_cell[ti];
                    let f_eff = responding(frac[tr], w_t[ti]) + frac[tr];
                    let sz = w_t[ti] * w_t[ti] * f_eff;
                    if sz == 0.0 {
                        continue;
                    }
                    let sp_c = &sp[c];
                    for a in 0..k {
                        for bi in 0..3 {
                            tmp[bi] = sp_c[[bi, 0]] * parts[(ti * 3) * k + a]
                                + sp_c[[bi, 1]] * parts[(ti * 3 + 1) * k + a]
                                + sp_c[[bi, 2]] * parts[(ti * 3 + 2) * k + a];
                        }
                        for b in a..k {
                            let dot = tmp[0] * parts[(ti * 3) * k + b]
                                + tmp[1] * parts[(ti * 3 + 1) * k + b]
                                + tmp[2] * parts[(ti * 3 + 2) * k + b];
                            let add = sz * dot;
                            self.extra[[a, b]] += add;
                            if a != b {
                                self.extra[[b, a]] += add;
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        // General nonlinear family/link paths.
        if smooth && !state.add_residual {
            let k_imp = state.k;
            let taker_z = compute_taker_z(state);
            let mut slope_c = vec![Array2::<f64>::zeros((n_cells, k_imp)); k];
            for ti in 0..n_t {
                if !taker_active[ti] {
                    continue;
                }
                let t_sc = state.takers[ti];
                let tr = taker_rows[ti];
                let expected = state.value[t_sc];
                let dv = expected - base_v[tr];
                let eta = eta_base[ti] + dv * deta_dv[ti];
                let yv = y[tr] + dv * dy_dv;
                let (r, dr_dv) = glm_score_and_deriv_scalar(fam, lnk, yv, eta, dy_dv, deta_dv[ti]);
                let c = state.taker_cell[ti];
                let wt = w_t[ti];
                for j in 0..k {
                    let x_val = x[[tr, j]] + dv * dx_dv[[tr, j]];
                    let ds_j = dr_dv * x_val + r * dx_dv[[tr, j]];
                    let ws = wt * ds_j;
                    for p in 0..k_imp {
                        slope_c[j][[c, p]] += ws * taker_z[[ti, p]];
                    }
                }
            }
            for (j, sc_j) in slope_c.iter().enumerate() {
                let added_col = &mut self.added[j];
                for (di, (&dr, &c)) in donor_rows.iter().zip(&state.donor_cell).enumerate() {
                    let dot = if is_ratio {
                        sc_j[[c, 0]]
                    } else {
                        let mut s = 0.0;
                        for p in 0..k_imp {
                            s += state.z[[di, p]] * sc_j[[c, p]];
                        }
                        s
                    };
                    added_col[dr] += w_d[di] * state.residual[di] * dot;
                }
            }
            if let Some(frac) = &self.fraction {
                if is_ratio {
                    let mut ratio_scale = vec![0.0; n_cells];
                    let mut mean_x = vec![0.0; n_cells];
                    for (di, &c) in state.donor_cell.iter().enumerate() {
                        let sh = w_d[di] / total[c];
                        ratio_scale[c] += sh * state.residual[di] * state.residual[di];
                        mean_x[c] += sh * state.x[[state.donors[di], 0]];
                    }
                    for c in 0..n_cells {
                        ratio_scale[c] = if mean_x[c] > 0.0 {
                            ratio_scale[c] / mean_x[c]
                        } else {
                            0.0
                        };
                    }
                    let mut diff = vec![0.0; k];
                    for ti in 0..n_t {
                        if !taker_active[ti] {
                            continue;
                        }
                        let t_sc = state.takers[ti];
                        let tr = taker_rows[ti];
                        let c = state.taker_cell[ti];
                        let sz = w_t[ti] * w_t[ti] * responding(frac[tr], w_t[ti]);
                        if sz == 0.0 {
                            continue;
                        }
                        let step = (ratio_scale[c] * state.x[[t_sc, 0]]).max(0.0).sqrt();
                        let expected = state.value[t_sc];
                        let dv_p = (expected + step) - base_v[tr];
                        let dv_m = (expected - step) - base_v[tr];
                        let r_p = glm_score_scalar(
                            fam,
                            lnk,
                            y[tr] + dv_p * dy_dv,
                            eta_base[ti] + dv_p * deta_dv[ti],
                        );
                        let r_m = glm_score_scalar(
                            fam,
                            lnk,
                            y[tr] + dv_m * dy_dv,
                            eta_base[ti] + dv_m * deta_dv[ti],
                        );
                        for j in 0..k {
                            let sp_j = r_p * (x[[tr, j]] + dv_p * dx_dv[[tr, j]]);
                            let sm_j = r_m * (x[[tr, j]] + dv_m * dx_dv[[tr, j]]);
                            diff[j] = 0.5 * (sp_j - sm_j);
                        }
                        for a in 0..k {
                            let da = sz * diff[a];
                            for (b, &db) in diff.iter().enumerate().skip(a) {
                                let add = da * db;
                                self.extra[[a, b]] += add;
                                if a != b {
                                    self.extra[[b, a]] += add;
                                }
                            }
                        }
                    }
                } else {
                    let d_ends = cell_bounds(&state.donor_cell, n_cells);
                    let mut takers_by_cell: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
                    for ti in 0..n_t {
                        if taker_active[ti] {
                            takers_by_cell[state.taker_cell[ti]].push(ti);
                        }
                    }
                    let cell_extras: Vec<Array2<f64>> = (0..n_cells)
                        .into_par_iter()
                        .map(|c| {
                            let mut ex = Array2::<f64>::zeros((k, k));
                            let t_list = &takers_by_cell[c];
                            if t_list.is_empty() {
                                return ex;
                            }
                            let a = d_ends[c];
                            let b = d_ends[c + 1];
                            let inv_tot = 1.0 / total[c];
                            let mut mean = vec![0.0; k];
                            let mut s_cur = vec![0.0; k];
                            let mut sec = Array2::<f64>::zeros((k, k));
                            for &ti in t_list {
                                let t_sc = state.takers[ti];
                                let tr = taker_rows[ti];
                                let sz = w_t[ti] * w_t[ti] * responding(frac[tr], w_t[ti]);
                                if sz == 0.0 {
                                    continue;
                                }
                                let expected = state.value[t_sc];
                                mean.fill(0.0);
                                sec.fill(0.0);
                                for (&wd_i, &res_i) in w_d[a..b].iter().zip(&state.residual[a..b]) {
                                    let sh = wd_i * inv_tot;
                                    let dv = (expected + res_i) - base_v[tr];
                                    let r = glm_score_scalar(
                                        fam,
                                        lnk,
                                        y[tr] + dv * dy_dv,
                                        eta_base[ti] + dv * deta_dv[ti],
                                    );
                                    for j in 0..k {
                                        let sj = r * (x[[tr, j]] + dv * dx_dv[[tr, j]]);
                                        s_cur[j] = sj;
                                        mean[j] += sh * sj;
                                    }
                                    for ia in 0..k {
                                        let sa = sh * s_cur[ia];
                                        for ib in ia..k {
                                            sec[[ia, ib]] += sa * s_cur[ib];
                                        }
                                    }
                                }
                                for ia in 0..k {
                                    for ib in ia..k {
                                        let cov = sec[[ia, ib]] - mean[ia] * mean[ib];
                                        let add = sz * cov;
                                        ex[[ia, ib]] += add;
                                        if ia != ib {
                                            ex[[ib, ia]] += add;
                                        }
                                    }
                                }
                            }
                            ex
                        })
                        .collect();
                    for ex in cell_extras {
                        self.extra += &ex;
                    }
                }
            }
            return Ok(());
        }

        if smooth && state.add_residual {
            let k_imp = state.k;
            let taker_z = compute_taker_z(state);
            let d_ends = cell_bounds(&state.donor_cell, n_cells);
            let mut takers_by_cell: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
            for ti in 0..n_t {
                if taker_active[ti] {
                    takers_by_cell[state.taker_cell[ti]].push(ti);
                }
            }
            let frac_ref = self.fraction.as_deref();
            type CellContrib = (usize, Array2<f64>, Array2<f64>);
            let cell_results: Vec<Option<CellContrib>> = (0..n_cells)
                .into_par_iter()
                .map(|c| {
                    let t_list = &takers_by_cell[c];
                    if t_list.is_empty() {
                        return None;
                    }
                    let a = d_ends[c];
                    let b = d_ends[c + 1];
                    let m_d = b - a;
                    let inv_tot = 1.0 / total[c];
                    let mut moved_d = Array2::<f64>::zeros((m_d, k));
                    let mut model_c = Array2::<f64>::zeros((k, k_imp));
                    let mut ex = Array2::<f64>::zeros((k, k));

                    let mut s_cur = vec![0.0; k];
                    let mut mean_s = vec![0.0; k];
                    let mut sec = Array2::<f64>::zeros((k, k));
                    let mut sum_ds = vec![0.0; k];
                    let mut sum_ds_zd = Array2::<f64>::zeros((k, k_imp));

                    for &ti in t_list {
                        let t_sc = state.takers[ti];
                        let tr = taker_rows[ti];
                        let wt = w_t[ti];
                        let expected = state.value[t_sc] - state.noise[t_sc];
                        let sz =
                            frac_ref.map_or(0.0, |fr| wt * wt * (responding(fr[tr], wt) + fr[tr]));
                        sum_ds.fill(0.0);
                        sum_ds_zd.fill(0.0);
                        if sz != 0.0 {
                            mean_s.fill(0.0);
                            sec.fill(0.0);
                        }
                        for (loc_d, di) in (a..b).enumerate() {
                            let sh = w_d[di] * inv_tot;
                            let dv = (expected + state.residual[di]) - base_v[tr];
                            let (r, dr_dv) = glm_score_and_deriv_scalar(
                                fam,
                                lnk,
                                y[tr] + dv * dy_dv,
                                eta_base[ti] + dv * deta_dv[ti],
                                dy_dv,
                                deta_dv[ti],
                            );
                            for j in 0..k {
                                let x_val = x[[tr, j]] + dv * dx_dv[[tr, j]];
                                let sj = r * x_val;
                                let dsj = dr_dv * x_val + r * dx_dv[[tr, j]];
                                s_cur[j] = sj;
                                moved_d[[loc_d, j]] += wt * sj;
                                sum_ds[j] += sh * dsj;
                                let sh_ds = sh * dsj;
                                for p in 0..k_imp {
                                    sum_ds_zd[[j, p]] += sh_ds * state.z[[di, p]];
                                }
                            }
                            if sz != 0.0 {
                                for ia in 0..k {
                                    let sa = sh * s_cur[ia];
                                    mean_s[ia] += sa;
                                    for ib in ia..k {
                                        sec[[ia, ib]] += sa * s_cur[ib];
                                    }
                                }
                            }
                        }
                        for j in 0..k {
                            for p in 0..k_imp {
                                model_c[[j, p]] +=
                                    wt * (sum_ds[j] * taker_z[[ti, p]] - sum_ds_zd[[j, p]]);
                            }
                        }
                        if sz != 0.0 {
                            for ia in 0..k {
                                for ib in ia..k {
                                    let add = sz * (sec[[ia, ib]] - mean_s[ia] * mean_s[ib]);
                                    ex[[ia, ib]] += add;
                                    if ia != ib {
                                        ex[[ib, ia]] += add;
                                    }
                                }
                            }
                        }
                    }

                    let mut mean_moved = vec![0.0; k];
                    for loc_d in 0..m_d {
                        let sh = w_d[a + loc_d] * inv_tot;
                        for j in 0..k {
                            mean_moved[j] += sh * moved_d[[loc_d, j]];
                        }
                    }
                    let mut cell_added = Array2::<f64>::zeros((m_d, k));
                    for (loc_d, di) in (a..b).enumerate() {
                        let sh = w_d[di] * inv_tot;
                        let wr = w_d[di] * state.residual[di];
                        for j in 0..k {
                            let term1 = sh * (moved_d[[loc_d, j]] - mean_moved[j]);
                            let dot = if is_ratio {
                                model_c[[j, 0]]
                            } else {
                                let mut s = 0.0;
                                for p in 0..k_imp {
                                    s += state.z[[di, p]] * model_c[[j, p]];
                                }
                                s
                            };
                            cell_added[[loc_d, j]] = term1 + wr * dot;
                        }
                    }
                    Some((a, cell_added, ex))
                })
                .collect();

            for item in cell_results.into_iter().flatten() {
                let (a, cell_added, ex) = item;
                for loc_d in 0..cell_added.nrows() {
                    let dr = donor_rows[a + loc_d];
                    for j in 0..k {
                        self.added[j][dr] += cell_added[[loc_d, j]];
                    }
                }
                self.extra += &ex;
            }
            return Ok(());
        }

        // General nonlinear family/link + Hotdeck: exact over deduplicated donor values per cell.
        let cells = donor_cells(state, scope, &self.weight);
        let frac_ref = self.fraction.as_deref();
        let w_ref = &self.weight;
        let cell_results: Vec<(usize, Array2<f64>, Array2<f64>)> = cells
            .par_iter()
            .enumerate()
            .map(|(ci, cell)| {
                let n_u = cell.first_global_rows.len();
                let mut moved = Array2::<f64>::zeros((n_u, k));
                let mut ex = Array2::<f64>::zeros((k, k));
                let vals: Vec<f64> = cell.first_global_rows.iter().map(|&r| base_v[r]).collect();

                let mut s_cur = vec![0.0; k];
                let mut mean_s = vec![0.0; k];
                let mut sec = Array2::<f64>::zeros((k, k));

                for &ti in &cell.taker_indices {
                    if !taker_active[ti] {
                        continue;
                    }
                    let tr = taker_rows[ti];
                    let wt = w_ref[tr];
                    let sz = frac_ref.map_or(0.0, |fr| wt * wt * (responding(fr[tr], wt) + fr[tr]));
                    if sz != 0.0 {
                        mean_s.fill(0.0);
                        sec.fill(0.0);
                    }
                    for (u, &v_val) in vals.iter().enumerate() {
                        let dv = v_val - base_v[tr];
                        let r = glm_score_scalar(
                            fam,
                            lnk,
                            y[tr] + dv * dy_dv,
                            eta_base[ti] + dv * deta_dv[ti],
                        );
                        for j in 0..k {
                            let sj = r * (x[[tr, j]] + dv * dx_dv[[tr, j]]);
                            s_cur[j] = sj;
                            moved[[u, j]] += wt * sj;
                        }
                        if sz != 0.0 {
                            let sh = cell.share[u];
                            for ia in 0..k {
                                let sa = sh * s_cur[ia];
                                mean_s[ia] += sa;
                                for ib in ia..k {
                                    sec[[ia, ib]] += sa * s_cur[ib];
                                }
                            }
                        }
                    }
                    if sz != 0.0 {
                        for ia in 0..k {
                            for ib in ia..k {
                                let add = sz * (sec[[ia, ib]] - mean_s[ia] * mean_s[ib]);
                                ex[[ia, ib]] += add;
                                if ia != ib {
                                    ex[[ib, ia]] += add;
                                }
                            }
                        }
                    }
                }
                (ci, moved, ex)
            })
            .collect();

        let rows_all: Vec<usize> = (0..k).collect();
        for (ci, moved, ex) in cell_results {
            self.finish_donor_members_cell(state, scope, &cells[ci], &rows_all, moved.view())?;
            self.extra += &ex;
        }
        Ok(())
    }

    /// Accumulate a chunk of takers when a hotdeck-imputed variable enters only `where=`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_glm_where_only_block(
        &mut self,
        cell_info: &DonorCellInfo,
        ready_scores: ArrayView2<'_, f64>,
        some: &[usize],
        number: &[usize],
        keep_2d: ArrayView2<'_, bool>,
        cell_moved: &mut Array2<f64>,
    ) -> IResult<()> {
        let k = self.k;
        let n_kinds = keep_2d.nrows();
        let n_unique = cell_info.first_donors.len();
        if ready_scores.dim() != (self.n_rows, k)
            || keep_2d.ncols() != n_unique
            || cell_moved.dim() != (n_unique, k)
            || some.len() != number.len()
        {
            return Err(ImputationError::ShapeMismatch {
                detail: "glm where-only block shape mismatch".into(),
            });
        }

        let mut sums = Array2::<f64>::zeros((n_kinds, k));
        for (&s_idx, &u) in some.iter().zip(number) {
            let tr = cell_info.taker_global_rows[s_idx];
            let wt = self.weight[tr];
            if wt <= 0.0 {
                continue;
            }
            for j in 0..k {
                sums[[u, j]] += wt * ready_scores[[tr, j]];
            }
        }
        for u in 0..n_kinds {
            for v in 0..n_unique {
                if keep_2d[[u, v]] {
                    for j in 0..k {
                        cell_moved[[v, j]] += sums[[u, j]];
                    }
                }
            }
        }

        if let Some(frac) = &self.fraction {
            let mut pq = vec![0.0; n_kinds];
            for u in 0..n_kinds {
                let mut p = 0.0;
                for v in 0..n_unique {
                    if keep_2d[[u, v]] {
                        p += cell_info.share[v];
                    }
                }
                pq[u] = p * (1.0 - p);
            }
            for (&s_idx, &u) in some.iter().zip(number) {
                let tr = cell_info.taker_global_rows[s_idx];
                let wt = self.weight[tr];
                let sz = wt * wt * (responding(frac[tr], wt) + frac[tr]) * pq[u];
                if sz == 0.0 {
                    continue;
                }
                for a in 0..k {
                    let sa = sz * ready_scores[[tr, a]];
                    for b in a..k {
                        let add = sa * ready_scores[[tr, b]];
                        self.extra[[a, b]] += add;
                        if a != b {
                            self.extra[[b, a]] += add;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Accumulate a chunk of takers when a hotdeck-imputed variable changes `Cat`/`Cross`/`where=`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_glm_members_block(
        &mut self,
        cell_info: &DonorCellInfo,
        family: &str,
        link: &str,
        theta: Option<f64>,
        beta: &[f64],
        taker_local: &[usize],
        active_bu: ArrayView2<'_, bool>,
        y_bu: ArrayView2<'_, f64>,
        offset_bu: ArrayView2<'_, f64>,
        x_bup: ArrayView3<'_, f64>,
        cell_moved: &mut Array2<f64>,
    ) -> IResult<()> {
        let (fam, lnk) = parse_glm_family_link(family, link, theta)?;
        let k = self.k;
        let b_len = taker_local.len();
        let n_u = cell_info.first_donors.len();
        if beta.len() != k
            || active_bu.dim() != (b_len, n_u)
            || y_bu.dim() != (b_len, n_u)
            || offset_bu.dim() != (b_len, n_u)
            || x_bup.dim() != (b_len, n_u, k)
            || cell_moved.dim() != (n_u, k)
        {
            return Err(ImputationError::ShapeMismatch {
                detail: "glm members block shape mismatch".into(),
            });
        }

        let mut s_cur = vec![0.0; k];
        let mut mean_s = vec![0.0; k];
        let mut sec = Array2::<f64>::zeros((k, k));
        let frac = self.fraction.as_deref();

        for (bi, &loc) in taker_local.iter().enumerate() {
            let tr = cell_info.taker_global_rows[loc];
            let wt = self.weight[tr];
            if wt <= 0.0 {
                continue;
            }
            let sz = frac.map_or(0.0, |fr| wt * wt * (responding(fr[tr], wt) + fr[tr]));
            if sz != 0.0 {
                mean_s.fill(0.0);
                sec.fill(0.0);
            }
            for u in 0..n_u {
                if !active_bu[[bi, u]] {
                    continue;
                }
                let mut eta = offset_bu[[bi, u]];
                for j in 0..k {
                    eta += x_bup[[bi, u, j]] * beta[j];
                }
                let r = glm_score_scalar(fam, lnk, y_bu[[bi, u]], eta);
                for j in 0..k {
                    let sj = r * x_bup[[bi, u, j]];
                    s_cur[j] = sj;
                    cell_moved[[u, j]] += wt * sj;
                }
                if sz != 0.0 {
                    let sh = cell_info.share[u];
                    for ia in 0..k {
                        let sa = sh * s_cur[ia];
                        mean_s[ia] += sa;
                        for ib in ia..k {
                            sec[[ia, ib]] += sa * s_cur[ib];
                        }
                    }
                }
            }
            if sz != 0.0 {
                for ia in 0..k {
                    for ib in ia..k {
                        let add = sz * (sec[[ia, ib]] - mean_s[ia] * mean_s[ib]);
                        self.extra[[ia, ib]] += add;
                        if ia != ib {
                            self.extra[[ib, ia]] += add;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn glm_outcome_mean_imputation_matches_finite_difference() {
        // 3 rows: 2 donors (y=10, w=1; y=30, w=3 -> mean=25), 1 taker (w=2), x = [1, z].
        let x_imp = array![[1.0], [1.0], [1.0]];
        let y_obs = vec![10.0, 30.0, 0.0];
        let w = vec![1.0, 3.0, 2.0];
        let st = ImputerState::fit(
            ImputerMethod::Mean,
            false,
            0,
            true,
            x_imp,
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
        let x_glm = array![[1.0, 2.0], [1.0, 4.0], [1.0, 5.0]];
        let beta = [5.0, 4.0];
        let off = [0.0; 3];
        let active = [true; 3];

        let mut acc = LinearizedAccumulator::new(3, 2, w, None).unwrap();
        acc.add_glm_base_scores(
            "gaussian",
            "identity",
            None,
            &beta,
            &y_comp,
            x_glm.view(),
            &off,
            &active,
        )
        .unwrap();
        acc.add_glm_outcome_contribution(
            &st,
            &[0, 1, 2],
            "gaussian",
            "identity",
            None,
            &beta,
            &y_comp,
            x_glm.view(),
            &off,
            &active,
        )
        .unwrap();

        // Taker weight = 2, x_taker = [1, 5], donor weights sum = 4.
        // Donor 0: w_d * (10 - 25) * 2 / 4 * [1, 5] = [-7.5, -37.5].
        // Donor 1: w_d * (30 - 25) * 2 / 4 * [1, 5] = [+7.5, +37.5].
        assert_relative_eq!(acc.added[0][0], -7.5, max_relative = 1e-12);
        assert_relative_eq!(acc.added[1][0], -37.5, max_relative = 1e-12);
        assert_relative_eq!(acc.added[0][1], 7.5, max_relative = 1e-12);
        assert_relative_eq!(acc.added[1][1], 37.5, max_relative = 1e-12);
    }

    #[test]
    fn glm_nonlinear_predictor_random_regression_matches_finite_difference() {
        // Logistic regression with random-regression-imputed predictor v.
        let z_imp = array![[1.0, 1.0], [1.0, 2.0], [1.0, 4.0], [1.0, 3.0]];
        let v_obs = vec![0.4, 1.6, 2.1, 0.0];
        let w = vec![1.5, 2.0, 2.5, 3.0];
        let st = ImputerState::fit(
            ImputerMethod::Regression,
            true,
            0,
            true,
            z_imp.clone(),
            v_obs.clone(),
            vec![1, 2, 3, 0],
            &[0, 0, 0, 0],
            1,
            vec![false, false, false, true],
            &w,
            vec![0.0, 0.0, 0.0, 0.25],
        )
        .unwrap();

        let v_comp = st.value.clone();
        let x_glm = array![
            [1.0, v_comp[0]],
            [1.0, v_comp[1]],
            [1.0, v_comp[2]],
            [1.0, v_comp[3]]
        ];
        let dx_dv = array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];
        let y_bin = [0.0, 1.0, 1.0, 1.0];
        let beta = [-0.5, 0.8];
        let off = [0.0; 4];
        let active = [true; 4];

        let mut acc = LinearizedAccumulator::new(4, 2, w.clone(), None).unwrap();
        acc.add_glm_predictor_contribution(
            &st,
            &[0, 1, 2, 3],
            "binomial",
            "logit",
            None,
            &beta,
            &y_bin,
            x_glm.view(),
            &off,
            &active,
            dx_dv.view(),
            0.0,
            0.0,
            &v_comp,
        )
        .unwrap();

        // Independent finite-difference oracle for E[w_t * s_t(v_hat(w) + e_d(w))].
        let eval_expected = |ww: &[f64]| -> [f64; 2] {
            let st_w = ImputerState::fit(
                ImputerMethod::Regression,
                true,
                0,
                true,
                z_imp.clone(),
                v_obs.clone(),
                vec![1, 2, 3, 0],
                &[0, 0, 0, 0],
                1,
                vec![false, false, false, true],
                ww,
                vec![0.0, 0.0, 0.0, 0.25],
            )
            .unwrap();
            let v_hat = st_w.value[3] - st_w.noise[3];
            let sum_wd: f64 = st_w.donors.iter().map(|&d| ww[d]).sum();
            let mut out = [0.0; 2];
            for (di, &d) in st_w.donors.iter().enumerate() {
                let v_val = v_hat + st_w.residual[di];
                let eta = beta[0] + beta[1] * v_val;
                let r = glm_score_scalar(Family::Binomial, Link::Logit, y_bin[3], eta);
                let p = ww[d] / sum_wd;
                out[0] += w[3] * p * r;
                out[1] += w[3] * p * r * v_val;
            }
            out
        };

        let eps = 1e-6;
        for d in 0..3 {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[d] += eps * w[d];
            wm[d] -= eps * w[d];
            let ep = eval_expected(&wp);
            let em = eval_expected(&wm);
            for j in 0..2 {
                let fd = (ep[j] - em[j]) / (2.0 * eps);
                assert_relative_eq!(acc.added[j][d], fd, max_relative = 1e-7);
            }
        }
    }
}
