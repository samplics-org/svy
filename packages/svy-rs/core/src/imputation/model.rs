//! Per-cell weighted least squares, ratio models, and replicate refits.

use faer::prelude::Reborrow;
use faer::{Mat, Side};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use super::ImputerMethod;
use super::draw::cell_bounds;
use super::error::{IResult, ImputationError};

/// Share of full-sample information below which a replicate does not determine a direction.
pub(crate) const NO_INFORMATION: f64 = 1e-9;

/// Fitted per-cell orthonormalized basis, numerical rank, and coefficients.
#[derive(Debug, Clone)]
pub struct CellModels {
    /// Flattened `(n_cells, k, k)` basis turning `x` into full-sample orthonormal coordinates.
    pub basis: Vec<f64>,
    pub rank: Vec<usize>,
    /// Flattened `(n_cells, k)` coefficients.
    pub coef: Vec<f64>,
    pub n_cells: usize,
    pub k: usize,
}

impl CellModels {
    #[inline]
    pub fn coef_slice(&self, cell: usize) -> &[f64] {
        let start = cell * self.k;
        &self.coef[start..start + self.k]
    }

    #[inline]
    pub fn basis_slice(&self, cell: usize) -> &[f64] {
        let kk = self.k * self.k;
        let start = cell * kk;
        &self.basis[start..start + kk]
    }
}

/// Predict `x[rows[i]] . coef[cell[i]]` for each entry of `rows`.
pub(crate) fn predict_rows(
    x: ArrayView2<'_, f64>,
    rows: &[usize],
    cell: &[usize],
    coef: &[f64],
    k: usize,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len());
    for (&r, &c) in rows.iter().zip(cell) {
        let cf = &coef[c * k..(c + 1) * k];
        let mut s = 0.0;
        for j in 0..k {
            s += x[[r, j]] * cf[j];
        }
        out.push(s);
    }
    out
}

/// Project donor `x` into each cell's orthonormal basis and compute full-sample residuals.
pub(crate) fn apply_models(
    x: ArrayView2<'_, f64>,
    y: &[f64],
    donors: &[usize],
    donor_cell: &[usize],
    models: &CellModels,
) -> (Array2<f64>, Vec<f64>) {
    let m = donors.len();
    let k = models.k;
    let mut z = Array2::<f64>::zeros((m, k));
    let mut residual = Vec::with_capacity(m);
    for (idx, (&r, &c)) in donors.iter().zip(donor_cell).enumerate() {
        let basis_c = models.basis_slice(c);
        let coef_c = models.coef_slice(c);
        let mut pred = 0.0;
        for j in 0..k {
            let xj = x[[r, j]];
            pred += xj * coef_c[j];
            let b_row = &basis_c[j * k..(j + 1) * k];
            for p in 0..k {
                z[[idx, p]] += xj * b_row[p];
            }
        }
        residual.push(y[r] - pred);
    }
    (z, residual)
}

/// Fit each cell's weighted least squares or ratio model on the full sample.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_cells(
    method: ImputerMethod,
    numeric: bool,
    x: ArrayView2<'_, f64>,
    y: &[f64],
    w: &[f64],
    donors: &[usize],
    donor_cell: &[usize],
    takers: &[usize],
    taker_cell: &[usize],
    n_cells: usize,
) -> IResult<CellModels> {
    let k = x.ncols();
    let kk = k * k;
    if !numeric || method == ImputerMethod::Knn {
        return Ok(CellModels {
            basis: vec![0.0; n_cells * kk],
            rank: vec![0; n_cells],
            coef: vec![0.0; n_cells * k],
            n_cells,
            k,
        });
    }

    let d_ends = cell_bounds(donor_cell, n_cells);
    let mut taker_by_cell: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    for (&t, &c) in takers.iter().zip(taker_cell) {
        taker_by_cell[c].push(t);
    }

    let fit_one = |c: usize| -> IResult<(Vec<f64>, usize, Vec<f64>)> {
        let d_slice = &donors[d_ends[c]..d_ends[c + 1]];
        let t_slice = &taker_by_cell[c];
        let mut basis_c = vec![0.0; kk];
        let mut coef_c = vec![0.0; k];
        if d_slice.is_empty() {
            return Ok((basis_c, 0, coef_c));
        }
        if method == ImputerMethod::Ratio {
            let mut total = 0.0;
            let mut wy = 0.0;
            for &r in d_slice {
                let wr = w[r];
                total += wr * x[[r, 0]];
                wy += wr * y[r];
            }
            if total > 0.0 {
                basis_c[0] = 1.0 / total;
                coef_c[0] = wy / total;
                return Ok((basis_c, 1, coef_c));
            }
            if !t_slice.is_empty() {
                return Err(ImputationError::Undetermined {
                    cell: c,
                    takers: t_slice.len(),
                });
            }
            return Ok((basis_c, 0, coef_c));
        }

        // Fast closed-form path for 1-column designs (mean, hotdeck) avoiding SVD overhead.
        if k == 1 {
            let mut scale = 0.0f64;
            for &r in d_slice {
                scale = scale.max(x[[r, 0]].abs());
            }
            if scale == 0.0 {
                scale = 1.0;
            }
            let mut sxx = 0.0;
            let mut sxy = 0.0;
            for &r in d_slice {
                let xs = x[[r, 0]] / scale;
                sxx += w[r] * xs * xs;
                sxy += w[r] * xs * y[r];
            }
            let s0 = sxx.sqrt();
            if s0 > 0.0 {
                basis_c[0] = 1.0 / (s0 * scale);
                coef_c[0] = sxy / (sxx * scale);
                return Ok((basis_c, 1, coef_c));
            }
            let unknown = t_slice.iter().filter(|&&t| x[[t, 0]] != 0.0).count();
            if unknown > 0 {
                return Err(ImputationError::Undetermined {
                    cell: c,
                    takers: unknown,
                });
            }
            return Ok((basis_c, 0, coef_c));
        }

        let n_d = d_slice.len();
        let mut scale = vec![0.0f64; k];
        for &r in d_slice {
            for j in 0..k {
                scale[j] = scale[j].max(x[[r, j]].abs());
            }
        }
        for s in &mut scale {
            if *s == 0.0 {
                *s = 1.0;
            }
        }

        let mut a = Mat::<f64>::zeros(n_d, k);
        let mut root_y = Vec::with_capacity(n_d);
        for (row, &r) in d_slice.iter().enumerate() {
            let root = w[r].sqrt();
            root_y.push(root * y[r]);
            for j in 0..k {
                a[(row, j)] = root * x[[r, j]] / scale[j];
            }
        }

        let svd = a
            .rb()
            .thin_svd()
            .map_err(|_| ImputationError::SvdFailed { cell: c })?;
        let u = svd.U();
        let s = svd.S().column_vector();
        let v = svd.V();
        let m = s.nrows();
        let s0 = if m > 0 { s[0] } else { 0.0 };
        let tol = s0 * (n_d.max(k) as f64) * f64::EPSILON;
        let rank = (0..m).filter(|&p| s[p] > tol).count();

        if !t_slice.is_empty() {
            let mut wanted = vec![0.0; k];
            let mut coords = vec![0.0; rank];
            let mut unknown = 0usize;
            for &t in t_slice {
                let mut max_w = 0.0f64;
                for j in 0..k {
                    let wj = x[[t, j]] / scale[j];
                    wanted[j] = wj;
                    max_w = max_w.max(wj.abs());
                }
                for p in 0..rank {
                    let mut dot = 0.0;
                    for j in 0..k {
                        dot += wanted[j] * v[(j, p)];
                    }
                    coords[p] = dot;
                }
                let mut max_off = 0.0f64;
                for j in 0..k {
                    let mut proj = 0.0;
                    for p in 0..rank {
                        proj += v[(j, p)] * coords[p];
                    }
                    max_off = max_off.max((wanted[j] - proj).abs());
                }
                if max_off > 1e-7 * max_w {
                    unknown += 1;
                }
            }
            if unknown > 0 {
                return Err(ImputationError::Undetermined {
                    cell: c,
                    takers: unknown,
                });
            }
        }

        for j in 0..k {
            for p in 0..rank {
                basis_c[j * k + p] = v[(j, p)] / s[p] / scale[j];
            }
        }
        let mut uy = vec![0.0; rank];
        for row in 0..n_d {
            let ry = root_y[row];
            for p in 0..rank {
                uy[p] += u[(row, p)] * ry;
            }
        }
        for j in 0..k {
            let mut val = 0.0;
            for p in 0..rank {
                val += basis_c[j * k + p] * uy[p];
            }
            coef_c[j] = val;
        }
        Ok((basis_c, rank, coef_c))
    };

    let per_cell: Vec<(Vec<f64>, usize, Vec<f64>)> = if n_cells >= 8 {
        (0..n_cells)
            .into_par_iter()
            .map(fit_one)
            .collect::<IResult<Vec<_>>>()?
    } else {
        (0..n_cells).map(fit_one).collect::<IResult<Vec<_>>>()?
    };

    let mut basis = Vec::with_capacity(n_cells * kk);
    let mut rank = Vec::with_capacity(n_cells);
    let mut coef = Vec::with_capacity(n_cells * k);
    for (b, r, cf) in per_cell {
        basis.extend_from_slice(&b);
        rank.push(r);
        coef.extend_from_slice(&cf);
    }
    Ok(CellModels {
        basis,
        rank,
        coef,
        n_cells,
        k,
    })
}

/// Refit coefficients under replicate donor weights `w_donors`, returning `(coef, short_per_cell)`.
pub(crate) fn refit_cells(
    method: ImputerMethod,
    models: &CellModels,
    z: ArrayView2<'_, f64>,
    residual: &[f64],
    donor_cell: &[usize],
    w_donors: &[f64],
) -> IResult<(Vec<f64>, Vec<bool>)> {
    let n_cells = models.n_cells;
    let k = models.k;
    let ends = cell_bounds(donor_cell, n_cells);
    let mut coef = Vec::with_capacity(n_cells * k);
    let mut short = Vec::with_capacity(n_cells);

    if k == 1 {
        let is_ratio = method == ImputerMethod::Ratio;
        for c in 0..n_cells {
            let mut gram = 0.0;
            let mut right = 0.0;
            for idx in ends[c]..ends[c + 1] {
                let wi = w_donors[idx];
                let zi = z[[idx, 0]];
                let ri = residual[idx];
                if is_ratio {
                    gram += wi * zi;
                    right += wi * ri;
                } else {
                    let wzi = wi * zi;
                    gram += wzi * zi;
                    right += wzi * ri;
                }
            }
            let kept = gram > NO_INFORMATION;
            let step = if kept { right / gram } else { 0.0 };
            coef.push(models.coef[c] + models.basis[c] * step);
            short.push((kept as usize) < models.rank[c]);
        }
        return Ok((coef, short));
    }

    let mut gram = Mat::<f64>::zeros(k, k);
    let mut right = vec![0.0; k];
    let mut along = vec![0.0; k];
    let mut step = vec![0.0; k];

    for c in 0..n_cells {
        for p in 0..k {
            right[p] = 0.0;
            for q in 0..k {
                gram[(p, q)] = 0.0;
            }
        }
        for idx in ends[c]..ends[c + 1] {
            let wi = w_donors[idx];
            let ri = residual[idx];
            for p in 0..k {
                let wzp = wi * z[[idx, p]];
                right[p] += wzp * ri;
                for q in p..k {
                    gram[(p, q)] += wzp * z[[idx, q]];
                }
            }
        }
        for p in 0..k {
            for q in (p + 1)..k {
                gram[(q, p)] = gram[(p, q)];
            }
        }

        let eig = gram
            .rb()
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| ImputationError::EigenFailed { cell: c })?;
        let info = eig.S().column_vector();
        let axes = eig.U();
        let mut n_kept = 0usize;
        for i in 0..k {
            if info[i] > NO_INFORMATION {
                n_kept += 1;
                let mut dot = 0.0;
                for j in 0..k {
                    dot += axes[(j, i)] * right[j];
                }
                along[i] = dot / info[i];
            } else {
                along[i] = 0.0;
            }
        }
        for j in 0..k {
            let mut s = 0.0;
            for i in 0..k {
                s += axes[(j, i)] * along[i];
            }
            step[j] = s;
        }
        let basis_c = models.basis_slice(c);
        let coef_c = models.coef_slice(c);
        for j in 0..k {
            let mut delta = 0.0;
            for p in 0..k {
                delta += basis_c[j * k + p] * step[p];
            }
            coef.push(coef_c[j] + delta);
        }
        short.push(n_kept < models.rank[c]);
    }
    Ok((coef, short))
}
