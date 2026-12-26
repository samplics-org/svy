//! Full-sample imputation and replicate reimputation kernels.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::rng::Rng;

use super::ImputerMethod;
use super::draw::{
    cell_bounds, drawn, drawn_between, nearest_window, nn_match_and_draw, ranked_draw,
};
use super::error::{IResult, ImputationError};
use super::model::{CellModels, apply_models, fit_cells, predict_rows, refit_cells};

/// Result of reimputing under one replicate weight vector.
#[derive(Debug, Clone)]
pub struct ReimputeOut {
    pub values: Vec<f64>,
    pub source: Vec<usize>,
    pub as_donors: bool,
    pub lost: bool,
}

/// Result of reimputing under `n_reps` replicate weight vectors in parallel.
#[derive(Debug, Clone)]
pub struct ReimputeBatchOut {
    /// Filled when `!as_donors`: shape `(n_reps, n_scope)`.
    pub values: Option<Array2<f64>>,
    /// Filled when `as_donors`: shape `(n_reps, n_scope)`.
    pub source: Option<Array2<usize>>,
    pub as_donors: bool,
    pub lost: Vec<bool>,
}

/// Result of running `n_imputations` independent Bayesian-bootstrap imputations in parallel.
#[derive(Debug, Clone)]
pub struct ImputeBatchOut {
    pub values: Option<Array2<f64>>,
    pub source: Option<Array2<usize>>,
    pub as_donors: bool,
}

/// Fitted full-sample imputation state shared across replicate refits and Taylor linearization.
#[derive(Debug, Clone)]
pub struct ImputerState {
    pub method: ImputerMethod,
    pub add_residual: bool,
    pub n_donors: usize,
    pub numeric: bool,
    pub n_scope: usize,
    pub n_cells: usize,
    pub k: usize,
    pub x: Array2<f64>,
    pub y_num: Vec<f64>,
    pub order: Vec<i64>,
    pub taker: Vec<bool>,
    pub donor_mask: Vec<bool>,
    pub draw: Vec<f64>,
    pub donors: Vec<usize>,
    pub donor_cell: Vec<usize>,
    pub takers: Vec<usize>,
    pub taker_cell: Vec<usize>,
    pub models: CellModels,
    pub z: Array2<f64>,
    pub residual: Vec<f64>,
    pub source: Vec<usize>,
    pub value: Vec<f64>,
    pub noise: Vec<f64>,
}

struct ReimputeView<'a> {
    x: ArrayView2<'a, f64>,
    donors: &'a [usize],
    donor_cell: &'a [usize],
    takers: &'a [usize],
    taker_cell: &'a [usize],
    z: ArrayView2<'a, f64>,
    residual: &'a [f64],
}

fn arrange_rows(
    donor_mask: &[bool],
    taker_mask: &[bool],
    cell: &[i64],
    order: &[i64],
    y_num: &[f64],
    use_y_order: bool,
    n_cells: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = cell.len();
    let mut counts = vec![0usize; n_cells];
    let mut n_donors = 0usize;
    let mut n_takers = 0usize;
    for i in 0..n {
        let c = cell[i];
        if c < 0 {
            continue;
        }
        if donor_mask[i] {
            counts[c as usize] += 1;
            n_donors += 1;
        } else if taker_mask[i] {
            n_takers += 1;
        }
    }

    let mut offsets = vec![0usize; n_cells + 1];
    for c in 0..n_cells {
        offsets[c + 1] = offsets[c] + counts[c];
    }
    let mut cursor = offsets[..n_cells].to_vec();
    let mut donors = vec![0usize; n_donors];
    let mut donor_cell = vec![0usize; n_donors];
    let mut takers = Vec::with_capacity(n_takers);
    let mut taker_cell = Vec::with_capacity(n_takers);

    for i in 0..n {
        let c = cell[i];
        if c < 0 {
            continue;
        }
        let cu = c as usize;
        if donor_mask[i] {
            let pos = cursor[cu];
            donors[pos] = i;
            donor_cell[pos] = cu;
            cursor[cu] = pos + 1;
        } else if taker_mask[i] {
            takers.push(i);
            taker_cell.push(cu);
        }
    }

    // Sort donors within each cell independently (parallel when large).
    let sort_cell = |slice: &mut [usize]| {
        if use_y_order {
            slice.sort_by(|&a, &b| y_num[a].total_cmp(&y_num[b]));
        } else {
            slice.sort_by_key(|&a| order[a]);
        }
    };
    if n_donors >= 8_192 && n_cells >= 4 {
        let mut rem: &mut [usize] = &mut donors;
        let mut slices: Vec<&mut [usize]> = Vec::with_capacity(n_cells);
        for &len in &counts {
            let (head, tail) = rem.split_at_mut(len);
            slices.push(head);
            rem = tail;
        }
        slices.into_par_iter().for_each(sort_cell);
    } else {
        for c in 0..n_cells {
            sort_cell(&mut donors[offsets[c]..offsets[c + 1]]);
        }
    }

    (donors, donor_cell, takers, taker_cell)
}

#[allow(clippy::too_many_arguments)]
fn validate_inputs(
    n_scope: usize,
    x: ArrayView2<'_, f64>,
    y_num: &[f64],
    order: &[i64],
    cell: &[i64],
    n_cells: usize,
    taker: &[bool],
    w: &[f64],
    draw: Option<&[f64]>,
) -> IResult<()> {
    if x.nrows() != n_scope
        || y_num.len() != n_scope
        || order.len() != n_scope
        || cell.len() != n_scope
        || taker.len() != n_scope
        || w.len() != n_scope
        || draw.is_some_and(|d| d.len() != n_scope)
    {
        return Err(ImputationError::ShapeMismatch {
            detail: format!("expected all scope arrays to have length {n_scope}"),
        });
    }
    if x.ncols() == 0 {
        return Err(ImputationError::InvalidParam {
            name: "x",
            detail: "design matrix must have at least one column".into(),
        });
    }
    if cell.iter().any(|&c| c >= n_cells as i64) {
        return Err(ImputationError::InvalidParam {
            name: "cell",
            detail: format!("cell code out of range 0..{n_cells}"),
        });
    }
    Ok(())
}

impl ImputerState {
    /// Fit and impute using explicit per-row uniform `draw` values (for replay or pre-drawn streams).
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        method: ImputerMethod,
        add_residual: bool,
        n_donors: usize,
        numeric: bool,
        x: Array2<f64>,
        y_num: Vec<f64>,
        order: Vec<i64>,
        cell: &[i64],
        n_cells: usize,
        taker: Vec<bool>,
        w: &[f64],
        draw: Vec<f64>,
    ) -> IResult<Self> {
        let n_scope = y_num.len();
        validate_inputs(
            n_scope,
            x.view(),
            &y_num,
            &order,
            cell,
            n_cells,
            &taker,
            w,
            Some(&draw),
        )?;
        let k = x.ncols();
        let donor_mask: Vec<bool> = taker
            .iter()
            .zip(w)
            .map(|(&t, &wi)| !t && wi > 0.0)
            .collect();
        let use_y_order = numeric && !method.from_donors();
        let (donors, donor_cell, takers, taker_cell) = arrange_rows(
            &donor_mask,
            &taker,
            cell,
            &order,
            &y_num,
            use_y_order,
            n_cells,
        );

        let models = fit_cells(
            method,
            numeric,
            x.view(),
            &y_num,
            w,
            &donors,
            &donor_cell,
            &takers,
            &taker_cell,
            n_cells,
        )?;
        let (z, residual) = apply_models(x.view(), &y_num, &donors, &donor_cell, &models);

        let mut source: Vec<usize> = (0..n_scope).collect();
        let mut value = vec![0.0; n_scope];
        let mut noise = vec![0.0; n_scope];

        if method == ImputerMethod::Knn {
            let picked = nn_match_and_draw(
                x.view(),
                &donors,
                &donor_cell,
                &takers,
                &taker_cell,
                n_cells,
                w,
                &draw,
                n_donors,
            );
            for (&t, chosen) in takers.iter().zip(picked) {
                if let Some(d) = chosen {
                    source[t] = d;
                }
                if numeric {
                    value[t] = y_num[source[t]];
                }
            }
        } else if method == ImputerMethod::Pmm {
            let pred_d = predict_rows(x.view(), &donors, &donor_cell, &models.coef, k);
            let wanted = predict_rows(x.view(), &takers, &taker_cell, &models.coef, k);
            let d_ends = cell_bounds(&donor_cell, n_cells);
            let m = donors.len();
            let mut perm: Vec<usize> = (0..m).collect();
            for c in 0..n_cells {
                perm[d_ends[c]..d_ends[c + 1]].sort_by(|&a, &b| pred_d[a].total_cmp(&pred_d[b]));
            }
            let pred_sorted: Vec<f64> = perm.iter().map(|&i| pred_d[i]).collect();
            let d_sorted: Vec<usize> = perm.iter().map(|&i| donors[i]).collect();
            let w_sorted: Vec<f64> = d_sorted.iter().map(|&r| w[r]).collect();
            let mut max_abs_cell = vec![0.0f64; n_cells];
            for c in 0..n_cells {
                let mut mx = 0.0f64;
                for &v in &pred_sorted[d_ends[c]..d_ends[c + 1]] {
                    mx = mx.max(v.abs());
                }
                max_abs_cell[c] = mx;
            }
            let k_near = n_donors.max(1);
            let mut first = Vec::with_capacity(takers.len());
            let mut end = Vec::with_capacity(takers.len());
            let mut u_t = Vec::with_capacity(takers.len());
            for (i, (&t, &c)) in takers.iter().zip(&taker_cell).enumerate() {
                let a = d_ends[c];
                let b = d_ends[c + 1];
                let (s, e) = nearest_window(&pred_sorted[a..b], wanted[i], k_near, max_abs_cell[c]);
                first.push(a + s);
                end.push(a + e);
                u_t.push(draw[t]);
            }
            let picked = drawn_between(&w_sorted, &first, &end, &u_t);
            for (&t, at) in takers.iter().zip(picked) {
                if at >= 0 {
                    source[t] = d_sorted[at as usize];
                }
            }
        } else {
            let expected = predict_rows(x.view(), &takers, &taker_cell, &models.coef, k);
            let u_t: Vec<f64> = takers.iter().map(|&t| draw[t]).collect();
            let w_d: Vec<f64> = donors.iter().map(|&r| w[r]).collect();
            if method.from_donors() {
                let picked = drawn(&w_d, &donor_cell, n_cells, &u_t, &taker_cell);
                for (i, (&t, at)) in takers.iter().zip(picked).enumerate() {
                    if at >= 0 {
                        source[t] = donors[at as usize];
                    }
                    value[t] = y_num[source[t]];
                    noise[t] = value[t] - expected[i];
                }
            } else {
                if add_residual {
                    let (ord, picked) =
                        ranked_draw(&residual, &w_d, &donor_cell, n_cells, &u_t, &taker_cell);
                    for (&t, at) in takers.iter().zip(picked) {
                        if at >= 0 {
                            noise[t] = residual[ord[at as usize]];
                        }
                    }
                }
                for (i, &t) in takers.iter().enumerate() {
                    value[t] = expected[i] + noise[t];
                }
            }
        }

        Ok(Self {
            method,
            add_residual,
            n_donors,
            numeric,
            n_scope,
            n_cells,
            k,
            x,
            y_num,
            order,
            taker,
            donor_mask,
            draw,
            donors,
            donor_cell,
            takers,
            taker_cell,
            models,
            z,
            residual,
            source,
            value,
            noise,
        })
    }

    /// Generate uniform draws (and optional Bayesian bootstrap weights) from `seed`, then fit.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_from_seed(
        method: ImputerMethod,
        add_residual: bool,
        n_donors: usize,
        numeric: bool,
        x: Array2<f64>,
        y_num: Vec<f64>,
        order: Vec<i64>,
        cell: &[i64],
        n_cells: usize,
        taker: Vec<bool>,
        w: &[f64],
        seed: u64,
        bayesian_bootstrap: bool,
    ) -> IResult<Self> {
        let n_scope = y_num.len();
        if w.len() != n_scope {
            return Err(ImputationError::ShapeMismatch {
                detail: format!("weight length {} != scope length {n_scope}", w.len()),
            });
        }
        let mut rng = Rng::new(seed);
        let w_use: Vec<f64> = if bayesian_bootstrap {
            if method == ImputerMethod::Knn {
                abb_donor_weights(w, &taker, cell, &order, n_cells, &mut rng)
            } else {
                w.iter().map(|&wi| wi * rng.next_exp1()).collect()
            }
        } else {
            w.to_vec()
        };
        let draw: Vec<f64> = if method.is_stochastic(add_residual) {
            (0..n_scope).map(|_| rng.next_f64()).collect()
        } else {
            vec![0.0; n_scope]
        };
        Self::fit(
            method,
            add_residual,
            n_donors,
            numeric,
            x,
            y_num,
            order,
            cell,
            n_cells,
            taker,
            &w_use,
            draw,
        )
    }

    /// Run `n_imputations` Bayesian-bootstrap imputations in parallel on shared scope inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn impute_batch(
        method: ImputerMethod,
        add_residual: bool,
        n_donors: usize,
        numeric: bool,
        x: ArrayView2<'_, f64>,
        y_num: &[f64],
        order: &[i64],
        cell: &[i64],
        n_cells: usize,
        taker: &[bool],
        w: &[f64],
        n_imputations: usize,
        seed: u64,
    ) -> IResult<ImputeBatchOut> {
        let n_scope = y_num.len();
        validate_inputs(n_scope, x, y_num, order, cell, n_cells, taker, w, None)?;
        if n_imputations == 0 {
            return Err(ImputationError::InvalidParam {
                name: "n_imputations",
                detail: "must be >= 1".into(),
            });
        }
        let as_donors = method.from_donors();
        let taker_pos: Vec<usize> = (0..n_scope).filter(|&i| taker[i] && cell[i] >= 0).collect();
        let n_takers = taker_pos.len();
        let results: Vec<(Vec<f64>, Vec<usize>)> = (0..n_imputations)
            .into_par_iter()
            .map(|m| {
                let st = Self::fit_from_seed(
                    method,
                    add_residual,
                    n_donors,
                    numeric,
                    x.to_owned(),
                    y_num.to_vec(),
                    order.to_vec(),
                    cell,
                    n_cells,
                    taker.to_vec(),
                    w,
                    seed.wrapping_add(m as u64),
                    n_imputations > 1,
                )?;
                if as_donors {
                    let s: Vec<usize> = taker_pos.iter().map(|&t| st.source[t]).collect();
                    Ok((Vec::new(), s))
                } else {
                    let v: Vec<f64> = taker_pos.iter().map(|&t| st.value[t]).collect();
                    Ok((v, Vec::new()))
                }
            })
            .collect::<IResult<Vec<_>>>()?;

        if as_donors {
            let mut src = Array2::<usize>::zeros((n_imputations, n_takers));
            for (m, (_, s)) in results.into_iter().enumerate() {
                src.row_mut(m).assign(&ndarray::ArrayView1::from(&s));
            }
            Ok(ImputeBatchOut {
                values: None,
                source: Some(src),
                as_donors: true,
            })
        } else {
            let mut vals = Array2::<f64>::zeros((n_imputations, n_takers));
            for (m, (v, _)) in results.into_iter().enumerate() {
                vals.row_mut(m).assign(&ndarray::ArrayView1::from(&v));
            }
            Ok(ImputeBatchOut {
                values: Some(vals),
                source: None,
                as_donors: false,
            })
        }
    }

    /// Reimpute under replicate weight vector `w_scope` (with optional moved `x` and `cell`).
    pub fn reimpute_one(
        &self,
        w_scope: &[f64],
        moved: Option<(ArrayView2<'_, f64>, &[i64])>,
        redraw: bool,
    ) -> IResult<ReimputeOut> {
        if w_scope.len() != self.n_scope {
            return Err(ImputationError::ShapeMismatch {
                detail: format!(
                    "replicate weight length {} != scope length {}",
                    w_scope.len(),
                    self.n_scope
                ),
            });
        }

        let moved_arranged = if let Some((xm, cm)) = moved {
            if xm.nrows() != self.n_scope || xm.ncols() != self.k || cm.len() != self.n_scope {
                return Err(ImputationError::ShapeMismatch {
                    detail: format!("moved inputs must match ({}, {})", self.n_scope, self.k),
                });
            }
            if cm.iter().any(|&c| c >= self.n_cells as i64) {
                return Err(ImputationError::InvalidParam {
                    name: "cell",
                    detail: format!("cell code out of range 0..{}", self.n_cells),
                });
            }
            let use_y_order = self.numeric && !self.method.from_donors();
            let (d, dc, t, tc) = arrange_rows(
                &self.donor_mask,
                &self.taker,
                cm,
                &self.order,
                &self.y_num,
                use_y_order,
                self.n_cells,
            );
            let (zm, rm) = apply_models(xm, &self.y_num, &d, &dc, &self.models);
            Some((xm, d, dc, t, tc, zm, rm))
        } else {
            None
        };

        let view = match &moved_arranged {
            Some((xm, d, dc, t, tc, zm, rm)) => ReimputeView {
                x: *xm,
                donors: d,
                donor_cell: dc,
                takers: t,
                taker_cell: tc,
                z: zm.view(),
                residual: rm,
            },
            None => ReimputeView {
                x: self.x.view(),
                donors: &self.donors,
                donor_cell: &self.donor_cell,
                takers: &self.takers,
                taker_cell: &self.taker_cell,
                z: self.z.view(),
                residual: &self.residual,
            },
        };
        let ReimputeView {
            x,
            donors,
            donor_cell,
            takers,
            taker_cell,
            z,
            residual,
        } = view;

        let mut source = self.source.clone();
        let mut values = self.value.clone();
        // Rows outside known cells (when inputs moved) stay marked lost and keep full-sample values.
        let mut lost_row = vec![true; self.n_scope];
        let w_d: Vec<f64> = donors.iter().map(|&r| w_scope[r]).collect();
        let u_t: Vec<f64> = takers.iter().map(|&t| self.draw[t]).collect();
        let as_donors = self.method.from_donors() && redraw;

        if as_donors {
            if self.method == ImputerMethod::Knn {
                let picked = nn_match_and_draw(
                    x,
                    donors,
                    donor_cell,
                    takers,
                    taker_cell,
                    self.n_cells,
                    w_scope,
                    &self.draw,
                    self.n_donors,
                );
                for (&t, chosen) in takers.iter().zip(picked) {
                    if let Some(d) = chosen {
                        source[t] = d;
                        if self.numeric {
                            values[t] = self.y_num[d];
                        }
                        lost_row[t] = false;
                    } else {
                        lost_row[t] = true;
                    }
                }
            } else {
                let picked = drawn(&w_d, donor_cell, self.n_cells, &u_t, taker_cell);
                for (&t, at) in takers.iter().zip(picked) {
                    if at >= 0 {
                        source[t] = donors[at as usize];
                        lost_row[t] = false;
                    } else {
                        lost_row[t] = true;
                    }
                }
            }
        } else {
            let (coef, short) =
                refit_cells(self.method, &self.models, z, residual, donor_cell, &w_d)?;
            let expected = predict_rows(x, takers, taker_cell, &coef, self.k);
            let mut noise_t: Vec<f64> = takers.iter().map(|&t| self.noise[t]).collect();
            if self.add_residual && redraw {
                let pred_d = predict_rows(x, donors, donor_cell, &coef, self.k);
                let resid_d: Vec<f64> = donors
                    .iter()
                    .zip(pred_d)
                    .map(|(&r, p)| self.y_num[r] - p)
                    .collect();
                let (ord, picked) =
                    ranked_draw(&resid_d, &w_d, donor_cell, self.n_cells, &u_t, taker_cell);
                for (i, at) in picked.into_iter().enumerate() {
                    if at >= 0 {
                        noise_t[i] = resid_d[ord[at as usize]];
                    }
                }
            }
            for (i, (&t, &c)) in takers.iter().zip(taker_cell).enumerate() {
                values[t] = expected[i] + noise_t[i];
                lost_row[t] = short[c];
            }
        }

        let lost = (0..self.n_scope).any(|i| lost_row[i] && self.taker[i] && w_scope[i] > 0.0);
        Ok(ReimputeOut {
            values,
            source,
            as_donors,
            lost,
        })
    }

    /// Reimpute under `weights_2d` of shape `(n_reps, n_scope)` in parallel, returning taker rows only.
    pub fn reimpute_batch(
        &self,
        weights_2d: ArrayView2<'_, f64>,
        redraw: bool,
    ) -> IResult<ReimputeBatchOut> {
        if weights_2d.ncols() != self.n_scope {
            return Err(ImputationError::ShapeMismatch {
                detail: format!(
                    "replicate weights ncols {} != scope length {}",
                    weights_2d.ncols(),
                    self.n_scope
                ),
            });
        }
        let n_reps = weights_2d.nrows();
        let n_takers = self.takers.len();
        let as_donors = self.method.from_donors() && redraw;
        let outs: Vec<(Vec<f64>, Vec<usize>, bool)> = (0..n_reps)
            .into_par_iter()
            .map(|r| {
                let row = weights_2d.row(r);
                let out = match row.as_slice() {
                    Some(s) => self.reimpute_one(s, None, redraw)?,
                    None => {
                        let buf: Vec<f64> = row.iter().copied().collect();
                        self.reimpute_one(&buf, None, redraw)?
                    }
                };
                if as_donors {
                    let s: Vec<usize> = self.takers.iter().map(|&t| out.source[t]).collect();
                    Ok((Vec::new(), s, out.lost))
                } else {
                    let v: Vec<f64> = self.takers.iter().map(|&t| out.values[t]).collect();
                    Ok((v, Vec::new(), out.lost))
                }
            })
            .collect::<IResult<Vec<_>>>()?;

        let mut lost = Vec::with_capacity(n_reps);
        if as_donors {
            let mut src = Array2::<usize>::zeros((n_reps, n_takers));
            for (r, (_, s, l)) in outs.into_iter().enumerate() {
                src.row_mut(r).assign(&ndarray::ArrayView1::from(&s));
                lost.push(l);
            }
            Ok(ReimputeBatchOut {
                values: None,
                source: Some(src),
                as_donors: true,
                lost,
            })
        } else {
            let mut vals = Array2::<f64>::zeros((n_reps, n_takers));
            for (r, (v, _, l)) in outs.into_iter().enumerate() {
                vals.row_mut(r).assign(&ndarray::ArrayView1::from(&v));
                lost.push(l);
            }
            Ok(ReimputeBatchOut {
                values: Some(vals),
                source: None,
                as_donors: false,
                lost,
            })
        }
    }
}

/// Discrete Approximate Bayesian Bootstrap (Rubin & Schenker 1986) donor weights per cell.
/// Resamples positive-weight donors with replacement so ~37% drop out per imputation and k-NN
/// donor pools vary across imputations, while every cell keeps at least one positive-weight donor.
fn abb_donor_weights(
    w: &[f64],
    taker: &[bool],
    cell: &[i64],
    order: &[i64],
    n_cells: usize,
    rng: &mut Rng,
) -> Vec<f64> {
    let mut out = w.to_vec();
    let mut by_cell: Vec<Vec<usize>> = vec![Vec::new(); n_cells];
    for i in 0..w.len() {
        let c = cell[i];
        if !taker[i] && c >= 0 && (c as usize) < n_cells && w[i] > 0.0 {
            by_cell[c as usize].push(i);
        }
    }
    for mut pos in by_cell {
        let r = pos.len();
        if r <= 1 {
            continue;
        }
        pos.sort_unstable_by_key(|&i| (order[i], i));
        let mut counts = vec![0u64; r];
        for _ in 0..r {
            let pick = ((rng.next_f64() * (r as f64)) as usize).min(r - 1);
            counts[pick] += 1;
        }
        for (&row, &cnt) in pos.iter().zip(&counts) {
            out[row] = w[row] * (cnt as f64);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn weighted_cell_mean_matches_hand_calculation() {
        // Cell 0 donors: (10, w=1), (30, w=3) -> mean = 25.
        // Cell 1 donors: (50, w=2), (90, w=2) -> mean = 70.
        let x = array![[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]];
        let y = vec![10.0, 30.0, 0.0, 50.0, 90.0, 0.0];
        let order = vec![1, 2, 0, 3, 4, 0];
        let cell = vec![0, 0, 0, 1, 1, 1];
        let taker = vec![false, false, true, false, false, true];
        let w = vec![1.0, 3.0, 2.0, 2.0, 2.0, 4.0];
        let draw = vec![0.0; 6];
        let st = ImputerState::fit(
            ImputerMethod::Mean,
            false,
            0,
            true,
            x,
            y,
            order,
            &cell,
            2,
            taker,
            &w,
            draw,
        )
        .unwrap();
        assert_relative_eq!(st.value[2], 25.0, max_relative = 1e-12);
        assert_relative_eq!(st.value[5], 70.0, max_relative = 1e-12);

        // Replicate dropping donor 0 in cell 0 -> cell 0 mean becomes 30.
        let rep = st
            .reimpute_one(&[0.0, 4.0, 2.0, 2.0, 2.0, 4.0], None, false)
            .unwrap();
        assert_relative_eq!(rep.values[2], 30.0, max_relative = 1e-12);
        assert_relative_eq!(rep.values[5], 70.0, max_relative = 1e-12);
        assert!(!rep.lost);

        // Replicate dropping all donors in cell 0 -> keeps full-sample value and sets lost.
        let lost = st
            .reimpute_one(&[0.0, 0.0, 2.0, 2.0, 2.0, 4.0], None, false)
            .unwrap();
        assert_relative_eq!(lost.values[2], 25.0, max_relative = 1e-12);
        assert!(lost.lost);
    }

    #[test]
    fn ratio_imputation_and_zero_total_error() {
        let x = array![[2.0], [4.0], [3.0]];
        let y = vec![10.0, 30.0, 0.0];
        let st = ImputerState::fit(
            ImputerMethod::Ratio,
            false,
            0,
            true,
            x,
            y,
            vec![1, 2, 0],
            &[0, 0, 0],
            1,
            vec![false, false, true],
            &[1.0, 3.0, 2.0],
            vec![0.0; 3],
        )
        .unwrap();
        // (1*10 + 3*30) / (1*2 + 3*4) * 3 = 100 / 14 * 3
        assert_relative_eq!(st.value[2], 300.0 / 14.0, max_relative = 1e-12);

        // Zero denominator with taker must return Undetermined.
        let err = ImputerState::fit(
            ImputerMethod::Ratio,
            false,
            0,
            true,
            array![[0.0], [0.0], [3.0]],
            vec![10.0, 30.0, 0.0],
            vec![1, 2, 0],
            &[0, 0, 0],
            1,
            vec![false, false, true],
            &[1.0, 3.0, 2.0],
            vec![0.0; 3],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ImputationError::Undetermined { cell: 0, takers: 1 }
        ));
    }

    #[test]
    fn regression_with_collinear_column_and_unestimable_taker() {
        // y = 2 + 3*x1; x2 = 2*x1 (redundant).
        let x = array![
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 4.0],
            [1.0, 4.0, 8.0],
            [1.0, 3.0, 6.0],
        ];
        let y = vec![5.0, 8.0, 14.0, 0.0];
        let st = ImputerState::fit(
            ImputerMethod::Regression,
            false,
            0,
            true,
            x,
            y,
            vec![1, 2, 3, 0],
            &[0, 0, 0, 0],
            1,
            vec![false, false, false, true],
            &[1.0, 2.0, 1.0, 1.0],
            vec![0.0; 4],
        )
        .unwrap();
        assert_eq!(st.models.rank, vec![2]);
        assert_relative_eq!(st.value[3], 11.0, max_relative = 1e-12);

        // Taker breaks collinearity (x2 != 2*x1) -> Undetermined.
        let bad_x = array![
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 4.0],
            [1.0, 4.0, 8.0],
            [1.0, 3.0, 7.0],
        ];
        let err = ImputerState::fit(
            ImputerMethod::Regression,
            false,
            0,
            true,
            bad_x,
            vec![5.0, 8.0, 14.0, 0.0],
            vec![1, 2, 3, 0],
            &[0, 0, 0, 0],
            1,
            vec![false, false, false, true],
            &[1.0, 2.0, 1.0, 1.0],
            vec![0.0; 4],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ImputationError::Undetermined { cell: 0, takers: 1 }
        ));
    }

    #[test]
    fn pmm_picks_closest_donor_by_prediction() {
        // y = 10 * x; donors at x = 1, 2, 5, 10; taker at x = 4.8 -> closest donor is row 2 (x=5).
        let x = array![[1.0, 1.0], [1.0, 2.0], [1.0, 5.0], [1.0, 10.0], [1.0, 4.8]];
        let y = vec![10.0, 20.0, 50.0, 100.0, 0.0];
        let st = ImputerState::fit(
            ImputerMethod::Pmm,
            false,
            1,
            true,
            x,
            y,
            vec![1, 2, 3, 4, 0],
            &[0, 0, 0, 0, 0],
            1,
            vec![false, false, false, false, true],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.5],
        )
        .unwrap();
        assert_eq!(st.source[4], 2);
    }

    #[test]
    fn hotdeck_and_reimpute_batch_match_single_calls() {
        let x = array![[1.0], [1.0], [1.0], [1.0]];
        let y = vec![10.0, 30.0, 0.0, 0.0];
        let st = ImputerState::fit(
            ImputerMethod::Hotdeck,
            false,
            0,
            true,
            x,
            y,
            vec![1, 2, 0, 0],
            &[0, 0, 0, 0],
            1,
            vec![false, false, true, true],
            &[1.0, 3.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.2, 0.5],
        )
        .unwrap();
        // Weight shares: [0.25, 0.75] -> u=0.2 picks 0, u=0.5 picks 1.
        assert_eq!(st.source[2], 0);
        assert_eq!(st.source[3], 1);

        let reps = array![
            [3.0, 1.0, 1.0, 1.0], // shares [0.75, 0.25] -> both pick 0
            [0.0, 0.0, 1.0, 1.0], // no donors -> lost, keeps full-sample
        ];
        let batch = st.reimpute_batch(reps.view(), true).unwrap();
        let src = batch.source.unwrap();
        // Takers are rows 2 and 3, so batch columns 0 and 1 correspond to them.
        assert_eq!(src[[0, 0]], 0);
        assert_eq!(src[[0, 1]], 0);
        assert_eq!(src[[1, 0]], 0);
        assert_eq!(src[[1, 1]], 1);
        assert_eq!(batch.lost, vec![false, true]);
    }

    #[test]
    fn nn_matches_on_standardized_x_and_reimputes_positive_weight_donors() {
        // x1 has range ~1, x2 has range ~1000; standardization puts both on unit variance.
        let x = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1000.0],
            [1.0, 1000.0],
            [0.85, 100.0], // closest to (1.0, 0.0) = row 1; without row 1, closest to (0.0, 0.0) = row 0
        ];
        let y = vec![10.0, 20.0, 30.0, 40.0, 0.0];
        let st = ImputerState::fit(
            ImputerMethod::Knn,
            false,
            1,
            true,
            x,
            y,
            vec![1, 2, 3, 4, 0],
            &[0, 0, 0, 0, 0],
            1,
            vec![false, false, false, false, true],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.5],
        )
        .unwrap();
        assert_eq!(st.source[4], 1);
        assert_relative_eq!(st.value[4], 20.0, max_relative = 1e-12);

        // Zeroing row 1's replicate weight excludes it; next closest is row 0 (0.0, 0.0).
        let rep = st
            .reimpute_one(&[1.0, 0.0, 1.0, 1.0, 1.0], None, true)
            .unwrap();
        assert!(!rep.lost);
        assert_eq!(rep.source[4], 0);

        // Zeroing all donors marks replicate lost and keeps full-sample donor.
        let lost = st
            .reimpute_one(&[0.0, 0.0, 0.0, 0.0, 1.0], None, true)
            .unwrap();
        assert!(lost.lost);
        assert_eq!(lost.source[4], 1);
    }

    #[test]
    fn abb_donor_weights_preserves_cell_counts_and_drops_about_one_over_e() {
        let r = 200usize;
        let w: Vec<f64> = (0..r)
            .map(|i| if i == 0 { 0.0 } else { 1.0 + (i % 5) as f64 })
            .collect();
        let taker = vec![false; r];
        let cell: Vec<i64> = (0..r).map(|i| (i % 2) as i64).collect();
        let order: Vec<i64> = (0..r as i64).collect();
        let mut rng = Rng::new(7);
        let out = abb_donor_weights(&w, &taker, &cell, &order, 2, &mut rng);

        // Zero-weight donor stays zero; counts per cell sum to positive donors in that cell.
        assert_eq!(out[0], 0.0);
        let mut dropped = 0usize;
        for c in 0..2i64 {
            let mut sum_mult = 0.0;
            let mut pos_n = 0usize;
            for i in 0..r {
                if cell[i] == c && w[i] > 0.0 {
                    pos_n += 1;
                    let mult = out[i] / w[i];
                    assert!((mult - mult.round()).abs() < 1e-12);
                    sum_mult += mult;
                    if mult == 0.0 {
                        dropped += 1;
                    }
                }
            }
            assert_relative_eq!(sum_mult, pos_n as f64, max_relative = 1e-12);
        }
        let drop_rate = dropped as f64 / (r - 1) as f64;
        assert!(
            (0.25..0.50).contains(&drop_rate),
            "expected ~0.368 dropped, got {drop_rate}"
        );

        // Scaling weights by 10 scales ABB weights by 10 with the same seed.
        let w10: Vec<f64> = w.iter().map(|&v| v * 10.0).collect();
        let mut rng2 = Rng::new(7);
        let out10 = abb_donor_weights(&w10, &taker, &cell, &order, 2, &mut rng2);
        for (&a, &b) in out.iter().zip(&out10) {
            assert_relative_eq!(b, a * 10.0, max_relative = 1e-12);
        }
    }

    #[test]
    fn knn_mi_batch_varies_donor_pool_via_abb() {
        let x = array![[1.0], [2.0], [4.0], [7.0], [11.0], [16.0], [2.1]];
        let y = vec![10.0, 20.0, 40.0, 70.0, 110.0, 160.0, 0.0];
        let order = vec![0, 1, 2, 3, 4, 5, 6];
        let cell = vec![0i64; 7];
        let taker = vec![false, false, false, false, false, false, true];
        let w = vec![1.0; 7];
        let batch = ImputerState::impute_batch(
            ImputerMethod::Knn,
            false,
            1,
            true,
            x.view(),
            &y,
            &order,
            &cell,
            1,
            &taker,
            &w,
            40,
            42,
        )
        .unwrap();
        // With n_donors=1 and ABB, row 1 (x=2.0) drops out in ~37% of draws so other donors appear.
        let src = batch.source.unwrap();
        let picked: std::collections::HashSet<usize> = src.column(0).iter().copied().collect();
        assert!(picked.contains(&1));
        assert!(
            picked.len() >= 2,
            "expected ABB to vary nearest donor, got {picked:?}"
        );
    }
}
