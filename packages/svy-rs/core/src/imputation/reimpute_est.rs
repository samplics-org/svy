//! Fused replicate reimputation and point estimation in a single parallel pass over replicates.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::estimation::taylor::{SvyQuantileMethod, weighted_quantile};

use super::error::{IResult, ImputationError};
use super::imputer::ImputerState;

/// Which estimator to compute on each replicate's reimputed values.
#[derive(Debug, Clone)]
pub enum ReimputeEstKind {
    Mean,
    Total,
    Ratio,
    Prop {
        n_levels: usize,
    },
    FactorTotal {
        n_levels: usize,
    },
    Quantile {
        probs: Vec<f64>,
        method: SvyQuantileMethod,
    },
    /// `full_n[g]` is the full-sample active row count in group `g`, matching R's `n / (n - 1)`.
    Cov {
        full_n: Vec<f64>,
    },
    Corr,
}

impl ReimputeEstKind {
    fn cols_per_group(&self) -> usize {
        match self {
            Self::Mean | Self::Total | Self::Ratio | Self::Cov { .. } | Self::Corr => 1,
            Self::Prop { n_levels } | Self::FactorTotal { n_levels } => *n_levels,
            Self::Quantile { probs, .. } => probs.len(),
        }
    }
}

/// Optional binding of one variable to its fitted `ImputerState` and scope row positions.
pub struct ImputerRef<'a> {
    pub state: &'a ImputerState,
    pub scope: &'a [usize],
}

/// Output of `reimpute_estimate`: `(n_reps, k)` point estimates plus per-replicate lost flags.
#[derive(Debug, Clone)]
pub struct ReimputeEstOut {
    pub theta: Array2<f64>,
    pub lost_y: Vec<bool>,
    pub lost_x: Vec<bool>,
    pub lost_g: Vec<bool>,
}

pub(crate) fn reimpute_float(
    base: &[f64],
    imp: &ImputerRef<'_>,
    w_row: &[f64],
    redraw: bool,
    w_scope: &mut Vec<f64>,
    out: &mut Vec<f64>,
) -> IResult<bool> {
    w_scope.clear();
    w_scope.extend(imp.scope.iter().map(|&r| w_row[r]));
    let res = imp.state.reimpute_one(w_scope, None, redraw)?;
    out.clear();
    out.extend_from_slice(base);
    if res.as_donors {
        for &t in &imp.state.takers {
            let dst = imp.scope[t];
            let src = imp.scope[res.source[t]];
            out[dst] = base[src];
        }
    } else {
        for &t in &imp.state.takers {
            out[imp.scope[t]] = res.values[t];
        }
    }
    Ok(res.lost)
}

fn reimpute_codes(
    base: &[i64],
    imp: &ImputerRef<'_>,
    w_row: &[f64],
    redraw: bool,
    w_scope: &mut Vec<f64>,
    out: &mut Vec<i64>,
) -> IResult<bool> {
    w_scope.clear();
    w_scope.extend(imp.scope.iter().map(|&r| w_row[r]));
    let res = imp.state.reimpute_one(w_scope, None, redraw)?;
    out.clear();
    out.extend_from_slice(base);
    for &t in &imp.state.takers {
        let dst = imp.scope[t];
        let src = imp.scope[res.source[t]];
        out[dst] = base[src];
    }
    Ok(res.lost)
}

/// Reimpute and evaluate point estimates across all replicates in parallel.
#[allow(clippy::too_many_arguments)]
pub fn reimpute_estimate(
    kind: &ReimputeEstKind,
    n_groups: usize,
    y_f64: Option<&[f64]>,
    y_codes: Option<&[i64]>,
    x_f64: Option<&[f64]>,
    group_base: &[i64],
    in_domain: &[bool],
    rep_weights: ArrayView2<'_, f64>,
    y_imp: Option<ImputerRef<'_>>,
    x_imp: Option<ImputerRef<'_>>,
    g_imp: Option<ImputerRef<'_>>,
    same_yx: bool,
    same_yg: bool,
    redraw: bool,
) -> IResult<ReimputeEstOut> {
    let n_reps = rep_weights.nrows();
    let n_rows = rep_weights.ncols();
    if group_base.len() != n_rows
        || in_domain.len() != n_rows
        || y_f64.is_some_and(|a| a.len() != n_rows)
        || y_codes.is_some_and(|a| a.len() != n_rows)
        || x_f64.is_some_and(|a| a.len() != n_rows)
    {
        return Err(ImputationError::ShapeMismatch {
            detail: format!("all row arrays must have length {n_rows}"),
        });
    }
    if let ReimputeEstKind::Cov { full_n } = kind
        && full_n.len() != n_groups
    {
        return Err(ImputationError::ShapeMismatch {
            detail: format!("full_n length {} != n_groups {n_groups}", full_n.len()),
        });
    }

    let k = n_groups * kind.cols_per_group();
    let is_levels = matches!(
        kind,
        ReimputeEstKind::Prop { .. } | ReimputeEstKind::FactorTotal { .. }
    );

    let per_rep: Vec<(Vec<f64>, bool, bool, bool)> = (0..n_reps)
        .into_par_iter()
        .map(|r| -> IResult<(Vec<f64>, bool, bool, bool)> {
            let row_view = rep_weights.row(r);
            let w_owned: Vec<f64>;
            let w_row: &[f64] = match row_view.as_slice() {
                Some(s) => s,
                None => {
                    w_owned = row_view.iter().copied().collect();
                    &w_owned
                }
            };

            let mut w_scope = Vec::new();
            let mut y_f_buf = Vec::new();
            let mut y_c_buf = Vec::new();
            let mut x_f_buf = Vec::new();
            let mut g_buf = Vec::new();

            let mut lost_y = false;
            let mut lost_x = false;
            let mut lost_g = false;

            let y_f_slice: Option<&[f64]> = if is_levels {
                None
            } else if let Some(imp) = &y_imp {
                let base = y_f64.ok_or_else(|| ImputationError::InvalidParam {
                    name: "y_f64",
                    detail: "required for continuous estimator".into(),
                })?;
                lost_y = reimpute_float(base, imp, w_row, redraw, &mut w_scope, &mut y_f_buf)?;
                Some(&y_f_buf)
            } else {
                y_f64
            };

            let y_c_slice: Option<&[i64]> = if !is_levels {
                None
            } else if let Some(imp) = &y_imp {
                let base = y_codes.ok_or_else(|| ImputationError::InvalidParam {
                    name: "y_codes",
                    detail: "required for level estimator".into(),
                })?;
                lost_y = reimpute_codes(base, imp, w_row, redraw, &mut w_scope, &mut y_c_buf)?;
                Some(&y_c_buf)
            } else {
                y_codes
            };

            let x_f_slice: Option<&[f64]> = if same_yx {
                y_f_slice
            } else if let Some(imp) = &x_imp {
                let base = x_f64.ok_or_else(|| ImputationError::InvalidParam {
                    name: "x_f64",
                    detail: "required when x_imp is set".into(),
                })?;
                lost_x = reimpute_float(base, imp, w_row, redraw, &mut w_scope, &mut x_f_buf)?;
                Some(&x_f_buf)
            } else {
                x_f64
            };

            let g_slice: &[i64] = if same_yg && y_imp.is_some() {
                if let Some(imp) = &y_imp {
                    // Reuse y's donor draw to move group codes.
                    lost_g =
                        reimpute_codes(group_base, imp, w_row, redraw, &mut w_scope, &mut g_buf)?;
                    &g_buf
                } else {
                    group_base
                }
            } else if let Some(imp) = &g_imp {
                lost_g = reimpute_codes(group_base, imp, w_row, redraw, &mut w_scope, &mut g_buf)?;
                &g_buf
            } else {
                group_base
            };

            let mut est = vec![f64::NAN; k];
            match kind {
                ReimputeEstKind::Mean => {
                    let y = y_f_slice.expect("y_f64 required");
                    let mut sw = vec![0.0; n_groups];
                    let mut swy = vec![0.0; n_groups];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            let gu = g as usize;
                            sw[gu] += wi;
                            swy[gu] += wi * yi;
                        }
                    }
                    for g in 0..n_groups {
                        if sw[g] != 0.0 {
                            est[g] = swy[g] / sw[g];
                        }
                    }
                }
                ReimputeEstKind::Total => {
                    let y = y_f_slice.expect("y_f64 required");
                    est.fill(0.0);
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            est[g as usize] += wi * yi;
                        }
                    }
                }
                ReimputeEstKind::Ratio => {
                    let y = y_f_slice.expect("y_f64 required");
                    let x = x_f_slice.expect("x_f64 required");
                    let mut swy = vec![0.0; n_groups];
                    let mut swx = vec![0.0; n_groups];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let xi = x[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && xi.is_finite()
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            let gu = g as usize;
                            swy[gu] += wi * yi;
                            swx[gu] += wi * xi;
                        }
                    }
                    for g in 0..n_groups {
                        if swx[g] != 0.0 {
                            est[g] = swy[g] / swx[g];
                        }
                    }
                }
                ReimputeEstKind::Prop { n_levels } => {
                    let codes = y_c_slice.expect("y_codes required");
                    let nl = *n_levels;
                    let mut sw = vec![0.0; n_groups];
                    let mut swl = vec![0.0; n_groups * nl];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let c = codes[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && c >= 0
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            let gu = g as usize;
                            sw[gu] += wi;
                            if (c as usize) < nl {
                                swl[gu * nl + c as usize] += wi;
                            }
                        }
                    }
                    for g in 0..n_groups {
                        if sw[g] != 0.0 {
                            let inv = 1.0 / sw[g];
                            for l in 0..nl {
                                est[g * nl + l] = swl[g * nl + l] * inv;
                            }
                        }
                    }
                }
                ReimputeEstKind::FactorTotal { n_levels } => {
                    let codes = y_c_slice.expect("y_codes required");
                    let nl = *n_levels;
                    est.fill(0.0);
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let c = codes[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && c >= 0
                            && (c as usize) < nl
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            est[g as usize * nl + c as usize] += wi;
                        }
                    }
                }
                ReimputeEstKind::Quantile { probs, method } => {
                    let y = y_f_slice.expect("y_f64 required");
                    let np = probs.len();
                    let mut by_g: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_groups];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && wi > 0.0
                            && wi.is_finite()
                        {
                            by_g[g as usize].push((yi, wi));
                        }
                    }
                    for (g, pairs) in by_g.iter_mut().enumerate() {
                        if pairs.is_empty() {
                            continue;
                        }
                        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let total_w: f64 = pairs.iter().map(|p| p.1).sum();
                        if total_w <= 0.0 {
                            continue;
                        }
                        let mut y_s = Vec::with_capacity(pairs.len());
                        let mut cdf = Vec::with_capacity(pairs.len());
                        let mut cum = 0.0;
                        for &(yv, wv) in pairs.iter() {
                            cum += wv;
                            y_s.push(yv);
                            cdf.push(cum / total_w);
                        }
                        for (pi, &p) in probs.iter().enumerate() {
                            est[g * np + pi] = weighted_quantile(&y_s, &cdf, p, *method);
                        }
                    }
                }
                ReimputeEstKind::Cov { .. } | ReimputeEstKind::Corr => {
                    let y = y_f_slice.expect("y_f64 required");
                    let x = x_f_slice.expect("x_f64 required");
                    let mut sw = vec![0.0; n_groups];
                    let mut swy = vec![0.0; n_groups];
                    let mut swx = vec![0.0; n_groups];
                    let mut cnt = vec![0usize; n_groups];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let xi = x[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && xi.is_finite()
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            let gu = g as usize;
                            sw[gu] += wi;
                            swy[gu] += wi * yi;
                            swx[gu] += wi * xi;
                            cnt[gu] += 1;
                        }
                    }
                    let my: Vec<f64> = (0..n_groups)
                        .map(|g| if sw[g] > 0.0 { swy[g] / sw[g] } else { 0.0 })
                        .collect();
                    let mx: Vec<f64> = (0..n_groups)
                        .map(|g| if sw[g] > 0.0 { swx[g] / sw[g] } else { 0.0 })
                        .collect();
                    let mut sxy = vec![0.0; n_groups];
                    let mut syy = vec![0.0; n_groups];
                    let mut sxx = vec![0.0; n_groups];
                    for i in 0..n_rows {
                        if !in_domain[i] {
                            continue;
                        }
                        let g = g_slice[i];
                        let yi = y[i];
                        let xi = x[i];
                        let wi = w_row[i];
                        if g >= 0
                            && (g as usize) < n_groups
                            && yi.is_finite()
                            && xi.is_finite()
                            && wi != 0.0
                            && wi.is_finite()
                        {
                            let gu = g as usize;
                            let dy = yi - my[gu];
                            let dx = xi - mx[gu];
                            sxy[gu] += wi * dx * dy;
                            syy[gu] += wi * dy * dy;
                            sxx[gu] += wi * dx * dx;
                        }
                    }
                    match kind {
                        ReimputeEstKind::Cov { full_n } => {
                            for g in 0..n_groups {
                                if cnt[g] >= 2 && sw[g] > 0.0 && full_n[g] > 1.0 {
                                    est[g] = (sxy[g] / sw[g]) * (full_n[g] / (full_n[g] - 1.0));
                                }
                            }
                        }
                        ReimputeEstKind::Corr => {
                            for g in 0..n_groups {
                                if cnt[g] >= 2 && syy[g] > 0.0 && sxx[g] > 0.0 {
                                    est[g] = sxy[g] / (syy[g] * sxx[g]).sqrt();
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }

            Ok((est, lost_y, lost_x, lost_g))
        })
        .collect::<IResult<Vec<_>>>()?;

    let mut theta = Array2::<f64>::zeros((n_reps, k));
    let mut lost_y = Vec::with_capacity(n_reps);
    let mut lost_x = Vec::with_capacity(n_reps);
    let mut lost_g = Vec::with_capacity(n_reps);
    for (r, (row, ly, lx, lg)) in per_rep.into_iter().enumerate() {
        theta.row_mut(r).assign(&ndarray::ArrayView1::from(&row));
        lost_y.push(ly);
        lost_x.push(lx);
        lost_g.push(lg);
    }
    Ok(ReimputeEstOut {
        theta,
        lost_y,
        lost_x,
        lost_g,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imputation::ImputerMethod;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn fused_mean_reimputation_matches_hand_calculation() {
        // Donors: y=10 (w=1), y=30 (w=3) -> full mean=25; taker row 2 (w=2).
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
        let y_base = [10.0, 30.0, 25.0];
        let reps = array![
            [0.0, 4.0, 2.0], // donor 1 only -> imputed=30, overall mean=30
            [2.0, 2.0, 2.0], // equal donors -> imputed=20, overall mean=20
            [0.0, 0.0, 2.0], // lost donors -> keeps 25, overall mean=25
        ];
        let out = reimpute_estimate(
            &ReimputeEstKind::Mean,
            1,
            Some(&y_base),
            None,
            None,
            &[0, 0, 0],
            &[true, true, true],
            reps.view(),
            Some(ImputerRef {
                state: &st,
                scope: &[0, 1, 2],
            }),
            None,
            None,
            false,
            false,
            false,
        )
        .unwrap();
        assert_relative_eq!(out.theta[[0, 0]], 30.0, max_relative = 1e-12);
        assert_relative_eq!(out.theta[[1, 0]], 20.0, max_relative = 1e-12);
        assert_relative_eq!(out.theta[[2, 0]], 25.0, max_relative = 1e-12);
        assert_eq!(out.lost_y, vec![false, false, true]);
    }
}
