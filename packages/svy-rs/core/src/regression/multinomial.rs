//! Baseline-category (multinomial) logit by Newton-Raphson, with a design-based sandwich.
//!
//! - `log P(Y = j) / P(Y = b) = x'beta_j` for every level j but the base b, as Stata's `mlogit`.
//! - Parameters are stacked by level in code order, the base skipped; each block is the intercept (if any), then x.

use faer::Mat;
use polars::prelude::*;
use rayon::prelude::*;

use crate::estimation::calib_sweep::CalibSweep;
use crate::estimation::taylor::SingletonRule;
use crate::regression::error::{RResult, RegressionError};
use crate::regression::glm::{
    SEPARATION_RESOLUTION, Separation, check_lengths, check_rank, invert_matrix,
};
use crate::regression::ordinal::{
    Newton, ROW_CHUNK, design_vcov, maximize, over_row_chunks, values,
};

/// The fit's inputs that do not depend on the weights.
struct Prepared {
    n: usize,
    /// Columns per equation, the intercept first.
    k: usize,
    n_levels: usize,
    base: usize,
    intercept: bool,
    y: Vec<f64>,
    /// Column-major n x k.
    x: Vec<f64>,
    x_names: Vec<String>,
}

impl Prepared {
    /// Equations, J - 1.
    fn q(&self) -> usize {
        self.n_levels - 1
    }

    fn p(&self) -> usize {
        self.k * self.q()
    }

    /// Level `l`'s equation; None for the base.
    fn equation(&self, l: usize) -> Option<usize> {
        match l.cmp(&self.base) {
            std::cmp::Ordering::Less => Some(l),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(l - 1),
        }
    }

    fn level(&self, e: usize) -> usize {
        if e < self.base { e } else { e + 1 }
    }

    fn row(&self, i: usize, xi: &mut [f64]) {
        for (a, v) in xi.iter_mut().enumerate() {
            *v = self.x[a * self.n + i];
        }
    }
}

/// A weighting of the rows: the contributing rows' weights (mean 1) and level codes.
struct Weighted {
    w: Vec<f64>,
    codes: Vec<usize>,
    n_obs: usize,
}

pub struct MultinomialResult {
    /// By level in code order, the base skipped: the intercept (if any), then the predictors.
    pub params: Vec<f64>,
    /// Row-major p x p design-based covariance of `params`.
    pub cov_params: Vec<f64>,
    /// `-2 sum(w l) / mean(w)`.
    pub deviance: f64,
    pub iterations: u32,
    pub n_obs: usize,
    /// Whether the Newton step met the tolerance rather than exhausting `max_iter`.
    pub converged: bool,
    /// Set when the fit pushed some level's probability to 0 on some rows; the Gram is over `params`.
    pub separation: Option<Separation>,
}

pub struct MultinomialRepFit {
    pub params: Vec<f64>,
    pub iterations: u32,
    pub converged: bool,
    pub separation: Option<Separation>,
}

fn prepare(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    base: usize,
    intercept: bool,
) -> RResult<Prepared> {
    if n_levels < 3 {
        return Err(RegressionError::MultinomialLevels(n_levels));
    }
    if base >= n_levels {
        return Err(RegressionError::MultinomialBase { base, n_levels });
    }
    let n = y.len();
    let k = x_cols.len() + usize::from(intercept);
    let y_vals = values(y, "response")?;
    let mut x = Vec::with_capacity(n * k);
    let mut x_names = Vec::with_capacity(k);
    if intercept {
        x.extend(std::iter::repeat_n(1.0, n));
        x_names.push("intercept".to_string());
    }
    for s in x_cols {
        x.extend(values(s, "predictor")?);
        x_names.push(s.name().to_string());
    }
    Ok(Prepared {
        n,
        k,
        n_levels,
        base,
        intercept,
        y: y_vals,
        x,
        x_names,
    })
}

/// Rows outside the domain or without weight stay, with weight 0: the design is the full design's.
fn weigh(prep: &Prepared, weights: &Series, domain_mask: Option<&[bool]>) -> RResult<Weighted> {
    let raw = values(weights, "weight")?;
    let (n, k) = (prep.n, prep.k);
    let mut w = vec![0.0; n];
    let mut codes = vec![0usize; n];
    let mut level_w = vec![0.0; prep.n_levels];
    let mut n_obs = 0usize;
    for i in 0..n {
        if !raw[i].is_finite() {
            return Err(RegressionError::NonFinite {
                what: "weight".into(),
                row: i,
            });
        }
        if !domain_mask.is_none_or(|m| m[i]) || raw[i] <= 0.0 {
            continue;
        }
        let yi = prep.y[i];
        if !(yi >= 0.0 && yi.fract() == 0.0 && yi < prep.n_levels as f64) {
            return Err(RegressionError::MultinomialCode {
                row: i,
                value: yi,
                n_levels: prep.n_levels,
            });
        }
        for j in 0..k {
            if !prep.x[j * n + i].is_finite() {
                return Err(RegressionError::NonFinite {
                    what: format!("predictor '{}'", prep.x_names[j]),
                    row: i,
                });
            }
        }
        codes[i] = yi as usize;
        w[i] = raw[i];
        level_w[codes[i]] += raw[i];
        n_obs += 1;
    }

    let p = prep.p();
    if n_obs <= p {
        return Err(RegressionError::TooFewObservations { n_obs, k: p });
    }
    if let Some(level) = level_w.iter().position(|&s| s <= 0.0) {
        return Err(RegressionError::MultinomialEmptyLevel(level));
    }

    let scale = n_obs as f64 / level_w.iter().sum::<f64>();
    for wi in &mut w {
        *wi *= scale;
    }

    check_identified(prep, &w)?;
    Ok(Weighted { w, codes, n_obs })
}

/// Each equation's columns must be of full rank over the contributing rows.
fn check_identified(prep: &Prepared, w: &[f64]) -> RResult<()> {
    let k = prep.k;
    let partials = over_row_chunks(prep.n, |rows| {
        let mut acc = vec![0.0; k * k];
        let mut xi = vec![0.0; k];
        for i in rows {
            // Rows outside the fit may hold non-finite predictors, and 0 * NaN is NaN.
            if w[i] == 0.0 {
                continue;
            }
            prep.row(i, &mut xi);
            add_blocks(&mut acc, k, 1, |_, _| w[i], &xi);
        }
        acc
    });
    let gram = symmetric(&partials, 0, k);
    let names: Vec<Series> = prep
        .x_names
        .iter()
        .map(|nm| Series::new(nm.as_str().into(), [0.0f64]))
        .collect();
    check_rank(&gram, k, &names)
}

/// Adds `c(e, f) x x'` to block (e, f) of the row-major `acc`, upper triangle only.
fn add_blocks(acc: &mut [f64], k: usize, q: usize, c: impl Fn(usize, usize) -> f64, x: &[f64]) {
    let p = k * q;
    for e in 0..q {
        for f in e..q {
            let cef = c(e, f);
            if cef == 0.0 {
                continue;
            }
            for a in 0..k {
                let ca = cef * x[a];
                if ca == 0.0 {
                    continue;
                }
                let row = &mut acc[(e * k + a) * p + f * k..(e * k + a) * p + (f + 1) * k];
                let from = if e == f { a } else { 0 };
                for b in from..k {
                    row[b] += ca * x[b];
                }
            }
        }
    }
}

/// Row-major p x p from its upper triangle, summed over the chunks' partials.
fn symmetric(partials: &[Vec<f64>], offset: usize, p: usize) -> Mat<f64> {
    Mat::<f64>::from_fn(p, p, |a, b| {
        let (a, b) = (a.min(b), a.max(b));
        partials.iter().map(|acc| acc[offset + a * p + b]).sum()
    })
}

/// Row i's level probabilities into `pi`, by a softmax shifted by the largest score; returns `ln pi[level]`.
fn probabilities(prep: &Prepared, theta: &[f64], xi: &[f64], level: usize, pi: &mut [f64]) -> f64 {
    let k = prep.k;
    for (l, s) in pi.iter_mut().enumerate() {
        *s = prep.equation(l).map_or(0.0, |e| {
            xi.iter()
                .zip(&theta[e * k..(e + 1) * k])
                .map(|(x, b)| x * b)
                .sum()
        });
    }
    let top = pi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = pi.iter().map(|s| (s - top).exp()).sum();
    let log_norm = top + total.ln();
    let log_p = pi[level] - log_norm;
    for s in pi.iter_mut() {
        *s = (*s - log_norm).exp();
    }
    log_p
}

/// The weighted log-likelihood.
fn loglik(prep: &Prepared, wt: &Weighted, theta: &[f64]) -> f64 {
    let partials = over_row_chunks(prep.n, |rows| {
        let mut xi = vec![0.0; prep.k];
        let mut pi = vec![0.0; prep.n_levels];
        let mut ll = 0.0;
        for i in rows {
            if wt.w[i] == 0.0 {
                continue;
            }
            prep.row(i, &mut xi);
            ll += wt.w[i] * probabilities(prep, theta, &xi, wt.codes[i], &mut pi);
        }
        ll
    });
    partials.iter().sum()
}

/// Gradient and Hessian of the weighted log-likelihood; block (e, f) of -H is `sum w (pi_e [e = f] - pi_e pi_f) x x'`.
fn derivatives(prep: &Prepared, wt: &Weighted, theta: &[f64]) -> (Vec<f64>, Mat<f64>) {
    let (k, q, p) = (prep.k, prep.q(), prep.p());
    let partials = over_row_chunks(prep.n, |rows| {
        let mut acc = vec![0.0; p + p * p];
        let mut xi = vec![0.0; k];
        let mut pi = vec![0.0; prep.n_levels];
        let mut pe = vec![0.0; q];
        for i in rows {
            let wi = wt.w[i];
            if wi == 0.0 {
                continue;
            }
            prep.row(i, &mut xi);
            probabilities(prep, theta, &xi, wt.codes[i], &mut pi);
            let code = wt.codes[i];
            for (e, v) in pe.iter_mut().enumerate() {
                *v = pi[prep.level(e)];
            }
            let (grad, hess) = acc.split_at_mut(p);
            for e in 0..q {
                let resid = f64::from(u8::from(prep.level(e) == code)) - pe[e];
                for a in 0..k {
                    grad[e * k + a] += wi * resid * xi[a];
                }
            }
            let c = |e: usize, f: usize| {
                let diag = if e == f { pe[e] } else { 0.0 };
                -wi * (diag - pe[e] * pe[f])
            };
            add_blocks(hess, k, q, c, &xi);
        }
        acc
    });
    let grad = (0..p)
        .map(|a| partials.iter().map(|acc| acc[a]).sum())
        .collect();
    (grad, symmetric(&partials, p, p))
}

/// The null model's MLE: each intercept at the log ratio of its level's weighted share to the base's.
fn null_start(prep: &Prepared, wt: &Weighted) -> Vec<f64> {
    let mut theta = vec![0.0; prep.p()];
    if !prep.intercept {
        return theta;
    }
    let mut level_w = vec![0.0; prep.n_levels];
    for i in 0..prep.n {
        level_w[wt.codes[i]] += wt.w[i];
    }
    for e in 0..prep.q() {
        theta[e * prep.k] = (level_w[prep.level(e)] / level_w[prep.base]).ln();
    }
    theta
}

fn newton(
    prep: &Prepared,
    wt: &Weighted,
    start: Vec<f64>,
    tol: f64,
    max_iter: usize,
) -> RResult<Newton> {
    maximize(
        start,
        tol,
        max_iter,
        |t| loglik(prep, wt, t),
        |t| Ok(derivatives(prep, wt, t)),
        |_| true,
    )
}

/// Fit the baseline-category logit and its design-based covariance (Taylor linearisation).
#[allow(clippy::too_many_arguments)]
pub fn fit_multinomial(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    base: usize,
    intercept: bool,
    weights: &Series,
    strata: Option<&Series>,
    psu: Option<&Series>,
    fpc: Option<&Series>,
    domain_mask: Option<&[bool]>,
    tol: f64,
    max_iter: usize,
    calib: Option<&CalibSweep>,
    singleton: SingletonRule,
) -> RResult<MultinomialResult> {
    check_lengths(y, x_cols, weights, [strata, psu, fpc, None], domain_mask)?;
    let prep = prepare(y, x_cols, n_levels, base, intercept)?;
    let wt = weigh(&prep, weights, domain_mask)?;
    let fit = newton(&prep, &wt, null_start(&prep, &wt), tol, max_iter)?;

    let deviance = -2.0 * loglik(&prep, &wt, &fit.theta);
    let cov_params = design_vcov(
        &influence(&prep, &wt, &fit.theta, calib)?,
        prep.n,
        prep.p(),
        strata,
        psu,
        fpc,
        calib.is_some(),
        singleton,
        domain_mask,
    )?;
    let separation = separation_check(&prep, &wt, &fit.theta, deviance, tol);
    Ok(MultinomialResult {
        params: fit.theta,
        cov_params,
        deviance,
        iterations: fit.iterations,
        n_obs: wt.n_obs,
        converged: fit.converged,
        separation,
    })
}

/// Refit under each replicate weight from `start` (the full-sample fit).
#[allow(clippy::too_many_arguments)]
pub fn fit_multinomial_reps(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    base: usize,
    intercept: bool,
    rep_weights: &[Series],
    domain_mask: Option<&[bool]>,
    start: &[f64],
    tol: f64,
    max_iter: usize,
) -> RResult<Vec<RResult<MultinomialRepFit>>> {
    for w in rep_weights {
        check_lengths(y, x_cols, w, [None, None, None, None], domain_mask)?;
    }
    let prep = prepare(y, x_cols, n_levels, base, intercept)?;
    if start.len() != prep.p() {
        return Err(RegressionError::DimensionMismatch {
            what: "start",
            expected: prep.p(),
            got: start.len(),
        });
    }
    Ok(rep_weights
        .par_iter()
        .map(|w| {
            let wt = weigh(&prep, w, domain_mask)?;
            let fit = newton(&prep, &wt, start.to_vec(), tol, max_iter)?;
            let deviance = -2.0 * loglik(&prep, &wt, &fit.theta);
            Ok(MultinomialRepFit {
                separation: separation_check(&prep, &wt, &fit.theta, deviance, tol),
                params: fit.theta,
                iterations: fit.iterations,
                converged: fit.converged,
            })
        })
        .collect())
}

/// GLM's rule per level: level l of a row sits at probability 0 when the deviance it holds is below what the fit resolves.
///
/// Per level, not per row: a covariate level absent from one outcome separates with no row at probability 1.
/// A recession direction keeps every other contrast `x'(beta_y - beta_l)` fixed: the null space of their Gram, returned.
fn separation_check(
    prep: &Prepared,
    wt: &Weighted,
    theta: &[f64],
    deviance: f64,
    tol: f64,
) -> Option<Separation> {
    let (k, q, p) = (prep.k, prep.q(), prep.p());
    let resolution = SEPARATION_RESOLUTION * tol * (deviance + 0.1);
    // Sending pi_l to 0 multiplies the row's likelihood by 1 / (1 - pi_l).
    let at_boundary = |wi: f64, pi_l: f64| -2.0 * wi * (-pi_l).ln_1p() < resolution;

    let boundary_rows: usize = over_row_chunks(prep.n, |rows| {
        let mut xi = vec![0.0; k];
        let mut pi = vec![0.0; prep.n_levels];
        rows.filter(|&i| {
            let wi = wt.w[i];
            if wi == 0.0 {
                return false;
            }
            prep.row(i, &mut xi);
            probabilities(prep, theta, &xi, wt.codes[i], &mut pi);
            (0..prep.n_levels).any(|l| l != wt.codes[i] && at_boundary(wi, pi[l]))
        })
        .count()
    })
    .iter()
    .sum();
    if boundary_rows == 0 {
        return None;
    }

    let partials = over_row_chunks(prep.n, |rows| {
        let mut acc = vec![0.0; p * p];
        let mut xi = vec![0.0; k];
        let mut pi = vec![0.0; prep.n_levels];
        // The kept contrasts' sum of s s', with s = e_eq(y) - e_eq(l) over the equations.
        let mut c = vec![0.0; q * q];
        for i in rows {
            let wi = wt.w[i];
            if wi == 0.0 {
                continue;
            }
            prep.row(i, &mut xi);
            let code = wt.codes[i];
            probabilities(prep, theta, &xi, code, &mut pi);
            c.fill(0.0);
            for l in (0..prep.n_levels).filter(|&l| l != code && !at_boundary(wi, pi[l])) {
                let s = [(prep.equation(code), 1.0), (prep.equation(l), -1.0)];
                for (ea, sa) in s {
                    for (eb, sb) in s {
                        if let (Some(ea), Some(eb)) = (ea, eb) {
                            c[ea * q + eb] += sa * sb;
                        }
                    }
                }
            }
            add_blocks(&mut acc, k, q, |e, f| wi * c[e * q + f], &xi);
        }
        acc
    });
    let gram = symmetric(&partials, 0, p);
    Some(Separation {
        boundary_rows,
        gram: (0..p * p).map(|t| gram[(t / p, t % p)]).collect(),
    })
}

/// `U (-H)^-1`, column-major n x p: per-row weighted scores times the inverse information.
fn influence(
    prep: &Prepared,
    wt: &Weighted,
    theta: &[f64],
    calib: Option<&CalibSweep>,
) -> RResult<Vec<f64>> {
    let (n, k, q, p) = (prep.n, prep.k, prep.q(), prep.p());
    let (_, hess) = derivatives(prep, wt, theta);
    let info = Mat::<f64>::from_fn(p, p, |r, c| -hess[(r, c)]);
    let info_inv = invert_matrix(info.as_ref(), p)?;

    // Row i's score on equation e's block is w_i (1[y_i = level e] - pi_ie) x_i.
    let mut row_g = vec![0.0f64; n * q];
    row_g
        .par_chunks_mut(ROW_CHUNK * q)
        .enumerate()
        .for_each(|(c, chunk)| {
            let mut xi = vec![0.0; k];
            let mut pi = vec![0.0; prep.n_levels];
            for (r, g) in chunk.chunks_mut(q).enumerate() {
                let i = c * ROW_CHUNK + r;
                let wi = wt.w[i];
                if wi == 0.0 {
                    continue;
                }
                prep.row(i, &mut xi);
                let code = wt.codes[i];
                probabilities(prep, theta, &xi, code, &mut pi);
                for (e, ge) in g.iter_mut().enumerate() {
                    let l = prep.level(e);
                    *ge = wi * (f64::from(u8::from(l == code)) - pi[l]);
                }
            }
        });

    let mut influence = vec![0.0; n * p];
    influence
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(col, dst)| {
            let coef: Vec<f64> = (0..p).map(|a| info_inv[(a, col)]).collect();
            for (i, d) in dst.iter_mut().enumerate() {
                if wt.w[i] == 0.0 {
                    continue;
                }
                let mut v = 0.0;
                for (e, ge) in row_g[i * q..(i + 1) * q].iter().enumerate() {
                    let mut xb = 0.0;
                    for a in 0..k {
                        xb += prep.x[a * n + i] * coef[e * k + a];
                    }
                    v += ge * xb;
                }
                *d = v;
            }
        });
    if let Some(c) = calib {
        for col in 0..p {
            c.apply(&mut influence[col * n..(col + 1) * n]);
        }
    }
    Ok(influence)
}

#[cfg(test)]
#[allow(clippy::excessive_precision)] // as R prints them
mod tests {
    use super::*;
    use crate::estimation::calib_sweep::SweepKind;
    use approx::assert_relative_eq;
    use faer::Side;

    /// tests/golden/multinomial_r.R's data: 3 strata of 4 PSUs of 5 rows.
    const N: usize = 60;

    /// multinomial_r.R's `y4`.
    const Y4: [f64; N] = [
        0.0, 3.0, 1.0, 3.0, 1.0, 3.0, 3.0, 0.0, 3.0, 2.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0,
        2.0, 3.0, 0.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 1.0, 1.0, 2.0,
        3.0, 0.0, 1.0, 2.0, 3.0, 3.0, 0.0, 3.0, 2.0, 1.0, 0.0, 3.0, 2.0, 2.0, 0.0, 1.0, 2.0, 1.0,
        3.0, 1.0, 3.0, 3.0, 1.0, 3.0,
    ];

    fn idx(f: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..N).map(f).collect()
    }

    fn w() -> Vec<f64> {
        idx(|i| 1.0 + ((i * 7) % 5) as f64 / 2.0)
    }

    fn x1() -> Vec<f64> {
        idx(|i| ((i * 37) % 23) as f64 / 10.0 - 1.0)
    }

    fn x2() -> Vec<f64> {
        idx(|i| ((i * 11) % 7) as f64 / 4.0)
    }

    fn y3() -> Vec<f64> {
        Y4.iter().map(|&y| y.min(2.0)).collect()
    }

    /// Every sixth row; `ys` keeps them all out of level 1.
    fn g() -> Vec<f64> {
        idx(|i| f64::from(u8::from(i % 6 == 0)))
    }

    fn ys() -> Vec<f64> {
        idx(|i| {
            if i % 6 == 0 && Y4[i] == 1.0 {
                2.0
            } else {
                Y4[i]
            }
        })
    }

    /// `ys` with row 24 back at level 1: identified, until a replicate drops PSU 5.
    fn yr() -> Vec<f64> {
        let mut y = ys();
        y[24] = 1.0;
        y
    }

    fn psu_of(i: usize) -> i64 {
        (i / 5 + 1) as i64
    }

    fn stratum_of(i: usize) -> i64 {
        (i / 20 + 1) as i64
    }

    /// JKn replicate `r`: PSU r dropped, its stratum's three others weighted by 4/3.
    fn jkn(r: i64) -> Vec<f64> {
        let h = stratum_of((r as usize - 1) * 5);
        let w = w();
        idx(|i| match (psu_of(i) == r, stratum_of(i) == h) {
            (true, _) => 0.0,
            (false, true) => 4.0 / 3.0 * w[i],
            (false, false) => w[i],
        })
    }

    fn series(name: &str, v: &[f64]) -> Series {
        Series::new(name.into(), v)
    }

    /// Every input of `fit_multinomial`, defaulting to the stratified cluster design, J = 4, base 0.
    #[derive(Clone)]
    struct Inputs {
        y: Vec<f64>,
        x: Vec<Series>,
        n_levels: usize,
        base: usize,
        intercept: bool,
        w: Vec<f64>,
        strata: Option<Series>,
        psu: Option<Series>,
        mask: Option<Vec<bool>>,
        max_iter: usize,
    }

    impl Inputs {
        fn new() -> Self {
            Self {
                y: Y4.to_vec(),
                x: vec![series("x1", &x1()), series("x2", &x2())],
                n_levels: 4,
                base: 0,
                intercept: true,
                w: w(),
                strata: Some(Series::new(
                    "st".into(),
                    (0..N).map(stratum_of).collect::<Vec<_>>(),
                )),
                psu: Some(Series::new(
                    "psu".into(),
                    (0..N).map(psu_of).collect::<Vec<_>>(),
                )),
                mask: None,
                max_iter: 100,
            }
        }

        fn separating(y: Vec<f64>) -> Self {
            let mut inp = Self::new();
            inp.y = y;
            inp.x.push(series("g", &g()));
            inp
        }

        fn fit_with(&self, calib: Option<&CalibSweep>) -> RResult<MultinomialResult> {
            fit_multinomial(
                &series("y", &self.y),
                &self.x,
                self.n_levels,
                self.base,
                self.intercept,
                &series("w", &self.w),
                self.strata.as_ref(),
                self.psu.as_ref(),
                None,
                self.mask.as_deref(),
                1e-10,
                self.max_iter,
                calib,
                SingletonRule::NONE,
            )
        }

        fn fit(&self) -> RResult<MultinomialResult> {
            self.fit_with(None)
        }

        fn reps(
            &self,
            rep_weights: &[Vec<f64>],
            start: &[f64],
        ) -> RResult<Vec<RResult<MultinomialRepFit>>> {
            let reps: Vec<Series> = rep_weights
                .iter()
                .enumerate()
                .map(|(r, w)| series(&format!("r{r}"), w))
                .collect();
            fit_multinomial_reps(
                &series("y", &self.y),
                &self.x,
                self.n_levels,
                self.base,
                self.intercept,
                &reps,
                self.mask.as_deref(),
                start,
                1e-10,
                self.max_iter,
            )
        }

        /// Fitted probabilities, row-major n x J, from `params` alone.
        fn probabilities(&self, params: &[f64]) -> Vec<f64> {
            let cols: Vec<Vec<f64>> = self
                .x
                .iter()
                .map(|s| s.f64().unwrap().into_no_null_iter().collect())
                .collect();
            let k = cols.len() + usize::from(self.intercept);
            let j = self.n_levels;
            let mut out = Vec::with_capacity(N * j);
            for i in 0..N {
                let mut xi: Vec<f64> = if self.intercept { vec![1.0] } else { vec![] };
                xi.extend(cols.iter().map(|c| c[i]));
                let mut eq = 0;
                let scores: Vec<f64> = (0..j)
                    .map(|l| {
                        if l == self.base {
                            return 0.0;
                        }
                        let b = &params[eq * k..(eq + 1) * k];
                        eq += 1;
                        xi.iter().zip(b).map(|(x, b)| x * b).sum()
                    })
                    .collect();
                let total: f64 = scores.iter().map(|s| s.exp()).sum();
                out.extend(scores.iter().map(|s| s.exp() / total));
            }
            out
        }
    }

    fn ses(r: &MultinomialResult) -> Vec<f64> {
        let p = r.params.len();
        (0..p).map(|a| r.cov_params[a * p + a].sqrt()).collect()
    }

    fn assert_all_close(got: &[f64], want: &[f64], rel: f64) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_relative_eq!(*g, *w, max_relative = rel);
        }
    }

    /// The coefficients svy's `_not_identified` flags: unit vectors' weight in the normalized Gram's null space.
    fn not_identified(sep: &Separation) -> Vec<usize> {
        let p = (sep.gram.len() as f64).sqrt() as usize;
        let g = |a: usize, b: usize| sep.gram[a * p + b];
        let t: Vec<f64> = (0..p)
            .map(|a| {
                if g(a, a) > 0.0 {
                    1.0 / g(a, a).sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let normalized = Mat::<f64>::from_fn(p, p, |a, b| g(a, b) * t[a] * t[b]);
        let eig = normalized.self_adjoint_eigen(Side::Lower).unwrap();
        let (s, u) = (eig.S().column_vector(), eig.U());
        let null: Vec<usize> = (0..p).filter(|&c| s[c] < 1e-10).collect();
        (0..p)
            .filter(|&a| null.iter().map(|&c| u[(a, c)].powi(2)).sum::<f64>() > 1e-6)
            .collect()
    }

    #[test]
    fn derivatives_match_central_differences() {
        // Away from the optimum. With h = 1e-5 the O(h^2) truncation and the eps*|l|/h rounding are ~1e-9.
        let inp = Inputs::new();
        let prep = prepare(&series("y", &inp.y), &inp.x, 4, 2, true).unwrap();
        let wt = weigh(&prep, &series("w", &inp.w), None).unwrap();
        let theta = [0.4, -0.2, 0.3, 1.1, -0.7, 0.5, -0.3, 0.9, 0.2];
        let h = 1e-5;
        let (grad, hess) = derivatives(&prep, &wt, &theta);
        for a in 0..theta.len() {
            let mut up = theta;
            let mut dn = theta;
            up[a] += h;
            dn[a] -= h;
            let num_g = (loglik(&prep, &wt, &up) - loglik(&prep, &wt, &dn)) / (2.0 * h);
            assert!(
                (grad[a] - num_g).abs() < 1e-7 * (1.0 + grad[a].abs()),
                "g[{a}]"
            );
            let (g_up, _) = derivatives(&prep, &wt, &up);
            let (g_dn, _) = derivatives(&prep, &wt, &dn);
            for b in 0..theta.len() {
                let num_h = (g_up[b] - g_dn[b]) / (2.0 * h);
                assert!(
                    (hess[(a, b)] - num_h).abs() < 1e-7 * (1.0 + hess[(a, b)].abs()),
                    "H[{a},{b}]"
                );
            }
        }
    }

    #[test]
    fn null_model_puts_intercepts_at_log_share_ratios() {
        let mut inp = Inputs::new();
        inp.x = vec![];
        inp.base = 2;
        let r = inp.fit().unwrap();
        let share = |l: f64| {
            (0..N)
                .filter(|&i| Y4[i] == l)
                .map(|i| inp.w[i])
                .sum::<f64>()
        };
        let want: Vec<f64> = [0.0, 1.0, 3.0]
            .iter()
            .map(|&l| (share(l) / share(2.0)).ln())
            .collect();
        assert_all_close(&r.params, &want, 1e-14);
        // The start is the optimum: the first step is rounding.
        assert!(r.converged && r.iterations == 1);
    }

    /// (coef, SE, deviance) of tests/golden/multinomial_r.R.
    type Reference = (&'static [f64], &'static [f64], f64);

    fn assert_matches(r: &MultinomialResult, (coef, se, dev): Reference) {
        assert!(r.converged);
        assert!(r.separation.is_none());
        // Both sides are Newton to rounding; Stata's svy: mlogit agrees with them to 3e-14.
        assert_all_close(&r.params, coef, 1e-9);
        assert_all_close(&ses(r), se, 1e-9);
        assert_relative_eq!(r.deviance, dev, max_relative = 1e-12);
    }

    const MN4: Reference = (
        &[
            -0.45807265596474128,
            -0.36582811922876868,
            2.78977309783707206,
            -0.20628074556926845,
            2.13793571948717620,
            1.85337690250788567,
            -1.41093804046934679,
            1.70998498353990325,
            3.79114838599284809,
        ],
        &[
            0.96496470099810028,
            1.04619576830779004,
            1.43776974805054181,
            0.71492210374008069,
            0.65226703121973229,
            1.22840830315145122,
            1.11977686917647579,
            1.03773798921322213,
            1.39035864275429688,
        ],
        125.95208466731896,
    );

    #[test]
    fn stratified_cluster_fit_matches_r_and_stata() {
        let r = Inputs::new().fit().unwrap();
        assert_eq!(r.n_obs, N);
        assert_matches(&r, MN4);
        let cov = [
            0.931156874172353155,
            0.547932981725634094,
            -1.219500182355308660,
            0.307964447885075987,
            0.278582832310612982,
            -0.343771655835625856,
            0.540091100628734555,
            0.498706705828299512,
            -0.964691503261785321,
            0.547932981725634094,
            1.094525585625127251,
            -0.773700007563896341,
            0.214435724901449160,
            0.456198736179027176,
            -0.020456215600141880,
            0.069249517370718564,
            0.911506334798108164,
            -0.288871553134216974,
            -1.219500182355308660,
            -0.773700007563896341,
            2.067181848409318512,
            -0.535780934983003831,
            -0.395510678384309422,
            0.744447550909137612,
            -0.355488365234231496,
            -1.028974877973972690,
            1.484779007065117229,
            0.307964447885075987,
            0.214435724901449160,
            -0.535780934983003831,
            0.511113614416142670,
            0.252744371083768016,
            -0.805586009686883764,
            0.497975161966100144,
            0.231103175894070700,
            -0.870181295991851567,
            0.278582832310612982,
            0.456198736179027176,
            -0.395510678384309422,
            0.252744371083768016,
            0.425452280016203277,
            -0.392774793815344747,
            0.170653387930699396,
            0.432629153514632658,
            -0.380938460402203916,
            -0.343771655835625856,
            -0.020456215600141880,
            0.744447550909137612,
            -0.805586009686883764,
            -0.392774793815344747,
            1.508986959251427562,
            -0.724905828964094057,
            -0.218244475828604401,
            1.403673607650275157,
            0.540091100628734555,
            0.069249517370718564,
            -0.355488365234231496,
            0.497975161966100144,
            0.170653387930699396,
            -0.724905828964094057,
            1.253900236742670149,
            -0.283953995785059754,
            -1.110367667592362162,
            0.498706705828299512,
            0.911506334798108164,
            -1.028974877973972690,
            0.231103175894070700,
            0.432629153514632658,
            -0.218244475828604401,
            -0.283953995785059754,
            1.076900134256301378,
            -0.365903684831972498,
            -0.964691503261785321,
            -0.288871553134216974,
            1.484779007065117229,
            -0.870181295991851567,
            -0.380938460402203916,
            1.403673607650275157,
            -1.110367667592362162,
            -0.365903684831972498,
            1.933097155481570573,
        ];
        assert_all_close(&r.cov_params, &cov, 1e-9);
    }

    const MN3: [(usize, Reference, [f64; 6]); 2] = [
        (
            0,
            (
                &[
                    -0.382971601329275213,
                    -0.294052403844464461,
                    2.661203531974605241,
                    -0.011430369025855839,
                    1.956267742812572097,
                    2.811351559402561762,
                ],
                &[
                    0.88786319572726280,
                    0.97339880711120674,
                    1.27359325555531999,
                    0.75010961514014984,
                    0.78451283520931803,
                    1.24317368895383473,
                ],
                83.44765871039138,
            ),
            [
                -0.3318292831966674350,
                -0.0090748959009523435,
                2.7020137721021897370,
                0.0635986274803064383,
                1.9359419475737271732,
                2.7095503352283691889,
            ],
        ),
        (
            2,
            (
                &[
                    0.011430369025855992,
                    -1.956267742812571431,
                    -2.811351559402562206,
                    -0.371541232303419844,
                    -2.250320146657036613,
                    -0.150148027427956104,
                ],
                &[
                    0.75010961514015018,
                    0.78451283520931847,
                    1.24317368895383429,
                    0.77714201381719017,
                    0.55811155396358436,
                    0.92019580775309218,
                ],
                83.447658710391366,
            ),
            [
                -0.063598627480305758,
                -1.935941947573726729,
                -2.709550335228370521,
                -0.464069696721079616,
                -2.171772853253868263,
                -0.049784967813209596,
            ],
        ),
    ];

    #[test]
    fn three_levels_with_the_base_at_either_end_are_not_binary_logits() {
        for (base, want, binary) in MN3 {
            let mut inp = Inputs::new();
            inp.y = y3();
            inp.n_levels = 3;
            inp.base = base;
            let r = inp.fit().unwrap();
            assert_matches(&r, want);
            // glm on the rows at the base or the equation's level: the same target, another estimator.
            for eq in 0..2 {
                for a in [1, 2] {
                    let (got, bin) = (r.params[eq * 3 + a], binary[eq * 3 + a]);
                    assert!(
                        (got - bin).abs() > 1e-3 * bin.abs().max(1.0),
                        "base {base} eq {eq} slope {a}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_intercept_matches_noconstant() {
        let mut inp = Inputs::new();
        inp.intercept = false;
        assert_matches(
            &inp.fit().unwrap(),
            (
                &[
                    -0.17833844194211534,
                    2.10415574952332385,
                    2.52398940162550556,
                    1.30988715996545868,
                    1.74871637141317549,
                    2.30687466952434628,
                ],
                &[
                    0.90651006806923973,
                    0.60081043445505011,
                    0.79053435958420271,
                    0.63300961080124762,
                    0.76979728854309171,
                    0.64846792950776777,
                ],
                129.55754164318759,
            ),
        );
    }

    #[test]
    fn domain_keeps_the_full_design() {
        let mut inp = Inputs::new();
        inp.mask = Some((0..N).map(|i| i % 4 != 0).collect());
        let r = inp.fit().unwrap();
        assert_eq!(r.n_obs, 45);
        assert_matches(
            &r,
            (
                &[
                    -0.63061569160597664,
                    -0.27095791389877072,
                    3.27467688894487274,
                    -0.54470259726089876,
                    2.26772509286290624,
                    2.03473821266159272,
                    -2.84632462560906241,
                    1.90581669658959929,
                    5.42497412797159662,
                ],
                &[
                    1.06266799307234794,
                    1.22657519269151338,
                    1.76734936052904068,
                    0.73165757103932849,
                    1.14329915964908246,
                    1.94504177583564575,
                    1.15390720843439110,
                    1.19661772289686508,
                    1.55566194179260786,
                ],
                86.062812201054115,
            ),
        );
    }

    #[test]
    fn poststratified_matches_r_and_stata() {
        // postStratify(des, ~r, Freq = c(80, 45)), r = (i %% 3 == 0).
        let cells: Vec<u32> = (0..N).map(|i| u32::from(i % 3 == 0)).collect();
        let w = w();
        let cell_w = |c: u32| (0..N).filter(|&i| cells[i] == c).map(|i| w[i]).sum::<f64>();
        let pop = [80.0, 45.0];
        let ps_w = idx(|i| w[i] * pop[cells[i] as usize] / cell_w(cells[i]));
        let calib = CalibSweep::new(
            SweepKind::Cells,
            vec![cells],
            vec![2],
            vec![],
            w,
            ps_w.clone(),
            true,
        );
        let mut inp = Inputs::new();
        inp.w = ps_w;
        let r = inp.fit_with(Some(&calib)).unwrap();
        assert_matches(
            &r,
            (
                &[
                    -0.50500782540254863,
                    -0.39355278227255486,
                    2.91395774301070842,
                    -0.24036892407992086,
                    2.09551322940889495,
                    1.98101791756484702,
                    -1.44078549017225610,
                    1.71716994032252845,
                    3.89525057148292042,
                ],
                &[
                    0.98189234500824629,
                    1.05958823539948810,
                    1.55276162617917812,
                    0.72023456044593903,
                    0.60488252407373289,
                    1.26358283819762995,
                    1.10931003989721710,
                    1.04719780194260226,
                    1.43869247827568825,
                ],
                125.63347561946723,
            ),
        );
    }

    /// Row-major map from the parameters under base `from` to those under base `to`: beta'_l = beta_l - beta_to.
    fn rebase(j: usize, k: usize, from: usize, to: usize) -> Mat<f64> {
        let q = j - 1;
        let eq = |base: usize, l: usize| (l != base).then(|| if l < base { l } else { l - 1 });
        let mut m = Mat::<f64>::zeros(q * k, q * k);
        for l in (0..j).filter(|&l| l != to) {
            let row = eq(to, l).unwrap();
            for a in 0..k {
                if let Some(c) = eq(from, l) {
                    m[(row * k + a, c * k + a)] += 1.0;
                }
                if let Some(c) = eq(from, to) {
                    m[(row * k + a, c * k + a)] -= 1.0;
                }
            }
        }
        m
    }

    #[test]
    fn the_base_changes_only_the_parametrisation() {
        let base0 = Inputs::new();
        let ref_fit = base0.fit().unwrap();
        let p = ref_fit.params.len();
        let cov0 = Mat::<f64>::from_fn(p, p, |a, b| ref_fit.cov_params[a * p + b]);
        for base in [1, 3] {
            let mut inp = Inputs::new();
            inp.base = base;
            let r = inp.fit().unwrap();
            assert_all_close(
                &inp.probabilities(&r.params),
                &base0.probabilities(&ref_fit.params),
                1e-10,
            );
            assert_relative_eq!(r.deviance, ref_fit.deviance, max_relative = 1e-12);
            let m = rebase(4, 3, 0, base);
            let moved: Vec<f64> = (0..p)
                .map(|a| (0..p).map(|b| m[(a, b)] * ref_fit.params[b]).sum())
                .collect();
            assert_all_close(&r.params, &moved, 1e-9);
            // The sandwich is equivariant: the covariance moves by the same linear map.
            let cov = &m * &cov0 * m.transpose();
            let want: Vec<f64> = (0..p * p).map(|t| cov[(t / p, t % p)]).collect();
            assert_all_close(&r.cov_params, &want, 1e-9);
        }
    }

    #[test]
    fn replicate_refits_match_r() {
        let inp = Inputs::new();
        let full = inp.fit().unwrap();
        let want = [
            [
                -0.837274983762462455,
                -0.481979116778959493,
                3.044516873640085830,
                -0.020763116632161408,
                2.061076401656532386,
                1.626170523062781204,
                -1.379457159860425275,
                1.562416087069097070,
                3.652292981811485983,
            ],
            [
                -0.40196082686108553,
                -0.46348508001203559,
                2.42302018186764201,
                -0.29026284880816494,
                2.05255193039982053,
                1.97431164858750452,
                -1.93286415935284728,
                1.85776774211035733,
                3.93552075105038712,
            ],
        ];
        let fits = inp.reps(&[jkn(1), jkn(7)], &full.params).unwrap();
        for (got, want) in fits.into_iter().zip(want) {
            let got = got.unwrap();
            assert!(got.converged && got.separation.is_none());
            assert_all_close(&got.params, &want, 1e-9);
        }
    }

    #[test]
    fn rescaling_the_weights_changes_nothing() {
        let base = Inputs::new().fit().unwrap();
        let mut inp = Inputs::new();
        inp.w = inp.w.iter().map(|w| 7.3 * w).collect();
        let scaled = inp.fit().unwrap();
        assert_all_close(&scaled.params, &base.params, 1e-10);
        assert_all_close(&scaled.cov_params, &base.cov_params, 1e-9);
        assert_relative_eq!(scaled.deviance, base.deviance, max_relative = 1e-12);
    }

    #[test]
    fn stacked_copies_spanning_many_chunks_match_one_copy() {
        // Same strata and PSU labels in every copy: scores and information scale alike.
        let copies = 100;
        assert!(copies * N > 2 * ROW_CHUNK);
        let tile = |s: &Series| {
            let mut out = s.clone();
            for _ in 1..copies {
                out.append(s).unwrap();
            }
            out.rechunk()
        };
        let one = Inputs::new();
        let base = one.fit().unwrap();
        let stacked = fit_multinomial(
            &tile(&series("y", &one.y)),
            &one.x.iter().map(tile).collect::<Vec<_>>(),
            4,
            0,
            true,
            &tile(&series("w", &one.w)),
            Some(&tile(one.strata.as_ref().unwrap())),
            Some(&tile(one.psu.as_ref().unwrap())),
            None,
            None,
            1e-10,
            100,
            None,
            SingletonRule::NONE,
        )
        .unwrap();
        assert_eq!(stacked.n_obs, copies * N);
        assert_all_close(&stacked.params, &base.params, 1e-10);
        assert_all_close(&stacked.cov_params, &base.cov_params, 1e-9);
        assert_relative_eq!(
            stacked.deviance,
            copies as f64 * base.deviance,
            max_relative = 1e-12
        );
    }

    #[test]
    fn non_finite_predictors_outside_the_fit_are_ignored() {
        let mask: Vec<bool> = (0..N).map(|i| i % 4 != 0).collect();
        let mut x1 = x1();
        let mut inp = Inputs::new();
        x1[0] = f64::NAN;
        x1[1] = f64::INFINITY;
        inp.w[1] = 0.0;
        inp.mask = Some(mask.clone());
        let clean = inp.clone();
        inp.x[0] = series("x1", &x1);
        let (got, want) = (inp.fit().unwrap(), clean.fit().unwrap());
        assert_eq!(got.params, want.params);
        assert_eq!(got.cov_params, want.cov_params);
    }

    #[test]
    fn stopping_at_max_iter_reports_not_converged() {
        let mut inp = Inputs::new();
        inp.max_iter = 1;
        let r = inp.fit().unwrap();
        assert!(!r.converged);
        assert_eq!(r.iterations, 1);
        assert!(r.params.iter().chain(&r.cov_params).all(|v| v.is_finite()));
    }

    fn fit_err(inp: &Inputs) -> RegressionError {
        inp.fit().err().expect("the fit should fail")
    }

    #[test]
    fn a_code_outside_the_levels_raises_naming_the_row() {
        for bad in [4.0, -1.0, 1.5, f64::NAN] {
            let mut inp = Inputs::new();
            inp.y[6] = bad;
            let e = fit_err(&inp);
            assert!(
                matches!(
                    e,
                    RegressionError::MultinomialCode {
                        row: 6,
                        n_levels: 4,
                        ..
                    }
                ),
                "{e}"
            );
            assert!(e.to_string().contains("row 6"), "{e}");
            assert_eq!(crate::errors::Coded::code(&e), "INVALID_VALUE");
        }
    }

    #[test]
    fn a_level_without_weight_raises_naming_it() {
        let mut inp = Inputs::new();
        inp.n_levels = 5;
        let e = fit_err(&inp);
        assert!(
            matches!(e, RegressionError::MultinomialEmptyLevel(4)),
            "{e}"
        );
        assert!(e.to_string().contains("level 4"), "{e}");
        assert_eq!(crate::errors::Coded::code(&e), "INSUFFICIENT_OBSERVATIONS");
        // In the domain: level 0 only on rows outside it.
        let mut inp = Inputs::new();
        inp.mask = Some(Y4.iter().map(|&y| y != 0.0).collect());
        assert!(matches!(
            fit_err(&inp),
            RegressionError::MultinomialEmptyLevel(0)
        ));
    }

    #[test]
    fn fewer_than_three_levels_raises() {
        for n_levels in [0, 1, 2] {
            let mut inp = Inputs::new();
            inp.y = Y4.iter().map(|&y| y.min(1.0)).collect();
            inp.n_levels = n_levels;
            let e = fit_err(&inp);
            assert!(
                matches!(e, RegressionError::MultinomialLevels(l) if l == n_levels),
                "{e}"
            );
            assert_eq!(crate::errors::Coded::code(&e), "INVALID_VALUE");
        }
    }

    #[test]
    fn a_base_outside_the_levels_raises() {
        let mut inp = Inputs::new();
        inp.base = 4;
        let e = fit_err(&inp);
        assert!(
            matches!(
                e,
                RegressionError::MultinomialBase {
                    base: 4,
                    n_levels: 4
                }
            ),
            "{e}"
        );
        assert_eq!(
            e.to_string(),
            "multinomial base level 4 is not a level code in 0..4"
        );
    }

    #[test]
    fn a_constant_predictor_is_aliased_with_the_intercept_only() {
        let mut inp = Inputs::new();
        inp.x.push(series("flat", &[2.0; N]));
        let e = fit_err(&inp);
        assert!(
            matches!(&e, RegressionError::RankDeficient(c) if c == "'flat'"),
            "{e}"
        );
        // Without an intercept it is one.
        inp.intercept = false;
        assert!(inp.fit().unwrap().converged);
    }

    #[test]
    fn too_few_rows_for_the_parameters_raises() {
        let mut inp = Inputs::new();
        // Nine parameters: rows 0..9 hold every level.
        inp.mask = Some((0..N).map(|i| i < 9).collect());
        assert!(matches!(
            inp.fit(),
            Err(RegressionError::TooFewObservations { n_obs: 9, k: 9 })
        ));
    }

    #[test]
    fn a_non_finite_or_null_input_raises_naming_it() {
        let mut weight = Inputs::new();
        weight.w[3] = f64::NAN;
        let mut predictor = Inputs::new();
        let mut bad = x2();
        bad[5] = f64::INFINITY;
        predictor.x[1] = series("x2", &bad);
        for (inp, what, row) in [(weight, "weight", 3), (predictor, "predictor 'x2'", 5)] {
            let e = fit_err(&inp);
            assert!(
                matches!(&e, RegressionError::NonFinite { what: got, row: r } if got == what && *r == row),
                "{e}"
            );
            assert_eq!(crate::errors::Coded::code(&e), "NON_FINITE_INPUT");
        }
        let with_null: Vec<Option<f64>> = (0..N).map(|i| (i != 2).then_some(Y4[i])).collect();
        let e = fit_multinomial(
            &Series::new("y".into(), with_null),
            &[],
            4,
            0,
            true,
            &series("w", &w()),
            None,
            None,
            None,
            None,
            1e-10,
            100,
            None,
            SingletonRule::NONE,
        )
        .err()
        .expect("a null response");
        assert!(
            matches!(&e, RegressionError::NullValues { what: "response", col } if col == "y"),
            "{e}"
        );
    }

    #[test]
    fn a_start_of_the_wrong_length_raises_shape_mismatch() {
        let e = Inputs::new()
            .reps(&[w()], &[0.0; 6])
            .err()
            .expect("6 of 9 parameters");
        assert_eq!(e.to_string(), "start has length 6, expected 9");
    }

    #[test]
    fn a_failed_replicate_leaves_the_others() {
        let inp = Inputs::new();
        let full = inp.fit().unwrap();
        let w = w();
        let starved = idx(|i| if Y4[i] == 2.0 { 0.0 } else { w[i] });
        let out = inp.reps(&[w.clone(), starved], &full.params).unwrap();
        assert!(matches!(
            out[1].as_ref().err(),
            Some(RegressionError::MultinomialEmptyLevel(2))
        ));
        assert_all_close(&out[0].as_ref().unwrap().params, &full.params, 1e-10);
    }

    #[test]
    fn identified_fits_carry_no_separation_record() {
        for base in 0..4 {
            let mut inp = Inputs::new();
            inp.base = base;
            assert!(inp.fit().unwrap().separation.is_none());
        }
    }

    /// The separated g coefficients: x1, x2, then g in each block of four.
    fn g_coefs(equations: &[usize]) -> Vec<usize> {
        equations.iter().map(|e| e * 4 + 3).collect()
    }

    #[test]
    fn a_covariate_level_absent_from_an_outcome_separates_only_its_coefficient() {
        // No g row at level 1: beta_(1, g) runs to -infinity, and no row reaches probability 1.
        let inp = Inputs::separating(ys());
        let r = inp.fit().unwrap();
        assert!(!r.converged);
        let sep = r.separation.as_ref().expect("separated");
        assert_eq!(sep.boundary_rows, N / 6);
        assert_eq!(not_identified(sep), g_coefs(&[0]));
        // multinomial_r.R's limit, level 1 held at probability 0 on the g rows; its 0 is the dropped coefficient.
        let limit = [
            0.0053851573585569548,
            -0.1792029118700945167,
            2.5856882571393491332,
            0.0000000000000000000,
            -0.1321123633217449189,
            1.8993634369581504640,
            2.2850773498095384717,
            -0.5359168259168102244,
            -1.2617501899079492933,
            1.8880403744901743668,
            3.8766971716598339626,
            -1.1580200331062673325,
        ];
        for a in (0..12).filter(|&a| a != 3) {
            assert_relative_eq!(r.params[a], limit[a], max_relative = 1e-8);
        }
        assert!(r.params[3] < -50.0);
    }

    #[test]
    fn an_absent_base_separates_every_equation_but_not_their_contrasts() {
        let base0 = Inputs::separating(ys());
        let r0 = base0.fit().unwrap();
        let mut base1 = Inputs::separating(ys());
        base1.base = 1;
        let r1 = base1.fit().unwrap();
        let sep = r1.separation.as_ref().expect("separated");
        assert_eq!(sep.boundary_rows, N / 6);
        assert_eq!(not_identified(sep), g_coefs(&[0, 1, 2]));
        // Both limits predict alike; the g rows' level 1 sits at 0 in each.
        let (p0, p1) = (
            base0.probabilities(&r0.params),
            base1.probabilities(&r1.params),
        );
        for (a, b) in p0.iter().zip(&p1) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn a_covariate_level_held_in_one_outcome_puts_its_rows_at_probability_one() {
        let y = idx(|i| if i % 6 == 0 { 3.0 } else { Y4[i] });
        let r = Inputs::separating(y).fit().unwrap();
        let sep = r.separation.as_ref().expect("separated");
        assert_eq!(sep.boundary_rows, N / 6);
        assert_eq!(not_identified(sep), g_coefs(&[0, 1, 2]));
    }

    #[test]
    fn a_replicate_that_drops_the_last_row_at_a_level_separates() {
        let inp = Inputs::separating(yr());
        let full = inp.fit().unwrap();
        assert!(full.converged && full.separation.is_none());
        assert_all_close(
            &full.params,
            &[
                -0.018575370488867718,
                -0.015212500687214799,
                2.673396549986886583,
                -1.959402939229993867,
                0.024205417721549174,
                1.880049591284900679,
                2.082148949769973001,
                -1.059658513240286482,
                -1.186533262217292162,
                1.808097390719665576,
                3.834566104143402043,
                -1.346776266924956111,
            ],
            1e-9,
        );

        let reps = inp.reps(&[jkn(5), jkn(1)], &full.params).unwrap();
        let separated = reps[0].as_ref().unwrap();
        assert!(!separated.converged);
        let sep = separated
            .separation
            .as_ref()
            .expect("PSU 5 held the g row at level 1");
        assert_eq!(not_identified(sep), g_coefs(&[0]));
        let limit = [
            -0.58149481654380575,
            -0.90766052261297736,
            3.61466560054188069,
            0.00000000000000000,
            -0.17875324381451785,
            1.80544794070539227,
            2.22880946832862659,
            -0.62800286270828587,
            -1.17220370396866036,
            1.27001338876289904,
            4.17347807716827290,
            -0.80855297918402680,
        ];
        for a in (0..12).filter(|&a| a != 3) {
            assert_relative_eq!(separated.params[a], limit[a], max_relative = 1e-8);
        }
        let other = reps[1].as_ref().unwrap();
        assert!(other.converged && other.separation.is_none());
        assert_all_close(
            &other.params,
            &[
                -0.422048967860436164,
                0.016209162762449159,
                2.954321427879746054,
                -1.802831070075401554,
                0.093286771880511918,
                1.821233757296353062,
                2.085231591219808500,
                -0.844254799185681803,
                -1.271083117161174947,
                1.767802034915805898,
                3.813591761694733240,
                -1.091330375953006415,
            ],
            1e-9,
        );
    }
}
