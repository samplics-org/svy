//! Cumulative-link (ordinal) regression by Newton-Raphson, with R `svyolr`'s design-based sandwich.
//!
//! - `P(Y <= j) = F(kappa_j - eta)`, `eta = x'beta + offset`; no intercept column: the J-1 cut points are the intercepts.
//! - Links are MASS::polr's: `cloglog` is `1 - exp(-exp(q))`. R svyolr's "cloglog" fits what is `loglog` here.

use std::f64::consts::PI;
use std::ops::Range;
use std::str::FromStr;

use faer::prelude::Solve;
use faer::{Mat, Side};
use polars::prelude::*;
use rayon::prelude::*;

use crate::categorical::ranktest::probit;
use crate::estimation::calib_sweep::CalibSweep;
use crate::estimation::taylor::SingletonRule;
use crate::regression::error::{RResult, RegressionError};
use crate::regression::glm::{
    SEPARATION_RESOLUTION, Separation, check_lengths, check_rank, design_codes,
    design_vcov_of_totals, invert_matrix, norm_cdf,
};

/// Past this `exp` overflows; the CDFs are flat there anyway.
const EXP_MAX: f64 = 700.0;

/// Step halvings before a Newton step is given up.
const MAX_HALVINGS: usize = 60;

/// Rows per parallel chunk; partials are added in chunk order, so results do not depend on the thread count.
pub(super) const ROW_CHUNK: usize = 2048;

pub(super) fn over_row_chunks<T: Send>(n: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
    (0..n.div_ceil(ROW_CHUNK))
        .into_par_iter()
        .map(|c| f(c * ROW_CHUNK..((c + 1) * ROW_CHUNK).min(n)))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrdinalLink {
    Logit,
    Probit,
    Cloglog,
    Loglog,
    Cauchit,
}

impl FromStr for OrdinalLink {
    type Err = RegressionError;

    fn from_str(s: &str) -> RResult<Self> {
        match s.to_lowercase().as_str() {
            "logit" => Ok(Self::Logit),
            "probit" => Ok(Self::Probit),
            "cloglog" => Ok(Self::Cloglog),
            "loglog" => Ok(Self::Loglog),
            "cauchit" => Ok(Self::Cauchit),
            _ => Err(RegressionError::UnsupportedLink(s.to_string())),
        }
    }
}

impl OrdinalLink {
    fn cdf(self, t: f64) -> f64 {
        match self {
            Self::Logit => logistic(t),
            Self::Probit => norm_cdf(t),
            Self::Cloglog => -(-t.min(EXP_MAX).exp()).exp_m1(),
            Self::Loglog => (-(-t).min(EXP_MAX).exp()).exp(),
            Self::Cauchit => cauchy_cdf(t),
        }
    }

    /// `1 - F(t)` without the cancellation of subtracting from 1.
    fn sf(self, t: f64) -> f64 {
        match self {
            Self::Logit => logistic(-t),
            Self::Probit => norm_cdf(-t),
            Self::Cloglog => (-t.min(EXP_MAX).exp()).exp(),
            Self::Loglog => -(-(-t).min(EXP_MAX).exp()).exp_m1(),
            Self::Cauchit => cauchy_cdf(-t),
        }
    }

    fn pdf(self, t: f64) -> f64 {
        match self {
            Self::Logit => logistic(t) * logistic(-t),
            Self::Probit => (-0.5 * t * t).exp() / (2.0 * PI).sqrt(),
            Self::Cloglog => (t - t.min(EXP_MAX).exp()).exp(),
            Self::Loglog => (-t - (-t).min(EXP_MAX).exp()).exp(),
            Self::Cauchit => 1.0 / (PI * (1.0 + t * t)),
        }
    }

    /// `f'(t)`.
    fn dpdf(self, t: f64) -> f64 {
        match self {
            Self::Logit => self.pdf(t) * (logistic(-t) - logistic(t)),
            Self::Probit => -t * self.pdf(t),
            Self::Cloglog => self.pdf(t) * (1.0 - t.min(EXP_MAX).exp()),
            Self::Loglog => self.pdf(t) * ((-t).min(EXP_MAX).exp() - 1.0),
            Self::Cauchit => {
                let d = 1.0 + t * t;
                -2.0 * t / (PI * d * d)
            }
        }
    }

    /// The tail mass no fit pushes an edge below: cauchit's curvature, ~t^-3, is rounding past t ~ eps^(-1/3).
    fn tail_floor(self) -> f64 {
        match self {
            Self::Cauchit => 10.0 * f64::EPSILON.cbrt() / PI,
            _ => 0.0,
        }
    }

    /// `F^-1(p)`, for starting values only.
    fn quantile(self, p: f64) -> f64 {
        match self {
            Self::Logit => (p / (1.0 - p)).ln(),
            Self::Probit => probit(p),
            Self::Cloglog => (-(-p).ln_1p()).ln(),
            Self::Loglog => -(-p.ln()).ln(),
            Self::Cauchit => (PI * (p - 0.5)).tan(),
        }
    }
}

fn logistic(t: f64) -> f64 {
    if t >= 0.0 {
        1.0 / (1.0 + (-t).exp())
    } else {
        let e = t.exp();
        e / (1.0 + e)
    }
}

/// As R's pcauchy: `0.5 + atan(t)/pi` cancels in the tails, `atan(1/t)` does not.
fn cauchy_cdf(t: f64) -> f64 {
    if t.abs() > 1.0 {
        let a = (1.0 / t).atan() / PI;
        if t > 0.0 { 1.0 - a } else { -a }
    } else {
        0.5 + t.atan() / PI
    }
}

/// One row's log-probability and its derivatives in (eta, upper cut, lower cut).
#[derive(Debug, Clone, Copy, Default)]
struct RowTerms {
    log_p: f64,
    g_eta: f64,
    g_up: f64,
    g_lo: f64,
    h_eta_eta: f64,
    h_eta_up: f64,
    h_eta_lo: f64,
    h_up_up: f64,
    h_lo_lo: f64,
    h_up_lo: f64,
}

/// `lo`/`up` are `kappa_{y-1} - eta` and `kappa_y - eta`, None for -inf/+inf; None back when P is 0.
fn row_terms(link: OrdinalLink, lo: Option<f64>, up: Option<f64>) -> Option<RowTerms> {
    let p = match (lo, up) {
        (None, Some(a)) => link.cdf(a),
        (Some(b), None) => link.sf(b),
        // Both in the upper tail: the difference of survivals keeps the digits.
        (Some(b), Some(a)) if b > 0.0 => link.sf(b) - link.sf(a),
        (Some(b), Some(a)) => link.cdf(a) - link.cdf(b),
        (None, None) => 1.0,
    };
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN takes this branch on purpose
    if !(p > 0.0) {
        return None;
    }
    let (fa, dfa) = up.map_or((0.0, 0.0), |a| (link.pdf(a), link.dpdf(a)));
    let (fb, dfb) = lo.map_or((0.0, 0.0), |b| (link.pdf(b), link.dpdf(b)));

    // Derivatives of P; l = ln P gives g = P'/P and h = P''/P - g g'.
    let g_up = fa / p;
    let g_lo = -fb / p;
    let g_eta = (fb - fa) / p;
    Some(RowTerms {
        log_p: p.ln(),
        g_eta,
        g_up,
        g_lo,
        h_eta_eta: (dfa - dfb) / p - g_eta * g_eta,
        h_eta_up: -dfa / p - g_eta * g_up,
        h_eta_lo: dfb / p - g_eta * g_lo,
        h_up_up: dfa / p - g_up * g_up,
        h_lo_lo: -dfb / p - g_lo * g_lo,
        h_up_lo: -g_up * g_lo,
    })
}

/// The fit's inputs that do not depend on the weights.
#[derive(Clone)]
struct Prepared {
    n: usize,
    k: usize,
    /// Cut points, J - 1.
    q: usize,
    link: OrdinalLink,
    y: Vec<f64>,
    /// Column-major n x k.
    x: Vec<f64>,
    offset: Vec<f64>,
    x_names: Vec<String>,
}

/// A weighting of the rows: the contributing rows' weights (mean 1) and level codes.
struct Weighted {
    w: Vec<f64>,
    codes: Vec<usize>,
    n_obs: usize,
}

pub(super) struct Newton {
    pub(super) theta: Vec<f64>,
    pub(super) iterations: u32,
    pub(super) converged: bool,
}

pub struct OrdinalResult {
    /// beta (k), then the J-1 cut points.
    pub params: Vec<f64>,
    /// Row-major p x p design-based covariance of `params`.
    pub cov_params: Vec<f64>,
    /// `-2 sum(w l) / mean(w)`, R svyolr's deviance.
    pub deviance: f64,
    pub iterations: u32,
    pub n_obs: usize,
    /// Whether the Newton step met the tolerance rather than exhausting `max_iter`.
    pub converged: bool,
    /// Set when the fit pushed rows to probability 1; the Gram is over beta, then the cut points.
    pub separation: Option<Separation>,
}

pub struct OrdinalRepFit {
    pub params: Vec<f64>,
    pub iterations: u32,
    pub converged: bool,
    pub separation: Option<Separation>,
}

/// The parallel-lines test's binary fits, `Y <= j` against `Y > j` with the ordinal link, one per cut.
pub struct ParallelResult {
    /// Cut by cut: beta (k), then the cut's kappa.
    pub params: Vec<f64>,
    /// Row-major joint design-based covariance of `params`, (J-1)(k+1) square.
    pub cov_params: Vec<f64>,
    pub iterations: Vec<u32>,
    pub n_obs: usize,
    pub converged: Vec<bool>,
    /// Per cut, over that cut's beta and kappa.
    pub separation: Vec<Option<Separation>>,
}

pub struct ParallelRepFit {
    pub params: Vec<f64>,
    pub converged: Vec<bool>,
    pub separation: Vec<Option<Separation>>,
}

pub(super) fn values(s: &Series, what: &'static str) -> RResult<Vec<f64>> {
    let cast = s.cast(&DataType::Float64)?;
    let ca = cast.f64()?;
    if ca.null_count() > 0 {
        return Err(RegressionError::NullValues {
            what,
            col: s.name().to_string(),
        });
    }
    Ok(ca.iter().map(|v| v.unwrap_or(0.0)).collect())
}

fn prepare(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    offset: Option<&Series>,
    link_str: &str,
) -> RResult<Prepared> {
    let link: OrdinalLink = link_str.parse()?;
    if n_levels < 2 {
        return Err(RegressionError::OrdinalLevels(n_levels));
    }
    let n = y.len();
    let k = x_cols.len();
    let y_vals = values(y, "response")?;
    let mut x = Vec::with_capacity(n * k);
    for s in x_cols {
        x.extend(values(s, "predictor")?);
    }
    let offset_vals = match offset {
        Some(s) => values(s, "offset")?,
        None => vec![0.0; n],
    };
    Ok(Prepared {
        n,
        k,
        q: n_levels - 1,
        link,
        y: y_vals,
        x,
        offset: offset_vals,
        x_names: x_cols.iter().map(|s| s.name().to_string()).collect(),
    })
}

/// Rows outside the domain or without weight stay, with weight 0: the design is the full design's.
fn weigh(prep: &Prepared, weights: &Series, domain_mask: Option<&[bool]>) -> RResult<Weighted> {
    let raw = values(weights, "weight")?;
    let (n, k) = (prep.n, prep.k);
    let mut w = vec![0.0; n];
    let mut codes = vec![0usize; n];
    let mut level_w = vec![0.0; prep.q + 1];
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
        if !(yi >= 0.0 && yi.fract() == 0.0 && yi < (prep.q + 1) as f64) {
            return Err(RegressionError::OrdinalCode {
                row: i,
                value: yi,
                n_levels: prep.q + 1,
            });
        }
        if !prep.offset[i].is_finite() {
            return Err(RegressionError::NonFinite {
                what: "offset".into(),
                row: i,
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

    let p = k + prep.q;
    if n_obs <= p {
        return Err(RegressionError::TooFewObservations { n_obs, k: p });
    }
    if let Some(level) = level_w.iter().position(|&s| s <= 0.0) {
        return Err(RegressionError::OrdinalEmptyLevel(level));
    }

    // Mean 1 over the contributing rows, which is also R's deviance scale.
    let scale = n_obs as f64 / level_w.iter().sum::<f64>();
    for wi in &mut w {
        *wi *= scale;
    }

    check_identified(prep, &w)?;
    Ok(Weighted { w, codes, n_obs })
}

/// A column constant over the contributing rows, or collinear with others, is not identified next to the cut points.
fn check_identified(prep: &Prepared, w: &[f64]) -> RResult<()> {
    let (n, m) = (prep.n, prep.k + 1);
    let col = |j: usize, i: usize| if j == 0 { 1.0 } else { prep.x[(j - 1) * n + i] };
    let partials = over_row_chunks(n, |rows| {
        let mut acc = vec![0.0; m * m];
        for i in rows {
            // Rows outside the fit may hold non-finite predictors, and 0 * NaN is NaN.
            if w[i] == 0.0 {
                continue;
            }
            for a in 0..m {
                let wa = w[i] * col(a, i);
                for b in a..m {
                    acc[a * m + b] += wa * col(b, i);
                }
            }
        }
        acc
    });
    let mut gram = Mat::<f64>::zeros(m, m);
    for acc in &partials {
        for a in 0..m {
            for b in a..m {
                gram[(a, b)] += acc[a * m + b];
            }
        }
    }
    for a in 0..m {
        for b in 0..a {
            gram[(a, b)] = gram[(b, a)];
        }
    }
    let mut names = vec![Series::new("cut points".into(), [0.0f64])];
    names.extend(
        prep.x_names
            .iter()
            .map(|nm| Series::new(nm.as_str().into(), [0.0f64])),
    );
    check_rank(&gram, m, &names)
}

fn eta(prep: &Prepared, beta: &[f64], i: usize) -> f64 {
    let mut e = prep.offset[i];
    for (j, b) in beta.iter().enumerate() {
        e += prep.x[j * prep.n + i] * b;
    }
    e
}

/// Row i's terms at theta; None when the row's probability is 0.
fn terms_at(prep: &Prepared, theta: &[f64], code: usize, i: usize) -> Option<RowTerms> {
    let (k, q) = (prep.k, prep.q);
    let e = eta(prep, &theta[..k], i);
    let lo = (code > 0).then(|| theta[k + code - 1] - e);
    let up = (code < q).then(|| theta[k + code] - e);
    row_terms(prep.link, lo, up)
}

/// The weighted log-likelihood, -inf when a contributing row has probability 0.
fn loglik(prep: &Prepared, wt: &Weighted, theta: &[f64]) -> f64 {
    let partials = over_row_chunks(prep.n, |rows| {
        let mut ll = 0.0;
        for i in rows {
            if wt.w[i] == 0.0 {
                continue;
            }
            match terms_at(prep, theta, wt.codes[i], i) {
                Some(t) => ll += wt.w[i] * t.log_p,
                None => return f64::NEG_INFINITY,
            }
        }
        ll
    });
    partials.iter().sum()
}

/// Gradient and Hessian of the weighted log-likelihood, ordered [beta..., kappa...].
fn derivatives(prep: &Prepared, wt: &Weighted, theta: &[f64]) -> RResult<(Vec<f64>, Mat<f64>)> {
    let (n, k) = (prep.n, prep.k);
    let p = k + prep.q;
    // Each chunk's gradient, then its row-major Hessian.
    let partials = over_row_chunks(n, |rows| -> RResult<Vec<f64>> {
        let mut acc = vec![0.0; p + p * p];
        let (grad, hess) = acc.split_at_mut(p);
        for i in rows {
            let wi = wt.w[i];
            if wi == 0.0 {
                continue;
            }
            let code = wt.codes[i];
            let t = terms_at(prep, theta, code, i).ok_or(RegressionError::NonFiniteCoefficients)?;
            let up = (code < prep.q).then_some(k + code);
            let lo = (code > 0).then(|| k + code - 1);
            let xi = |a: usize| prep.x[a * n + i];

            for a in 0..k {
                grad[a] += wi * t.g_eta * xi(a);
                for b in a..k {
                    hess[a * p + b] += wi * t.h_eta_eta * xi(a) * xi(b);
                }
                if let Some(u) = up {
                    hess[a * p + u] += wi * t.h_eta_up * xi(a);
                }
                if let Some(l) = lo {
                    hess[a * p + l] += wi * t.h_eta_lo * xi(a);
                }
            }
            if let Some(u) = up {
                grad[u] += wi * t.g_up;
                hess[u * p + u] += wi * t.h_up_up;
            }
            if let Some(l) = lo {
                grad[l] += wi * t.g_lo;
                hess[l * p + l] += wi * t.h_lo_lo;
            }
            if let (Some(u), Some(l)) = (up, lo) {
                hess[l * p + u] += wi * t.h_up_lo;
            }
        }
        Ok(acc)
    });
    let mut grad = vec![0.0; p];
    let mut hess = Mat::<f64>::zeros(p, p);
    for acc in partials {
        let acc = acc?;
        for (g, a) in grad.iter_mut().zip(&acc[..p]) {
            *g += a;
        }
        for a in 0..p {
            for b in a..p {
                hess[(a, b)] += acc[p + a * p + b];
            }
        }
    }
    // Filled above the diagonal only (lo < up and beta before kappa).
    for a in 0..p {
        for b in 0..a {
            hess[(a, b)] = hess[(b, a)];
        }
    }
    Ok((grad, hess))
}

/// Solve `-H d = g`, and whether it took a ridge: only where -H is not positive definite (cauchit is not log-concave).
fn newton_direction(hess: &Mat<f64>, grad: &[f64]) -> RResult<(Vec<f64>, bool)> {
    let p = grad.len();
    let scale = (0..p).map(|j| hess[(j, j)].abs()).fold(1.0, f64::max);
    let mut ridge = 0.0;
    for _ in 0..30 {
        let a = Mat::<f64>::from_fn(p, p, |r, c| {
            -hess[(r, c)] + if r == c { ridge } else { 0.0 }
        });
        if let Ok(llt) = a.llt(Side::Lower) {
            let mut rhs = Mat::<f64>::from_fn(p, 1, |r, _| grad[r]);
            llt.solve_in_place(rhs.as_mut());
            let d: Vec<f64> = (0..p).map(|r| rhs[(r, 0)]).collect();
            if d.iter().all(|v| v.is_finite()) {
                return Ok((d, ridge > 0.0));
            }
        }
        ridge = if ridge == 0.0 {
            1e-8 * scale
        } else {
            ridge * 10.0
        };
    }
    Err(RegressionError::InfoNotInvertible)
}

fn cuts_ordered(theta: &[f64], k: usize) -> bool {
    theta[k..].windows(2).all(|c| c[0] < c[1])
}

/// The null model's MLE when there is no offset: F(kappa_j) = the weighted share at or below level j.
fn null_start(prep: &Prepared, wt: &Weighted) -> Vec<f64> {
    let mut level_w = vec![0.0; prep.q + 1];
    for i in 0..prep.n {
        level_w[wt.codes[i]] += wt.w[i];
    }
    let total: f64 = level_w.iter().sum();
    let mut theta = vec![0.0; prep.k];
    let mut cum = 0.0;
    for lw in &level_w[..prep.q] {
        cum += lw;
        theta.push(prep.link.quantile(cum / total));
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
        |t| derivatives(prep, wt, t),
        |t| cuts_ordered(t, prep.k),
    )
}

/// Newton steps, halved while a candidate is not `admissible` or lowers the log-likelihood.
pub(super) fn maximize(
    start: Vec<f64>,
    tol: f64,
    max_iter: usize,
    loglik: impl Fn(&[f64]) -> f64,
    derivatives: impl Fn(&[f64]) -> RResult<(Vec<f64>, Mat<f64>)>,
    admissible: impl Fn(&[f64]) -> bool,
) -> RResult<Newton> {
    let mut theta = start;
    let mut ll = loglik(&theta);
    if !ll.is_finite() || !admissible(&theta) {
        return Err(RegressionError::NonFiniteCoefficients);
    }
    let mut iterations = 0u32;
    let mut converged = false;

    for _ in 0..max_iter {
        let (grad, hess) = derivatives(&theta)?;
        let (dir, ridged) = newton_direction(&hess, &grad)?;

        // Near the optimum the gain is below rounding, so a rounding-sized loss is not a failed step.
        let slack = 1e-12 * (1.0 + ll.abs());
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..MAX_HALVINGS {
            let cand: Vec<f64> = theta.iter().zip(&dir).map(|(t, d)| t + step * d).collect();
            if admissible(&cand) {
                let cand_ll = loglik(&cand);
                if cand_ll.is_finite() && cand_ll >= ll - slack {
                    accepted = Some((cand, cand_ll));
                    break;
                }
            }
            step *= 0.5;
        }
        let Some((cand, cand_ll)) = accepted else {
            break;
        };
        iterations += 1;
        // Only a full Newton step shows convergence: a halved one is short because it was halved.
        let small = step == 1.0
            && theta
                .iter()
                .zip(&cand)
                .all(|(old, new)| (new - old).abs() <= tol * (1.0 + new.abs()));
        theta = cand;
        ll = cand_ll;
        if small {
            // A ridge shortens the step where the information is singular: the fit has stalled, not converged.
            converged = !ridged;
            break;
        }
    }

    if theta.iter().any(|v| !v.is_finite()) {
        return Err(RegressionError::NonFiniteCoefficients);
    }
    Ok(Newton {
        theta,
        iterations,
        converged,
    })
}

/// Fit the cumulative-link model and its design-based covariance (Taylor linearisation).
#[allow(clippy::too_many_arguments)]
pub fn fit_ordinal(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    weights: &Series,
    strata: Option<&Series>,
    psu: Option<&Series>,
    fpc: Option<&Series>,
    offset: Option<&Series>,
    domain_mask: Option<&[bool]>,
    link_str: &str,
    tol: f64,
    max_iter: usize,
    calib: Option<&CalibSweep>,
    singleton: SingletonRule,
) -> RResult<OrdinalResult> {
    check_lengths(y, x_cols, weights, [strata, psu, fpc, offset], domain_mask)?;
    let prep = prepare(y, x_cols, n_levels, offset, link_str)?;
    let wt = weigh(&prep, weights, domain_mask)?;
    let fit = newton(&prep, &wt, null_start(&prep, &wt), tol, max_iter)?;

    let deviance = -2.0 * loglik(&prep, &wt, &fit.theta);
    let cov_params = design_vcov(
        &influence(&prep, &wt, &fit.theta, calib)?,
        prep.n,
        prep.k + prep.q,
        strata,
        psu,
        fpc,
        calib.is_some(),
        singleton,
        domain_mask,
    )?;
    let separation = separation_check(&prep, &wt, &fit.theta, deviance, tol);
    Ok(OrdinalResult {
        params: fit.theta,
        cov_params,
        deviance,
        iterations: fit.iterations,
        n_obs: wt.n_obs,
        converged: fit.converged,
        separation,
    })
}

/// Refit under each replicate weight from `start` (the full-sample fit), as R's `svyolr.svyrep.design`.
#[allow(clippy::too_many_arguments)]
pub fn fit_ordinal_reps(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    rep_weights: &[Series],
    offset: Option<&Series>,
    domain_mask: Option<&[bool]>,
    link_str: &str,
    start: &[f64],
    tol: f64,
    max_iter: usize,
) -> RResult<Vec<RResult<OrdinalRepFit>>> {
    for w in rep_weights {
        check_lengths(y, x_cols, w, [None, None, None, offset], domain_mask)?;
    }
    let prep = prepare(y, x_cols, n_levels, offset, link_str)?;
    if start.len() != prep.k + prep.q {
        return Err(RegressionError::DimensionMismatch {
            what: "start",
            expected: prep.k + prep.q,
            got: start.len(),
        });
    }
    Ok(rep_weights
        .par_iter()
        .map(|w| {
            let wt = weigh(&prep, w, domain_mask)?;
            let fit = newton(&prep, &wt, start.to_vec(), tol, max_iter)?;
            let deviance = -2.0 * loglik(&prep, &wt, &fit.theta);
            Ok(OrdinalRepFit {
                separation: separation_check(&prep, &wt, &fit.theta, deviance, tol),
                params: fit.theta,
                iterations: fit.iterations,
                converged: fit.converged,
            })
        })
        .collect())
}

/// Each cut's binary outcome on the ordinal fit's rows and weights: code 1 above the cut.
fn cut_weightings(wt: &Weighted, q: usize) -> Vec<Weighted> {
    (0..q)
        .map(|j| Weighted {
            w: wt.w.clone(),
            codes: wt.codes.iter().map(|&c| usize::from(c > j)).collect(),
            n_obs: wt.n_obs,
        })
        .collect()
}

/// Fit the J-1 binary models behind the parallel-lines test and their joint design-based covariance.
#[allow(clippy::too_many_arguments)]
pub fn fit_ordinal_parallel(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    weights: &Series,
    strata: Option<&Series>,
    psu: Option<&Series>,
    fpc: Option<&Series>,
    offset: Option<&Series>,
    domain_mask: Option<&[bool]>,
    link_str: &str,
    tol: f64,
    max_iter: usize,
    calib: Option<&CalibSweep>,
    singleton: SingletonRule,
) -> RResult<ParallelResult> {
    check_lengths(y, x_cols, weights, [strata, psu, fpc, offset], domain_mask)?;
    let prep = prepare(y, x_cols, n_levels, offset, link_str)?;
    let wt = weigh(&prep, weights, domain_mask)?;
    let cuts = cut_weightings(&wt, prep.q);
    let bin = Prepared { q: 1, ..prep };
    let fits = cuts
        .par_iter()
        .map(|cw| newton(&bin, cw, null_start(&bin, cw), tol, max_iter))
        .collect::<RResult<Vec<_>>>()?;

    let mut stacked = Vec::with_capacity(bin.n * (bin.k + 1) * cuts.len());
    for (cw, fit) in cuts.iter().zip(&fits) {
        stacked.extend(influence(&bin, cw, &fit.theta, calib)?);
    }
    let cov_params = design_vcov(
        &stacked,
        bin.n,
        cuts.len() * (bin.k + 1),
        strata,
        psu,
        fpc,
        calib.is_some(),
        singleton,
        domain_mask,
    )?;
    Ok(ParallelResult {
        params: fits.iter().flat_map(|f| f.theta.iter().copied()).collect(),
        cov_params,
        iterations: fits.iter().map(|f| f.iterations).collect(),
        n_obs: wt.n_obs,
        converged: fits.iter().map(|f| f.converged).collect(),
        separation: cut_separations(&bin, &cuts, &fits, tol),
    })
}

/// Refit each cut's binary model under each replicate weight from `start` (the full-sample cut fits).
#[allow(clippy::too_many_arguments)]
pub fn fit_ordinal_parallel_reps(
    y: &Series,
    x_cols: &[Series],
    n_levels: usize,
    rep_weights: &[Series],
    offset: Option<&Series>,
    domain_mask: Option<&[bool]>,
    link_str: &str,
    start: &[f64],
    tol: f64,
    max_iter: usize,
) -> RResult<Vec<RResult<ParallelRepFit>>> {
    for w in rep_weights {
        check_lengths(y, x_cols, w, [None, None, None, offset], domain_mask)?;
    }
    let prep = prepare(y, x_cols, n_levels, offset, link_str)?;
    let m = prep.k + 1;
    if start.len() != prep.q * m {
        return Err(RegressionError::DimensionMismatch {
            what: "start",
            expected: prep.q * m,
            got: start.len(),
        });
    }
    let bin = Prepared {
        q: 1,
        ..prep.clone()
    };
    Ok(rep_weights
        .par_iter()
        .map(|w| {
            let wt = weigh(&prep, w, domain_mask)?;
            let cuts = cut_weightings(&wt, prep.q);
            let fits = cuts
                .iter()
                .zip(start.chunks(m))
                .map(|(cw, s)| newton(&bin, cw, s.to_vec(), tol, max_iter))
                .collect::<RResult<Vec<_>>>()?;
            Ok(ParallelRepFit {
                params: fits.iter().flat_map(|f| f.theta.iter().copied()).collect(),
                converged: fits.iter().map(|f| f.converged).collect(),
                separation: cut_separations(&bin, &cuts, &fits, tol),
            })
        })
        .collect())
}

fn cut_separations(
    bin: &Prepared,
    cuts: &[Weighted],
    fits: &[Newton],
    tol: f64,
) -> Vec<Option<Separation>> {
    cuts.iter()
        .zip(fits)
        .map(|(cw, f)| {
            let deviance = -2.0 * loglik(bin, cw, &f.theta);
            separation_check(bin, cw, &f.theta, deviance, tol)
        })
        .collect()
}

/// Row i's cut edges still finite: one is at its limit when sending `F` there costs less deviance than the fit resolves.
fn finite_edges(
    prep: &Prepared,
    theta: &[f64],
    code: usize,
    i: usize,
    wi: f64,
    resolution: f64,
) -> [Option<usize>; 2] {
    let (k, q) = (prep.k, prep.q);
    let e = eta(prep, &theta[..k], i);
    let lo = (code > 0).then(|| theta[k + code - 1] - e);
    let up = (code < q).then(|| theta[k + code] - e);
    let Some(p) = row_terms(prep.link, lo, up).map(|t| t.log_p.exp()) else {
        return [code.checked_sub(1), up.map(|_| code)];
    };
    // Dropping the mass beyond an edge multiplies the row's likelihood by 1 + mass / p.
    let finite =
        |mass: f64| mass > prep.link.tail_floor() && 2.0 * wi * (mass / p).ln_1p() >= resolution;
    [
        lo.filter(|&b| finite(prep.link.cdf(b))).map(|_| code - 1),
        up.filter(|&a| finite(prep.link.sf(a))).map(|_| code),
    ]
}

/// GLM's rule per cut edge, `kappa_j - x'beta`: a row loses one at its limit, and both when it sits at probability 1.
///
/// Per edge, not per row: a dummy spread over the top levels separates with no row at probability 1.
/// A recession direction keeps every finite edge fixed: it is in the null space of the Gram of their `(-x, e_j)`, returned.
fn separation_check(
    prep: &Prepared,
    wt: &Weighted,
    theta: &[f64],
    deviance: f64,
    tol: f64,
) -> Option<Separation> {
    let (n, k, q) = (prep.n, prep.k, prep.q);
    let p = k + q;
    let resolution = SEPARATION_RESOLUTION * tol * (deviance + 0.1);
    let partials = over_row_chunks(n, |rows| {
        let mut acc = vec![0.0; p * p];
        let mut boundary = 0usize;
        for i in rows {
            let wi = wt.w[i];
            if wi == 0.0 {
                continue;
            }
            let code = wt.codes[i];
            let edges = finite_edges(prep, theta, code, i, wi, resolution);
            if edges.iter().flatten().count() < usize::from(code > 0) + usize::from(code < q) {
                boundary += 1;
            }
            for cut in edges.into_iter().flatten() {
                let z = |a: usize| {
                    if a < k {
                        -prep.x[a * n + i]
                    } else if a == k + cut {
                        1.0
                    } else {
                        0.0
                    }
                };
                for a in 0..p {
                    let wa = wi * z(a);
                    if wa == 0.0 {
                        continue;
                    }
                    for b in a..p {
                        acc[a * p + b] += wa * z(b);
                    }
                }
            }
        }
        (boundary, acc)
    });
    let boundary_rows: usize = partials.iter().map(|(b, _)| b).sum();
    if boundary_rows == 0 {
        return None;
    }
    let mut gram = vec![0.0; p * p];
    for (_, acc) in &partials {
        for a in 0..p {
            for b in a..p {
                gram[a * p + b] += acc[a * p + b];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            gram[a * p + b] = gram[b * p + a];
        }
    }
    Some(Separation {
        boundary_rows,
        gram,
    })
}

/// `U (-H)^-1`, column-major n x p: per-row weighted scores times the inverse information, as R's svyolr.
fn influence(
    prep: &Prepared,
    wt: &Weighted,
    theta: &[f64],
    calib: Option<&CalibSweep>,
) -> RResult<Vec<f64>> {
    let (n, k) = (prep.n, prep.k);
    let p = k + prep.q;
    let (_, hess) = derivatives(prep, wt, theta)?;
    let info = Mat::<f64>::from_fn(p, p, |r, c| -hess[(r, c)]);
    let info_inv = invert_matrix(info.as_ref(), p)?;

    // Row i's score is w_i * g_eta * x_i on beta, w_i * g_lo and w_i * g_up on its two cut points.
    let mut row_g = vec![[0.0f64; 3]; n];
    row_g
        .par_chunks_mut(ROW_CHUNK)
        .enumerate()
        .try_for_each(|(c, chunk)| -> RResult<()> {
            for (r, g) in chunk.iter_mut().enumerate() {
                let i = c * ROW_CHUNK + r;
                let wi = wt.w[i];
                if wi == 0.0 {
                    continue;
                }
                let t = terms_at(prep, theta, wt.codes[i], i)
                    .ok_or(RegressionError::NonFiniteCoefficients)?;
                *g = [wi * t.g_eta, wi * t.g_lo, wi * t.g_up];
            }
            Ok(())
        })?;

    // Column-major n x p: the scores times the inverse information.
    let mut influence = vec![0.0; n * p];
    influence
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(col, dst)| {
            let coef = |a: usize| info_inv[(a, col)];
            for (i, d) in dst.iter_mut().enumerate() {
                if wt.w[i] == 0.0 {
                    continue;
                }
                let [g_eta, g_lo, g_up] = row_g[i];
                let code = wt.codes[i];
                let mut v = 0.0;
                for a in 0..k {
                    v += g_eta * prep.x[a * n + i] * coef(a);
                }
                if code > 0 {
                    v += g_lo * coef(k + code - 1);
                }
                if code < prep.q {
                    v += g_up * coef(k + code);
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

/// `svyrecvar` of column-major n x p influence functions: their row-major p x p design covariance.
#[allow(clippy::too_many_arguments)]
pub(super) fn design_vcov(
    influence: &[f64],
    n: usize,
    p: usize,
    strata: Option<&Series>,
    psu: Option<&Series>,
    fpc: Option<&Series>,
    calibrated: bool,
    singleton: SingletonRule,
    domain_mask: Option<&[bool]>,
) -> RResult<Vec<f64>> {
    let (strata_idx, n_strata) = match strata {
        Some(_) => design_codes(strata, None, n)?,
        None => (vec![0usize; n], 1usize),
    };
    let (psu_idx, n_psu_levels) = match psu {
        Some(_) => design_codes(strata, psu, n)?,
        None => ((0..n).collect::<Vec<_>>(), n),
    };
    let mut strata_obs: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
    for (i, &h) in strata_idx.iter().enumerate() {
        strata_obs[h].push(i);
    }
    let fpc_rows: Option<Vec<f64>> = match fpc {
        Some(s) => {
            let cast = s.cast(&DataType::Float64)?;
            Some(cast.f64()?.iter().map(|v| v.unwrap_or(1.0)).collect())
        }
        None => None,
    };
    // The domain's rows whatever their weight, as `fit_glm_domain`; calibrated scores reach outside it.
    let active = (!calibrated && singleton != SingletonRule::NONE).then(|| {
        (0..n)
            .map(|i| domain_mask.is_none_or(|m| m[i]))
            .collect::<Vec<_>>()
    });
    Ok(design_vcov_of_totals(
        influence,
        n,
        p,
        &strata_idx,
        &strata_obs,
        psu.is_some().then_some(psu_idx.as_slice()),
        n_psu_levels,
        fpc_rows.as_deref(),
        singleton,
        active.as_deref(),
    ))
}

#[cfg(test)]
#[allow(clippy::excessive_precision)] // as R prints them
mod tests {
    use super::*;
    use crate::estimation::calib_sweep::SweepKind;
    use crate::test_fixtures::{COUNTS, G2, G3, N, PSU, ROW, STRATA, W, X2, Y, psu, strata};
    use approx::assert_relative_eq;

    const LINKS: [&str; 5] = ["logit", "probit", "cloglog", "loglog", "cauchit"];

    /// `o4` of tests/golden/kernel_unit_r.R: COUNTS cut at 0 | 1-3 | 4-9 | 10+, as codes 0..3.
    fn o4() -> [f64; N] {
        COUNTS.map(|k| match k as u32 {
            0 => 0.0,
            1..=3 => 1.0,
            4..=9 => 2.0,
            _ => 3.0,
        })
    }

    fn series(name: &str, v: &[f64]) -> Series {
        Series::new(name.into(), v)
    }

    fn predictors() -> Vec<Series> {
        vec![series("x2", &X2), series("y", &Y)]
    }

    fn fit(
        link: &str,
        w: &[f64],
        mask: Option<&[bool]>,
        calib: Option<&CalibSweep>,
    ) -> OrdinalResult {
        let st = strata().as_materialized_series().clone();
        let ps = psu().as_materialized_series().clone();
        fit_ordinal(
            &series("o4", &o4()),
            &predictors(),
            4,
            &series("w", w),
            Some(&st),
            Some(&ps),
            None,
            None,
            mask,
            link,
            1e-10,
            100,
            calib,
            SingletonRule::NONE,
        )
        .unwrap()
    }

    fn ses(r: &OrdinalResult) -> Vec<f64> {
        let p = r.params.len();
        (0..p).map(|a| r.cov_params[a * p + a].sqrt()).collect()
    }

    fn assert_all_close(got: &[f64], want: &[f64], rel: f64) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_relative_eq!(*g, *w, max_relative = rel);
        }
    }

    fn prepared(link: &str) -> (Prepared, Weighted) {
        let prep = prepare(&series("o4", &o4()), &predictors(), 4, None, link).unwrap();
        let wt = weigh(&prep, &series("w", &W), None).unwrap();
        (prep, wt)
    }

    #[test]
    fn derivatives_match_central_differences() {
        // Away from the optimum, so the gradient is not ~0. With h = 1e-5 the O(h^2)
        // truncation and the eps*|l|/h rounding are both ~1e-9 against O(1) entries.
        let theta = [0.4, -0.2, 0.3, 1.7, 2.9];
        let h = 1e-5;
        for link in LINKS {
            let (prep, wt) = prepared(link);
            let (grad, hess) = derivatives(&prep, &wt, &theta).unwrap();
            for a in 0..theta.len() {
                let mut up = theta;
                let mut dn = theta;
                up[a] += h;
                dn[a] -= h;
                let num_g = (loglik(&prep, &wt, &up) - loglik(&prep, &wt, &dn)) / (2.0 * h);
                assert!(
                    (grad[a] - num_g).abs() < 1e-7 * (1.0 + grad[a].abs()),
                    "{link} g[{a}]"
                );
                let (g_up, _) = derivatives(&prep, &wt, &up).unwrap();
                let (g_dn, _) = derivatives(&prep, &wt, &dn).unwrap();
                for b in 0..theta.len() {
                    let num_h = (g_up[b] - g_dn[b]) / (2.0 * h);
                    assert!(
                        (hess[(a, b)] - num_h).abs() < 1e-7 * (1.0 + hess[(a, b)].abs()),
                        "{link} H[{a},{b}]"
                    );
                }
            }
        }
    }

    #[test]
    fn null_model_puts_cut_points_at_cumulative_shares() {
        // Without predictors the MLE solves F(kappa_j) = weighted share at or below level j.
        let y = o4();
        let total: f64 = W.iter().sum();
        let want: Vec<f64> = (0..3)
            .map(|j| {
                let below: f64 = (0..N).filter(|&i| y[i] <= j as f64).map(|i| W[i]).sum();
                below / total
            })
            .collect();
        for link in LINKS {
            let r = fit_ordinal(
                &series("o4", &y),
                &[],
                4,
                &series("w", &W),
                None,
                None,
                None,
                None,
                None,
                link,
                1e-12,
                100,
                None,
                SingletonRule::NONE,
            )
            .unwrap();
            let lk = OrdinalLink::from_str(link).unwrap();
            let got: Vec<f64> = r.params.iter().map(|&c| lk.cdf(c)).collect();
            assert_all_close(&got, &want, 1e-12);
        }
    }

    // R svyolr at reltol = 0 and ndeps = 1e-5 (see kernel_unit_r.R): its coefficients and
    // finite-difference SEs then sit ~1e-8 from the exact optimum, where Newton lands.
    const R_FITS: [(&str, [f64; 5], [f64; 5], f64); 5] = [
        (
            "logit",
            [
                2.15296670379680899,
                0.18931486296621475,
                3.28398519689039059,
                6.01119047083391145,
                7.01313487802767277,
            ],
            [
                3.15927904659984771,
                1.84006975303178644,
                1.56216306563816354,
                0.72445270530280781,
                0.42883245586550550,
            ],
            21.924979289574992,
        ),
        (
            "probit",
            [
                1.03982770255038814,
                0.21413704085710386,
                1.93370852108573454,
                3.47228703069223155,
                4.04125016547320648,
            ],
            [
                1.47058349303438529,
                0.98661564453436079,
                1.30890353977047980,
                0.80505705106317949,
                0.73627814083191589,
            ],
            21.965731012849044,
        ),
        (
            // svyolr's copy with MASS's cloglog and +-Inf bounds (kernel_unit_r.R)
            "cloglog",
            [
                0.43375428755323830,
                0.91820673070086389,
                2.91610426815331669,
                4.60867750494384154,
                5.27285894134613198,
            ],
            [
                1.8221013726286552,
                1.5981661141582439,
                2.6536220980414518,
                2.6709112491639995,
                2.5035004654065625,
            ],
            22.259857795823542,
        ),
        (
            // svyolr(method = "cloglog")
            "loglog",
            [
                1.371534773518609862,
                -0.037760405227830168,
                1.894096001932333184,
                3.718244204276198950,
                4.317219740056522426,
            ],
            [
                1.48458977915692381,
                0.94580904322002668,
                1.29889402921776287,
                0.53043030313325756,
                0.78981743763019951,
            ],
            22.551297740998631,
        ),
        (
            // the same copy: svyolr's +-100 bounds cut cauchit's tails
            "cauchit",
            [
                11.6239833543873363,
                -2.4893434728925543,
                7.3980559333496725,
                17.0184200053755816,
                19.8281783044235631,
            ],
            [
                16.1736100794667870,
                4.1992456688192163,
                9.0283152429256592,
                21.4424397872041901,
                24.7088309411716658,
            ],
            20.071536005548136,
        ),
    ];

    #[test]
    fn fits_match_svyolr() {
        for (link, coef, se, dev) in R_FITS {
            let r = fit(link, &W, None, None);
            assert!(r.converged, "{link}");
            assert_eq!(r.n_obs, N);
            assert_all_close(&r.params, &coef, 1e-6);
            assert_all_close(&ses(&r), &se, 1e-6);
            assert_relative_eq!(r.deviance, dev, max_relative = 1e-10);
        }
    }

    #[test]
    fn domain_fit_matches_svyolr_on_subset() {
        // subset(des, g3 != "c"): R drops the rows but keeps the strata's PSU counts.
        let mask: Vec<bool> = G3.iter().map(|&g| g != 2).collect();
        let r = fit("logit", &W, Some(&mask), None);
        assert_eq!(r.n_obs, 8);
        let coef = [
            3.27007186474510458,
            -1.29290844050562725,
            -0.83191007873598832,
            1.60070048437713264,
            2.83122101575792939,
        ];
        let se = [
            2.2971703294793318,
            1.2939324458259458,
            3.9669012408311382,
            4.0305409416691642,
            4.5244787200037182,
        ];
        assert_all_close(&r.params, &coef, 1e-6);
        assert_all_close(&ses(&r), &se, 1e-6);
    }

    #[test]
    fn non_finite_predictors_outside_the_fit_are_ignored() {
        let mask: Vec<bool> = G3.iter().map(|&g| g != 2).collect();
        let mut x2 = X2;
        let mut w = W;
        let outside = mask.iter().position(|&m| !m).unwrap();
        x2[outside] = f64::NAN;
        let zero_weight = mask.iter().rposition(|&m| m).unwrap();
        x2[zero_weight] = f64::INFINITY;
        w[zero_weight] = 0.0;
        let st = strata().as_materialized_series().clone();
        let ps = psu().as_materialized_series().clone();
        let got = fit_ordinal(
            &series("o4", &o4()),
            &[series("x2", &x2), series("y", &Y)],
            4,
            &series("w", &w),
            Some(&st),
            Some(&ps),
            None,
            None,
            Some(&mask),
            "logit",
            1e-10,
            100,
            None,
            SingletonRule::NONE,
        )
        .unwrap();
        let mut keep = mask.clone();
        keep[zero_weight] = false;
        let want = fit("logit", &w, Some(&keep), None);
        assert_eq!(got.n_obs, want.n_obs);
        assert_all_close(&got.params, &want.params, 1e-12);
        assert_all_close(&got.cov_params, &want.cov_params, 1e-12);
    }

    #[test]
    fn poststratified_se_matches_svyolr() {
        use crate::estimation::calib_sweep::{CalibSweep, SweepKind};
        // postStratify(des, ~r, Freq = c(15, 13)), the calib_sweep tests' weights.
        let ps_w: [f64; N] = [
            2.0454545454545454,
            2.1666666666666665,
            1.3636363636363635,
            3.2500000000000000,
            2.7083333333333330,
            1.3636363636363635,
            2.7272727272727271,
            1.6250000000000000,
            4.0909090909090908,
            1.0833333333333333,
            2.1666666666666665,
            3.4090909090909083,
        ];
        let calib = CalibSweep::new(
            SweepKind::Cells,
            vec![ROW.to_vec()],
            vec![2],
            vec![],
            W.to_vec(),
            ps_w.to_vec(),
            true,
        );
        let r = fit("logit", &ps_w, None, Some(&calib));
        let coef = [
            2.20165593386084835,
            0.21218062271314411,
            3.51758757587229987,
            6.31588279095996352,
            7.29023070974443499,
        ];
        let se = [
            3.21634986301190784,
            1.88365693258865363,
            1.52860249490408351,
            0.84114734827546966,
            0.39188455028786562,
        ];
        assert_all_close(&r.params, &coef, 1e-6);
        assert_all_close(&ses(&r), &se, 1e-6);
    }

    #[test]
    fn replicate_refits_match_polr() {
        // JKn replicates 1 and 4 of as.svrepdesign(des); MASS::polr(method = "probit") on each.
        let rep1 = [0.0, 0.0, 2.0, 6.0, 2.5, 1.0, 2.0, 1.5, 3.0, 1.0, 2.0, 2.5];
        let rep4 = [1.5, 2.0, 1.0, 3.0, 5.0, 2.0, 0.0, 0.0, 3.0, 1.0, 2.0, 2.5];
        let want = [
            [
                0.62035103138259107,
                0.49433684525715621,
                1.94658348274505255,
                3.71057158607550530,
                3.89239971151678787,
            ],
            [
                2.38756068576077141,
                -0.41467781760459033,
                1.65934208950938578,
                3.59177733649545239,
                4.46161559163906496,
            ],
        ];
        let start = fit("probit", &W, None, None).params;
        let fits = fit_ordinal_reps(
            &series("o4", &o4()),
            &predictors(),
            4,
            &[series("r1", &rep1), series("r4", &rep4)],
            None,
            None,
            "probit",
            &start,
            1e-10,
            100,
        )
        .unwrap();
        for (got, want) in fits.into_iter().zip(want) {
            let got = got.unwrap();
            assert!(got.converged);
            assert_all_close(&got.params, &want, 1e-6);
        }
    }

    #[test]
    fn loglog_is_cloglog_on_reversed_levels() {
        // P_loglog(Y <= j) = 1 - P_cloglog(Y' <= 2 - j) with Y' = 3 - Y, beta' = -beta, kappa'_j = -kappa_{2-j}.
        let fit_y = |link: &str, y: &[f64]| {
            fit_ordinal(
                &series("o4", y),
                &predictors(),
                4,
                &series("w", &W),
                Some(strata().as_materialized_series()),
                Some(psu().as_materialized_series()),
                None,
                None,
                None,
                link,
                1e-12,
                100,
                None,
                SingletonRule::NONE,
            )
            .unwrap()
        };
        let y = o4();
        let reversed = y.map(|v| 3.0 - v);
        let ll = fit_y("loglog", &y);
        let cl = fit_y("cloglog", &reversed);
        let mirrored = [
            -cl.params[0],
            -cl.params[1],
            -cl.params[4],
            -cl.params[3],
            -cl.params[2],
        ];
        assert_all_close(&ll.params, &mirrored, 1e-9);
        // Every parameter is negated, so the covariance only permutes.
        let perm = [0, 1, 4, 3, 2];
        for a in 0..5 {
            for b in 0..5 {
                assert_relative_eq!(
                    ll.cov_params[a * 5 + b],
                    cl.cov_params[perm[a] * 5 + perm[b]],
                    max_relative = 1e-8
                );
            }
        }
        assert_relative_eq!(ll.deviance, cl.deviance, max_relative = 1e-12);
    }

    #[test]
    fn rescaling_the_weights_changes_nothing() {
        let base = fit("logit", &W, None, None);
        let scaled = fit("logit", &W.map(|w| 7.3 * w), None, None);
        assert_all_close(&scaled.params, &base.params, 1e-10);
        assert_all_close(&scaled.cov_params, &base.cov_params, 1e-9);
        assert_relative_eq!(scaled.deviance, base.deviance, max_relative = 1e-12);
    }

    #[test]
    fn stacked_copies_spanning_many_chunks_match_one_copy() {
        // Same strata and PSU labels in every copy: scores and information scale alike, so the
        // covariance is unchanged and only the deviance grows with the copies.
        let copies = 2000;
        assert!(copies * N > 2 * ROW_CHUNK);
        let tile = |s: &Series| {
            let mut out = s.clone();
            for _ in 1..copies {
                out.append(s).unwrap();
            }
            out.rechunk()
        };
        let st = tile(strata().as_materialized_series());
        let ps = tile(psu().as_materialized_series());
        for link in LINKS {
            let base = fit(link, &W, None, None);
            let stacked = fit_ordinal(
                &tile(&series("o4", &o4())),
                &[tile(&series("x2", &X2)), tile(&series("y", &Y))],
                4,
                &tile(&series("w", &W)),
                Some(&st),
                Some(&ps),
                None,
                None,
                None,
                link,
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
    }

    fn fit_err(y: &[f64], x: &[Series], n_levels: usize, link: &str) -> RegressionError {
        fit_ordinal(
            &series("o4", y),
            x,
            n_levels,
            &series("w", &W),
            None,
            None,
            None,
            None,
            None,
            link,
            1e-8,
            100,
            None,
            SingletonRule::NONE,
        )
        .err()
        .expect("the fit should fail")
    }

    #[test]
    fn a_code_outside_the_levels_raises_naming_the_row() {
        for bad in [4.0, -1.0, 1.5, f64::NAN] {
            let mut y = o4();
            y[6] = bad;
            let e = fit_err(&y, &predictors(), 4, "logit");
            assert!(
                matches!(
                    e,
                    RegressionError::OrdinalCode {
                        row: 6,
                        n_levels: 4,
                        ..
                    }
                ),
                "{e}"
            );
            assert!(e.to_string().contains("row 6"), "{e}");
        }
    }

    #[test]
    fn a_level_without_weight_raises_naming_it() {
        let e = fit_err(&o4(), &predictors(), 5, "logit");
        assert!(matches!(e, RegressionError::OrdinalEmptyLevel(4)), "{e}");
        assert!(e.to_string().contains("level 4"), "{e}");
        assert_eq!(crate::errors::Coded::code(&e), "INSUFFICIENT_OBSERVATIONS");
    }

    #[test]
    fn fewer_than_two_levels_raises() {
        let e = fit_err(&[0.0; N], &predictors(), 1, "logit");
        assert!(matches!(e, RegressionError::OrdinalLevels(1)), "{e}");
    }

    #[test]
    fn a_constant_predictor_is_aliased_with_the_cut_points() {
        let x = vec![series("x2", &X2), series("flat", &[2.0; N])];
        let e = fit_err(&o4(), &x, 4, "logit");
        assert!(
            matches!(&e, RegressionError::RankDeficient(c) if c == "'flat'"),
            "{e}"
        );
    }

    #[test]
    fn r_spelling_logistic_is_not_a_link() {
        let e = fit_err(&o4(), &predictors(), 4, "logistic");
        assert!(
            matches!(&e, RegressionError::UnsupportedLink(l) if l == "logistic"),
            "{e}"
        );
    }

    #[test]
    fn too_few_rows_for_the_parameters_raises() {
        // Five contributing rows for five parameters.
        let mask: Vec<bool> = (0..N).map(|i| i < 5).collect();
        let r = fit_ordinal(
            &series("o4", &o4()),
            &predictors(),
            4,
            &series("w", &W),
            None,
            None,
            None,
            None,
            Some(&mask),
            "logit",
            1e-8,
            100,
            None,
            SingletonRule::NONE,
        );
        assert!(matches!(
            r,
            Err(RegressionError::TooFewObservations { n_obs: 5, k: 5 })
        ));
    }

    #[test]
    fn a_short_predictor_raises_shape_mismatch() {
        let x = vec![series("x2", &X2[..N - 1])];
        let e = fit_err(&o4(), &x, 4, "logit");
        assert!(
            matches!(
                e,
                RegressionError::DimensionMismatch {
                    what: "predictor",
                    ..
                }
            ),
            "{e}"
        );
    }

    /// Every input of `fit_ordinal`, defaulting to the fixture's full design.
    #[derive(Clone)]
    struct Inputs {
        y: Series,
        x: Vec<Series>,
        n_levels: usize,
        w: Series,
        strata: Option<Series>,
        psu: Option<Series>,
        fpc: Option<Series>,
        offset: Option<Series>,
        mask: Option<Vec<bool>>,
        link: &'static str,
        max_iter: usize,
        singleton: SingletonRule,
    }

    impl Inputs {
        fn new() -> Self {
            Self {
                y: series("o4", &o4()),
                x: predictors(),
                n_levels: 4,
                w: series("w", &W),
                strata: Some(strata().as_materialized_series().clone()),
                psu: Some(psu().as_materialized_series().clone()),
                fpc: None,
                offset: None,
                mask: None,
                link: "logit",
                max_iter: 100,
                singleton: SingletonRule::NONE,
            }
        }

        fn fit(&self) -> RResult<OrdinalResult> {
            fit_ordinal(
                &self.y,
                &self.x,
                self.n_levels,
                &self.w,
                self.strata.as_ref(),
                self.psu.as_ref(),
                self.fpc.as_ref(),
                self.offset.as_ref(),
                self.mask.as_deref(),
                self.link,
                1e-10,
                self.max_iter,
                None,
                self.singleton,
            )
        }
    }

    #[test]
    fn two_levels_is_logistic_regression_with_the_intercept_negated() {
        // svyglm(o2 ~ x2 + y): P(Y = 1) = F(x'b - kappa), so the GLM's intercept is -kappa.
        let mut inp = Inputs::new();
        inp.y = series("o2", &COUNTS.map(|k| if k >= 4.0 { 1.0 } else { 0.0 }));
        inp.n_levels = 2;
        let from_glm = [1, 2, 0];
        let sign = [1.0, 1.0, -1.0];
        let from =
            |glm: &[f64]| -> Vec<f64> { (0..3).map(|a| sign[a] * glm[from_glm[a]]).collect() };

        let glm_coef = [-1.6566143683502434, 2.8121644082937776, -1.1840909473303989];
        let glm_vcov = [
            4.1247769964358616,
            3.3369447314165712,
            -2.7718403791259409,
            3.3369447314165712,
            6.1114003190687525,
            -4.1479736526280240,
            -2.7718403791259409,
            -4.1479736526280240,
            2.9312516078148732,
        ];
        let want_cov: Vec<f64> = (0..9)
            .map(|t| {
                let (a, b) = (t / 3, t % 3);
                sign[a] * sign[b] * glm_vcov[from_glm[a] * 3 + from_glm[b]]
            })
            .collect();
        let r = inp.fit().unwrap();
        assert_all_close(&r.params, &from(&glm_coef), 1e-8);
        assert_all_close(&r.cov_params, &want_cov, 1e-8);

        // svyglm's probit finished by Newton steps (kernel_unit_r.R): its own stops ~1e-8 short.
        inp.link = "probit";
        let glm_probit = [-1.0152525891242534, 1.5727827766884741, -0.6426097607595731];
        assert_all_close(&inp.fit().unwrap().params, &from(&glm_probit), 1e-8);
    }

    #[test]
    fn no_predictors_fits_the_cut_points_alone() {
        let mut inp = Inputs::new();
        inp.x = vec![];
        let r = inp.fit().unwrap();

        let total: f64 = W.iter().sum();
        let mut below = 0.0;
        let logits_of_cumulative_shares: Vec<f64> = (0..3)
            .map(|j| {
                below += (0..N)
                    .filter(|&i| o4()[i] == j as f64)
                    .map(|i| W[i])
                    .sum::<f64>();
                (below / (total - below)).ln()
            })
            .collect();
        assert_all_close(&r.params, &logits_of_cumulative_shares, 1e-10);
        // svyolr(o4 ~ 1)
        let se = [
            0.87326050719346471,
            0.40441351800244441,
            0.80913254033021564,
        ];
        assert_all_close(&ses(&r), &se, 1e-6);
    }

    #[test]
    fn an_offset_holding_a_coefficient_at_its_estimate_reproduces_the_rest() {
        let full = Inputs::new().fit().unwrap();
        let mut inp = Inputs::new();
        inp.x = vec![series("x2", &X2)];
        inp.offset = Some(series("off", &Y.map(|v| full.params[1] * v)));
        let r = inp.fit().unwrap();
        let rest: Vec<f64> = [0, 2, 3, 4].iter().map(|&a| full.params[a]).collect();
        assert_all_close(&r.params, &rest, 1e-8);
    }

    #[test]
    fn fpc_matches_svyolr() {
        // Two PSUs sampled from 10, 8 and 5.
        let mut inp = Inputs::new();
        let fpc = STRATA.map(|h| 1.0 - 2.0 / [10.0, 8.0, 5.0][h as usize - 1]);
        inp.fpc = Some(series("fpc", &fpc));
        let r = inp.fit().unwrap();
        let coef = [
            2.15296670379680899,
            0.18931486296621475,
            3.28398519689039059,
            6.01119047083391145,
            7.01313487802767277,
        ];
        let se = [
            2.70385931210460351,
            1.57771671703523841,
            1.29698557138467518,
            0.62401610819322484,
            0.37821778756004748,
        ];
        assert_all_close(&r.params, &coef, 1e-6);
        assert_all_close(&ses(&r), &se, 1e-6);
    }

    #[test]
    fn singleton_strata_match_svyolr_lonely_psu() {
        // Stratum 3 sampled one PSU. "center" is R's "adjust", "scale" its "average".
        let full = [
            2.15296670379680899,
            0.18931486296621475,
            3.28398519689039059,
            6.01119047083391145,
            7.01313487802767277,
        ];
        let domain = [
            3.27007186474510458,
            -1.29290844050562725,
            -0.83191007873598832,
            1.60070048437713264,
            2.83122101575792939,
        ];
        let not_c: Vec<bool> = G3.iter().map(|&g| g != 2).collect();
        let cases = [
            (
                "center",
                None,
                full,
                [
                    3.0306261310871507,
                    2.0007687530770348,
                    2.6803710926078259,
                    2.2610390341860653,
                    2.1841529358842111,
                ],
            ),
            (
                "scale",
                None,
                full,
                [
                    3.50158393138402024,
                    2.05340466074081851,
                    1.46664529695692725,
                    0.81193345844264464,
                    0.51026611452293591,
                ],
            ),
            (
                "center",
                Some(not_c),
                domain,
                [
                    2.2908822828864559,
                    1.2573993300082682,
                    3.5992930188380812,
                    3.6316072239696089,
                    4.3444433252697490,
                ],
            ),
        ];
        for (rule, mask, coef, se) in cases {
            let mut inp = Inputs::new();
            inp.psu = Some(Series::new("psu".into(), PSU.map(|p| p.min(5))));
            inp.singleton = SingletonRule::parse(Some(rule)).unwrap();
            inp.mask = mask;
            let r = inp.fit().unwrap();
            assert_all_close(&r.params, &coef, 1e-6);
            assert_all_close(&ses(&r), &se, 1e-6);
        }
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

    #[test]
    fn a_step_halved_below_the_tolerance_is_not_convergence() {
        // -(t - 1)^2 / 2 from 0, where only t < 1e-9 is admissible: the Newton step is 1 and the slope stays 1.
        let fit = maximize(
            vec![0.0],
            1e-8,
            100,
            |t| -0.5 * (t[0] - 1.0).powi(2),
            |t| Ok((vec![1.0 - t[0]], Mat::from_fn(1, 1, |_, _| -1.0))),
            |t| t[0] < 1e-9,
        )
        .unwrap();
        assert!(!fit.converged);
        assert!(fit.theta[0] > 0.0 && fit.theta[0] < 1e-9);
    }

    #[test]
    fn steps_halved_on_the_way_do_not_stop_a_full_step_from_converging() {
        // -sqrt(1 + t^2) peaks at 0; from 2 the Newton step -t (1 + t^2) = -10 overshoots to -8.
        let fit = maximize(
            vec![2.0],
            1e-8,
            100,
            |t| -(1.0 + t[0] * t[0]).sqrt(),
            |t| {
                let r = 1.0 + t[0] * t[0];
                Ok((
                    vec![-t[0] / r.sqrt()],
                    Mat::from_fn(1, 1, |_, _| -r.powf(-1.5)),
                ))
            },
            |_| true,
        )
        .unwrap();
        assert!(fit.converged);
        assert!(fit.theta[0].abs() <= 1e-8);
    }

    #[test]
    fn a_step_shortened_by_the_ridge_is_not_convergence() {
        // 1e-20 t has no maximum; its zero curvature takes the ridge, which makes the step 1e-12.
        let fit = maximize(
            vec![0.0],
            1e-8,
            100,
            |t| 1e-20 * t[0],
            |_| Ok((vec![1e-20], Mat::zeros(1, 1))),
            |_| true,
        )
        .unwrap();
        assert!(!fit.converged);
    }

    fn reps(rep_weights: &[Series], start: &[f64]) -> RResult<Vec<RResult<OrdinalRepFit>>> {
        fit_ordinal_reps(
            &series("o4", &o4()),
            &predictors(),
            4,
            rep_weights,
            None,
            None,
            "logit",
            start,
            1e-10,
            100,
        )
    }

    #[test]
    fn a_failed_replicate_leaves_the_others() {
        let full = Inputs::new().fit().unwrap();
        let starved: Vec<f64> = (0..N)
            .map(|i| if o4()[i] == 3.0 { 0.0 } else { W[i] })
            .collect();
        let rep_weights = [
            series("r1", &W),
            series("r2", &starved),
            series("r3", &W.map(|w| 2.0 * w)),
        ];
        let out = reps(&rep_weights, &full.params).unwrap();
        assert_eq!(out.len(), 3);
        let e = out[1].as_ref().err().expect("level 3 has no weight");
        assert!(matches!(e, RegressionError::OrdinalEmptyLevel(3)), "{e}");
        for fit in [&out[0], &out[2]] {
            let fit = fit.as_ref().unwrap();
            assert!(fit.converged);
            assert_all_close(&fit.params, &full.params, 1e-10);
        }
    }

    #[test]
    fn a_start_of_the_wrong_length_raises_shape_mismatch() {
        let e = reps(&[series("r1", &W)], &[0.0; 4])
            .err()
            .expect("start has 4 of 5 parameters");
        assert!(
            matches!(
                e,
                RegressionError::DimensionMismatch {
                    what: "start",
                    expected: 5,
                    got: 4
                }
            ),
            "{e}"
        );
        assert_eq!(e.to_string(), "start has length 4, expected 5");
    }

    #[test]
    fn a_non_finite_input_in_the_fit_raises_naming_it_and_the_row() {
        let mut bad_w = W;
        bad_w[3] = f64::NAN;
        let mut bad_x = X2;
        bad_x[5] = f64::INFINITY;
        let mut bad_offset = [0.0; N];
        bad_offset[4] = f64::NEG_INFINITY;

        let mut weight = Inputs::new();
        weight.w = series("w", &bad_w);
        let mut offset = Inputs::new();
        offset.offset = Some(series("off", &bad_offset));
        let mut predictor = Inputs::new();
        predictor.x = vec![series("x2", &bad_x), series("y", &Y)];

        for (inp, what, row) in [
            (weight, "weight", 3),
            (offset, "offset", 4),
            (predictor, "predictor 'x2'", 5),
        ] {
            let e = inp.fit().err().expect("a non-finite input");
            assert!(
                matches!(&e, RegressionError::NonFinite { what: got, row: r } if got == what && *r == row),
                "{e}"
            );
            assert!(e.to_string().contains(&format!("row {row}")), "{e}");
            assert_eq!(crate::errors::Coded::code(&e), "NON_FINITE_INPUT");
        }
    }

    #[test]
    fn a_null_input_raises_naming_the_column() {
        let with_null = |name: &str, v: &[f64]| {
            let vals: Vec<Option<f64>> = v
                .iter()
                .enumerate()
                .map(|(i, &x)| (i != 2).then_some(x))
                .collect();
            Series::new(name.into(), vals)
        };
        let mut response = Inputs::new();
        response.y = with_null("o4", &o4());
        let mut predictor = Inputs::new();
        predictor.x = vec![series("x2", &X2), with_null("y", &Y)];
        let mut weight = Inputs::new();
        weight.w = with_null("w", &W);

        for (inp, what, col) in [
            (response, "response", "o4"),
            (predictor, "predictor", "y"),
            (weight, "weight", "w"),
        ] {
            let e = inp.fit().err().expect("a null input");
            assert!(
                matches!(&e, RegressionError::NullValues { what: got, col: c } if *got == what && c == col),
                "{e}"
            );
            assert_eq!(crate::errors::Coded::code(&e), "MISSING_VALUES");
        }
    }

    #[test]
    fn integer_columns_fit_as_their_float_values() {
        // Doubled weights are whole numbers; g2 is a 0/1 predictor.
        let w2 = W.map(|w| 2.0 * w);
        let mut floats = Inputs::new();
        floats.x = vec![series("x2", &X2), series("g2", &G2.map(f64::from))];
        floats.w = series("w", &w2);
        let want = floats.fit().unwrap();

        let codes = o4();
        for y in [
            Series::new("o4".into(), codes.map(|c| c as i32)),
            Series::new("o4".into(), codes.map(|c| c as i64)),
            Series::new("o4".into(), codes.map(|c| c as u32)),
        ] {
            let mut ints = floats.clone();
            ints.y = y;
            ints.x[1] = Series::new("g2".into(), G2.map(i64::from));
            ints.w = Series::new("w".into(), w2.map(|w| w as i64));
            let got = ints.fit().unwrap();
            assert_eq!(got.params, want.params);
            assert_eq!(got.cov_params, want.cov_params);
        }
    }

    #[test]
    fn row_order_changes_nothing() {
        let base = Inputs::new().fit().unwrap();
        let rev = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
        let rev_int = |v: &[i64]| v.iter().rev().copied().collect::<Vec<_>>();
        let mut inp = Inputs::new();
        inp.y = series("o4", &rev(&o4()));
        inp.x = vec![series("x2", &rev(&X2)), series("y", &rev(&Y))];
        inp.w = series("w", &rev(&W));
        inp.strata = Some(Series::new("st".into(), rev_int(&STRATA)));
        inp.psu = Some(Series::new("psu".into(), rev_int(&PSU)));
        let r = inp.fit().unwrap();
        assert_all_close(&r.params, &base.params, 1e-10);
        assert_all_close(&r.cov_params, &base.cov_params, 1e-9);
    }

    #[test]
    fn rescaling_a_predictor_rescales_only_its_coefficient() {
        let base = Inputs::new().fit().unwrap();
        for c in [1e6, 1e-6] {
            let mut inp = Inputs::new();
            inp.x = vec![series("x2", &X2.map(|v| c * v)), series("y", &Y)];
            let r = inp.fit().unwrap();
            let mut want = base.params.clone();
            want[0] /= c;
            assert_all_close(&r.params, &want, 1e-9);
            let mut want_se = ses(&base);
            want_se[0] /= c;
            assert_all_close(&ses(&r), &want_se, 1e-9);
        }
    }

    #[test]
    fn a_negative_weight_drops_the_row_like_a_zero_weight() {
        let mut negative = W;
        negative[2] = -1.0;
        let mut zero = W;
        zero[2] = 0.0;
        let mut a = Inputs::new();
        a.w = series("w", &negative);
        let mut b = Inputs::new();
        b.w = series("w", &zero);
        let (a, b) = (a.fit().unwrap(), b.fit().unwrap());
        assert_eq!(a.n_obs, N - 1);
        assert_eq!(a.params, b.params);
        assert_eq!(a.cov_params, b.cov_params);
    }

    #[test]
    fn no_contributing_rows_raises_too_few_observations() {
        let mut zero = Inputs::new();
        zero.w = series("w", &[0.0; N]);
        let mut empty = Inputs::new();
        empty.y = series("o4", &[]);
        empty.x = vec![series("x2", &[]), series("y", &[])];
        empty.w = series("w", &[]);
        empty.strata = None;
        empty.psu = None;
        for inp in [zero, empty] {
            let e = inp.fit().err().expect("no rows");
            assert!(
                matches!(e, RegressionError::TooFewObservations { n_obs: 0, k: 5 }),
                "{e}"
            );
        }
    }

    /// The parallel-lines fits on the fixture's full design.
    fn parallel(
        link: &str,
        w: &[f64],
        mask: Option<&[bool]>,
        calib: Option<&CalibSweep>,
    ) -> ParallelResult {
        let st = strata().as_materialized_series().clone();
        let ps = psu().as_materialized_series().clone();
        fit_ordinal_parallel(
            &series("o4", &o4()),
            &predictors(),
            4,
            &series("w", w),
            Some(&st),
            Some(&ps),
            None,
            None,
            mask,
            link,
            1e-10,
            100,
            calib,
            SingletonRule::NONE,
        )
        .unwrap()
    }

    fn par_ses(r: &ParallelResult) -> Vec<f64> {
        let p = r.params.len();
        (0..p).map(|a| r.cov_params[a * p + a].sqrt()).collect()
    }

    /// Wald F on predictor `col`'s slope differences between adjacent cuts, as the reference script's `wald`.
    fn wald_f(r: &ParallelResult, col: usize) -> f64 {
        let (q, p) = (r.converged.len(), r.params.len());
        let m = p / q;
        let at = |j: usize| j * m + col;
        let cov = |a: usize, b: usize| r.cov_params[a * p + b];
        let d: Vec<f64> = (0..q - 1)
            .map(|j| r.params[at(j)] - r.params[at(j + 1)])
            .collect();
        let cvc = Mat::<f64>::from_fn(q - 1, q - 1, |a, b| {
            cov(at(a), at(b)) - cov(at(a), at(b + 1)) - cov(at(a + 1), at(b))
                + cov(at(a + 1), at(b + 1))
        });
        let inv = invert_matrix(cvc.as_ref(), q - 1).unwrap();
        let mut w = 0.0;
        for a in 0..q - 1 {
            for b in 0..q - 1 {
                w += d[a] * inv[(a, b)] * d[b];
            }
        }
        w / (q - 1) as f64
    }

    /// (params, SEs, Wald F of x2 and y) from tests/golden/kernel_unit_r.R's `parallel`.
    type ParallelRef = ([f64; 9], [f64; 9], [f64; 2]);

    fn assert_parallel_matches(r: &ParallelResult, (params, se, wald): &ParallelRef) {
        assert!(r.converged.iter().all(|&c| c));
        // Both sides stop on steps ~1e-10 relative, well inside 1e-8.
        assert_all_close(&r.params, params, 1e-8);
        assert_all_close(&par_ses(r), se, 1e-8);
        assert_all_close(&[wald_f(r, 0), wald_f(r, 1)], wald, 1e-8);
    }

    const R_PARALLEL: [(&str, ParallelRef); 4] = [
        (
            "logit",
            (
                [
                    2.54642025084033374,
                    0.28993441799373165,
                    4.05400877378323443,
                    2.81216440829377268,
                    -1.18409094733039377,
                    1.65661436835025411,
                    1.63990380295550575,
                    1.32397326484502553,
                    11.10401035075518195,
                ],
                [
                    4.0441137915751790,
                    2.5235839514409295,
                    3.4216215939480779,
                    2.4721246568653537,
                    1.7120898363762340,
                    2.0309547007366366,
                    2.4568603084699183,
                    1.0429134686958563,
                    5.5633317330402194,
                ],
                [0.61424004262414877, 67.09195594467516344],
            ),
        ),
        (
            "probit",
            (
                [
                    1.34014772706154028,
                    0.27455216083002404,
                    2.50645417050440678,
                    1.57278277668847499,
                    -0.64260976075957388,
                    1.01525258912425254,
                    0.95366616163118789,
                    0.73374832323508743,
                    6.36512245706443114,
                ],
                [
                    1.67848673634196999,
                    1.12556647875088611,
                    1.94050825970215146,
                    1.32462557054715280,
                    0.98108425017137346,
                    1.26249413773144514,
                    1.33688142092258833,
                    0.76145531776683206,
                    2.41879726663867967,
                ],
                [0.7511455558821678, 19.2902603119330642],
            ),
        ),
        (
            "cloglog",
            (
                [
                    0.78621373449143650,
                    1.10040223462596498,
                    3.88300945157628696,
                    1.52451166393422799,
                    -0.53023253809782456,
                    0.91042949090295489,
                    1.09282104626545973,
                    1.41372409272194344,
                    9.45056059940220905,
                ],
                [
                    1.90196241143876033,
                    1.73071679467580219,
                    3.06973670501302109,
                    1.15568553008497799,
                    0.90146879105311961,
                    1.23505859595825429,
                    1.23974862797285712,
                    0.78472345226662288,
                    5.57923189188600599,
                ],
                [15.522367824976049, 20.575987132792484],
            ),
        ),
        (
            "loglog",
            (
                [
                    2.031507317568733928,
                    -0.017391857925629247,
                    2.968025427783385517,
                    2.064715511047683805,
                    -1.001619783097434047,
                    1.133642409338120327,
                    1.052596224985411055,
                    0.638288378718617544,
                    6.745018167149191335,
                ],
                [
                    2.06807936449330709,
                    0.98049849469788641,
                    1.84127674221614690,
                    1.94170256654626194,
                    1.53521717977571548,
                    2.10641972864993177,
                    1.77861928027641358,
                    1.40046653310287761,
                    2.92933254663734299,
                ],
                [0.20126801906488787, 1.50093144442549598],
            ),
        ),
    ];

    #[test]
    fn parallel_fits_match_binary_glms_on_stacked_influence() {
        for (link, want) in &R_PARALLEL {
            let r = parallel(link, &W, None, None);
            assert_eq!(r.n_obs, N, "{link}");
            assert_parallel_matches(&r, want);
        }
    }

    #[test]
    fn parallel_covariance_matches_across_cuts() {
        let want = [
            16.35485635920856851,
            -9.78807426773982669,
            -8.32179483485331239,
            8.01702630947549899,
            -6.23350124635499725,
            -7.65169870157796694,
            0.37244201198302090,
            3.31561161594565545,
            17.55933356209239093,
            -9.78807426773982669,
            6.36847595997021454,
            6.92578213372616602,
            -5.82488966490841520,
            4.22968287787277575,
            4.27205753144215450,
            -1.55240740813417677,
            -1.82518106203973285,
            -12.76132417752607928,
            -8.32179483485331239,
            6.92578213372616602,
            11.70749433217178392,
            -7.90880888295843576,
            5.00980532020374092,
            2.57521629849247935,
            -4.86337357335770903,
            -1.22882495539271175,
            -17.15766215076655499,
            8.01702630947549899,
            -5.82488966490841520,
            -7.90880888295843576,
            6.11140031908164172,
            -4.14797365263819717,
            -3.33694473142917625,
            3.40241334045909660,
            1.09911389053044184,
            13.63873981203574282,
            -6.23350124635499725,
            4.22968287787277575,
            5.00980532020374092,
            -4.14797365263819717,
            2.93125160782280014,
            2.77184037913523307,
            -1.85792132896094420,
            -0.95091978153984635,
            -9.27646641878191325,
            -7.65169870157796694,
            4.27205753144215450,
            2.57521629849247935,
            -3.33694473142917625,
            2.77184037913523307,
            4.12477699644424067,
            -0.33461843747175107,
            -1.28418158791556691,
            -7.74088152705971666,
            0.37244201198302090,
            -1.55240740813417677,
            -4.86337357335770903,
            3.40241334045909660,
            -1.85792132896094420,
            -0.33461843747175107,
            6.03616257533490153,
            -1.30776581586079454,
            8.61988879828810539,
            3.31561161594565545,
            -1.82518106203973285,
            -1.22882495539271175,
            1.09911389053044184,
            -0.95091978153984635,
            -1.28418158791556691,
            -1.30776581586079454,
            1.08766850318722308,
            1.96856102147861733,
            17.55933356209239093,
            -12.76132417752607928,
            -17.15766215076655499,
            13.63873981203574282,
            -9.27646641878191325,
            -7.74088152705971666,
            8.61988879828810539,
            1.96856102147861733,
            30.95065997185229278,
        ];
        let r = parallel("logit", &W, None, None);
        assert_all_close(&r.cov_params, &want, 1e-8);
    }

    #[test]
    fn parallel_wald_matches_the_stacked_svyglm_route() {
        // regTermTest on one svyglm(yb ~ split * (x2 + y)) over a copy of the data per cut.
        let want = [0.61424004262423215, 67.09195594468427259];
        let r = parallel("logit", &W, None, None);
        assert_all_close(&[wald_f(&r, 0), wald_f(&r, 1)], &want, 1e-8);
    }

    #[test]
    fn parallel_domain_keeps_the_full_design() {
        let mask: Vec<bool> = G3.iter().map(|&g| g != 0).collect();
        let r = parallel("logit", &W, Some(&mask), None);
        assert_eq!(r.n_obs, 8);
        assert_parallel_matches(
            &r,
            &(
                [
                    2.15706735654123394,
                    0.41024997984942502,
                    3.91647080444263862,
                    5.90474522985489969,
                    -3.84061864512288942,
                    -1.46376188285655173,
                    1.13697989201940786,
                    0.55072566734347972,
                    7.02639707841820105,
                ],
                [
                    4.0417888092155287,
                    2.5226282196965943,
                    3.4804461890441298,
                    5.3134805411477011,
                    3.8121882726303329,
                    4.3809816611924841,
                    2.0519530832617652,
                    1.1157898111503590,
                    3.4507447602192824,
                ],
                [0.82941419679130957, 1.12086861531487880],
            ),
        );
    }

    #[test]
    fn parallel_poststratified_matches() {
        // postStratify(des, ~r, Freq = c(15, 13)): each row scaled to its cell's population.
        let cell_w = |c: u32| (0..N).filter(|&i| ROW[i] == c).map(|i| W[i]).sum::<f64>();
        let pop = [15.0, 13.0];
        let ps_w: Vec<f64> = (0..N)
            .map(|i| W[i] * pop[ROW[i] as usize] / cell_w(ROW[i]))
            .collect();
        let calib = CalibSweep::new(
            SweepKind::Cells,
            vec![ROW.to_vec()],
            vec![2],
            vec![],
            W.to_vec(),
            ps_w.clone(),
            true,
        );
        let r = parallel("logit", &ps_w, None, Some(&calib));
        assert_parallel_matches(
            &r,
            &(
                [
                    2.50694826886649436,
                    0.25331171787658091,
                    3.98153498754646229,
                    2.77107840003564343,
                    -1.02306888516338312,
                    2.35580506891037533,
                    1.66895675075962124,
                    1.42456787979241462,
                    11.68452422123475642,
                ],
                [
                    3.9120413183465423,
                    2.4270621688283112,
                    3.3655472653180696,
                    2.3314693061702259,
                    1.5516694051862345,
                    2.4464675603359693,
                    2.4161636071109109,
                    1.0013317564540820,
                    6.0287528146384837,
                ],
                [0.7498853462944558, 33.8830739935241922],
            ),
        );
    }

    #[test]
    fn each_cut_is_the_two_level_fit_of_its_split() {
        for link in LINKS {
            let r = parallel(link, &W, None, None);
            let p = r.params.len();
            for j in 0..3 {
                let split = o4().map(|c| if c > j as f64 { 1.0 } else { 0.0 });
                let mut inp = Inputs::new();
                inp.y = series("split", &split);
                inp.n_levels = 2;
                inp.link = link;
                let one = inp.fit().unwrap();
                let block = j * 3..(j + 1) * 3;
                assert_eq!(r.converged[j], one.converged, "{link} cut {j}");
                assert_eq!(r.iterations[j], one.iterations, "{link} cut {j}");
                assert_all_close(&r.params[block.clone()], &one.params, 1e-12);
                for (a, ra) in block.clone().enumerate() {
                    for (b, rb) in block.clone().enumerate() {
                        assert_relative_eq!(
                            r.cov_params[ra * p + rb],
                            one.cov_params[a * 3 + b],
                            max_relative = 1e-12
                        );
                    }
                }
            }
        }
    }

    /// JKn replicate `r` of the fixture: PSU r dropped, its stratum's other PSU doubled.
    fn jkn(r: i64) -> Vec<f64> {
        let h = STRATA[PSU.iter().position(|&p| p == r).unwrap()];
        (0..N)
            .map(|i| match (PSU[i] == r, STRATA[i] == h) {
                (true, _) => 0.0,
                (false, true) => 2.0 * W[i],
                (false, false) => W[i],
            })
            .collect()
    }

    fn parallel_reps(
        rep_weights: &[Series],
        start: &[f64],
    ) -> RResult<Vec<RResult<ParallelRepFit>>> {
        fit_ordinal_parallel_reps(
            &series("o4", &o4()),
            &predictors(),
            4,
            rep_weights,
            None,
            None,
            "probit",
            start,
            1e-10,
            100,
        )
    }

    #[test]
    fn parallel_replicate_refits_match_and_a_separated_one_is_flagged() {
        let want = [
            [
                0.41061765003332901,
                0.67251818627994508,
                2.25801746882139032,
                1.14596260610721101,
                -0.16602729720895143,
                2.06114781776406542,
                2.02325618674524366,
                -0.41805980965973222,
                3.44504331987545465,
            ],
            [
                0.66474744902075644,
                0.80310537858136688,
                3.48244295903108014,
                1.09440409958160312,
                -0.30295228137130142,
                1.23863253333521062,
                1.08321724357803695,
                0.52263159971440964,
                5.97203575564543332,
            ],
        ];
        let start = parallel("probit", &W, None, None).params;
        let reps = parallel_reps(
            &[
                series("r1", &jkn(1)),
                series("r2", &jkn(2)),
                series("r6", &jkn(6)),
            ],
            &start,
        )
        .unwrap();
        for (got, want) in [&reps[0], &reps[2]].into_iter().zip(want) {
            let got = got.as_ref().unwrap();
            assert!(got.converged.iter().all(|&c| c));
            assert_all_close(&got.params, &want, 1e-8);
        }
        // Dropping PSU 2 leaves the first cut separated by x2 and y; glm runs its slopes off to ~800.
        assert_eq!(reps[1].as_ref().unwrap().converged, [false, true, true]);
    }

    #[test]
    fn a_parallel_start_of_the_wrong_length_raises_shape_mismatch() {
        let e = parallel_reps(&[series("r1", &W)], &[0.0; 5])
            .err()
            .expect("start has 5 of 9 parameters");
        assert_eq!(e.to_string(), "start has length 5, expected 9");
    }

    #[test]
    fn parallel_checks_the_ordinal_outcome() {
        let st = strata().as_materialized_series().clone();
        let ps = psu().as_materialized_series().clone();
        let run = |y: &[f64], w: &[f64]| {
            fit_ordinal_parallel(
                &series("o4", y),
                &predictors(),
                4,
                &series("w", w),
                Some(&st),
                Some(&ps),
                None,
                None,
                None,
                "logit",
                1e-10,
                100,
                None,
                SingletonRule::NONE,
            )
            .err()
            .expect("invalid outcome")
        };
        let mut bad = o4();
        bad[2] = 4.0;
        let e = run(&bad, &W);
        assert!(
            matches!(e, RegressionError::OrdinalCode { row: 2, .. }),
            "{e}"
        );
        let starved: Vec<f64> = (0..N)
            .map(|i| if o4()[i] == 2.0 { 0.0 } else { W[i] })
            .collect();
        let e = run(&o4(), &starved);
        assert!(matches!(e, RegressionError::OrdinalEmptyLevel(2)), "{e}");
    }

    const SEP_N: usize = 90;

    /// Three levels from x and noise; every third row has dummy `c` = 1 and sits at `c_level`.
    fn sep_data(c_level: f64) -> (Series, Vec<Series>, Vec<bool>) {
        let x: Vec<f64> = (0..SEP_N).map(|i| (i as f64 * 1.7).sin()).collect();
        let is_c: Vec<bool> = (0..SEP_N).map(|i| i % 3 == 2).collect();
        let y: Vec<f64> = (0..SEP_N)
            .map(|i| {
                let s = x[i] + (i as f64 * 2.3).cos();
                match (is_c[i], s) {
                    (true, _) => c_level,
                    (false, s) if s < -0.4 => 0.0,
                    (false, s) if s < 0.6 => 1.0,
                    _ => 2.0,
                }
            })
            .collect();
        let c: Vec<f64> = is_c.iter().map(|&b| f64::from(u8::from(b))).collect();
        (
            series("y", &y),
            vec![series("x", &x), series("c", &c)],
            is_c,
        )
    }

    fn sep_fit(c_level: f64, link: &str, x: &[Series], mask: Option<&[bool]>) -> OrdinalResult {
        fit_ordinal(
            &sep_data(c_level).0,
            x,
            3,
            &series("w", &[1.0; SEP_N]),
            None,
            None,
            None,
            None,
            mask,
            link,
            1e-10,
            100,
            None,
            SingletonRule::NONE,
        )
        .unwrap()
    }

    #[test]
    fn a_level_holding_a_dummy_separates_and_the_rest_fit_the_other_rows() {
        let codes = |c_level: f64| -> Vec<f64> {
            let y = sep_data(c_level).0;
            y.f64().unwrap().into_no_null_iter().collect()
        };
        for c_level in [0.0, 2.0] {
            let (_, x, is_c) = sep_data(c_level);
            let y = codes(c_level);
            for link in LINKS {
                let r = sep_fit(c_level, link, &x, None);
                assert!(!r.converged, "{link}: the dummy runs off to infinity");
                let sep = r.separation.as_ref().expect("separated");
                assert_eq!(sep.boundary_rows, SEP_N / 3, "{link}");
                // Gram over (x, c, kappa_0, kappa_1): c is 0 on every row left.
                for a in 0..4 {
                    assert_eq!(sep.gram[4 + a], 0.0);
                    assert_eq!(sep.gram[a * 4 + 1], 0.0);
                }
                // kappa_j is an edge of the rows at levels j and j + 1.
                for j in 0..2 {
                    let rows = (0..SEP_N)
                        .filter(|&i| !is_c[i] && (y[i] == j as f64 || y[i] == j as f64 + 1.0))
                        .count();
                    assert_eq!(sep.gram[(2 + j) * 4 + 2 + j], rows as f64, "{link}");
                }
                // The separated rows' likelihood is 1 in the limit: the rest is the fit without them.
                let keep: Vec<bool> = is_c.iter().map(|&b| !b).collect();
                let rest = sep_fit(c_level, link, &x[..1], Some(&keep));
                assert!(rest.converged && rest.separation.is_none());
                assert_all_close(&[r.params[0], r.params[2], r.params[3]], &rest.params, 1e-8);
            }
        }
    }

    #[test]
    fn a_dummy_held_in_the_middle_level_is_identified_but_separates_each_cut() {
        let (y, x, _) = sep_data(1.0);
        for link in LINKS {
            let r = sep_fit(1.0, link, &x, None);
            assert!(r.converged && r.separation.is_none(), "{link}");
            let par = fit_ordinal_parallel(
                &y,
                &x,
                3,
                &series("w", &[1.0; SEP_N]),
                None,
                None,
                None,
                None,
                None,
                link,
                1e-10,
                100,
                None,
                SingletonRule::NONE,
            )
            .unwrap();
            // Above the first cut and below the second: c separates both binary fits.
            assert_eq!(par.converged, [false, false], "{link}");
            for sep in &par.separation {
                let sep = sep.as_ref().expect("separated cut");
                assert_eq!(sep.boundary_rows, SEP_N / 3, "{link}");
                for a in 0..3 {
                    assert_eq!(sep.gram[3 + a], 0.0);
                    assert_eq!(sep.gram[a * 3 + 1], 0.0);
                }
            }
        }
    }

    #[test]
    fn a_dummy_spread_over_the_top_levels_separates_with_no_row_at_probability_one() {
        // Dummy rows hold levels 2 and 3 and no other row does: its slope and the top two cuts run off.
        let x: Vec<f64> = (0..SEP_N).map(|i| (i as f64 * 1.7).sin()).collect();
        let c: Vec<f64> = (0..SEP_N)
            .map(|i| f64::from(u8::from(i % 3 == 2)))
            .collect();
        let y: Vec<f64> = (0..SEP_N)
            .map(|i| {
                let high = x[i] + (i as f64 * 2.3).cos() > 0.1;
                2.0 * c[i] + f64::from(u8::from(high))
            })
            .collect();
        for link in LINKS {
            let r = fit_ordinal(
                &series("y", &y),
                &[series("x", &x), series("c", &c)],
                4,
                &series("w", &[1.0; SEP_N]),
                None,
                None,
                None,
                None,
                None,
                link,
                1e-10,
                100,
                None,
                SingletonRule::NONE,
            )
            .unwrap();
            assert!(!r.converged, "{link}");
            // kappa_1 splits the dummy rows from the rest: level 1 loses its upper edge and level 2 its lower one.
            let sep = r.separation.as_ref().expect("separated");
            let inner = (0..SEP_N).filter(|&i| y[i] == 1.0 || y[i] == 2.0).count();
            assert_eq!(sep.boundary_rows, inner, "{link}");
            // Gram over (x, c, kappa_0, kappa_1, kappa_2): kappa_1 is on no edge left, and c moves with kappa_2.
            for a in 0..5 {
                assert_eq!(sep.gram[a * 5 + 3], 0.0, "{link}");
                assert_eq!(sep.gram[a * 5 + 1] + sep.gram[a * 5 + 4], 0.0, "{link}");
            }
            let kept = [0, 2, 4];
            let rest = Mat::<f64>::from_fn(3, 3, |a, b| sep.gram[kept[a] * 5 + kept[b]]);
            assert!(rest.llt(Side::Lower).is_ok(), "{link}");
        }
    }

    /// No coefficient is unidentified: no record, or rows at the boundary that leave the Gram full rank.
    fn identifies_all(sep: &Option<Separation>) -> bool {
        let Some(sep) = sep else {
            return true;
        };
        let p = (sep.gram.len() as f64).sqrt() as usize;
        let g = |a: usize, b: usize| sep.gram[a * p + b];
        // svy's rule: eigenvalues of the diagonally normalized Gram, null below 1e-10.
        let normalized = Mat::<f64>::from_fn(p, p, |a, b| g(a, b) / (g(a, a) * g(b, b)).sqrt());
        let ev = normalized.self_adjoint_eigenvalues(Side::Lower).unwrap();
        ev.iter().all(|&e| e > 1e-10)
    }

    #[test]
    fn identified_fits_leave_every_coefficient_identified() {
        for link in LINKS {
            let r = fit(link, &W, None, None);
            assert!(identifies_all(&r.separation), "{link}");
            if link != "cauchit" {
                let par = parallel(link, &W, None, None);
                assert!(par.separation.iter().all(identifies_all), "{link}");
            }
        }
        // cloglog's double-exponential tail puts ordinary rows at probability 1.
        let par = parallel("cloglog", &W, None, None);
        assert!(par.separation.iter().any(Option::is_some));
    }

    #[test]
    fn replicate_and_cut_refits_carry_their_own_separation() {
        let (y, x, _) = sep_data(2.0);
        let start = sep_fit(2.0, "logit", &x, None).params;
        let reps = fit_ordinal_reps(
            &y,
            &x,
            3,
            &[series("r1", &[1.0; SEP_N]), series("r2", &[2.0; SEP_N])],
            None,
            None,
            "logit",
            &start,
            1e-10,
            100,
        )
        .unwrap();
        for fit in &reps {
            let sep = fit
                .as_ref()
                .unwrap()
                .separation
                .as_ref()
                .expect("separated");
            assert_eq!(sep.boundary_rows, SEP_N / 3);
        }

        // JKn replicate 2 of the R fixture separates only its first cut.
        let full = parallel("probit", &W, None, None).params;
        let cut_reps =
            parallel_reps(&[series("r2", &jkn(2)), series("r1", &jkn(1))], &full).unwrap();
        let separated = cut_reps[0].as_ref().unwrap();
        assert!(separated.separation[0].is_some());
        assert!(separated.separation[1..].iter().all(Option::is_none));
        assert!(
            cut_reps[1]
                .as_ref()
                .unwrap()
                .separation
                .iter()
                .all(Option::is_none)
        );
    }
}
