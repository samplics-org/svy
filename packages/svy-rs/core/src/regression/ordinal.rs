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
    check_lengths, check_rank, design_codes, design_vcov_of_totals, invert_matrix, norm_cdf,
};

/// Past this `exp` overflows; the CDFs are flat there anyway.
const EXP_MAX: f64 = 700.0;

/// Step halvings before a Newton step is given up.
const MAX_HALVINGS: usize = 60;

/// Rows per parallel chunk; partials are added in chunk order, so results do not depend on the thread count.
const ROW_CHUNK: usize = 2048;

fn over_row_chunks<T: Send>(n: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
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

struct Newton {
    theta: Vec<f64>,
    iterations: u32,
    converged: bool,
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
}

pub struct OrdinalRepFit {
    pub params: Vec<f64>,
    pub iterations: u32,
    pub converged: bool,
}

fn values(s: &Series, what: &'static str) -> RResult<Vec<f64>> {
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

/// Solve `-H d = g`; a ridge only where -H is not positive definite (cauchit is not log-concave).
fn newton_direction(hess: &Mat<f64>, grad: &[f64]) -> RResult<Vec<f64>> {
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
                return Ok(d);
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
    let k = prep.k;
    let mut theta = start;
    let mut ll = loglik(prep, wt, &theta);
    if !ll.is_finite() || !cuts_ordered(&theta, k) {
        return Err(RegressionError::NonFiniteCoefficients);
    }
    let mut iterations = 0u32;
    let mut converged = false;

    for _ in 0..max_iter {
        let (grad, hess) = derivatives(prep, wt, &theta)?;
        let dir = newton_direction(&hess, &grad)?;

        // Near the optimum the gain is below rounding, so a rounding-sized loss is not a failed step.
        let slack = 1e-12 * (1.0 + ll.abs());
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..MAX_HALVINGS {
            let cand: Vec<f64> = theta.iter().zip(&dir).map(|(t, d)| t + step * d).collect();
            if cuts_ordered(&cand, k) {
                let cand_ll = loglik(prep, wt, &cand);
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
        let small = theta
            .iter()
            .zip(&cand)
            .all(|(old, new)| (new - old).abs() <= tol * (1.0 + new.abs()));
        theta = cand;
        ll = cand_ll;
        if small {
            converged = true;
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
    let cov_params = sandwich(
        &prep,
        &wt,
        &fit.theta,
        strata,
        psu,
        fpc,
        calib,
        singleton,
        domain_mask,
    )?;
    Ok(OrdinalResult {
        params: fit.theta,
        cov_params,
        deviance,
        iterations: fit.iterations,
        n_obs: wt.n_obs,
        converged: fit.converged,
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
            Ok(OrdinalRepFit {
                params: fit.theta,
                iterations: fit.iterations,
                converged: fit.converged,
            })
        })
        .collect())
}

/// `svyrecvar(U (-H)^-1)`: per-row weighted scores times the inverse information, as R's svyolr.
#[allow(clippy::too_many_arguments)]
fn sandwich(
    prep: &Prepared,
    wt: &Weighted,
    theta: &[f64],
    strata: Option<&Series>,
    psu: Option<&Series>,
    fpc: Option<&Series>,
    calib: Option<&CalibSweep>,
    singleton: SingletonRule,
    domain_mask: Option<&[bool]>,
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
    let active = (calib.is_none() && singleton != SingletonRule::NONE).then(|| {
        (0..n)
            .map(|i| domain_mask.is_none_or(|m| m[i]))
            .collect::<Vec<_>>()
    });
    Ok(design_vcov_of_totals(
        &influence,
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
}
