//! Design-based one- and two-sample t-tests, matching R's `svyttest`.
//!
//! - One sample is R's svymean; two samples is svyglm(y ~ group), i.e. weighted OLS plus a sandwich.

use crate::categorical::error::CResult;
use polars::prelude::*;

use crate::categorical::replicate::RepSpec;
use crate::estimation::calib_sweep::{CalibSweep, sweep_scores};
use crate::estimation::se_from_variance;
use crate::estimation::taylor::{
    degrees_of_freedom, point_estimate_mean, point_estimate_mean_domain, scores_mean,
    scores_mean_domain, singleton_domain_rows, singleton_rows, taylor_variance_in,
};
use crate::regression::wols::{fit_wols, influence_se};

// ============================================================================
// Result structures
// ============================================================================

/// Result for a one-sample t-test.
#[allow(dead_code)]
pub(crate) struct TTestOneResult {
    pub(crate) estimate: f64,
    pub(crate) se: f64,
    /// estimate - null_value
    pub(crate) diff: f64,
    /// Equals `se` for one sample.
    pub(crate) se_diff: f64,
    pub(crate) t_stat: f64,
    /// degf(design) - 1
    pub(crate) df: f64,
    pub(crate) p_value: f64,
    /// Records in the domain with a nonzero weight and a non-missing y
    pub(crate) n_obs: usize,
}

/// Result for a two-sample t-test.
#[allow(dead_code)]
pub(crate) struct TTestTwoResult {
    /// group1 - group0
    pub(crate) diff: f64,
    pub(crate) se_diff: f64,
    pub(crate) t_stat: f64,
    /// degf(design) - 1
    pub(crate) df: f64,
    pub(crate) p_value: f64,
    pub(crate) levels: Vec<String>,
    pub(crate) group_means: Vec<f64>,
    pub(crate) group_ses: Vec<f64>,
    pub(crate) group_ns: Vec<usize>,
    /// Records in either group
    pub(crate) n_obs: usize,
}

/// Records with a nonzero weight and a non-missing y, within the domain if given.
fn count_active(y: &Float64Chunked, w: &Float64Chunked, domain: Option<&BooleanChunked>) -> usize {
    let active = |(yi, wi): (Option<f64>, Option<f64>)| {
        yi.is_some_and(|v| !v.is_nan()) && wi.is_some_and(|v| v != 0.0 && !v.is_nan())
    };
    match domain {
        None => y.iter().zip(w.iter()).filter(|p| active(*p)).count(),
        Some(mask) => y
            .iter()
            .zip(w.iter())
            .zip(mask.iter())
            .filter(|(p, d)| d.unwrap_or(false) && active(*p))
            .count(),
    }
}

// ============================================================================
// One-sample t-test
// ============================================================================

/// One-sample t-test: R's svyttest(y ~ 1), i.e. svymean with df = degf(design) - 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ttest_one_sample(
    y: &Float64Chunked,
    weights: &Float64Chunked,
    strata: Option<&Column>,
    psu: Option<&Column>,
    ssu: Option<&Column>,
    fpc: Option<&Float64Chunked>,
    fpc_ssu: Option<&Float64Chunked>,
    singleton_method: Option<&str>,
    calib: Option<&CalibSweep>,
    null_value: f64,
) -> CResult<TTestOneResult> {
    let n = count_active(y, weights, None);

    let estimate = point_estimate_mean(y, weights)?;
    let scores = sweep_scores(&scores_mean(y, weights)?, calib);
    let active = singleton_domain_rows(
        singleton_method,
        calib.is_some(),
        strata.is_some(),
        y.len(),
        None,
    )?;
    let variance = taylor_variance_in(
        &scores,
        strata,
        psu,
        ssu,
        fpc,
        fpc_ssu,
        singleton_method,
        active.as_deref(),
    )?;
    let se = se_from_variance(variance);

    let design_df = degrees_of_freedom(weights, strata, psu)? as f64;
    let df = (design_df - 1.0).max(1.0);

    let diff = estimate - null_value;
    let t_stat = if se > 0.0 { diff / se } else { f64::NAN };
    let p_value = crate::categorical::ranktest::two_sided_t_pvalue(t_stat, df);

    Ok(TTestOneResult {
        estimate,
        se,
        diff,
        se_diff: se,
        t_stat,
        df,
        p_value,
        n_obs: n,
    })
}

/// One-sample t-test within a domain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ttest_one_sample_domain(
    y: &Float64Chunked,
    weights: &Float64Chunked,
    domain_mask: &BooleanChunked,
    strata: Option<&Column>,
    psu: Option<&Column>,
    ssu: Option<&Column>,
    fpc: Option<&Float64Chunked>,
    fpc_ssu: Option<&Float64Chunked>,
    singleton_method: Option<&str>,
    calib: Option<&CalibSweep>,
    null_value: f64,
) -> CResult<TTestOneResult> {
    let estimate = point_estimate_mean_domain(y, weights, domain_mask)?;
    let scores = sweep_scores(&scores_mean_domain(y, weights, domain_mask)?, calib);
    let active = singleton_domain_rows(
        singleton_method,
        calib.is_some(),
        strata.is_some(),
        y.len(),
        Some(domain_mask),
    )?;
    let variance = taylor_variance_in(
        &scores,
        strata,
        psu,
        ssu,
        fpc,
        fpc_ssu,
        singleton_method,
        active.as_deref(),
    )?;
    let se = se_from_variance(variance);

    // df from the full design, not the domain subset.
    let design_df = degrees_of_freedom(weights, strata, psu)? as f64;
    let df = (design_df - 1.0).max(1.0);

    let diff = estimate - null_value;
    let t_stat = if se > 0.0 { diff / se } else { f64::NAN };
    let p_value = crate::categorical::ranktest::two_sided_t_pvalue(t_stat, df);

    let n_domain = count_active(y, weights, Some(domain_mask));

    Ok(TTestOneResult {
        estimate,
        se,
        diff,
        se_diff: se,
        t_stat,
        df,
        p_value,
        n_obs: n_domain,
    })
}

// ============================================================================
// Two-sample t-test
// ============================================================================

/// Two-sample t-test: R's svyttest(y ~ group), whose gaussian svyglm sandwich equals weighted OLS + Taylor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ttest_two_sample(
    y: &[f64],
    g: &[u32], // group indices: 0 or 1
    w: &[f64],
    n: usize,
    strata: Option<&Column>,
    psu: Option<&Column>,
    ssu: Option<&Column>,
    fpc: Option<&Float64Chunked>,
    fpc_ssu: Option<&Float64Chunked>,
    singleton_method: Option<&str>,
    calib: Option<&CalibSweep>,
    levels: Vec<String>,
    null_value: f64,
    // The domain's rows for the singleton rules, whatever their weight.
    rows: &[bool],
) -> CResult<TTestTwoResult> {
    let k = 2;
    let mut xmat = vec![0.0; n * k];
    for i in 0..n {
        xmat[i * k] = 1.0;
        xmat[i * k + 1] = g[i] as f64;
    }

    let wols = fit_wols(y, &xmat, w, n, k)?;

    let active = singleton_rows(singleton_method, calib.is_some(), strata.is_some(), rows)?;
    let ses = influence_se(
        &wols.influence,
        w,
        n,
        k,
        strata,
        psu,
        ssu,
        fpc,
        fpc_ssu,
        singleton_method,
        calib,
        active.as_deref(),
    )?;

    let diff = wols.beta[1] - null_value;
    let se_diff = ses[1];
    let t_stat = if se_diff > 0.0 {
        diff / se_diff
    } else {
        f64::NAN
    };

    let y_chunked = Float64Chunked::from_slice("y".into(), y);
    let weights_chunked = Float64Chunked::from_slice("w".into(), w);

    // degf(design) - 1 is R's m$df.resid.
    let design_df = degrees_of_freedom(&weights_chunked, strata, psu)? as f64;
    let df = (design_df - 1.0).max(1.0);

    let p_value = crate::categorical::ranktest::two_sided_t_pvalue(t_stat, df);

    let group_means = vec![wols.beta[0], wols.beta[0] + wols.beta[1]];

    let group_ses = compute_per_group_ses(
        &y_chunked,
        g,
        &weights_chunked,
        strata,
        psu,
        ssu,
        fpc,
        fpc_ssu,
        singleton_method,
        calib,
        rows,
    )?;

    // w is already zero outside the domain and where y is missing.
    let mut group_ns = vec![0usize; 2];
    for (gi, wi) in g.iter().zip(w) {
        if *wi != 0.0 && !wi.is_nan() {
            group_ns[*gi as usize] += 1;
        }
    }

    Ok(TTestTwoResult {
        diff: wols.beta[1], // raw difference (before subtracting null)
        se_diff,
        t_stat,
        df,
        p_value,
        levels,
        group_means,
        group_ses,
        n_obs: group_ns.iter().sum(),
        group_ns,
    })
}

/// Per-group SEs by domain estimation.
#[allow(clippy::too_many_arguments)]
fn compute_per_group_ses(
    y_chunked: &Float64Chunked,
    g: &[u32],
    w_chunked: &Float64Chunked,
    strata: Option<&Column>,
    psu: Option<&Column>,
    ssu: Option<&Column>,
    fpc: Option<&Float64Chunked>,
    fpc_ssu: Option<&Float64Chunked>,
    singleton_method: Option<&str>,
    calib: Option<&CalibSweep>,
    rows: &[bool],
) -> CResult<Vec<f64>> {
    let mut ses = Vec::with_capacity(2);
    for group_val in 0..2u32 {
        let mask_vec: Vec<bool> = g.iter().map(|&gi| gi == group_val).collect();
        let mask = BooleanChunked::from_slice("mask".into(), &mask_vec);
        let in_group: Vec<bool> = mask_vec.iter().zip(rows).map(|(&g, &r)| g && r).collect();

        let scores = sweep_scores(&scores_mean_domain(y_chunked, w_chunked, &mask)?, calib);
        let active = singleton_domain_rows(
            singleton_method,
            calib.is_some(),
            strata.is_some(),
            in_group.len(),
            Some(&BooleanChunked::from_slice("rows".into(), &in_group)),
        )?;
        let var = taylor_variance_in(
            &scores,
            strata,
            psu,
            ssu,
            fpc,
            fpc_ssu,
            singleton_method,
            active.as_deref(),
        )?;
        ses.push(se_from_variance(var));
    }

    Ok(ses)
}

// ============================================================================
// Replication variance
// ============================================================================

/// One-sample t-test on a replicate design (R's svyttest on svyrep.design); df = replicate df - 1.
pub(crate) fn ttest_one_sample_rep(
    y: &Float64Chunked,
    weights: &Float64Chunked,
    domain: Option<&BooleanChunked>,
    null_value: f64,
    spec: &RepSpec,
) -> CResult<TTestOneResult> {
    let n = y.len();
    let mut y_arr = vec![0.0; n];
    let mut w_arr = vec![0.0; n];
    let mut mask = vec![false; n];
    for i in 0..n {
        let yi = y.get(i).unwrap_or(f64::NAN);
        let in_dom = domain.is_none_or(|m| m.get(i).unwrap_or(false));
        if in_dom && !yi.is_nan() {
            y_arr[i] = yi;
            w_arr[i] = weights.get(i).unwrap_or(0.0);
            mask[i] = true;
        }
    }
    let (estimate, reps) = spec.means(&y_arr, &w_arr, &mask);
    let se = se_from_variance(spec.cov(&[estimate], &[reps])[0][0]);
    let df = (spec.df - 1.0).max(1.0);
    let diff = estimate - null_value;
    let t_stat = if se > 0.0 { diff / se } else { f64::NAN };
    Ok(TTestOneResult {
        estimate,
        se,
        diff,
        se_diff: se,
        t_stat,
        df,
        p_value: crate::categorical::ranktest::two_sided_t_pvalue(t_stat, df),
        n_obs: count_active(y, weights, domain),
    })
}

/// Two-sample t-test on a replicate design: R's svrepglm slope per replicate; df = replicate df - 1.
pub(crate) fn ttest_two_sample_rep(
    y: &[f64],
    g: &[u32],
    w: &[f64],
    levels: Vec<String>,
    null_value: f64,
    rows: &[bool],
    spec: &RepSpec,
) -> CResult<TTestTwoResult> {
    let mut means = Vec::with_capacity(2);
    let mut reps = Vec::with_capacity(2);
    let mut group_ns = vec![0usize; 2];
    for group in 0..2u32 {
        // Rows outside the domain, or zero-weighted, are not in R's subset.
        let mask: Vec<bool> = (0..y.len())
            .map(|i| rows[i] && w[i] != 0.0 && g[i] == group)
            .collect();
        group_ns[group as usize] = mask.iter().filter(|&&m| m).count();
        let (m, r) = spec.means(y, w, &mask);
        means.push(m);
        reps.push(r);
    }
    let diff_reps: Vec<f64> = reps[1].iter().zip(&reps[0]).map(|(a, b)| a - b).collect();
    let diff = means[1] - means[0];
    let cov = spec.cov(
        &[means[0], means[1], diff],
        &[reps[0].clone(), reps[1].clone(), diff_reps],
    );
    let se_diff = se_from_variance(cov[2][2]);
    let t_stat = if se_diff > 0.0 {
        (diff - null_value) / se_diff
    } else {
        f64::NAN
    };
    let df = (spec.df - 1.0).max(1.0);
    Ok(TTestTwoResult {
        diff,
        se_diff,
        t_stat,
        df,
        p_value: crate::categorical::ranktest::two_sided_t_pvalue(t_stat, df),
        levels,
        group_means: means,
        group_ses: vec![se_from_variance(cov[0][0]), se_from_variance(cov[1][1])],
        n_obs: group_ns.iter().sum(),
        group_ns,
    })
}

#[cfg(test)]
#[allow(clippy::excessive_precision)] // as R prints them
mod tests {
    use super::*;
    use crate::estimation::replication::VarianceCenter;
    use crate::test_fixtures::{G2, N, W, Y, floats, psu, strata};
    use approx::assert_relative_eq;

    // R values: tests/golden/kernel_unit_r.R. P-values carry the incomplete beta's
    // 1e-14 continued-fraction stop, so they get 1e-12; the rest is a few ulps.

    #[test]
    fn one_sample_matches_r_svyttest() {
        let (st, ps) = (strata(), psu());
        let r = ttest_one_sample(
            &floats("y", &Y),
            &floats("w", &W),
            Some(&st),
            Some(&ps),
            None,
            None,
            None,
            None,
            None,
            0.0,
        )
        .unwrap();
        assert_relative_eq!(r.estimate, 4.1826086956521742, max_relative = 1e-14);
        assert_relative_eq!(r.se, 0.41353154710429291, max_relative = 1e-13);
        assert_relative_eq!(r.t_stat, 10.114364248484573, max_relative = 1e-13);
        assert_eq!(r.df, 2.0);
        assert_relative_eq!(r.p_value, 0.009634102196810301, max_relative = 1e-12);
        assert_eq!(r.n_obs, N);
    }

    #[test]
    fn two_sample_matches_r_svyttest() {
        let (st, ps) = (strata(), psu());
        let r = ttest_two_sample(
            &Y,
            &G2,
            &W,
            N,
            Some(&st),
            Some(&ps),
            None,
            None,
            None,
            None,
            None,
            vec!["0".into(), "1".into()],
            0.0,
            &[true; N],
        )
        .unwrap();
        assert_relative_eq!(r.diff, 1.2647619047619041, max_relative = 1e-13);
        assert_relative_eq!(r.t_stat, 3.0969258648989153, max_relative = 1e-13);
        assert_eq!(r.df, 2.0);
        assert_relative_eq!(r.p_value, 0.090356340868573512, max_relative = 1e-12);
    }

    // Group 1 has no weight in the first replicate, so its mean there is 0/0.
    fn spec_missing_group_one() -> RepSpec {
        RepSpec {
            weights: vec![
                vec![1.0, 2.0, 1.0, 0.0, 0.0, 0.0],
                vec![1.0, 1.0, 1.0, 2.0, 0.0, 1.0],
                vec![0.0, 1.0, 2.0, 1.0, 1.0, 1.0],
            ],
            coefs: vec![1.0 / 3.0; 3],
            center: VarianceCenter::ReplicateMean,
            df: 2.0,
        }
    }
    const Y_REP: [f64; 6] = [1.0, 2.0, 4.0, 3.0, 5.0, 9.0];
    const G_REP: [u32; 6] = [0, 0, 0, 1, 1, 1];

    #[test]
    fn two_sample_group_without_weight_in_a_replicate_has_no_se() {
        let r = ttest_two_sample_rep(
            &Y_REP,
            &G_REP,
            &[1.0; 6],
            vec!["0".into(), "1".into()],
            0.0,
            &[true; 6],
            &spec_missing_group_one(),
        )
        .unwrap();
        // Group 0's replicate means are 9/4, 7/3 and 10/3: variance 157/648.
        assert_relative_eq!(
            r.group_ses[0],
            (157.0_f64 / 648.0).sqrt(),
            max_relative = 1e-14
        );
        assert_relative_eq!(r.diff, 10.0 / 3.0, max_relative = 1e-14);
        for v in [r.group_ses[1], r.se_diff, r.t_stat, r.p_value] {
            assert!(v.is_nan(), "{v}");
        }
    }

    #[test]
    fn one_sample_domain_without_weight_in_a_replicate_has_no_se() {
        let domain = BooleanChunked::from_slice("d".into(), &G_REP.map(|g| g == 1));
        let r = ttest_one_sample_rep(
            &floats("y", &Y_REP),
            &floats("w", &[1.0; 6]),
            Some(&domain),
            0.0,
            &spec_missing_group_one(),
        )
        .unwrap();
        assert_relative_eq!(r.estimate, 17.0 / 3.0, max_relative = 1e-14);
        for v in [r.se, r.se_diff, r.t_stat, r.p_value] {
            assert!(v.is_nan(), "{v}");
        }
    }
}
