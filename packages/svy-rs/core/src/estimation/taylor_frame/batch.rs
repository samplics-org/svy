//! Batched Taylor estimation across multiple columns sharing one design, calibration, and by-groups.

use crate::estimation::taylor::WeightedCdf;

use super::prop::{LevelCodes, LevelScale};
use super::*;

pub type BatchQuantileRow = (DataFrame, Vec<(Option<String>, Option<WeightedCdf>)>);

struct SharedDesign<'a> {
    weights: &'a Float64Chunked,
    rows: Option<BooleanChunked>,
    design: TaylorDesign,
    n_all: u32,
    df_all: u32,
    active_all: Option<Vec<bool>>,
    groups: Vec<String>,
    masks: Vec<BooleanChunked>,
    group_dfs: Vec<u32>,
    group_ns: Vec<u32>,
    group_actives: Vec<Option<Vec<bool>>>,
}

#[allow(clippy::too_many_arguments)]
fn build_shared<'a>(
    df: &'a DataFrame,
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    calib: Option<CalibSweep>,
) -> EResult<SharedDesign<'a>> {
    let weights = df.column(weight_col)?.f64()?;
    let rows = rows_column(df, domain_rows_col)?;
    let strata = strata_col.map(|c| df.column(c)).transpose()?;
    let psu = psu_col.map(|c| df.column(c)).transpose()?;
    let ssu = ssu_col.map(|c| df.column(c)).transpose()?;
    let fpc = fpc_col
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .transpose()?;
    let fpc_ssu = fpc_ssu_col
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .transpose()?;

    match by_col {
        None => {
            let design = build_taylor_design(strata, psu, ssu, fpc, fpc_ssu, singleton_method)?
                .with_calib(calib);
            let df_all = degrees_of_freedom_from_design(weights, &design, None);
            let n_all = active_count(weights, None);
            let active_all = design.domain_rows(weights.len(), rows.as_ref(), None);
            Ok(SharedDesign {
                weights,
                rows,
                design,
                n_all,
                df_all,
                active_all,
                groups: Vec::new(),
                masks: Vec::new(),
                group_dfs: Vec::new(),
                group_ns: Vec::new(),
                group_actives: Vec::new(),
            })
        }
        Some(by) => {
            let by_str = df.column(by)?.str()?;
            let (unique_groups, design) = rayon::join(
                || crate::estimation::sorted_groups(by_str),
                || build_taylor_design(strata, psu, ssu, fpc, fpc_ssu, singleton_method),
            );
            let unique_groups = unique_groups?;
            let design = design?.with_calib(calib);
            let groups: Vec<String> = unique_groups.iter().flatten().map(str::to_string).collect();
            let masks: Vec<BooleanChunked> = groups
                .par_iter()
                .map(|g| by_str.equal(g.as_str()))
                .collect();
            let group_dfs: Vec<u32> = masks
                .par_iter()
                .map(|m| degrees_of_freedom_from_design(weights, &design, Some(m)))
                .collect();
            let group_ns: Vec<u32> = masks
                .par_iter()
                .map(|m| active_count(weights, Some(m)))
                .collect();
            let group_actives: Vec<Option<Vec<bool>>> = masks
                .par_iter()
                .map(|m| design.domain_rows(weights.len(), rows.as_ref(), Some(m)))
                .collect();
            Ok(SharedDesign {
                weights,
                rows,
                design,
                n_all: 0,
                df_all: 0,
                active_all: None,
                groups,
                masks,
                group_dfs,
                group_ns,
                group_actives,
            })
        }
    }
}

/// Batched means (ungrouped or grouped, with calibration and per-column covariance).
#[allow(clippy::too_many_arguments)]
pub fn compute_mean_batch(
    df: &DataFrame,
    value_cols: &[String],
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    srs: SrsRef,
    calib: Option<CalibSweep>,
) -> EResult<Vec<(DataFrame, Option<Vec<f64>>)>> {
    let sh = build_shared(
        df,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        calib,
    )?;
    let y_cols: Vec<&Float64Chunked> = value_cols
        .iter()
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .collect::<PolarsResult<Vec<_>>>()?;

    (0..value_cols.len())
        .into_par_iter()
        .map(|i| -> EResult<(DataFrame, Option<Vec<f64>>)> {
            let y = y_cols[i];
            let vc = value_cols[i].as_str();
            match by_col {
                None => {
                    let (estimate, variance, se, deff) = if let Ok(est) =
                        point_estimate_mean(y, sh.weights)
                    {
                        let scores = scores_mean_arr(y, sh.weights)?;
                        let (var, se) = var_se(
                            est,
                            taylor_variance_apply_in(&scores, &sh.design, sh.active_all.as_deref()),
                        );
                        let srs_var = srs_variance_mean(y, sh.weights, srs)?;
                        let deff = if srs_var > 0.0 {
                            var / srs_var
                        } else {
                            f64::NAN
                        };
                        (est, var, se, deff)
                    } else {
                        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                    };
                    let out = df!["y" => vec![vc], "est" => vec![estimate], "se" => vec![se],
                        "var" => vec![variance], "df" => vec![sh.df_all], "n" => vec![sh.n_all],
                        "deff" => vec![deff]]?;
                    Ok((out, None))
                }
                Some(by) => {
                    let ng = sh.groups.len();
                    let mut estimates = Vec::with_capacity(ng);
                    let mut ses = Vec::with_capacity(ng);
                    let mut variances = Vec::with_capacity(ng);
                    let mut deffs = Vec::with_capacity(ng);
                    let mut score_cols = Vec::with_capacity(ng);
                    for g in 0..ng {
                        let mask = &sh.masks[g];
                        let Some((est, scores_arr, srs_var)) =
                            mean_domain_parts(y, sh.weights, mask, srs)?
                        else {
                            estimates.push(f64::NAN);
                            ses.push(f64::NAN);
                            variances.push(f64::NAN);
                            deffs.push(f64::NAN);
                            score_cols.push(vec![0.0; y.len()]);
                            continue;
                        };
                        let var = taylor_variance_apply_in(
                            &scores_arr,
                            &sh.design,
                            sh.group_actives[g].as_deref(),
                        );
                        let se = var.max(0.0).sqrt();
                        let deff = if srs_var > 0.0 {
                            var / srs_var
                        } else {
                            f64::NAN
                        };
                        estimates.push(est);
                        ses.push(se);
                        variances.push(var);
                        deffs.push(deff);
                        score_cols.push(scores_arr);
                    }
                    let cov = flat_cov(&score_cols, &sh.design, &estimates);
                    let out = df![by => sh.groups.clone(), "y" => vec![vc; ng],
                        "est" => estimates, "se" => ses, "var" => variances,
                        "df" => sh.group_dfs.clone(), "n" => sh.group_ns.clone(), "deff" => deffs]?;
                    Ok((out, Some(cov)))
                }
            }
        })
        .collect()
}

/// Batched totals (ungrouped or grouped, with calibration and per-column covariance).
#[allow(clippy::too_many_arguments)]
pub fn compute_total_batch(
    df: &DataFrame,
    value_cols: &[String],
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    srs: SrsRef,
    calib: Option<CalibSweep>,
) -> EResult<Vec<(DataFrame, Option<Vec<f64>>)>> {
    let sh = build_shared(
        df,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        calib,
    )?;
    let y_cols: Vec<&Float64Chunked> = value_cols
        .iter()
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .collect::<PolarsResult<Vec<_>>>()?;

    (0..value_cols.len())
        .into_par_iter()
        .map(|i| -> EResult<(DataFrame, Option<Vec<f64>>)> {
            let y = y_cols[i];
            let vc = value_cols[i].as_str();
            match by_col {
                None => {
                    let est = point_estimate_total(y, sh.weights)?;
                    let scores = scores_total_arr(y, sh.weights)?;
                    let var =
                        taylor_variance_apply_in(&scores, &sh.design, sh.active_all.as_deref());
                    let se = var.max(0.0).sqrt();
                    let srs_var = srs_variance_total(y, sh.weights, srs)?;
                    let deff = if srs_var > 0.0 {
                        var / srs_var
                    } else {
                        f64::NAN
                    };
                    let out = df!["y" => vec![vc], "est" => vec![est], "se" => vec![se],
                        "var" => vec![var], "df" => vec![sh.df_all], "n" => vec![sh.n_all],
                        "deff" => vec![deff]]?;
                    Ok((out, None))
                }
                Some(by) => {
                    let ng = sh.groups.len();
                    let mut estimates = Vec::with_capacity(ng);
                    let mut ses = Vec::with_capacity(ng);
                    let mut variances = Vec::with_capacity(ng);
                    let mut deffs = Vec::with_capacity(ng);
                    let mut score_cols = Vec::with_capacity(ng);
                    for g in 0..ng {
                        let mask = &sh.masks[g];
                        let est = point_estimate_total_domain(y, sh.weights, mask)?;
                        let scores = scores_total_domain(y, sh.weights, mask)?;
                        let scores_arr: Vec<f64> =
                            scores.iter().map(|s| s.unwrap_or(0.0)).collect();
                        let var = taylor_variance_apply_in(
                            &scores_arr,
                            &sh.design,
                            sh.group_actives[g].as_deref(),
                        );
                        let se = var.max(0.0).sqrt();
                        let srs_var = srs_variance_total_domain(y, sh.weights, mask, srs)?;
                        let deff = if srs_var > 0.0 {
                            var / srs_var
                        } else {
                            f64::NAN
                        };
                        estimates.push(est);
                        ses.push(se);
                        variances.push(var);
                        deffs.push(deff);
                        score_cols.push(scores_arr);
                    }
                    let cov = flatten_cov(taylor_covariance_apply(&score_cols, &sh.design));
                    let out = df![by => sh.groups.clone(), "y" => vec![vc; ng],
                        "est" => estimates, "se" => ses, "var" => variances,
                        "df" => sh.group_dfs.clone(), "n" => sh.group_ns.clone(), "deff" => deffs]?;
                    Ok((out, Some(cov)))
                }
            }
        })
        .collect()
}

/// Batched ratios (ungrouped or grouped, with calibration and per-column covariance).
#[allow(clippy::too_many_arguments)]
pub fn compute_ratio_batch(
    df: &DataFrame,
    numerator_cols: &[String],
    denominator_cols: &[String],
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    srs: SrsRef,
    calib: Option<CalibSweep>,
) -> EResult<Vec<(DataFrame, Option<Vec<f64>>)>> {
    if numerator_cols.len() != denominator_cols.len() {
        return Err(EstimationError::PairLengths {
            y: numerator_cols.len(),
            x: denominator_cols.len(),
        });
    }
    let sh = build_shared(
        df,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        calib,
    )?;
    let y_cols: Vec<&Float64Chunked> = numerator_cols
        .iter()
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .collect::<PolarsResult<Vec<_>>>()?;
    let x_cols: Vec<&Float64Chunked> = denominator_cols
        .iter()
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .collect::<PolarsResult<Vec<_>>>()?;

    (0..numerator_cols.len())
        .into_par_iter()
        .map(|i| -> EResult<(DataFrame, Option<Vec<f64>>)> {
            let y = y_cols[i];
            let x = x_cols[i];
            let yc = numerator_cols[i].as_str();
            let xc = denominator_cols[i].as_str();
            match by_col {
                None => {
                    let (estimate, variance, se, deff) =
                        if let Ok(est) = point_estimate_ratio(y, x, sh.weights) {
                            let scores = scores_ratio(y, x, sh.weights)?;
                            let scores_arr: Vec<f64> =
                                scores.iter().map(|s| s.unwrap_or(0.0)).collect();
                            let (var, se) = var_se(
                                est,
                                taylor_variance_apply_in(
                                    &scores_arr,
                                    &sh.design,
                                    sh.active_all.as_deref(),
                                ),
                            );
                            let srs_var = srs_variance_ratio(y, x, sh.weights, srs)?;
                            let deff = if srs_var > 0.0 {
                                var / srs_var
                            } else {
                                f64::NAN
                            };
                            (est, var, se, deff)
                        } else {
                            (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                        };
                    let out = df!["y" => vec![yc], "x" => vec![xc], "est" => vec![estimate],
                        "se" => vec![se], "var" => vec![variance], "df" => vec![sh.df_all],
                        "n" => vec![sh.n_all], "deff" => vec![deff]]?;
                    Ok((out, None))
                }
                Some(by) => {
                    let ng = sh.groups.len();
                    let mut estimates = Vec::with_capacity(ng);
                    let mut ses = Vec::with_capacity(ng);
                    let mut variances = Vec::with_capacity(ng);
                    let mut deffs = Vec::with_capacity(ng);
                    let mut score_cols = Vec::with_capacity(ng);
                    for g in 0..ng {
                        let mask = &sh.masks[g];
                        let Ok(est) = point_estimate_ratio_domain(y, x, sh.weights, mask) else {
                            estimates.push(f64::NAN);
                            ses.push(f64::NAN);
                            variances.push(f64::NAN);
                            deffs.push(f64::NAN);
                            score_cols.push(vec![0.0; y.len()]);
                            continue;
                        };
                        let scores = scores_ratio_domain(y, x, sh.weights, mask)?;
                        let scores_arr: Vec<f64> =
                            scores.iter().map(|s| s.unwrap_or(0.0)).collect();
                        let var = taylor_variance_apply_in(
                            &scores_arr,
                            &sh.design,
                            sh.group_actives[g].as_deref(),
                        );
                        let se = var.max(0.0).sqrt();
                        let srs_var = srs_variance_ratio_domain(y, x, sh.weights, mask, srs)?;
                        let deff = if srs_var > 0.0 {
                            var / srs_var
                        } else {
                            f64::NAN
                        };
                        estimates.push(est);
                        ses.push(se);
                        variances.push(var);
                        deffs.push(deff);
                        score_cols.push(scores_arr);
                    }
                    let cov = flat_cov(&score_cols, &sh.design, &estimates);
                    let out = df![by => sh.groups.clone(), "y" => vec![yc; ng],
                        "x" => vec![xc; ng], "est" => estimates, "se" => ses, "var" => variances,
                        "df" => sh.group_dfs.clone(), "n" => sh.group_ns.clone(), "deff" => deffs]?;
                    Ok((out, Some(cov)))
                }
            }
        })
        .collect()
}

/// Batched proportions or factor totals (ungrouped or grouped, with full covariance and calibration).
#[allow(clippy::too_many_arguments)]
pub fn compute_levels_batch(
    df: &DataFrame,
    value_cols: &[String],
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    srs: SrsRef,
    calib: Option<CalibSweep>,
    scale: LevelScale,
) -> EResult<Vec<(DataFrame, Vec<f64>)>> {
    let sh = build_shared(
        df,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        calib,
    )?;
    let value_series_str: Vec<Column> = value_cols
        .iter()
        .map(|vc| df.column(vc)?.cast(&DataType::String))
        .collect::<PolarsResult<Vec<_>>>()?;
    let value_strs: Vec<&StringChunked> = value_series_str
        .iter()
        .map(|s| s.str())
        .collect::<PolarsResult<Vec<_>>>()?;

    (0..value_cols.len())
        .into_par_iter()
        .map(|i| -> EResult<(DataFrame, Vec<f64>)> {
            let vc = value_cols[i].as_str();
            let coded = LevelCodes::new(value_strs[i]);
            let levels = &coded.levels;
            let indicators: Vec<Float64Chunked> =
                (0..levels.len()).map(|j| coded.indicator(j)).collect();

            match by_col {
                None => {
                    let nl = levels.len();
                    let mut estimates = Vec::with_capacity(nl);
                    let mut ses = Vec::with_capacity(nl);
                    let mut variances = Vec::with_capacity(nl);
                    let mut deffs = Vec::with_capacity(nl);
                    let mut score_cols = Vec::with_capacity(nl);
                    for ind in &indicators {
                        let (est, scores_arr, srs_var) = match scale {
                            LevelScale::Share => match point_estimate_mean(ind, sh.weights) {
                                Ok(e) => (
                                    e,
                                    scores_mean_arr(ind, sh.weights)?,
                                    srs_variance_mean(ind, sh.weights, srs)?,
                                ),
                                Err(_) => (f64::NAN, vec![0.0; ind.len()], f64::NAN),
                            },
                            LevelScale::Count => (
                                point_estimate_total(ind, sh.weights)?,
                                scores_total_arr(ind, sh.weights)?,
                                srs_variance_total(ind, sh.weights, srs)?,
                            ),
                        };
                        let (var, se) = var_se(
                            est,
                            taylor_variance_apply_in(
                                &scores_arr,
                                &sh.design,
                                sh.active_all.as_deref(),
                            ),
                        );
                        let deff = if srs_var > 0.0 {
                            var / srs_var
                        } else {
                            f64::NAN
                        };
                        estimates.push(est);
                        ses.push(se);
                        variances.push(var);
                        deffs.push(deff);
                        score_cols.push(scores_arr);
                    }
                    let cov = flat_cov_in(
                        &score_cols,
                        &sh.design,
                        &estimates,
                        sh.active_all.as_deref(),
                    );
                    let out = df!["y" => vec![vc; nl], "level" => levels.clone(),
                        "est" => estimates, "se" => ses, "var" => variances,
                        "df" => vec![sh.df_all; nl], "n" => vec![sh.n_all; nl], "deff" => deffs]?;
                    Ok((out, cov))
                }
                Some(by) => {
                    let ng = sh.groups.len();
                    let nl = levels.len();
                    let n_rows = ng * nl;
                    let mut by_vals = Vec::with_capacity(n_rows);
                    let mut level_vals = Vec::with_capacity(n_rows);
                    let mut estimates = Vec::with_capacity(n_rows);
                    let mut ses = Vec::with_capacity(n_rows);
                    let mut variances = Vec::with_capacity(n_rows);
                    let mut ns = Vec::with_capacity(n_rows);
                    let mut deffs = Vec::with_capacity(n_rows);
                    let mut score_cols = Vec::with_capacity(n_rows);
                    for g in 0..ng {
                        let mask = &sh.masks[g];
                        let active = sh.group_actives[g].as_deref();
                        for (lvl, ind) in levels.iter().zip(&indicators) {
                            let (est, scores_arr, srs_var) = match scale {
                                LevelScale::Share => mean_domain_parts(ind, sh.weights, mask, srs)?
                                    .unwrap_or_else(|| (f64::NAN, vec![0.0; ind.len()], f64::NAN)),
                                LevelScale::Count => (
                                    point_estimate_total_domain(ind, sh.weights, mask)?,
                                    scores_total_domain(ind, sh.weights, mask)?
                                        .iter()
                                        .map(|s| s.unwrap_or(0.0))
                                        .collect(),
                                    srs_variance_total_domain(ind, sh.weights, mask, srs)?,
                                ),
                            };
                            let (var, se) = var_se(
                                est,
                                taylor_variance_apply_in(&scores_arr, &sh.design, active),
                            );
                            let deff = if srs_var > 0.0 {
                                var / srs_var
                            } else {
                                f64::NAN
                            };
                            by_vals.push(sh.groups[g].clone());
                            level_vals.push(lvl.clone());
                            estimates.push(est);
                            ses.push(se);
                            variances.push(var);
                            ns.push(sh.group_ns[g]);
                            deffs.push(deff);
                            score_cols.push(scores_arr);
                        }
                    }
                    let cov = flat_cov(&score_cols, &sh.design, &estimates);
                    let dfs_vec: Vec<u32> = sh
                        .group_dfs
                        .iter()
                        .flat_map(|d| std::iter::repeat_n(*d, nl))
                        .collect();
                    let out = df![by => by_vals, "y" => vec![vc; n_rows], "level" => level_vals,
                        "est" => estimates, "se" => ses, "var" => variances,
                        "df" => dfs_vec, "n" => ns, "deff" => deffs]?;
                    Ok((out, cov))
                }
            }
        })
        .collect()
}

/// Batched quantiles or medians (ungrouped or grouped, with calibration and per-domain CDFs).
#[allow(clippy::too_many_arguments)]
pub fn compute_quantile_batch(
    df: &DataFrame,
    value_cols: &[String],
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    by_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_col: Option<&str>,
    calib: Option<CalibSweep>,
    probs: &[f64],
    q_method: SvyQuantileMethod,
) -> EResult<Vec<BatchQuantileRow>> {
    let sh = build_shared(
        df,
        weight_col,
        strata_col,
        psu_col,
        ssu_col,
        fpc_col,
        fpc_ssu_col,
        by_col,
        singleton_method,
        domain_rows_col,
        calib,
    )?;
    let y_cols: Vec<&Float64Chunked> = value_cols
        .iter()
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .collect::<PolarsResult<Vec<_>>>()?;
    let k = probs.len();

    (0..value_cols.len())
        .into_par_iter()
        .map(|i| -> EResult<BatchQuantileRow> {
            let y = y_cols[i];
            let vc = value_cols[i].as_str();
            match by_col {
                None => {
                    let (rows, cdf) = quantiles_woodruff(
                        y,
                        sh.weights,
                        None,
                        sh.rows.as_ref(),
                        &sh.design,
                        probs,
                        q_method,
                    )?;
                    let mut ests = Vec::with_capacity(k);
                    let mut vars = Vec::with_capacity(k);
                    let mut ses = Vec::with_capacity(k);
                    for (e, v, s) in rows {
                        ests.push(e);
                        vars.push(v);
                        ses.push(s);
                    }
                    let out = df!["y" => vec![vc; k], "prob" => probs.to_vec(), "est" => ests,
                        "se" => ses, "var" => vars, "df" => vec![sh.df_all; k],
                        "n" => vec![sh.n_all; k]]?;
                    Ok((out, vec![(None, cdf)]))
                }
                Some(by) => {
                    let ng = sh.groups.len();
                    let n_rows = ng * k;
                    let mut by_vals = Vec::with_capacity(n_rows);
                    let mut dfs = Vec::with_capacity(n_rows);
                    let mut ns = Vec::with_capacity(n_rows);
                    let mut ests = Vec::with_capacity(n_rows);
                    let mut vars = Vec::with_capacity(n_rows);
                    let mut ses = Vec::with_capacity(n_rows);
                    let mut cdfs = Vec::with_capacity(ng);
                    for g in 0..ng {
                        let (rows, cdf) = quantiles_woodruff(
                            y,
                            sh.weights,
                            Some(&sh.masks[g]),
                            sh.rows.as_ref(),
                            &sh.design,
                            probs,
                            q_method,
                        )?;
                        by_vals.extend(std::iter::repeat_n(sh.groups[g].clone(), k));
                        dfs.extend(std::iter::repeat_n(sh.group_dfs[g], k));
                        ns.extend(std::iter::repeat_n(sh.group_ns[g], k));
                        for (e, v, s) in rows {
                            ests.push(e);
                            vars.push(v);
                            ses.push(s);
                        }
                        cdfs.push((Some(sh.groups[g].clone()), cdf));
                    }
                    let probs_rep: Vec<f64> =
                        std::iter::repeat_n(probs, ng).flatten().copied().collect();
                    let out = df![by => by_vals, "y" => vec![vc; n_rows], "prob" => probs_rep,
                        "est" => ests, "se" => ses, "var" => vars, "df" => dfs, "n" => ns]?;
                    Ok((out, cdfs))
                }
            }
        })
        .collect()
}
