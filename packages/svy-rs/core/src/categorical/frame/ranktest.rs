use super::*;

#[allow(clippy::too_many_arguments)]
pub fn compute_svyranktest(
    df: &DataFrame,
    y_col: &str,
    group_col: &str,
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    score_method: Option<&str>,
    singleton_method: Option<&str>,
    domain_col: Option<&str>,
    domain_val: Option<&str>,
    by_col: Option<&str>,
    calib: Option<&CalibSweep>,
    rep: Option<&RepSpec>,
    scores_given: bool,
) -> CResult<DataFrame> {
    match by_col {
        None => compute_svyranktest_single(
            df,
            y_col,
            group_col,
            weight_col,
            strata_col,
            psu_col,
            ssu_col,
            fpc_col,
            fpc_ssu_col,
            score_method,
            singleton_method,
            domain_col,
            domain_val,
            calib,
            rep,
            scores_given,
            None,
        ),
        Some(by) => {
            let frame_levels = prepare_two_sample_data(
                df, y_col, weight_col, group_col, strata_col, psu_col, domain_col, domain_val,
            )?
            .3;
            compute_by_groups(df, by, domain_col, domain_val, |temp_df, d_col, d_val| {
                compute_svyranktest_single(
                    temp_df,
                    y_col,
                    group_col,
                    weight_col,
                    strata_col,
                    psu_col,
                    ssu_col,
                    fpc_col,
                    fpc_ssu_col,
                    score_method,
                    singleton_method,
                    d_col,
                    d_val,
                    calib,
                    rep,
                    scores_given,
                    Some(&frame_levels),
                )
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_svyranktest_single(
    df: &DataFrame,
    y_col: &str,
    group_col: &str,
    weight_col: &str,
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    score_method: Option<&str>,
    singleton_method: Option<&str>,
    domain_col: Option<&str>,
    domain_val: Option<&str>,
    calib: Option<&CalibSweep>,
    rep: Option<&RepSpec>,
    scores_given: bool,
    // By-group only: the frame's levels, so fewer than two weighted groups yields a NaN row, not an error.
    frame_levels: Option<&[String]>,
) -> CResult<DataFrame> {
    let method = score_method
        .map(str::parse::<RankScoreMethod>)
        .transpose()?
        .unwrap_or(RankScoreMethod::Wilcoxon);

    let method_name = if scores_given {
        "custom"
    } else {
        match method {
            RankScoreMethod::Wilcoxon | RankScoreMethod::KruskalWallis => "KruskalWallis",
            RankScoreMethod::VanDerWaerden => "vanderWaerden",
            RankScoreMethod::Median => "median",
        }
    };
    let rep_score = (!scores_given).then_some(method);

    let strata = get_opt_col(df, strata_col)?;
    let psu = get_opt_col(df, psu_col)?;
    let ssu = get_opt_col(df, ssu_col)?;
    let fpc = get_opt_f64(df, fpc_col)?;
    let fpc_ssu = get_opt_f64(df, fpc_ssu_col)?;

    let (y_arr, w_arr, g_arr, levels, n, rows) = prepare_two_sample_data(
        df, y_col, weight_col, group_col, strata_col, psu_col, domain_col, domain_val,
    )?;
    let n_groups = levels.len();

    if let Some(frame) = frame_levels
        && n_groups < 2
        && frame.len() >= 2
    {
        let nan = f64::NAN;
        let n_obs = level_counts(&w_arr, &g_arr, &levels, frame)
            .iter()
            .sum::<u32>();
        let row = if frame.len() == 2 {
            RankRow::two(
                (frame[0].clone(), frame[1].clone()),
                nan,
                nan,
                nan,
                nan,
                nan,
                n_obs,
            )
        } else {
            RankRow::k((frame.len() - 1) as u32, nan, nan, nan, nan, n_obs)
        };
        return row.frame(method_name, y_col, group_col);
    }

    if n_groups == 2 {
        let (level_0, level_1) = (levels[0].clone(), levels[1].clone());
        let res = match rep {
            Some(spec) => {
                ranktest_two_sample_rep(&y_arr, &g_arr, &w_arr, n, rep_score, levels, &rows, spec)?
            }
            None => ranktest_two_sample(
                &y_arr,
                &g_arr,
                &w_arr,
                n,
                strata,
                psu,
                ssu,
                fpc,
                fpc_ssu,
                method,
                singleton_method,
                calib,
                levels,
                &rows,
            )?,
        };

        RankRow::two(
            (level_0, level_1),
            res.delta,
            res.se,
            res.t_stat,
            res.df,
            res.p_value,
            res.n_obs as u32,
        )
        .frame(method_name, y_col, group_col)
    } else {
        let res = match rep {
            Some(spec) => ranktest_k_sample_rep(
                &y_arr, &g_arr, &w_arr, n, n_groups, rep_score, levels, &rows, spec,
            )?,
            None => ranktest_k_sample(
                &y_arr,
                &g_arr,
                &w_arr,
                n,
                n_groups,
                strata,
                psu,
                ssu,
                fpc,
                fpc_ssu,
                method,
                singleton_method,
                calib,
                levels,
                &rows,
            )?,
        };

        RankRow::k(
            res.ndf as u32,
            res.ddf,
            res.chisq,
            res.f_stat,
            res.p_value,
            res.n_obs as u32,
        )
        .with_effects(res.beta, res.cov)
        .frame(method_name, y_col, group_col)
    }
}

/// A rank-test result row. It has the columns of both tests, null where one does not apply,
/// so by-domain rows stack when domains compare different numbers of groups. `beta` and `cov`
/// (row-major) are the group effects behind the F test and their covariance.
struct RankRow {
    levels: Option<(String, String)>,
    delta: Option<f64>,
    se: Option<f64>,
    t: Option<f64>,
    df: Option<f64>,
    ndf: Option<u32>,
    ddf: Option<f64>,
    chisq: Option<f64>,
    f_stat: Option<f64>,
    beta: Option<Vec<f64>>,
    cov: Option<Vec<f64>>,
    p_value: f64,
    n: u32,
}

impl RankRow {
    fn two(
        levels: (String, String),
        delta: f64,
        se: f64,
        t: f64,
        df: f64,
        p_value: f64,
        n: u32,
    ) -> Self {
        Self {
            levels: Some(levels),
            delta: Some(delta),
            se: Some(se),
            t: Some(t),
            df: Some(df),
            ndf: None,
            ddf: None,
            chisq: None,
            f_stat: None,
            beta: None,
            cov: None,
            p_value,
            n,
        }
    }

    fn k(ndf: u32, ddf: f64, chisq: f64, f_stat: f64, p_value: f64, n: u32) -> Self {
        Self {
            levels: None,
            delta: None,
            se: None,
            t: None,
            df: None,
            ndf: Some(ndf),
            ddf: Some(ddf),
            chisq: Some(chisq),
            f_stat: Some(f_stat),
            beta: None,
            cov: None,
            p_value,
            n,
        }
    }

    fn with_effects(self, beta: Vec<f64>, cov: Vec<f64>) -> Self {
        Self {
            beta: Some(beta),
            cov: Some(cov),
            ..self
        }
    }

    fn frame(self, method: &str, y: &str, group: &str) -> CResult<DataFrame> {
        let kind = if self.levels.is_some() {
            "two-sample"
        } else {
            "k-sample"
        };
        let (level_0, level_1) = match self.levels {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };
        let mut frame = df![
            "type" => vec![kind],
            "method" => vec![method],
            "y" => vec![y],
            "group" => vec![group],
            "level_0" => vec![level_0],
            "level_1" => vec![level_1],
            "delta" => vec![self.delta],
            "se" => vec![self.se],
            "t" => vec![self.t],
            "df" => vec![self.df],
            "ndf" => vec![self.ndf],
            "ddf" => vec![self.ddf],
            "chisq" => vec![self.chisq],
            "f_stat" => vec![self.f_stat],
            "p_value" => vec![self.p_value],
            "n" => vec![self.n],
        ]?;
        frame.with_column(list_column("beta", &[self.beta.as_deref()]))?;
        frame.with_column(list_column("cov", &[self.cov.as_deref()]))?;
        Ok(frame)
    }
}
