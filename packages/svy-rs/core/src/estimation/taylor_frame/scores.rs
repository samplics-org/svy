use super::*;

/// Variances and row-major covariance of estimates given as linearized score columns.
///
/// `domain_rows_cols` names, per score column, the rows whose strata the singleton rules see. The
/// covariance follows them only when all columns share them, as [`flat_cov`] does.
#[allow(clippy::too_many_arguments)]
pub fn compute_score_covariance(
    df: &DataFrame,
    score_cols: &[String],
    strata_col: Option<&str>,
    psu_col: Option<&str>,
    ssu_col: Option<&str>,
    fpc_col: Option<&str>,
    fpc_ssu_col: Option<&str>,
    singleton_method: Option<&str>,
    domain_rows_cols: Option<&[String]>,
    calib: Option<CalibSweep>,
) -> EResult<(Vec<f64>, Vec<f64>)> {
    if let Some(rows) = domain_rows_cols
        && rows.len() != score_cols.len()
    {
        return Err(EstimationError::PairLengths {
            y: score_cols.len(),
            x: rows.len(),
        });
    }
    let strata = strata_col.map(|c| df.column(c)).transpose()?;
    let psu = psu_col.map(|c| df.column(c)).transpose()?;
    let ssu = ssu_col.map(|c| df.column(c)).transpose()?;
    let fpc = fpc_col
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .transpose()?;
    let fpc_ssu = fpc_ssu_col
        .map(|c| df.column(c).and_then(|s| s.f64()))
        .transpose()?;
    let design =
        build_taylor_design(strata, psu, ssu, fpc, fpc_ssu, singleton_method)?.with_calib(calib);

    let scores = score_cols
        .iter()
        .map(|c| Ok(scores_to_arr(df.column(c)?.f64()?)))
        .collect::<EResult<Vec<_>>>()?;
    let active = |name: Option<&String>| -> EResult<Option<Vec<bool>>> {
        let rows = rows_column(df, name.map(String::as_str))?;
        Ok(design.domain_rows(df.height(), rows.as_ref(), None))
    };
    let actives = (0..score_cols.len())
        .map(|j| active(domain_rows_cols.map(|c| &c[j])))
        .collect::<EResult<Vec<_>>>()?;

    let variances = scores
        .par_iter()
        .zip(&actives)
        .map(|(s, a)| taylor_variance_apply_in(s, &design, a.as_deref()))
        .collect();
    let shared = domain_rows_cols.is_none_or(|c| c.windows(2).all(|w| w[0] == w[1]));
    let active = actives.first().filter(|_| shared).cloned().flatten();
    let cov = taylor_covariance_apply_in(&scores, &design, active.as_deref());
    Ok((variances, flatten_cov(cov)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::{W, Y, floats, psu, strata};
    use approx::assert_relative_eq;

    fn frame() -> DataFrame {
        let sum_w: f64 = W.iter().sum();
        let mean = Y.iter().zip(&W).map(|(y, w)| y * w).sum::<f64>() / sum_w;
        let score = |i: usize| W[i] * (Y[i] - mean) / sum_w;
        let mean_scores: Vec<f64> = (0..Y.len()).map(score).collect();
        let total_scores: Vec<f64> = Y.iter().zip(&W).map(|(y, w)| y * w).collect();
        DataFrame::new_infer_height(vec![
            strata().into_column(),
            psu().into_column(),
            floats("w", &W).into_column(),
            floats("y", &Y).into_column(),
            floats("mean", &mean_scores).into_column(),
            floats("total", &total_scores).into_column(),
        ])
        .unwrap()
    }

    fn covariance(cols: &[&str], rows: Option<&[String]>) -> EResult<(Vec<f64>, Vec<f64>)> {
        let cols: Vec<String> = cols.iter().map(|c| c.to_string()).collect();
        compute_score_covariance(
            &frame(),
            &cols,
            Some("st"),
            Some("psu"),
            None,
            None,
            None,
            None,
            rows,
            None,
        )
    }

    #[test]
    fn a_mean_given_as_scores_has_the_mean_kernels_variance() {
        let df = frame();
        let out = compute_mean_ungrouped(
            &df,
            "y",
            "w",
            Some("st"),
            Some("psu"),
            None,
            None,
            None,
            None,
            None,
            SrsRef::WithReplacement,
            None,
        )
        .unwrap();
        let expected = out.column("var").unwrap().f64().unwrap().get(0).unwrap();
        let (var, cov) = covariance(&["mean", "total"], None).unwrap();
        assert_relative_eq!(var[0], expected, max_relative = 1e-12);
        assert_relative_eq!(cov[0], var[0], max_relative = 1e-12);
        assert_relative_eq!(cov[3], var[1], max_relative = 1e-12);
        assert_eq!(cov[1], cov[2]);
    }

    #[test]
    fn the_covariance_is_half_what_adding_scores_adds() {
        let df = frame();
        let sum = (df.column("mean").unwrap() + df.column("total").unwrap()).unwrap();
        let (_, cov) = covariance(&["mean", "total"], None).unwrap();
        let mut df = df;
        df.with_column(sum.with_name("sum".into())).unwrap();
        let (var, _) = compute_score_covariance(
            &df,
            &["mean".into(), "total".into(), "sum".into()],
            Some("st"),
            Some("psu"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_relative_eq!(
            cov[1],
            (var[2] - var[0] - var[1]) / 2.0,
            max_relative = 1e-9
        );
    }

    #[test]
    fn each_score_needs_its_domain_rows() {
        assert!(covariance(&["mean", "total"], Some(&["d".to_string()])).is_err());
    }
}
