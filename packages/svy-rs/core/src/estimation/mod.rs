//! Survey estimation kernels: Taylor linearisation, replication and association.
//!
//! - Parallel over by-groups and replicates only, each summed in row order: bit-identical output.

pub mod calib_sweep;
pub mod error;

pub mod association;
pub mod replication;
pub mod replication_frame;
pub mod taylor;
pub mod taylor_frame;

// Only what categorical/tabulation.rs uses; anything more warns as an unused import.
pub(crate) use taylor::{
    point_estimate_mean, point_estimate_total, scores_mean, scores_total, singleton_domain_rows,
    srs_variance_mean,
};

use crate::estimation::error::EResult;
use polars::prelude::{ChunkSort, ChunkUnique, StringChunked};

/// Standard error of a variance: a rounding negative is 0, but NaN stays NaN (`f64::max` drops it).
pub(crate) fn se_from_variance(variance: f64) -> f64 {
    if variance.is_nan() {
        return f64::NAN;
    }
    variance.max(0.0).sqrt()
}

/// Unique by-group levels, sorted: `unique()` is hash-ordered and varies by process.
pub(crate) fn sorted_groups(by: &StringChunked) -> EResult<StringChunked> {
    Ok(by.unique()?.sort(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::NewChunkedArray;

    #[test]
    fn sorted_groups_ignores_input_order() {
        let by = StringChunked::from_slice("g".into(), &["c", "a", "b", "a", "c"]);
        let groups = sorted_groups(&by).unwrap();
        let got: Vec<&str> = groups.iter().flatten().collect();
        assert_eq!(got, ["a", "b", "c"]);
    }

    #[test]
    fn se_keeps_an_undefined_variance_and_zeroes_a_rounding_negative() {
        assert!(se_from_variance(f64::NAN).is_nan());
        assert_eq!(se_from_variance(-1e-18), 0.0);
        assert_eq!(se_from_variance(0.0), 0.0);
        assert_eq!(se_from_variance(2.25), 1.5);
    }
}
