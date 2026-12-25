//! Errors raised by the imputation kernels.

use thiserror::Error;

use crate::errors::{Coded, KERNEL_INTERNAL};

pub type IResult<T> = Result<T, ImputationError>;

#[derive(Debug, Error)]
pub enum ImputationError {
    #[error("unknown imputation method '{0}'")]
    UnknownMethod(String),

    #[error("invalid parameter '{name}': {detail}")]
    InvalidParam { name: &'static str, detail: String },

    #[error("array shape mismatch: {detail}")]
    ShapeMismatch { detail: String },

    #[error("cell {cell} has {takers} row(s) not determined by respondents")]
    Undetermined { cell: usize, takers: usize },

    #[error("SVD did not converge in cell {cell}")]
    SvdFailed { cell: usize },

    #[error("eigendecomposition did not converge in cell {cell}")]
    EigenFailed { cell: usize },

    #[error(transparent)]
    Estimation(#[from] crate::estimation::error::EstimationError),
}

impl Coded for ImputationError {
    fn code(&self) -> &'static str {
        match self {
            Self::UnknownMethod(_) | Self::InvalidParam { .. } | Self::ShapeMismatch { .. } => {
                "INVALID_VALUE"
            }
            Self::Undetermined { .. } => "IMPUTATION_NO_DONORS",
            Self::SvdFailed { .. } | Self::EigenFailed { .. } => KERNEL_INTERNAL,
            Self::Estimation(e) => e.code(),
        }
    }

    fn invalid_input(&self) -> bool {
        match self {
            Self::SvdFailed { .. } | Self::EigenFailed { .. } => false,
            Self::Estimation(e) => e.invalid_input(),
            _ => true,
        }
    }
}
