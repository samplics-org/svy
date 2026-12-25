//! Survey imputation kernels in plain Rust.

pub mod draw;
pub mod error;
pub mod imputer;
pub mod linearize;
pub mod linearize_glm;
pub mod model;
pub mod reimpute_est;

use error::{IResult, ImputationError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImputerMethod {
    Mean,
    Ratio,
    Regression,
    Hotdeck,
    Knn,
    Pmm,
}

impl ImputerMethod {
    pub fn parse(s: &str) -> IResult<Self> {
        match s {
            "mean" => Ok(Self::Mean),
            "ratio" => Ok(Self::Ratio),
            "regression" => Ok(Self::Regression),
            "hotdeck" => Ok(Self::Hotdeck),
            "knn" => Ok(Self::Knn),
            "pmm" => Ok(Self::Pmm),
            other => Err(ImputationError::UnknownMethod(other.to_string())),
        }
    }

    pub fn from_donors(self) -> bool {
        matches!(self, Self::Hotdeck | Self::Knn | Self::Pmm)
    }

    pub fn is_stochastic(self, add_residual: bool) -> bool {
        add_residual || self.from_donors()
    }
}
