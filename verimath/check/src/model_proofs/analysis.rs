//! Proof laws over `verimath_model::analysis` completed real (`Cut`) definitions.
pub mod addition;
pub mod cut;
pub mod exponential;
pub mod limits;
pub mod logarithm;
pub mod multiplication;
pub mod native;
pub mod positive;
pub mod quotient;
pub mod ring;
pub mod root;
pub mod series;
pub mod variation;
pub mod weighted;
pub mod weighted_range;
pub mod weighted_residual;

pub use cut::*;
