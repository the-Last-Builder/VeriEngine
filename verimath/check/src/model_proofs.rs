//! Verified proof library over `verimath_model`'s pure declarative specifications.
//!
//! Organized in at most two directory levels (`model_proofs/{number,analysis,rounding,opspec}`).
//! See [`crate::spec_laws`] for the curated public theorem catalog.
pub mod analysis;
pub mod number;
pub mod opspec;
pub mod rounding;
