//! Structured 5-category verification errors with explicit blame attribution.
//!
//! `VerifyError` aliases [`makos_step::Diagnostic`] so static graph verification, runtime
//! execution, and e2e verification share one canonical 5-field error representation.

/// Error returned by pure-CPU verification, Parquet I/O, or runner backends.
pub type VerifyError = makos_step::Diagnostic;
