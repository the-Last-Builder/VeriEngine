//! Structured 5-category runtime errors with explicit blame attribution.

use std::fmt;

use makos_pool::PoolError;
use makos_step::{Diagnostic, ErrorCategory, VerifyErrors};

/// Runtime error classified into one of the five explicit blame categories
/// (`Verify`, `KernelArtifact`, `WeightArtifact`, `CallerApi`, `CudaDriver`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaError {
    pub category: ErrorCategory,
    pub subject: String,
    pub expected: String,
    pub actual: String,
    pub message: String,
}

impl CudaError {
    /// Creates an error with explicit blame attribution and expected vs actual values.
    pub fn new(
        category: ErrorCategory,
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            category,
            subject: subject.into(),
            expected: expected.into(),
            actual: actual.into(),
            message: message.into(),
        }
    }

    /// Creates a `Verify`-category error (graph/config/compatibility error).
    pub fn verify(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::Verify, subject, expected, actual, message)
    }

    /// Creates a `KernelArtifact`-category error (missing binary, digest mismatch, ABI mismatch, forbidden SASS).
    pub fn kernel_artifact(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::KernelArtifact,
            subject,
            expected,
            actual,
            message,
        )
    }

    /// Creates a `WeightArtifact`-category error (checkpoint vs weight binding mismatch).
    pub fn weight_artifact(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::WeightArtifact,
            subject,
            expected,
            actual,
            message,
        )
    }

    /// Creates a `CallerApi`-category error (out-of-bounds vars, missing input, invalid handle).
    pub fn caller_api(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::CallerApi, subject, expected, actual, message)
    }

    /// Creates a `CudaDriver`-category error (driver/hardware/library failure).
    pub fn cuda_driver(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(
            ErrorCategory::CudaDriver,
            subject,
            expected,
            actual,
            message,
        )
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {} (expected {}, got {})",
            self.category, self.subject, self.message, self.expected, self.actual
        )
    }
}

impl std::error::Error for CudaError {}

impl From<Diagnostic> for CudaError {
    fn from(err: Diagnostic) -> Self {
        Self {
            category: err.category,
            subject: err.subject,
            expected: err.expected,
            actual: err.actual,
            message: err.message,
        }
    }
}

impl From<VerifyErrors> for CudaError {
    fn from(err: VerifyErrors) -> Self {
        Self::verify(
            "StepGraph",
            "verified StepGraph with 0 diagnostics",
            format!("{} verification error(s)", err.len()),
            err.to_string(),
        )
    }
}

impl From<PoolError> for CudaError {
    fn from(err: PoolError) -> Self {
        Self::caller_api(
            "state_pool",
            "valid pool operation",
            "PoolError",
            err.to_string(),
        )
    }
}

impl From<vericache::CacheError> for CudaError {
    fn from(err: vericache::CacheError) -> Self {
        Self::cuda_driver(
            "VeriCache",
            "successful VeriCache operation",
            "CacheError",
            err.to_string(),
        )
    }
}
