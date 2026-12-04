//! Structured 5-category verification errors with explicit blame attribution.

use std::fmt;

use makos_step::ErrorCategory;

/// Error returned by pure-CPU verification, Parquet I/O, or `Side` backend calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyError {
    pub category: ErrorCategory,
    pub subject: String,
    pub expected: String,
    pub actual: String,
    pub message: String,
}

impl VerifyError {
    /// Creates an error with explicit blame category and expected vs actual context.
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

    /// Creates a `Verify`-category error (graph, baseline, corpus, or configuration error).
    pub fn verify(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::Verify, subject, expected, actual, message)
    }

    /// Creates a `KernelArtifact`-category error.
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

    /// Creates a `WeightArtifact`-category error.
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

    /// Creates a `CallerApi`-category error.
    pub fn caller_api(
        subject: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCategory::CallerApi, subject, expected, actual, message)
    }

    /// Creates a `CudaDriver`-category error.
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

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}: {} (expected {}, got {})",
            self.category, self.subject, self.message, self.expected, self.actual
        )
    }
}

impl std::error::Error for VerifyError {}
