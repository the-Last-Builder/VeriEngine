//! Structured 5-category runtime errors with explicit blame attribution.
//!
//! `CudaError` aliases [`veriengine_step::Diagnostic`] so runtime, verification, and static graph
//! diagnostics share a single canonical 5-field representation across crate boundaries.

use veriengine_pool::PoolError;
use veriengine_step::Diagnostic;

/// Runtime error classified into one of the five explicit blame categories
/// (`Verify`, `KernelArtifact`, `WeightArtifact`, `CallerApi`, `CudaDriver`).
pub type CudaError = Diagnostic;

/// Converts a pure-CPU [`PoolError`] into a `CallerApi`-attributed [`CudaError`].
pub fn pool_error(err: PoolError) -> CudaError {
    CudaError::caller_api(
        "state_pool",
        "valid pool operation",
        "PoolError",
        err.to_string(),
    )
}

/// Converts a [`vericache::CacheError`] into a `CudaDriver`-attributed [`CudaError`].
pub(crate) fn cache_error(err: vericache::CacheError) -> CudaError {
    CudaError::cuda_driver(
        "VeriCache",
        "successful VeriCache operation",
        "CacheError",
        err.to_string(),
    )
}
