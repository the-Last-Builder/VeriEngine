//! Low-level pure-Rust FFI driver layer (zero C shims, zero build-time driver linkage).
pub mod bootstrap_ffi;
pub mod cuda_ffi;
pub mod host_ffi;
pub mod nvme_ffi;
pub mod rdma_ffi;

use vstd::prelude::*;

verus! {

/// Explicit error classification shared across all pure-Rust FFI drivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverError {
    InvalidArgument,
    OutOfMemory,
    WouldBlock,
    Busy,
    NotFound,
    NotSupported,
    FeatureDisabled,
    DriverUnavailable,
    Io(i32),
    Cuda(i32),
    Rdma(i32),
    Protocol,
    Closed,
}

impl DriverError {
    /// Convert a positive Linux errno value into a structured `DriverError`.
    pub fn from_errno(errno: i32) -> (r: Self)
        ensures
            errno == 22 ==> r == DriverError::InvalidArgument,
            errno == 12 ==> r == DriverError::OutOfMemory,
            errno == 11 ==> r == DriverError::WouldBlock,
            errno == 16 ==> r == DriverError::Busy,
    {
        match errno {
            22 => DriverError::InvalidArgument,
            12 => DriverError::OutOfMemory,
            11 => DriverError::WouldBlock,
            16 => DriverError::Busy,
            2 | 19 => DriverError::NotFound,
            38 | 95 => DriverError::NotSupported,
            other => DriverError::Io(other),
        }
    }
}

} // verus!
