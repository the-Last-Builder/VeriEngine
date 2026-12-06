//! Verified hardware drivers for Host CPU, CUDA, NVMe, and RDMA.
#![cfg_attr(
    not(verus_only),
    allow(
        unused_variables,
        unused_imports,
        unused_mut,
        dead_code,
        non_shorthand_field_patterns,
    )
)]
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod host;
#[cfg(feature = "rdma")]
pub mod integration_proofs;
#[cfg(feature = "nvme")]
pub mod nvme;
#[cfg(feature = "rdma")]
pub mod rdma;

pub use transfer_core::{context, domain, memory, transport};
