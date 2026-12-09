#![deny(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Sole NVIDIA CUDA device runtime crate for `makos`.
//!
//! All CUDA Driver API (`libcuda.so.1`) and `cuBLASLt` (`libcublasLt.so`) symbols are loaded
//! dynamically via runtime `dlopen` with zero build-time CUDA linking, allowing CPU-only hosts
//! to compile the full workspace and execute pure-CPU unit tests cleanly.

pub mod cupti;
pub mod engine;
pub mod error;
pub mod memory;
pub mod resident;
pub(crate) mod sys;
pub mod tensors;

pub use cupti::{CuptiTimestampSource, CuptiTraceCapture, KernelTimingRecord};
pub use engine::{BufferHandle, Engine, EngineConfig, PendingStep, ProgramHandle, VarHandle};
pub use error::{CudaError, pool_error};
pub use makos_step::artifact::{
    self, check_device_sm_compatibility, check_sass_text_for_peer_multicast, decode_sha256_hex,
    extract_device_images, extract_nv_fatbin_images, load_verified_artifact_bytes,
    scan_peer_sass_forbidden, sha256_hex, verify_artifact_sha256,
};
pub use memory::{DeviceBuffer, VmmStateLayout, VmmStatePool};
pub use resident::{
    CapacityOutcome, ResidentCacheConfig, ResidentCacheSession, ResidentResources, ResidentWeight,
    StatePoolCapacity,
};
pub use sys::CudaContext;
pub use tensors::{
    CopySegment, DeviceTensors, EmptyTensors, HostTensors, RankAssignment, ResolvedWeightPlan,
    SafetensorsDir, TensorMeta, Tensors, materialize_plan_to_host, resolve_weight_bind,
    write_safetensors,
};
