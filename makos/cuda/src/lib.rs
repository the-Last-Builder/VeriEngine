#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Sole NVIDIA CUDA device runtime crate for `makos`.
//!
//! All CUDA Driver API (`libcuda.so.1`) and `cuBLASLt` (`libcublasLt.so`) symbols are loaded
//! dynamically via runtime `dlopen` with zero build-time CUDA linking, allowing CPU-only hosts
//! to compile the full workspace and execute pure-CPU unit tests cleanly.

pub mod artifact;
pub mod error;
pub mod memory;
pub mod profile;
pub mod resident;
pub mod sys;
pub mod tensors;

pub use artifact::{
    check_device_sm_compatibility, check_sass_text_for_peer_multicast, decode_sha256_hex,
    extract_device_images, extract_nv_fatbin_images, load_verified_artifact_bytes,
    scan_peer_sass_forbidden, sha256_hex, verify_artifact_sha256,
};
pub use error::CudaError;
pub use memory::{
    CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer, RegisteredHostSlab, VmmStateLayout,
    VmmStatePool,
};
pub use profile::{BufferHandle, Engine, EngineConfig, PendingStep, ProgramHandle, VarHandle};
pub use resident::{
    ResidentCacheConfig, ResidentCacheSession, ResidentResources, ResidentWeight, StatePoolCapacity,
};
pub use sys::CudaContext;
pub use tensors::{
    CopySegment, DeviceTensors, RankAssignment, ResolvedWeightPlan, SafetensorsDir, TensorMeta,
    Tensors, WeightStagingPool, load_weight_bind_to_device,
    load_weight_bind_to_device_with_staging, materialize_plan_to_host, resolve_weight_bind,
    write_safetensors,
};
