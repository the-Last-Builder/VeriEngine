//! Sole FFI and minimal RAII boundary for NVIDIA CUDA Driver API, `cuBLASLt`, and `CUPTI`.
//!
//! Raw C handles (`CUstream`, `CUmodule`, `CUfunction`, `CUgraphExec`, `cublasLtHandle_t`, etc.)
//! and dynamic symbol tables remain strictly encapsulated inside `sys/`. Higher-level modules in
//! `veriengine-cuda` interact exclusively through the RAII primitives re-exported below.

mod context;
mod cublaslt;
pub(crate) mod cupti;
mod dlopen;
mod graph;
mod ipc;
mod memory;
mod module;
mod nccl;
mod stream;

pub use context::{
    CudaContext, DeviceNumaAffinity, exit_process_immediate, pin_current_process_to_device_numa,
};
pub(crate) use cublaslt::{
    CublasLtAlgo, CublasLtHandle, CublasLtLayouts, CublasLtMatmulArgs, CublasLtMatmulDesc,
    CublasLtMatrixLayout, CublasLtOp,
};
pub(crate) use dlopen::CUtensorMap;
pub(crate) use graph::{CudaGraphExec, capture_graph};
pub use ipc::UnixGroupBootstrap;
pub use memory::DeviceBuffer;
pub(crate) use memory::{
    ImportedPeerVmm, MulticastMapping, PinnedHostBuffer, VmmRegion,
    multicast_recommended_granularity,
};
pub(crate) use module::{
    CudaFunction, CudaModule, KernelLaunch, TiledTensorMapSpec, encode_tiled_tensor_map,
};
pub(crate) use nccl::NcclComm;
pub(crate) use stream::{CudaEvent, CudaStream};
