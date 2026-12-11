//! Sole FFI and minimal RAII boundary for NVIDIA CUDA Driver API, `cuBLASLt`, and `CUPTI`.
//!
//! Raw C handles (`CUstream`, `CUmodule`, `CUfunction`, `CUgraphExec`, `cublasLtHandle_t`, etc.)
//! and dynamic symbol tables remain strictly encapsulated inside `sys/`. Higher-level modules in
//! `makos-cuda` interact exclusively through the RAII primitives re-exported below.

mod context;
mod cublaslt;
pub(crate) mod cupti;
mod dlopen;
mod graph;
mod memory;
mod module;
mod stream;

pub use context::CudaContext;
pub(crate) use cublaslt::{
    CublasLtAlgo, CublasLtHandle, CublasLtMatmulArgs, CublasLtMatmulDesc, CublasLtMatrixLayout,
    CublasLtOp,
};
pub(crate) use dlopen::CUtensorMap;
pub(crate) use graph::{CudaGraphExec, capture_graph};
pub use memory::DeviceBuffer;
pub(crate) use memory::{PinnedHostBuffer, VmmRegion};
pub(crate) use module::{
    CudaFunction, CudaModule, KernelLaunch, TiledTensorMapSpec, encode_tiled_tensor_map,
};
pub(crate) use stream::{CudaEvent, CudaStream};
