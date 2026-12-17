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
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Sole NVIDIA CUDA device runtime crate for `veriengine`.
//!
//! All CUDA Driver API (`libcuda.so.1`), `cuBLASLt` (`libcublasLt.so`), and `CUPTI`
//! (`libcupti.so`) symbols are loaded dynamically via runtime `dlopen` with zero build-time CUDA
//! linking, allowing CPU-only hosts to compile the full workspace and execute pure-CPU unit tests
//! cleanly.
//!
//! Public runtime architecture centers on four irreducible concepts:
//! 1. [`CudaContext`] — retained primary GPU device context;
//! 2. [`StatePools`] — permanent fixed-address CUDA VMM state pools + `CopyPlan` transfer engine;
//! 3. [`CacheSession`] — owned RAII `VeriCache` session bound over `Arc<StatePools>`;
//! 4. [`Engine`] — single-GPU online graph execution engine (`load`, `swap_graph`, `enqueue`,
//!    `synchronize`).
//!
//! Offline span debugging, buffer/VMM inspection, cold-L2 cache flushing, and on-demand CUPTI
//! profiling live in [`debug`] and [`cupti`].

pub mod artifact;
pub mod cache;
pub mod cupti;
pub mod debug;
pub mod engine;
pub mod error;
pub mod state_pool;
pub(crate) mod sys;
pub mod weights;

pub use cache::{CacheSession, CacheSessionConfig, CapacityOutcome};
pub use cupti::{
    CuptiSession, CuptiTimestampSource, CuptiTraceCapture, KernelTimingRecord,
    live_attributed_graph_nodes, live_cupti_attr_entries,
};
pub use engine::{
    BufferHandle, Engine, EngineConfig, PendingStep, PreparedGraphSwap, ProgramHandle, VarHandle,
    engine_commit_prepared_graph_swap, engine_commit_prepared_weights, engine_weight_refresh_spec,
    prepare_graph_swap_off_thread,
};
pub use error::{CudaError, pool_error};
pub use state_pool::{
    ComputeStreamRef, StatePoolCapacity, StatePools, StateSpan, VmmStateLayout, VmmStatePool,
};
pub use sys::{
    CudaContext, DeviceBuffer, DeviceNumaAffinity, UnixGroupBootstrap, exit_process_immediate,
    pin_current_process_to_device_numa,
};
pub use veriengine_weights::RankAssignment;
pub use weights::{
    DeviceTensors, EmptyTensors, PreparedWeightRefresh, Tensors, WeightRefreshSpec,
    prepare_weight_refresh_from_dir,
};
