#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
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

//! Model-agnostic online GPU execution runtime and continuous-batching scheduler.
//!
//! All buffer bindings, state pools, and compute programs are projected purely from
//! [`makos_contract::GraphRoleBindings`] and [`makos_contract::ModelPackage`], with zero
//! CLI (`clap`), HTTP/SSE frontend, offline verification (`makos-verify` / Parquet), or
//! synchronous debug readback API dependencies.

pub mod cache_ops;
pub mod gpu_scheduler;
pub mod runner;
pub mod state_layout;
pub mod vericache;

use std::collections::BTreeMap;
use std::path::PathBuf;

use makos_contract::ModelPackage;
use makos_step::DType;

pub use cache_ops::{
    ReclaimStepOutcome, cascade_evict_gpu_arena, ensure_nvme_staging_slot,
    evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity, step_reclaim_capacity,
};
pub use gpu_scheduler::{GpuSchedulerConfig, spawn_gpu_scheduler};
pub use runner::{
    GpuModelRunner, bytes_to_f32_into, bytes_to_f32_vec, map_pool_err, validate_dispatch_graph_name,
};
pub use state_layout::StateRuntimeLayout;
pub use vericache::{MultiTurnVeriCacheReport, RunTurnOutput, VeriCacheRunConfig};

/// Complete standalone model runtime configuration shared across online serving and CLI drivers.
///
/// Carries only token-level metadata required on the GPU execution path (`vocab_size`,
/// `eos_token_ids`) without coupling the runtime to any offline text tokenizer trait.
pub struct ModelRuntimeBundle {
    pub package: Box<dyn ModelPackage>,
    /// Vocabulary size matching the model's logits output dimension.
    pub vocab_size: usize,
    /// End-of-sequence token IDs stopping generation.
    pub eos_token_ids: Vec<u32>,
    /// Key inside `package.build_reference_graphs()` selecting the default reference graph.
    pub default_graph_name: String,
    /// Path to safetensors checkpoint file or directory.
    pub weights_path: PathBuf,
    /// Search roots for `.cubin` / `.nv_fatbin` kernel binaries.
    pub artifact_roots: Vec<PathBuf>,
    /// Layout fingerprint tag isolating `VeriCache` keys across precisions/models.
    pub layout_tag: String,
    /// Maximum tokens per GPU step (chunk boundary for long prompts).
    pub max_batch_tokens: usize,
    /// Maximum concurrent sequences per GPU step.
    pub max_batch_seqs: usize,
    /// Physical pages allocated for every declared `Paged` state pool.
    pub kv_pool_pages: u32,
    /// Physical slots allocated for every declared `PerSeq` state pool.
    pub per_seq_slots: u32,
    /// Optional dtype hints for opaque `State` pools during differential reporting.
    pub state_dtypes: BTreeMap<String, DType>,
    /// CUDA device ordinal (default `0`).
    pub device_ordinal: i32,
}
