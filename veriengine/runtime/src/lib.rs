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
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Model-agnostic online GPU execution runtime and continuous-batching scheduler.
//!
//! All buffer bindings, state pools, and compute programs are projected purely from
//! [`veriengine_contract::GraphRoleBindings`] and [`veriengine_contract::ModelPackage`], with zero
//! CLI (`clap`), HTTP/SSE frontend, offline verification (`veriengine-verify`), or
//! synchronous debug readback API dependencies.

pub mod cache_ops;
pub mod cluster;
pub mod controller;
mod gpu_memory;
pub mod gpu_scheduler;
pub mod pd;
pub mod runner;
pub mod state_layout;
pub mod topology;
pub mod vericache;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use veriengine_contract::{Diagnostic, ModelPackage};
use veriengine_opt::resolve_profile;
use veriengine_step::{DType, StepGraph, VerifiedStepGraph, verify};

pub use cache_ops::{
    ReclaimStepOutcome, cascade_evict_gpu_arena, ensure_nvme_staging_slot,
    evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity, step_reclaim_capacity,
};
pub use cluster::{
    ClusterCheckpoint, ClusterLease, ClusterRunner, cluster_plan_window_end,
    try_run_worker_from_env,
};
pub use controller::{RuntimeController, RuntimeStatusSnapshot};
pub use gpu_memory::compute_auto_kv_pool_pages;
pub use gpu_scheduler::{
    GpuBackend, GpuSchedulerConfig, spawn_gpu_scheduler, spawn_gpu_scheduler_with,
};
pub use pd::{PdController, PdEndpointConfig, PdHandoffToken};
pub use runner::{
    GpuModelRunner, ShapeBucketingConfig, bytes_to_f32_into, bytes_to_f32_vec,
    load_gpu_model_runner_on_device, map_pool_err,
};
pub use state_layout::StateRuntimeLayout;
pub use topology::{DistributedTopology, RankStageSpec};
pub use vericache::{MultiTurnVeriCacheReport, RunTurnOutput, VeriCacheRunConfig};

/// Complete standalone model runtime configuration shared across online serving and CLI drivers.
///
/// Carries only token-level metadata required on the GPU execution path (`vocab_size`,
/// `eos_token_ids`) without coupling the runtime to any offline text tokenizer trait.
#[non_exhaustive]
pub struct ModelRuntimeBundle {
    pub package: Box<dyn ModelPackage>,
    /// Vocabulary size matching the model's logits output dimension.
    pub vocab_size: usize,
    /// End-of-sequence token IDs stopping generation.
    pub eos_token_ids: Vec<u32>,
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
    /// Optional multi-GPU 1-GPU-per-process topology configuration (`None` runs single-GPU in-process).
    pub topology: Option<DistributedTopology>,
}

impl ModelRuntimeBundle {
    /// Creates a runtime bundle with conservative defaults for `package`, `weights_path`, and
    /// `vocab_size`.
    #[must_use]
    pub fn new(
        package: Box<dyn ModelPackage>,
        weights_path: impl Into<PathBuf>,
        vocab_size: usize,
    ) -> Self {
        let layout_tag = package.package_id().to_owned();
        Self {
            package,
            vocab_size,
            eos_token_ids: Vec::new(),
            weights_path: weights_path.into(),
            artifact_roots: Vec::new(),
            layout_tag,
            max_batch_tokens: 256,
            max_batch_seqs: 16,
            kv_pool_pages: 0,
            per_seq_slots: 0,
            state_dtypes: BTreeMap::new(),
            device_ordinal: 0,
            topology: None,
        }
    }

    /// Configures natural end-of-sequence token IDs stopping generation.
    #[must_use]
    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<u32>) -> Self {
        self.eos_token_ids = eos_token_ids;
        self
    }

    /// Configures search roots for `.cubin` / `.nv_fatbin` kernel binaries.
    #[must_use]
    pub fn with_artifact_roots(mut self, artifact_roots: Vec<PathBuf>) -> Self {
        self.artifact_roots = artifact_roots;
        self
    }

    /// Sets the cache layout fingerprint tag isolating keys across model precisions.
    #[must_use]
    pub fn with_layout_tag(mut self, layout_tag: impl Into<String>) -> Self {
        self.layout_tag = layout_tag.into();
        self
    }

    /// Configures per-step batch limits `(max_batch_tokens, max_batch_seqs)`.
    #[must_use]
    pub fn with_batch_limits(mut self, max_batch_tokens: usize, max_batch_seqs: usize) -> Self {
        self.max_batch_tokens = max_batch_tokens;
        self.max_batch_seqs = max_batch_seqs;
        self
    }

    /// Configures physical pool capacities `(kv_pool_pages, per_seq_slots)`.
    #[must_use]
    pub fn with_state_capacity(mut self, kv_pool_pages: u32, per_seq_slots: u32) -> Self {
        self.kv_pool_pages = kv_pool_pages;
        self.per_seq_slots = per_seq_slots;
        self
    }

    /// Sets optional dtype hints for opaque persistent state pools during differential reporting.
    #[must_use]
    pub fn with_state_dtypes(mut self, state_dtypes: BTreeMap<String, DType>) -> Self {
        self.state_dtypes = state_dtypes;
        self
    }

    /// Selects the target CUDA device ordinal.
    #[must_use]
    pub fn with_device(mut self, device_ordinal: i32) -> Self {
        self.device_ordinal = device_ordinal;
        self
    }

    /// Configures a multi-GPU 1-GPU-per-process distributed topology (`TP` / `EP` / `CP` / `PP`).
    #[must_use]
    pub fn with_topology(mut self, topology: DistributedTopology) -> Self {
        self.topology = Some(topology);
        self
    }
}

/// Resolved serving graph override plus propagated profile execution policy (`batch_invariant`).
#[must_use]
#[derive(Debug)]
pub struct ResolvedServingGraph {
    /// Statically verified `StepGraph` override (`None` = use package's default `reference_graph()`).
    pub verified_graph: Option<VerifiedStepGraph>,
    /// Whether the resolved profile requires strict bitwise batch-invariant execution.
    pub batch_invariant: bool,
}

/// Resolves an optional `--profile` manifest or `--graph` JSON override against `bundle` into a
/// statically verified [`ResolvedServingGraph`], propagating profile `batch_invariant` policy.
pub fn resolve_serving_graph(
    bundle: &ModelRuntimeBundle,
    profile_path: Option<&Path>,
    graph_path: Option<&Path>,
) -> Result<ResolvedServingGraph, Diagnostic> {
    if profile_path.is_some() && graph_path.is_some() {
        return Err(Diagnostic::caller_api(
            "serve.graph_override",
            "at most one of --profile or --graph",
            "both --profile and --graph supplied",
            "specify either --profile or --graph, not both",
        ));
    }
    if let Some(prof) = profile_path {
        let default_graph = bundle.package.reference_graph();
        let resolved =
            resolve_profile(prof, bundle.package.package_id(), &default_graph).map_err(|errs| {
                Diagnostic::verify(
                    prof.display().to_string(),
                    "valid verified profile manifest",
                    errs.to_string(),
                    "failed to resolve serve profile",
                )
            })?;
        return Ok(ResolvedServingGraph {
            verified_graph: Some(resolved.verified_graph),
            batch_invariant: resolved.batch_invariant,
        });
    }
    if let Some(gpath) = graph_path {
        let raw = fs::read_to_string(gpath).map_err(|err| {
            Diagnostic::caller_api(
                gpath.display().to_string(),
                "readable StepGraph JSON file",
                err.to_string(),
                "failed to read --graph file",
            )
        })?;
        let graph: StepGraph = serde_json::from_str(&raw).map_err(|err| {
            Diagnostic::verify(
                gpath.display().to_string(),
                "valid StepGraph JSON",
                err.to_string(),
                "failed to parse --graph JSON",
            )
        })?;
        let verified = verify(graph).map_err(|errs| {
            Diagnostic::verify(
                gpath.display().to_string(),
                "statically verified StepGraph",
                errs.to_string(),
                "static verification failed for --graph",
            )
        })?;
        return Ok(ResolvedServingGraph {
            verified_graph: Some(verified),
            batch_invariant: false,
        });
    }
    Ok(ResolvedServingGraph {
        verified_graph: None,
        batch_invariant: false,
    })
}

/// Resolves an optional `--profile` manifest or `--graph` JSON override against `bundle` into a
/// statically verified [`VerifiedStepGraph`], preserving strict crate layering for `veriengine-serve`.
pub fn resolve_graph_override(
    bundle: &ModelRuntimeBundle,
    profile_path: Option<&Path>,
    graph_path: Option<&Path>,
) -> Result<Option<VerifiedStepGraph>, Diagnostic> {
    Ok(resolve_serving_graph(bundle, profile_path, graph_path)?.verified_graph)
}

/// Resolves `--devices` and `--group <name>=<size>[@<stride>]` CLI overrides into an optional
/// [`DistributedTopology`], preserving strict crate layering for `veriengine-cli` and `veriengine-serve`.
pub fn resolve_topology_for_bundle(
    bundle: &ModelRuntimeBundle,
    override_graph: Option<&VerifiedStepGraph>,
    devices: &[i32],
    groups: &[String],
) -> Result<Option<DistributedTopology>, Diagnostic> {
    if devices.len() <= 1 {
        if !groups.is_empty() && bundle.topology.is_none() {
            return Err(Diagnostic::caller_api(
                "--group",
                ">= 2 --devices when specifying --group",
                format!("devices={devices:?}, groups={groups:?}"),
                "--group requires multi-GPU --devices selection",
            ));
        }
        return Ok(match bundle.topology.clone() {
            Some(topo) => Some(apply_step_timeout_override(topo)?),
            None => None,
        });
    }
    let world = devices.len();
    let effective_specs: Vec<String> = if groups.is_empty() {
        let ref_graph;
        let graph = match override_graph {
            Some(v) => v.graph(),
            None => {
                ref_graph = bundle.package.reference_graph();
                &ref_graph
            }
        };
        let ir = veriengine_step::graph_ir(graph);
        let matching: Vec<String> = ir
            .groups
            .iter()
            .filter(|g| usize::try_from(g.size).ok() == Some(world))
            .map(|g| format!("{}={}", g.name, g.size))
            .collect();
        if matching.len() == 1 {
            matching
        } else if !ir.groups.is_empty() {
            return Err(Diagnostic::caller_api(
                "--group",
                format!(
                    "explicit --group <name>=<size>[@<stride>] matching {} devices",
                    world
                ),
                format!("{} declared groups", ir.groups.len()),
                "ambiguous topology groups in StepGraph; specify --group explicitly",
            ));
        } else {
            Vec::new()
        }
    } else {
        groups.to_vec()
    };
    let topo = DistributedTopology::from_group_specs(devices.to_vec(), &effective_specs)?;
    Ok(Some(apply_step_timeout_override(topo)?))
}

/// Applies the optional `VERIENGINE_STEP_TIMEOUT_MS` whole-group per-step watchdog override to a
/// resolved cluster topology.
fn apply_step_timeout_override(
    topo: DistributedTopology,
) -> Result<DistributedTopology, Diagnostic> {
    let Ok(raw) = std::env::var("VERIENGINE_STEP_TIMEOUT_MS") else {
        return Ok(topo);
    };
    let ms = raw.trim().parse::<u64>().map_err(|_| {
        Diagnostic::caller_api(
            "VERIENGINE_STEP_TIMEOUT_MS",
            "positive integer milliseconds",
            raw.clone(),
            "invalid distributed step timeout override",
        )
    })?;
    topo.with_step_timeout(std::time::Duration::from_millis(ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_contract::{
        BatchRole, Capabilities, InputRole, ModelPackage, OutputRole, ServingBindings, StepBatch,
        StepDispatch, StepInputs,
    };
    use veriengine_step::{Access, DimExpr, KernelArg, ModuleKind, StepBuilder};
    use veriengine_weights::WeightBindings;

    struct DummyPkg {
        graph: StepGraph,
    }

    impl ModelPackage for DummyPkg {
        fn package_id(&self) -> &str {
            "dummy-runtime-test"
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: 64,
                tool_parser_hint: None,
                requires_turn_boundaries: false,
                max_speculative_tokens: 0,
                supported_modalities: Vec::new(),
                batch_invariant: false,
            }
        }

        fn serving_bindings(&self) -> ServingBindings {
            ServingBindings::new()
                .input(InputRole::TokenIds, "tok")
                .output(OutputRole::Logits, "logits")
                .program_batch("step", BatchRole::tokens("tokens"))
        }

        fn weight_bindings(&self) -> WeightBindings {
            WeightBindings::new()
        }

        fn reference_graph(&self) -> StepGraph {
            self.graph.clone()
        }

        fn plan_step(&self, _batch: &StepBatch, _out: &mut StepInputs) -> StepDispatch {
            StepDispatch::program("step")
        }
    }

    fn minimal_bundle() -> ModelRuntimeBundle {
        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 8);
        let tok = b.input("tok", DType::U32, [v_tok]);
        let logits = b.output("logits", DType::F32, [DimExpr::from(v_tok), 4.into()]);
        let m = b.module("m", "0".repeat(64), "m.cubin", ModuleKind::Cubin, "sm_120");
        let emit = b.op("emit", |o| {
            let in_tok = o.buf("in_tok", DType::U32, Access::In);
            let out = o.buf("out", DType::F32, Access::Out);
            o.kernel_1d(
                m,
                "k",
                1,
                32,
                vec![KernelArg::param(in_tok), KernelArg::param(out)],
            );
        });
        b.step_program("step", true, |p| {
            p.call(emit, |c| {
                c.buf(tok).buf(logits);
            });
        });
        let graph = b.build();

        ModelRuntimeBundle::new(Box::new(DummyPkg { graph }), "/nonexistent", 4)
            .with_eos_token_ids(vec![0])
            .with_layout_tag("test")
            .with_batch_limits(8, 4)
    }

    #[test]
    fn resolve_graph_override_validates_exclusivity_and_loads_graph_json() {
        let bundle = minimal_bundle();
        assert!(
            resolve_graph_override(&bundle, None, None)
                .unwrap()
                .is_none()
        );

        let dummy_p = Path::new("/tmp/a.toml");
        let dummy_g = Path::new("/tmp/b.json");
        let both_err = resolve_graph_override(&bundle, Some(dummy_p), Some(dummy_g)).unwrap_err();
        assert_eq!(both_err.category, veriengine_step::ErrorCategory::CallerApi);

        let dir = std::env::temp_dir().join(format!(
            "veriengine-runtime-resolve-override-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let gpath = dir.join("graph.json");
        let graph = bundle.package.reference_graph();
        fs::write(&gpath, serde_json::to_vec(&graph).unwrap()).unwrap();

        let loaded = resolve_graph_override(&bundle, None, Some(&gpath))
            .unwrap()
            .expect("verified graph");
        assert_eq!(veriengine_step::graph_ir(loaded.graph()).programs.len(), 1);

        let bad_path = dir.join("bad.json");
        fs::write(&bad_path, "{not json").unwrap();
        assert!(resolve_graph_override(&bundle, None, Some(&bad_path)).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
