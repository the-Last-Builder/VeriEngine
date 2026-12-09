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
use std::fs;
use std::path::{Path, PathBuf};

use makos_contract::{Diagnostic, ModelPackage};
use makos_step::{DType, StepGraph, VerifiedStepGraph, resolve_profile, verify};

pub use cache_ops::{
    ReclaimStepOutcome, cascade_evict_gpu_arena, ensure_nvme_staging_slot,
    evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity, step_reclaim_capacity,
};
pub use gpu_scheduler::{
    GpuBackend, GpuSchedulerConfig, spawn_gpu_scheduler, spawn_gpu_scheduler_with,
};
pub use runner::{
    GpuModelRunner, ShapeBucketingConfig, bytes_to_f32_into, bytes_to_f32_vec, map_pool_err,
    validate_dispatch_graph_name,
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

/// Resolves an optional `--profile` manifest or `--graph` JSON override against `bundle` into a
/// statically verified [`VerifiedStepGraph`], preserving strict crate layering for `makos-serve`.
pub fn resolve_graph_override(
    bundle: &ModelRuntimeBundle,
    profile_path: Option<&Path>,
    graph_path: Option<&Path>,
) -> Result<Option<VerifiedStepGraph>, Diagnostic> {
    if profile_path.is_some() && graph_path.is_some() {
        return Err(Diagnostic::caller_api(
            "serve.graph_override",
            "at most one of --profile or --graph",
            "both --profile and --graph supplied",
            "specify either --profile or --graph, not both",
        ));
    }
    if let Some(prof) = profile_path {
        let graphs = bundle.package.build_reference_graphs();
        let default_graph = graphs.get(&bundle.default_graph_name).ok_or_else(|| {
            Diagnostic::verify(
                &bundle.default_graph_name,
                "existing default graph name",
                "not found",
                "default reference graph missing from package",
            )
        })?;
        let resolved =
            resolve_profile(prof, bundle.package.package_id(), default_graph).map_err(|errs| {
                Diagnostic::verify(
                    prof.display().to_string(),
                    "valid verified profile manifest",
                    errs.to_string(),
                    "failed to resolve serve profile",
                )
            })?;
        return Ok(Some(resolved.verified_graph));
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
        return Ok(Some(verified));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_contract::{
        Capabilities, ModelPackage, StepBatch, StepDispatch, StepInputs, WeightPlan,
    };
    use makos_pool::StateSpec;
    use makos_step::{
        BatchRole, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl,
        OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ScalarExpr, StepBuilder,
    };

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
            }
        }

        fn state_specs(&self) -> Vec<StateSpec> {
            Vec::new()
        }

        fn weight_plan(&self) -> WeightPlan {
            WeightPlan {
                sources: BTreeMap::new(),
                weights: BTreeMap::new(),
            }
        }

        fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph> {
            BTreeMap::from([("ref".to_owned(), self.graph.clone())])
        }

        fn plan_step(&self, _batch: &StepBatch, _out: &mut StepInputs) -> StepDispatch {
            StepDispatch {
                graph_name: "ref".to_owned(),
                program_name: "step".to_owned(),
            }
        }
    }

    fn minimal_bundle() -> ModelRuntimeBundle {
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 8)
            .input_buf("tok", InputRole::TokenIds, DType::U32, tok() * 4)
            .output_buf("logits", OutputRole::Logits, DType::F32, tok() * 16)
            .module(
                "m",
                ModuleDecl {
                    sha256: "0".repeat(64),
                    source: "m.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "emit",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "in_tok".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m".to_owned(),
                                entry: "k".to_owned(),
                            },
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [32, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "in_tok".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .step_program("step", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("emit", |c| c.bufs([("in_tok", "tok"), ("out", "logits")]));
            })
            .build();

        ModelRuntimeBundle {
            package: Box::new(DummyPkg { graph }),
            vocab_size: 4,
            eos_token_ids: vec![0],
            default_graph_name: "ref".to_owned(),
            weights_path: PathBuf::from("/nonexistent"),
            artifact_roots: Vec::new(),
            layout_tag: "test".to_owned(),
            max_batch_tokens: 8,
            max_batch_seqs: 4,
            kv_pool_pages: 0,
            per_seq_slots: 0,
            state_dtypes: BTreeMap::new(),
            device_ordinal: 0,
        }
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
        assert_eq!(both_err.category, makos_step::ErrorCategory::CallerApi);

        let dir = std::env::temp_dir().join(format!(
            "makos-runtime-resolve-override-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let gpath = dir.join("graph.json");
        let graph = bundle
            .package
            .build_reference_graphs()
            .remove("ref")
            .unwrap();
        fs::write(&gpath, serde_json::to_vec(&graph).unwrap()).unwrap();

        let loaded = resolve_graph_override(&bundle, None, Some(&gpath))
            .unwrap()
            .expect("verified graph");
        assert_eq!(loaded.graph().programs.len(), 1);

        let bad_path = dir.join("bad.json");
        fs::write(&bad_path, "{not json").unwrap();
        assert!(resolve_graph_override(&bundle, None, Some(&bad_path)).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
