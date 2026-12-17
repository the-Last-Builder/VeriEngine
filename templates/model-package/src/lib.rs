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

//! Standalone Model Package starter template featuring a 2-layer exact-oracle Toy model
//! with both `Paged` KV state and `PerSeq` recurrent state.

pub mod config;
pub mod oracle;
pub mod state;
pub mod steps;
pub mod weights;

use veriengine::Diagnostic;
use veriengine::model::{
    Capabilities, ModelPackage, ServingBindings, StepBatch, StepDispatch, StepInputs,
};
use veriengine::step::StepGraph;
use veriengine::weights::WeightBindings;

pub use config::ToyModelConfig;
pub use oracle::ToyOracle;
pub use state::{KV_STATE_NAME, REC_STATE_NAME};
pub use steps::{
    BUF_KV_PT_IN, BUF_LOGITS_OUT, BUF_POS_IN, BUF_REC_SLOT_IN, BUF_SEQ_IDX_IN, BUF_SEQ_LENS_IN,
    BUF_TOK_IN, TOY_STEP_PROGRAM, ToyKernelArtifact, ToyKernelBundle, build_toy_step_graph,
    plan_toy_step, toy_serving_bindings,
};
pub use veriengine::model::pack_page_tables;
pub use weights::{ToyWeights, toy_weight_bindings};

/// Concrete [`ModelPackage`] implementation for the 2-layer exact-oracle Toy model.
#[derive(Clone, Debug)]
pub struct ToyModelPackage {
    config: ToyModelConfig,
    kernels: ToyKernelBundle,
    reference_graph: StepGraph,
}

impl ToyModelPackage {
    /// Validates `config`, materializes the reference `StepGraph`, and creates a [`ToyModelPackage`].
    pub fn try_new(config: ToyModelConfig, kernels: ToyKernelBundle) -> Result<Self, Diagnostic> {
        config.validate()?;
        let reference_graph = build_toy_step_graph(&config, &kernels)?;
        Ok(Self {
            config,
            kernels,
            reference_graph,
        })
    }

    /// Borrows the model configuration.
    pub fn config(&self) -> &ToyModelConfig {
        &self.config
    }

    /// Borrows the kernel module bundle.
    pub fn kernels(&self) -> &ToyKernelBundle {
        &self.kernels
    }
}

impl ModelPackage for ToyModelPackage {
    fn package_id(&self) -> &str {
        env!("CARGO_PKG_NAME")
    }

    fn capabilities(&self) -> Capabilities {
        self.config.capabilities()
    }

    fn serving_bindings(&self) -> ServingBindings {
        toy_serving_bindings()
    }

    fn weight_bindings(&self) -> WeightBindings {
        toy_weight_bindings()
    }

    fn reference_graph(&self) -> StepGraph {
        self.reference_graph.clone()
    }

    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        plan_toy_step(batch, out)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use veriengine::model::{History, InputRole, OutputRole, SamplingParams};
    use veriengine::policy::{AbortFlag, QueuedRequest, RequestId, TenantId, TerminalState};
    use veriengine::step::{DimExpr, KernelArg, ModuleId, ModuleKind, ParamIdx, verify};
    use veriengine::weights::RankAssignment;
    use veriengine_testing::opt::{
        GraphRoleBindings, LaunchAction, LaunchSpec, ModuleDecl, OpCandidate, OpPatch,
        PatchProvenance, WeightPlan, apply_patch,
    };
    use veriengine_testing::sim::{
        SafetensorsDir, SchedulerDriver, SimConfig, SimScheduler, resolve_weight_bind,
    };

    use super::*;

    fn build_alt_residual_candidate(
        cfg: &ToyModelConfig,
        alt_kernel: &ToyKernelArtifact,
    ) -> OpCandidate {
        let d = u64::from(cfg.hidden_size);
        OpCandidate {
            op: "residual_add".to_owned(),
            patch: OpPatch {
                provenance: PatchProvenance {
                    target_sm: alt_kernel.target_sm.clone(),
                    repro_cmd: format!("kernels/build_kernels.sh {}", alt_kernel.target_sm),
                },
                modules: vec![ModuleDecl {
                    name: "toy_alt_mod".to_owned(),
                    sha256: alt_kernel.sha256.clone(),
                    source: alt_kernel.source.clone(),
                    kind: alt_kernel.kind,
                    target_sm: alt_kernel.target_sm.clone(),
                }],
                locals: Vec::new(),
                launches: vec![LaunchSpec {
                    action: LaunchAction::Kernel {
                        module: ModuleId(0),
                        entry: "toy_residual_add_alt".to_owned(),
                        grid: [
                            DimExpr::Param(ParamIdx(3)),
                            DimExpr::Const(1),
                            DimExpr::Const(1),
                        ],
                        block: [cfg.hidden_size, 1, 1],
                        shared_mem: DimExpr::Const(0),
                        cluster: None,
                        pdl: false,
                        args: vec![
                            KernelArg::param(ParamIdx(0)),
                            KernelArg::param(ParamIdx(1)),
                            KernelArg::param(ParamIdx(2)),
                            KernelArg::dim_u32(DimExpr::Param(ParamIdx(3)) * d),
                        ],
                    },
                    when: None,
                }],
            },
        }
    }

    #[test]
    fn toy_model_passes_cpu_static_verify_projection_splicing_and_sim_gates() {
        let cfg = ToyModelConfig::default();
        assert!(cfg.validate().is_ok());
        let mut bad_cfg = cfg.clone();
        bad_cfg.hidden_size = 2048;
        assert!(bad_cfg.validate().is_err());
        assert!(
            ToyModelPackage::try_new(bad_cfg, ToyKernelBundle::cpu_placeholder("sm_120")).is_err()
        );
        let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::cpu_placeholder("sm_120"))
            .expect("default ToyModelConfig must validate");

        // 1. Exhaustive static verification + GraphRoleBindings projection.
        let verified = verify(pkg.reference_graph()).expect("Toy StepGraph must verify");
        let serving = pkg.serving_bindings();
        let projected =
            GraphRoleBindings::project(&verified, &serving, cfg.max_context_tokens, None)
                .expect("Toy StepGraph must project cleanly without hardcoded names");
        assert_eq!(projected.inputs[&InputRole::TokenIds], BUF_TOK_IN);
        assert_eq!(projected.outputs[&OutputRole::Logits], BUF_LOGITS_OUT);
        assert_eq!(projected.step_programs.len(), 1);
        assert_eq!(projected.step_programs[0].name, TOY_STEP_PROGRAM);
        assert!(projected.step_programs[0].graph_capture);

        // 2. WeightBindings + WeightPlan + safetensors pread binding verification (including Concat QKV).
        let wb = pkg.weight_bindings();
        wb.validate_against_graph(&verified)
            .expect("Toy WeightBindings must match graph");
        let wp = WeightPlan::from_verified(&verified, &wb);
        assert_eq!(wp.weights.len(), 7);
        assert_eq!(wp.stagings.len(), 1);

        let tmp = std::env::temp_dir().join(format!("veriengine-toy-cpu-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let st_path = tmp.join("model.safetensors");
        let weights = ToyWeights::deterministic(&cfg);
        weights.write_safetensors_file(&cfg, &st_path).unwrap();
        let store = SafetensorsDir::open(&st_path).unwrap();
        for (name, spec) in &wp.weights {
            if let Some(ref bind) = spec.bind {
                resolve_weight_bind(
                    name,
                    bind,
                    spec.dtype,
                    spec.size_bytes,
                    &store,
                    &RankAssignment::single_gpu(),
                )
                .expect("every bound weight must resolve cleanly");
            }
        }
        let _ = fs::remove_dir_all(&tmp);

        // 3. OpPatch splicing for step-boundary `swap_graph` hot swap verifies cleanly.
        let alt_kernel = ToyKernelArtifact {
            sha256: std::iter::repeat_n('f', 64).collect(),
            source: "toy_kernels_alt.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        };
        let cand = build_alt_residual_candidate(&cfg, &alt_kernel);
        let spliced = apply_patch(verified.graph(), &cand.op, &cand.patch)
            .expect("alternate residual_add candidate must splice cleanly");
        assert!(spliced.graph().module_id("toy_alt_mod").is_some());

        // 4. End-to-end northbound protocol verification via zero-GPU SimScheduler.
        let sim = SimScheduler::new(SimConfig {
            capabilities: pkg.capabilities(),
            max_active_batch: 2,
            max_queue_depth: 8,
            vocab_size: cfg.vocab_size,
            stop_token: Some(0),
            fail_at_step: None,
        });
        let mut driver = SchedulerDriver::new(sim);
        driver
            .submit(QueuedRequest {
                id: RequestId(1),
                tenant_id: TenantId::default(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_tokens: 3,
                history: History::Boundary {
                    turn_end_tokens: vec![2],
                },
                sampling: SamplingParams::greedy(),
                want_logprobs: false,
                logit_mask: None,
                abort: AbortFlag::new(),
                media_spans: Vec::new(),
                custom_inputs: std::sync::Arc::new(std::collections::BTreeMap::new()),
            })
            .unwrap();
        let mut finished = false;
        for _ in 0..10 {
            let out = driver.step().unwrap();
            if out
                .updates
                .iter()
                .any(|u| matches!(u.terminal, Some(TerminalState::Finished(_))))
            {
                finished = true;
                break;
            }
        }
        assert!(finished);
    }
}
