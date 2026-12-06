#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Standalone Model Package starter template featuring a 2-layer exact-oracle Toy model
//! with both `Paged` KV state and `PerSeq` recurrent state.

pub mod config;
pub mod oracle;
pub mod state;
pub mod steps;
pub mod weights;

use std::collections::BTreeMap;

use makos_contract::{Capabilities, ModelPackage, StepBatch, StepDispatch, StepInputs, WeightPlan};
use makos_pool::StateSpec;
use makos_step::{StepGraph, verify};

pub use config::ToyModelConfig;
pub use oracle::ToyOracle;
pub use state::{KV_STATE_NAME, REC_STATE_NAME, toy_state_specs};
pub use steps::{
    BUF_KV_PT_IN, BUF_LOGITS_OUT, BUF_POS_IN, BUF_REC_SLOT_IN, BUF_SEQ_IDX_IN, BUF_SEQ_LENS_IN,
    BUF_TOK_IN, TOY_GRAPH_NAME, TOY_STEP_PROGRAM, ToyKernelArtifact, ToyKernelBundle,
    build_alt_residual_candidate, build_toy_step_graph, plan_toy_step,
};
pub use weights::ToyWeights;

/// Concrete [`ModelPackage`] implementation for the 2-layer exact-oracle Toy model.
#[derive(Clone, Debug)]
pub struct ToyModelPackage {
    config: ToyModelConfig,
    kernels: ToyKernelBundle,
}

impl ToyModelPackage {
    /// Validates `config` and creates a new [`ToyModelPackage`].
    pub fn try_new(config: ToyModelConfig, kernels: ToyKernelBundle) -> Result<Self, String> {
        config.validate()?;
        Ok(Self { config, kernels })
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

    fn state_specs(&self) -> Vec<StateSpec> {
        toy_state_specs(&self.config)
    }

    fn weight_plan(&self) -> WeightPlan {
        let graph = build_toy_step_graph(&self.config, &self.kernels);
        match verify(graph) {
            Ok(verified) => WeightPlan::from_verified(&verified),
            Err(_) => WeightPlan::default(),
        }
    }

    fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph> {
        BTreeMap::from([(
            TOY_GRAPH_NAME.to_owned(),
            build_toy_step_graph(&self.config, &self.kernels),
        )])
    }

    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        plan_toy_step(batch, out)
    }
}

/// Packs one or more sequence page tables into a flat `[seqs, max_pages_per_seq]` buffer.
pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32> {
    let mut flat = vec![0u32; tables.len() * max_pages_per_seq];
    for (seq_idx, pt) in tables.iter().enumerate() {
        let count = pt.len().min(max_pages_per_seq);
        flat[seq_idx * max_pages_per_seq..seq_idx * max_pages_per_seq + count]
            .copy_from_slice(&pt[..count]);
    }
    flat
}

#[cfg(test)]
mod tests {
    use std::fs;

    use makos_contract::{
        AbortFlag, GraphRoleBindings, History, QueuedRequest, RequestId, SamplingParams,
        SchedulerDriver, SimConfig, SimScheduler, TenantId, TerminalState,
    };
    use makos_step::{
        InputRole, OutputRole, RankAssignment, SafetensorsDir, resolve_weight_bind,
        splice_and_verify, verify,
    };

    use super::*;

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

        // 1. Exhaustive static verification + GraphRoleBindings role projection.
        let graphs = pkg.build_reference_graphs();
        let verified = verify(graphs[TOY_GRAPH_NAME].clone()).expect("Toy StepGraph must verify");
        let projected = GraphRoleBindings::from_verified(&verified, cfg.max_context_tokens, None)
            .expect("Toy StepGraph must project cleanly without hardcoded names");
        assert_eq!(projected.inputs[&InputRole::TokenIds], BUF_TOK_IN);
        assert_eq!(projected.outputs[&OutputRole::Logits], BUF_LOGITS_OUT);
        assert_eq!(projected.step_programs.len(), 1);
        assert_eq!(projected.step_programs[0].name, TOY_STEP_PROGRAM);
        assert!(projected.step_programs[0].graph_capture);

        // 2. WeightPlan + safetensors pread binding verification (including Concat QKV).
        let wp = pkg.weight_plan();
        assert_eq!(wp.weights.len(), 7);
        assert_eq!(wp.sources.len(), 1);

        let tmp = std::env::temp_dir().join(format!("makos-toy-cpu-{}", std::process::id()));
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

        // 3. Candidate splicing for step-boundary `swap_graph` hot swap verifies cleanly.
        let alt_kernel = ToyKernelArtifact {
            sha256: std::iter::repeat_n('f', 64).collect(),
            source: "toy_kernels_alt.cubin".to_owned(),
            kind: makos_step::ModuleKind::Cubin,
            target_sm: "sm_120".to_owned(),
        };
        let cand = build_alt_residual_candidate(&cfg, &alt_kernel);
        let spliced = splice_and_verify(verified.graph(), &cand)
            .expect("alternate residual_add candidate must splice cleanly");
        assert!(spliced.graph().modules.contains_key("toy_alt_mod"));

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
