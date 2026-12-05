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
    use std::collections::BTreeMap;
    use std::fs;

    use makos_contract::{
        AbortFlag, History, ProjectedDriver, QueuedRequest, RequestId, SamplingParams,
        SchedulerDriver, SimConfig, SimScheduler, TenantId, TerminalState,
    };
    use makos_cuda::{RankAssignment, SafetensorsDir, resolve_weight_bind};
    use makos_pool::{
        KeyNamespace, Pool, PoolConfig, PoolError, layout_fingerprint, recommended_frame_size,
    };
    use makos_step::{InputRole, OutputRole, splice_and_verify, verify};
    use vericache::{
        CpuOnlyRuntime, DefaultPolicy, NoTransport, PageLedger, StorageConfig, VeriCache,
    };

    use super::*;

    #[test]
    fn toy_model_passes_cpu_static_verify_projection_splicing_pool_and_sim_gates() {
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

        // 1. Exhaustive static verification + ProjectedDriver role projection.
        let graphs = pkg.build_reference_graphs();
        let verified = verify(graphs[TOY_GRAPH_NAME].clone()).expect("Toy StepGraph must verify");
        let projected = ProjectedDriver::from_verified(&verified, cfg.max_context_tokens, None)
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

        // 3. Candidate splicing for step-boundary `load_over` hot swap verifies cleanly.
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

        // 4. Pool + Paged KV + PerSeq recurrent slot invariants & exact oracle consistency.
        let specs = pkg.state_specs();
        let frame_size = recommended_frame_size(&specs).unwrap();
        assert_eq!(frame_size, 4096);
        let fp = layout_fingerprint(&specs, "toy-cpu-test").unwrap();
        let ns = KeyNamespace::new("tenant-toy-cpu", fp).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns).unwrap();
        let mut oracle = ToyOracle::new(cfg.clone(), weights);

        let vc_cfg = StorageConfig::new(0, frame_size, 16).with_version_quota(1 << 20);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            vc_cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                let s0 = ledger.register_compute_stream(0x1000).unwrap();
                let (mut lease_a, plan_a) = pool.lease(ledger, 16).unwrap();
                assert!(lease_a.slot_id().unwrap() >= 1);
                oracle.apply_copy_plan(&plan_a);

                // Multi-token prompt step (length 10, crossing 8-token page boundary).
                let prompt: Vec<u32> = (1..=10).collect();
                let batch_prompt = StepBatch {
                    tokens: prompt.clone(),
                    positions: (0..10).collect(),
                    token_seq_indices: vec![0; 10],
                    seq_lens: vec![10],
                    query_lens: vec![10],
                    page_tables: BTreeMap::from([(
                        KV_STATE_NAME.to_owned(),
                        pack_page_tables(&[lease_a.page_table()], cfg.max_pages_per_seq() as usize),
                    )]),
                    slot_ids: BTreeMap::from([(
                        REC_STATE_NAME.to_owned(),
                        vec![lease_a.slot_id().unwrap()],
                    )]),
                };
                let mut staged = StepInputs::default();
                let dispatch = pkg.plan_step(&batch_prompt, &mut staged);
                assert_eq!(dispatch.program_name, TOY_STEP_PROGRAM);
                assert_eq!(staged.vars["tokens"], 10);
                let logits_prompt = oracle.forward_step(&batch_prompt);
                assert_eq!(logits_prompt.len(), 10 * cfg.vocab_size as usize);
                assert!(logits_prompt.iter().all(|x| x.is_finite()));
                lease_a.advance_filled_tokens(&prompt).unwrap();

                // Fork at exact length 10 -> zero-copy shared full page 0, copied partial page 1 & PerSeq slot!
                let (mut lease_b, fork_plan) =
                    pool.fork(ledger, &mut lease_a, 10, 16, Some(s0)).unwrap();
                assert_eq!(fork_plan.page_copies.len(), 1);
                assert!(fork_plan.slot_copy.is_some());
                oracle.apply_copy_plan(&fork_plan);

                // Next token step on both branches must produce bit-identical logits!
                let make_single = |lease: &makos_pool::Lease, tok: u32, pos: u32| StepBatch {
                    tokens: vec![tok],
                    positions: vec![pos],
                    token_seq_indices: vec![0],
                    seq_lens: vec![pos + 1],
                    query_lens: vec![1],
                    page_tables: BTreeMap::from([(
                        KV_STATE_NAME.to_owned(),
                        pack_page_tables(&[lease.page_table()], cfg.max_pages_per_seq() as usize),
                    )]),
                    slot_ids: BTreeMap::from([(
                        REC_STATE_NAME.to_owned(),
                        vec![lease.slot_id().unwrap()],
                    )]),
                };
                let out_a = oracle.forward_step(&make_single(&lease_a, 7, 10));
                let out_b = oracle.forward_step(&make_single(&lease_b, 7, 10));
                assert_eq!(out_a, out_b);
                lease_a.advance_filled_tokens(&[7]).unwrap();
                lease_b.advance_filled_tokens(&[7]).unwrap();

                let ckpt_b = pool.retire(ledger, lease_b, 11, Some(s0)).unwrap();
                assert!(matches!(
                    pool.lease_from(ledger, &ckpt_b, 8, 16),
                    Err(PoolError::PerSeqTruncationForbidden { .. })
                ));
                drop(ckpt_b);
                drop(lease_a);
                let _ = pool.poll(ledger).unwrap();
                let _ = ledger.evict_cold(16).unwrap();
                assert_eq!(pool.stats(ledger).free_pages, 16);
                assert_eq!(pool.stats(ledger).free_slots, 3);
                Ok(())
            },
        )
        .expect("CPU VeriCache session");

        // 5. End-to-end northbound protocol verification via zero-GPU SimScheduler.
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
