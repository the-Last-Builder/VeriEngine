#![forbid(unsafe_code)]

//! Pure-CPU integration gate for the standalone Toy model package covering `VeriCache`
//! `CpuOnlyRuntime` `PageLedger`, `Pool` COW fork/retire invariants, and exact `ToyOracle` parity.

use std::collections::BTreeMap;

use makos_contract::{ModelPackage, StepBatch, StepInputs};
use makos_model_package_template::{
    KV_STATE_NAME, REC_STATE_NAME, TOY_STEP_PROGRAM, ToyKernelBundle, ToyModelConfig,
    ToyModelPackage, ToyOracle, ToyWeights, pack_page_tables,
};
use makos_pool::{
    KeyNamespace, Lease, PageLedger, Pool, PoolConfig, PoolError, layout_fingerprint,
    recommended_frame_size,
};
use vericache::{CpuOnlyRuntime, DefaultPolicy, NoTransport, StorageConfig, VeriCache};

#[test]
fn toy_model_passes_cpu_vericache_pool_and_oracle_gate() {
    let cfg = ToyModelConfig::default();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::cpu_placeholder("sm_120"))
        .expect("default ToyModelConfig must validate");
    let weights = ToyWeights::deterministic(&cfg);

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

            // Fork at exact length 10 -> zero-copy shared full page 0, copied partial page 1 & PerSeq slot.
            let (mut lease_b, fork_plan) =
                pool.fork(ledger, &mut lease_a, 10, 16, Some(s0)).unwrap();
            assert_eq!(fork_plan.page_copies.len(), 1);
            assert!(fork_plan.slot_copy.is_some());
            oracle.apply_copy_plan(&fork_plan);

            // Next token step on both branches must produce bit-identical logits.
            let make_single = |lease: &Lease, tok: u32, pos: u32| StepBatch {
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
}
