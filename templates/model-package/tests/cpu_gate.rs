#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Pure-CPU integration gate for the standalone Toy model package covering multi-arena
//! `VeriCache` (`PAGED_ARENA` + `PER_SEQ_ARENA`), `Pool` COW fork/retire invariants, and exact
//! `ToyOracle` parity.

use std::collections::BTreeMap;
use std::path::Path;

use makos_cli::{run_verify_with_package, try_parse_cli_from};
use makos_contract::{GraphRoleBindings, ModelPackage, StepBatch, StepInputs};
use makos_model_package_template::{
    KV_STATE_NAME, REC_STATE_NAME, TOY_GRAPH_NAME, TOY_STEP_PROGRAM, ToyKernelBundle,
    ToyModelConfig, ToyModelPackage, ToyOracle, ToyWeights, pack_page_tables,
};
use makos_pool::{
    KeyNamespace, Lease, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolConfig, PoolError, StateSpec,
    TierKind, layout_fingerprint, recommended_frame_size, recommended_per_seq_frame_size,
};
use makos_step::{ProfileKind, StateKind, resolve_profile};
use vericache::{
    ArenaConfig, CacheConfig, DramTierConfig, EvictMode, ExternalStream, HostBacking, HostPinning,
    VeriCache,
};

#[test]
fn toy_model_passes_cpu_vericache_pool_and_oracle_gate() {
    let cfg = ToyModelConfig::default();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::cpu_placeholder("sm_120"))
        .expect("default ToyModelConfig must validate");
    let weights = ToyWeights::deterministic(&cfg);

    let specs = pkg.state_specs();
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_frame_size = recommended_per_seq_frame_size(&specs).unwrap().unwrap();
    assert_eq!(frame_size, 4096);
    assert_eq!(per_seq_frame_size, 4096);
    let fp = layout_fingerprint(&specs, "toy-cpu-test").unwrap();
    let ns = KeyNamespace::new("tenant-toy-cpu", fp).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);

    let vc_cfg = CacheConfig::multi_arena(
        0,
        vec![
            ArenaConfig {
                id: PAGED_ARENA,
                name: "paged".to_owned(),
                block_size: frame_size,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 16,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
            ArenaConfig {
                id: PER_SEQ_ARENA,
                name: "per_seq".to_owned(),
                block_size: per_seq_frame_size,
                reserved_prefix_blocks: 1,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 4,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
        ],
    )
    .with_version_quota(1 << 20);
    let mut cache = VeriCache::open(vc_cfg).expect("open CPU VeriCache");
    let s0 = cache
        .register_stream(ExternalStream::new(0x1000).unwrap())
        .unwrap();
    let (mut lease_a, plan_a) = pool.lease(&mut cache, 16).unwrap();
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
        slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![lease_a.slot_id().unwrap()])]),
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
    let (mut lease_b, fork_plan) = pool
        .fork(&mut cache, &mut lease_a, 10, 16, Some(s0))
        .unwrap();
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
        slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![lease.slot_id().unwrap()])]),
    };
    let out_a = oracle.forward_step(&make_single(&lease_a, 7, 10));
    let out_b = oracle.forward_step(&make_single(&lease_b, 7, 10));
    assert_eq!(out_a, out_b);
    lease_a.advance_filled_tokens(&[7]).unwrap();
    lease_b.advance_filled_tokens(&[7]).unwrap();

    let ckpt_b = pool.retire(&mut cache, lease_b, 11, Some(s0)).unwrap();
    assert!(matches!(
        pool.lease_from(&mut cache, &ckpt_b, 8, 16),
        Err(PoolError::PerSeqTruncationForbidden { .. })
    ));
    drop(ckpt_b);
    drop(lease_a);
    let _ = pool.poll(&mut cache).unwrap();
    for arena in [PAGED_ARENA, PER_SEQ_ARENA] {
        let mut entries = Vec::new();
        cache.snapshot_resident(arena, TierKind::Dram, &mut entries);
        for entry in entries {
            let _ = cache.evict(arena, entry.key, TierKind::Dram, EvictMode::IfUnpinned);
        }
        let _ = cache.reclaim(arena, TierKind::Dram, 32);
    }
    assert_eq!(pool.stats(&cache).free_pages, 16);
    assert_eq!(pool.stats(&cache).free_slots, 3);
    cache.shutdown().unwrap();
}

#[test]
fn toy_model_profiles_resolve_project_and_pass_cli_verify() {
    let cfg = ToyModelConfig::default();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::cpu_placeholder("sm_120"))
        .expect("default ToyModelConfig must validate");
    assert_eq!(pkg.package_id(), "makos-model-package-template");

    let default_graph = pkg
        .build_reference_graphs()
        .remove(TOY_GRAPH_NAME)
        .expect("reference graph must exist");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ref_path = manifest_dir.join("profiles/reference.toml");
    let opt_path = manifest_dir.join("profiles/optimized.toml");

    let resolved_ref = resolve_profile(&ref_path, pkg.package_id(), &default_graph)
        .expect("reference.toml must resolve cleanly");
    assert_eq!(resolved_ref.kind, ProfileKind::Reference);
    assert_eq!(resolved_ref.package, pkg.package_id());
    assert_eq!(resolved_ref.target_sm, "sm_120");
    assert!(resolved_ref.inheritance_chain.is_empty());
    assert!(resolved_ref.baselines.is_empty());

    let resolved_opt = resolve_profile(&opt_path, pkg.package_id(), &default_graph)
        .expect("optimized.toml must resolve cleanly");
    assert_eq!(resolved_opt.kind, ProfileKind::Optimized);
    assert_eq!(resolved_opt.package, pkg.package_id());
    assert_eq!(resolved_opt.target_sm, "sm_120");
    assert_eq!(resolved_opt.inheritance_chain.len(), 1);
    assert_eq!(resolved_opt.graph_digest, resolved_ref.graph_digest);

    // Role projection and exact StateSpec <-> StepGraph.states agreement.
    let caps = pkg.capabilities();
    let projected = GraphRoleBindings::from_verified(
        &resolved_opt.verified_graph,
        caps.max_context_tokens,
        caps.tool_parser_hint,
    )
    .expect("profile graph must project cleanly");
    assert_eq!(projected.step_programs.len(), 1);

    let specs = pkg.state_specs();
    assert_eq!(
        specs.len(),
        resolved_opt.verified_graph.graph().states.len()
    );
    for spec in &specs {
        let decl = resolved_opt
            .verified_graph
            .graph()
            .states
            .get(spec.name())
            .expect("state spec must exist in StepGraph");
        let expected_kind = match spec {
            StateSpec::Paged {
                bytes_per_token,
                tokens_per_page,
                ..
            } => StateKind::Paged {
                bytes_per_token: *bytes_per_token,
                tokens_per_page: *tokens_per_page,
            },
            StateSpec::PerSeq { bytes_per_seq, .. } => StateKind::PerSeq {
                bytes_per_seq: *bytes_per_seq,
            },
            StateSpec::Fixed { bytes, .. } => StateKind::Fixed { bytes: *bytes },
        };
        assert_eq!(decl.kind, expected_kind);
    }

    // Pure-CPU `makos verify` CLI pass without `--check-artifacts`.
    let args_ok = try_parse_cli_from(["makos", "verify", "--profile", opt_path.to_str().unwrap()])
        .expect("verify args must parse");
    let empty_dir =
        std::env::temp_dir().join(format!("makos-toy-empty-artifacts-{}", std::process::id()));
    assert_eq!(
        run_verify_with_package(
            &pkg,
            TOY_GRAPH_NAME,
            std::slice::from_ref(&empty_dir),
            &args_ok
        ),
        0
    );

    // Pure-CPU `makos verify --check-artifacts` must fail with exit code 1 when cubins are absent.
    let args_art = try_parse_cli_from([
        "makos",
        "verify",
        "--profile",
        opt_path.to_str().unwrap(),
        "--check-artifacts",
    ])
    .expect("verify --check-artifacts args must parse");
    assert_eq!(
        run_verify_with_package(&pkg, TOY_GRAPH_NAME, &[empty_dir], &args_art),
        1
    );
}
