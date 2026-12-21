#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Pure-CPU integration gate for the standalone Toy model package covering multi-arena
//! `VeriCache` (`PAGED_ARENA` + `PER_SEQ_ARENA`), `Pool` COW fork/retire invariants, and exact
//! `ToyOracle` parity.

use std::collections::BTreeMap;
use std::path::Path;

use veriengine::app::{run_weightless_with_package, try_parse_cli_from};
use veriengine::model::{
    MediaModality, MediaSpan, ModelPackage, SamplingParams, SpeculativeVerifyResult, StepBatch,
    StepInputs, verify_speculative_tokens,
};
use veriengine::policy::{PoolError, StateSpec};
use veriengine::step::{CallId, StateKind, verify, verify_swap_graph_compatible};
use veriengine_model_package_template::{
    KV_STATE_NAME, REC_STATE_NAME, TOY_STEP_PROGRAM, ToyKernelArtifact, ToyKernelBundle,
    ToyModelConfig, ToyModelPackage, ToyOracle, ToyWeights, pack_page_tables,
};
use veriengine_testing::opt::{
    GraphRoleBindings, ProfileKind, apply_patch, compile_recipe, graph_state_kinds,
    load_recipe_file, program_call_schedule, resolve_profile,
};
use veriengine_testing::pool::{
    KeyNamespace, Lease, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolConfig, close_cpu_test_cache,
    evict_and_reclaim_cpu_dram, layout_fingerprint, open_cpu_test_cache, recommended_frame_size,
    recommended_per_seq_frame_size, register_cpu_test_stream, state_specs_from_graph,
};

#[test]
fn catalog_rejects_inconsistent_artifacts_and_unaddressable_storage() {
    let kernels = ToyKernelBundle::certified("sm_120").unwrap();
    let smallest = ToyModelConfig {
        vocab_size: 1,
        max_context_tokens: 1,
        tokens_per_page: 1,
        max_batch_tokens: 1,
        max_batch_seqs: 1,
        ..ToyModelConfig::default()
    };
    let one = ToyModelPackage::try_new(smallest.clone(), kernels.clone()).unwrap();
    let verified = verify(one.reference_graph()).unwrap();
    assert_eq!(verified.graph().paged_frame_bytes().unwrap(), Some(4096));
    let mut invalid = kernels.clone();
    invalid.step.sha256 = "0".repeat(64);
    assert!(ToyModelPackage::try_new(smallest.clone(), invalid).is_err());
    let mut mixed = kernels.clone();
    mixed.step = ToyKernelBundle::certified("sm_90").unwrap().step;
    assert!(ToyModelPackage::try_new(smallest.clone(), mixed).is_err());
    for cfg in [
        ToyModelConfig {
            vocab_size: 65,
            ..smallest.clone()
        },
        ToyModelConfig {
            max_context_tokens: 129,
            ..smallest.clone()
        },
        ToyModelConfig {
            max_batch_tokens: 65,
            ..smallest.clone()
        },
        ToyModelConfig {
            max_batch_seqs: u64::MAX,
            ..smallest.clone()
        },
        ToyModelConfig {
            tokens_per_page: u32::MAX,
            ..smallest.clone()
        },
        ToyModelConfig {
            rec_decay: 1.,
            ..smallest.clone()
        },
        ToyModelConfig {
            derive_head_scale: f32::NAN,
            ..smallest
        },
    ] {
        assert!(ToyModelPackage::try_new(cfg, kernels.clone()).is_err());
    }
}

#[test]
fn toy_model_passes_cpu_vericache_pool_and_oracle_gate() {
    let cfg = ToyModelConfig::default();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::certified("sm_120").unwrap())
        .expect("default ToyModelConfig must validate");
    let weights = ToyWeights::deterministic(&cfg);

    let specs = state_specs_from_graph(&pkg.reference_graph());
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_frame_size = recommended_per_seq_frame_size(&specs).unwrap().unwrap();
    assert_eq!(frame_size, 4096);
    assert_eq!(per_seq_frame_size, 4096);
    let fp = layout_fingerprint(&specs, "toy-cpu-test").unwrap();
    let ns = KeyNamespace::new("tenant-toy-cpu", fp).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);

    let mut cache = open_cpu_test_cache(frame_size, 16, Some((per_seq_frame_size, 4)))
        .expect("open CPU VeriCache");
    let s0 = register_cpu_test_stream(&mut cache, 0x1000).unwrap();
    let (mut lease_a, plan_a) = pool.lease(&mut cache, 16).unwrap();
    assert!(lease_a.slot_id().unwrap() >= 1);
    oracle.apply_state_copies(&plan_a.page_copies, plan_a.slot_copy, &plan_a.zero_slots);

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
        seq_media_spans: Vec::new(),
        seq_custom_inputs: Vec::new(),
    };
    let mut staged = StepInputs::default();
    let dispatch = pkg.plan_step(&batch_prompt, &mut staged);
    assert_eq!(dispatch.program_name, TOY_STEP_PROGRAM);
    assert_eq!(staged.vars["tokens"], 10);
    assert_eq!(staged.vars["page_0"], u64::from(lease_a.page_table()[0]));
    assert_eq!(staged.vars["page_8"], u64::from(lease_a.page_table()[1]));
    let mut malformed = batch_prompt.clone();
    malformed.page_tables.clear();
    pkg.plan_step(&malformed, &mut staged);
    assert!(staged.vars["page_0"] > u64::from(u32::MAX));
    assert!(staged.vars["history_0_0"] > u64::from(u32::MAX));
    malformed = batch_prompt.clone();
    malformed.token_seq_indices[0] = 1;
    malformed.tokens[1] = cfg.vocab_size;
    malformed.positions[2] = u32::try_from(cfg.max_context_tokens).unwrap();
    pkg.plan_step(&malformed, &mut staged);
    for param in ["page_0", "slot_0", "token_1", "page_2"] {
        assert!(staged.vars[param] > u64::from(u32::MAX), "{param}");
    }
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
    oracle.apply_state_copies(
        &fork_plan.page_copies,
        fork_plan.slot_copy,
        &fork_plan.zero_slots,
    );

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
        seq_media_spans: Vec::new(),
        seq_custom_inputs: Vec::new(),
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
    evict_and_reclaim_cpu_dram(&mut cache, &[PAGED_ARENA, PER_SEQ_ARENA]);
    assert_eq!(pool.stats(&cache).free_pages, 16);
    assert_eq!(pool.stats(&cache).free_slots, 3);
    close_cpu_test_cache(cache).unwrap();
}

#[test]
fn toy_model_profiles_resolve_project_and_pass_cli_verify() {
    let cfg = ToyModelConfig::default();
    let pkg = ToyModelPackage::try_new(cfg.clone(), ToyKernelBundle::certified("sm_120").unwrap())
        .expect("default ToyModelConfig must validate");
    assert_eq!(pkg.package_id(), "veriengine-model-package-template");

    let default_graph = pkg.reference_graph();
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
    let serving = pkg.serving_bindings();
    let projected = GraphRoleBindings::project(
        &resolved_opt.verified_graph,
        &serving,
        caps.max_context_tokens,
        caps.tool_parser_hint,
    )
    .expect("profile graph must project cleanly");
    assert_eq!(projected.step_programs.len(), 1);

    let specs = state_specs_from_graph(&default_graph);
    let opt_states = graph_state_kinds(resolved_opt.verified_graph.graph());
    assert_eq!(specs.len(), opt_states.len());
    for spec in &specs {
        let actual_kind = opt_states
            .get(spec.name())
            .copied()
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
        };
        assert_eq!(actual_kind, expected_kind);
    }

    // Pure-CPU `veriengine verify` CLI pass without `--check-artifacts`.
    let args_ok = try_parse_cli_from([
        "veriengine",
        "verify",
        "--profile",
        opt_path.to_str().unwrap(),
    ])
    .expect("verify args must parse");
    let empty_dir = std::env::temp_dir().join(format!(
        "veriengine-toy-empty-artifacts-{}",
        std::process::id()
    ));
    assert_eq!(
        run_weightless_with_package(&pkg, std::slice::from_ref(&empty_dir), &args_ok),
        0
    );

    // Pure-CPU `veriengine verify --check-artifacts` must fail with exit code 1 when cubins are absent.
    let args_art = try_parse_cli_from([
        "veriengine",
        "verify",
        "--profile",
        opt_path.to_str().unwrap(),
        "--check-artifacts",
    ])
    .expect("verify --check-artifacts args must parse");
    assert_eq!(
        run_weightless_with_package(&pkg, &[empty_dir], &args_art),
        1
    );
}

#[path = "support/candidate.rs"]
mod candidate;

#[test]
fn kernel_and_step_graph_template_artifacts_validate_against_real_ir_and_verifiers() {
    let templates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("templates parent directory");

    // 1. Validate templates/kernel/candidate.json splices cleanly onto Toy's StepGraph!
    let toy_pkg = ToyModelPackage::try_new(
        ToyModelConfig::default(),
        ToyKernelBundle::certified("sm_120").unwrap(),
    )
    .expect("toy package");
    let toy_graph = toy_pkg.reference_graph();
    let cand = candidate::load(&toy_graph, &templates_root.join("kernel/candidate.json"));
    let spliced = apply_patch(&toy_graph, &cand.op, &cand.patch)
        .expect("templates/kernel/candidate.json must splice cleanly onto Toy StepGraph");
    verify_swap_graph_compatible(&toy_graph, spliced.graph())
        .expect("kernel candidate splice must remain swap_graph compatible");

    // 2. Validate templates/step-graph/starter_graph.json, profiles/*.toml, and recipes/optimize.toml.
    let sg_dir = templates_root.join("step-graph");
    let starter = resolve_profile(
        &sg_dir.join("profiles/reference.toml"),
        "starter-step-graph",
        &toy_graph,
    )
    .expect("parse and verify starter_graph.json");
    let verified_starter = starter.verified_graph;
    let starter_graph = verified_starter.graph();

    let recipe = load_recipe_file(&sg_dir.join("recipes/optimize.toml"))
        .expect("load templates/step-graph/recipes/optimize.toml");
    let compiled = compile_recipe(
        verified_starter.graph(),
        &recipe,
        Some(&sg_dir.join("recipes")),
    )
    .expect("compile templates/step-graph/recipes/optimize.toml");
    verify_swap_graph_compatible(verified_starter.graph(), compiled.graph())
        .expect("compiled step-graph recipe must stay swap_graph compatible");
    let fwd_schedule = program_call_schedule(compiled.graph(), "forward").expect("forward program");
    assert_eq!(fwd_schedule[1].1, 1);
    assert_eq!(fwd_schedule[2].2, vec![CallId(1)]);

    for prof_name in ["reference.toml", "optimized.toml", "batch_invariant.toml"] {
        let prof_path = sg_dir.join("profiles").join(prof_name);
        resolve_profile(&prof_path, "starter-step-graph", starter_graph)
            .unwrap_or_else(|e| panic!("failed to resolve {prof_name}: {e}"));
    }
}

#[test]
fn distributed_ir_and_composable_weight_shard_surface_verifies_on_cpu() {
    use veriengine::step::{
        Access, CollectiveOp, DType, DimExpr, KernelArg, ResourceSlice, StepBuilder,
    };
    use veriengine::weights::{RankAssignment, WeightBind, WeightBindings};

    let mut sb = StepBuilder::new();
    let m_var = sb.var("m", 64);
    let tp = sb.group("tp", 2);
    let ep = sb.group("ep", 2);
    let a = sb.input(
        "a",
        DType::FP8E4M3,
        [DimExpr::var(m_var), DimExpr::Const(64)],
    );
    let w = sb.weight("w", DType::FP8E4M3, [32, 64]);
    let sa = sb.input("sa", DType::F32, [1]);
    let sb_scale = sb.weight("sb", DType::F32, [1]);
    let act = sb.inout(
        "act",
        DType::BF16,
        [DimExpr::var(m_var), DimExpr::Const(32)],
    );
    sb.export_buffer(act);
    let out = sb.output(
        "out",
        DType::BF16,
        [DimExpr::var(m_var), DimExpr::Const(32)],
    );
    sb.export_buffer(out);
    let peer_tbl = sb.peer_table("act_peers", tp, act);
    let mc_buf = sb.multicast_buffer("out_mc", tp, out);
    let fp8_op = sb.op("fp8_proj", |op| {
        let pa = op.buf("a", DType::FP8E4M3, Access::In);
        let pb = op.buf("b", DType::FP8E4M3, Access::In);
        let pd = op.buf("d", DType::BF16, Access::Out);
        let psa = op.buf("sa", DType::F32, Access::In);
        let psb = op.buf("sb", DType::F32, Access::In);
        let dm = op.dim("m");
        op.gemm(
            ResourceSlice::param(pa),
            ResourceSlice::param(pb),
            ResourceSlice::param(pd),
            dm,
            32u64,
            64u64,
        )
        .trans_b(true)
        .scale_a(ResourceSlice::param(psa))
        .scale_b(ResourceSlice::param(psb))
        .fast_accum(true);
    });
    let comm_op = sb.op("comm_step", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let c = op.dim("c");
        // Exercise exported aliases and rank substitution on the collective lane.
        // The native operations transfer the local BF16 operands.
        op.buf("peers", DType::U64, Access::In);
        op.dim("rank");
        op.collective(
            CollectiveOp::Broadcast { root: 0 },
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            c,
        );
    });
    let exchange = sb.op("exchange", |op| {
        let s = op.buf("s", DType::BF16, Access::In);
        let d = op.buf("d", DType::BF16, Access::Out);
        let c = op.dim("c");
        op.buf("multicast", DType::BF16, Access::InOut);
        op.collective(
            CollectiveOp::RingSendRecv { delta: 1 },
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            c,
        );
        op.send(ep, 1, ResourceSlice::param(s), c);
        op.recv(ep, 0, ResourceSlice::param(d), c);
    });
    sb.step_program("step", true, |p| {
        p.call(fp8_op, |c| {
            c.buf(a).buf(w).buf(act).buf(sa).buf(sb_scale).dim(m_var);
        });
        p.call(comm_op, |c| {
            c.buf(act)
                .buf(out)
                .dim(DimExpr::var(m_var) * 32)
                .buf(peer_tbl)
                .dim(DimExpr::rank(tp))
                .lane(0);
        });
        p.call(exchange, |c| {
            c.buf(act)
                .buf(out)
                .dim(DimExpr::var(m_var) * 32)
                .buf(mc_buf)
                .lane(0);
        });
    });

    let verified = sb.verify().expect("distributed IR surface verifies");
    let wb = WeightBindings::new()
        .bind(
            "w",
            WeightBind::tensor("w.weight").shard("tp", 0).shard("ep", 1),
        )
        .bind("sb", WeightBind::tensor("w.scale"));
    wb.validate_against_graph(&verified)
        .expect("composable multi-axis WeightBind::Shard validates");
    let ranks = RankAssignment::single_gpu()
        .with_group("tp", 0, 2)
        .unwrap()
        .with_group("ep", 1, 2)
        .unwrap();
    assert_eq!(ranks.groups().len(), 2);

    // Verify speculative rejection/residual sampler and MediaSpan public model SDK exports.
    let target_rows: [&[f32]; 3] = [&[0.0, 5.0, 0.0], &[0.0, 0.0, 5.0], &[5.0, 0.0, 0.0]];
    let verified_spec: SpeculativeVerifyResult =
        verify_speculative_tokens(&[1, 2], &target_rows, None, &SamplingParams::greedy(), 0)
            .expect("greedy speculative verification");
    assert_eq!(
        verified_spec,
        SpeculativeVerifyResult {
            accepted_drafts: 2,
            bonus_token: 0,
        }
    );
    let span = MediaSpan {
        start_pos: 2,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0x11; 32],
    };
    assert_eq!(span.end_pos(), 6);

    // Exercise public RuntimeController and RuntimeStatusSnapshot SDK app exports.
    let rt_ctrl = veriengine::app::RuntimeController::new();
    assert!(!rt_ctrl.is_attached());
    let rt_snap: veriengine::app::RuntimeStatusSnapshot = rt_ctrl.status();
    assert_eq!(rt_snap.weight_epoch, 0);
    assert!(!rt_snap.draining);

    // Exercise StepBuilder::host_weight, StepBuilder::var_from_zero, and ServeCliArgs distributed/P/D flags.
    let mut hv = StepBuilder::new();
    let v_tok = hv.var("tokens", 16);
    let v_opt = hv.var_from_zero("vis_tokens", 8);
    let b_tok = hv.input("tok", DType::F32, [DimExpr::var(v_tok), 32.into()]);
    let b_hw = hv.host_weight("hw_table", DType::F32, [64, 32]);
    let b_ws = hv.workspace("ws_opt", DType::F32, [DimExpr::var(v_opt), 32.into()]);
    let b_out = hv.output("out", DType::F32, [DimExpr::var(v_tok), 32.into()]);
    let copy = ToyKernelArtifact::certified("sm_120", "copy_rows.cubin").unwrap();
    let hm = hv.module("copy", copy.sha256, copy.source, copy.kind, copy.target_sm);
    let op_opt = hv.op("opt_write", |op| {
        let ph = op.buf("hw", DType::F32, Access::In);
        let po = op.buf("o", DType::F32, Access::Out);
        let nv = op.dim("nv");
        op.kernel_1d(
            hm,
            "copy_rows",
            nv,
            32,
            vec![KernelArg::param(ph), KernelArg::param(po)],
        )
        .when(nv, 1, 8);
    });
    let op_main = hv.op("main_step", |op| {
        let pt = op.buf("t", DType::F32, Access::In);
        let po = op.buf("o", DType::F32, Access::Out);
        let nt = op.dim("nt");
        op.kernel_1d(
            hm,
            "copy_rows",
            nt,
            32,
            vec![KernelArg::param(pt), KernelArg::param(po)],
        );
    });
    hv.step_program("step", true, |p| {
        p.call(op_opt, |c| {
            c.buf(b_hw).buf(b_ws).dim(v_opt);
        });
        p.call(op_main, |c| {
            c.buf(b_tok).buf(b_out).dim(v_tok);
        });
    });
    let hv_verified = hv
        .verify()
        .expect("host_weight + var_from_zero graph verifies");
    WeightBindings::new()
        .bind("hw_table", WeightBind::tensor("ple.shard"))
        .validate_against_graph(&hv_verified)
        .expect("host_weight WeightBindings validates");
}

#[path = "support/speculative.rs"]
mod speculative;

#[test]
fn speculative_drafts_project_with_and_without_host_proposals() {
    for with_drafts in [false, true] {
        let pkg = speculative::SpeculativePackage {
            target_sm: "sm_120".to_owned(),
            with_drafts,
        };
        let graph = verify(pkg.reference_graph()).expect("verified stateful speculative graph");
        let roles = GraphRoleBindings::project(&graph, &pkg.serving_bindings(), 64, None).unwrap();
        assert_eq!(
            roles.step_programs[0].draft_tokens_k,
            if with_drafts { 3 } else { 0 }
        );
        let batch = StepBatch {
            tokens: vec![1, 2, 3],
            positions: vec![0, 1, 2],
            token_seq_indices: vec![0; 3],
            seq_lens: vec![3],
            query_lens: vec![3],
            page_tables: BTreeMap::from([("kv".to_owned(), pack_page_tables(&[&[0]], 16))]),
            slot_ids: BTreeMap::from([("rec".to_owned(), vec![1])]),
            seq_media_spans: Vec::new(),
            seq_custom_inputs: Vec::new(),
        };
        let mut inputs = StepInputs::default();
        pkg.plan_step(&batch, &mut inputs);
        for (i, mode) in [2, 3, 3, 1].into_iter().enumerate() {
            assert_eq!(inputs.vars[&format!("mode_{i}")], mode);
        }
        if with_drafts {
            let proposals: Vec<u32> = inputs.buffers["proposals"]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect();
            assert_eq!(proposals, [3, 4, 5, 4, 6, 6, 6, 6, 7]);
        }
    }
}
