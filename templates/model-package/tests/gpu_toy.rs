#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit single-GPU end-to-end verification suite for the 2-layer exact-oracle Toy model.
//!
//! Covers:
//! 1. `eager` vs `CUDA Graph` byte-for-byte parity + exact `ToyOracle` numerical match
//!    across multi-page prompt ingestion, single-token steps, and `Pool::fork`;
//! 2. `swap_graph` step-boundary kernel hot swap with unchanged weight device pointers and 0 disk reads;
//! 3. `VeriCache` `with_gpu_read_batch_pipelined` 1-hop H2D roundtrip with per-page & per-slot SHA-256 parity;
//! 4. Load-time rejection of 1-byte `sha256` corruption and 1-parameter ABI width tampering.
//!
//! These tests NEVER skip silently when a GPU or `nvcc` is missing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use veriengine::model::{ModelPackage, StepBatch, StepInputs};
use veriengine::step::{
    DType, DimExpr, KernelArg, ModuleId, ModuleKind, ParamIdx, sha256_hex, verify,
};
use veriengine::weights::RankAssignment;
use veriengine::{Diagnostic, ErrorCategory};
use veriengine_model_package_template::{
    BUF_LOGITS_OUT, KV_STATE_NAME, REC_STATE_NAME, TOY_STEP_PROGRAM, ToyKernelArtifact,
    ToyKernelBundle, ToyModelConfig, ToyModelPackage, ToyOracle, ToyWeights, build_toy_step_graph,
    pack_page_tables,
};
use veriengine_testing::opt::{
    LaunchAction, LaunchSpec, ModuleDecl, OpCandidate, OpPatch, PatchProvenance, apply_patch,
    mutate_op_launches,
};
use veriengine_testing::pool::{
    KeyNamespace, Pool, PoolConfig, TierKind, layout_fingerprint, recommended_frame_size,
    state_specs_from_graph,
};
use veriengine_testing::whitebox::{
    CacheSession, CacheSessionConfig, CudaContext, Engine, EngineConfig, EngineDebug,
    SafetensorsDir, StatePoolCapacity, StatePoolDebug, StateSpan,
};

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

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("veriengine-toy-gpu-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp work dir");
    dir
}

fn compile_toy_kernels(
    out_dir: &Path,
    target_sm: &str,
) -> (
    ToyKernelArtifact,
    ToyKernelArtifact,
    ToyKernelArtifact,
    ToyKernelArtifact,
) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir.join("kernels").join("build_kernels.sh");
    let output = Command::new("bash")
        .arg(&script)
        .arg(target_sm)
        .arg(out_dir)
        .output()
        .expect("kernels/build_kernels.sh requires nvcc");
    assert!(
        output.status.success(),
        "build_kernels.sh failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let init_sha = sha256_hex(&fs::read(out_dir.join("toy_init_kernels.cubin")).unwrap());
    let cubin_sha = sha256_hex(&fs::read(out_dir.join("toy_kernels.cubin")).unwrap());
    let alt_sha = sha256_hex(&fs::read(out_dir.join("toy_kernels_alt.cubin")).unwrap());
    let so_sha = sha256_hex(&fs::read(out_dir.join("libtoy_kernels.so")).unwrap());

    (
        ToyKernelArtifact {
            sha256: init_sha,
            source: "toy_init_kernels.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: target_sm.to_owned(),
        },
        ToyKernelArtifact {
            sha256: cubin_sha,
            source: "toy_kernels.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: target_sm.to_owned(),
        },
        ToyKernelArtifact {
            sha256: alt_sha,
            source: "toy_kernels_alt.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: target_sm.to_owned(),
        },
        ToyKernelArtifact {
            sha256: so_sha,
            source: "libtoy_kernels.so".to_owned(),
            kind: ModuleKind::NvFatbin,
            target_sm: target_sm.to_owned(),
        },
    )
}

fn run_engine_step(pkg: &ToyModelPackage, engine: &mut Engine, batch: &StepBatch) -> Vec<u8> {
    let mut staged = StepInputs::default();
    let dispatch = pkg.plan_step(batch, &mut staged);
    assert_eq!(dispatch.program_name, TOY_STEP_PROGRAM);
    for (buf_name, payload) in &staged.buffers {
        engine
            .stage_input(buf_name, payload)
            .expect("stage input buffer asynchronously");
    }
    let prog = engine.program_handle(&dispatch.program_name).unwrap();
    let pending = engine.enqueue(prog, &staged.vars).expect("enqueue step");
    engine.synchronize(pending).expect("synchronize step");

    let out_bytes = batch.tokens.len() * (pkg.config().vocab_size as usize) * 4;
    let mut raw = vec![0u8; out_bytes];
    engine
        .read_output(BUF_LOGITS_OUT, &mut raw)
        .expect("read logits");
    raw
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[allow(clippy::too_many_arguments)]
fn make_batch(
    cfg: &ToyModelConfig,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    token_seq_indices: Vec<u32>,
    seq_lens: Vec<u32>,
    query_lens: Vec<u32>,
    page_tables: &[&[u32]],
    slot_ids: Vec<u32>,
) -> StepBatch {
    StepBatch {
        tokens,
        positions,
        token_seq_indices,
        seq_lens,
        query_lens,
        page_tables: BTreeMap::from([(
            KV_STATE_NAME.to_owned(),
            pack_page_tables(page_tables, cfg.max_pages_per_seq() as usize),
        )]),
        slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), slot_ids)]),
        seq_media_spans: Vec::new(),
        seq_custom_inputs: Vec::new(),
    }
}

#[test]
fn toy_eager_vs_cuda_graph_parity_and_oracle_match() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("eager_graph");
    let (init_art, cubin_art, _alt_art, so_art) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    // Run identical multi-turn + fork workload across 3 modes:
    //   0: .cubin + eager
    //   1: .cubin + CUDA Graph
    //   2: .nv_fatbin (.so) + CUDA Graph
    let mut mode_outputs: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut oracle_outputs: Vec<Vec<f32>> = Vec::new();

    for (mode_idx, (step_art, eager)) in [(&cubin_art, true), (&cubin_art, false), (&so_art, false)]
        .into_iter()
        .enumerate()
    {
        let bundle = ToyKernelBundle {
            init: init_art.clone(),
            step: step_art.clone(),
        };
        let pkg = ToyModelPackage::try_new(cfg.clone(), bundle).unwrap();
        let verified = verify(pkg.reference_graph()).unwrap();
        let mut engine = Engine::load(
            ctx.clone(),
            verified,
            &StatePoolCapacity::new(16, 4),
            &store,
            EngineConfig {
                artifact_roots: vec![dir.clone()],
                ranks: RankAssignment::single_gpu(),
                eager_mode: eager,
                weight_bindings: pkg.weight_bindings(),
                ..EngineConfig::default()
            },
        )
        .expect("load Toy engine");
        assert_eq!(
            EngineDebug::new(&engine).derive_stats().0,
            1,
            "Derive must load and immediately free the temporary lm_head_src buffer"
        );

        let specs = state_specs_from_graph(&pkg.reference_graph());
        let fp = layout_fingerprint(&specs, "toy-eager-graph").unwrap();
        let ns = KeyNamespace::new("tenant-eager-graph", fp).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns).unwrap();
        let mut oracle = ToyOracle::new(cfg.clone(), weights.clone());
        let mut step_bytes = Vec::new();
        let mut session =
            CacheSession::open(engine.state_pools_arc(), CacheSessionConfig::ephemeral())
                .expect("open eager/graph parity cache session");
        let s0 = session
            .register_compute_stream(engine.compute_stream_ref())
            .expect("register compute stream");
        {
            // Step 1: 10-token prompt crossing the 8-token KV page boundary.
            let prompt_toks = vec![1, 5, 9, 13, 17, 21, 25, 29, 33, 37];
            let (mut lease_a, plan_a) = pool.lease(session.cache_mut(), 24).unwrap();
            engine.apply_copy_plan_async(&plan_a).unwrap();
            oracle.apply_state_copies(&plan_a.page_copies, plan_a.slot_copy, &plan_a.zero_slots);
            let b1 = make_batch(
                &cfg,
                prompt_toks.clone(),
                (0..10).collect(),
                vec![0; 10],
                vec![10],
                vec![10],
                &[lease_a.page_table()],
                vec![lease_a.slot_id().unwrap()],
            );
            let out1 = run_engine_step(&pkg, &mut engine, &b1);
            let ref1 = oracle.forward_step(&b1);
            assert!(max_abs_diff(&bytes_to_f32(&out1), &ref1) < 1e-5);
            lease_a.advance_filled_tokens(&prompt_toks).unwrap();
            step_bytes.push(out1);
            if mode_idx == 0 {
                oracle_outputs.push(ref1);
            }

            // Fork lease_a at length 10 -> lease_b (shares sealed page 0, copies partial page 1 + PerSeq slot).
            let (mut lease_b, fork_plan) = pool
                .fork(session.cache_mut(), &mut lease_a, 10, 24, Some(s0))
                .unwrap();
            assert!(
                !fork_plan.wait_events.is_empty(),
                "forking partial tail + PerSeq slot on active stream must emit GPU event fence"
            );
            session
                .apply_copy_plan_async(&fork_plan, engine.compute_stream_ref())
                .unwrap();
            oracle.apply_state_copies(
                &fork_plan.page_copies,
                fork_plan.slot_copy,
                &fork_plan.zero_slots,
            );

            // Step 2: Batched 2-sequence single-token step (exercises seqs=2, tokens=2 CUDA Graph bucket).
            let b2 = make_batch(
                &cfg,
                vec![41, 41],
                vec![10, 10],
                vec![0, 1],
                vec![11, 11],
                vec![1, 1],
                &[lease_a.page_table(), lease_b.page_table()],
                vec![lease_a.slot_id().unwrap(), lease_b.slot_id().unwrap()],
            );
            let out2 = run_engine_step(&pkg, &mut engine, &b2);
            let ref2 = oracle.forward_step(&b2);
            let f2 = bytes_to_f32(&out2);
            assert!(max_abs_diff(&f2, &ref2) < 1e-5);
            let v = cfg.vocab_size as usize;
            assert_eq!(
                out2[..v * 4],
                out2[v * 4..],
                "forked sequences must match byte-for-byte"
            );
            lease_a.advance_filled_tokens(&[41]).unwrap();
            lease_b.advance_filled_tokens(&[41]).unwrap();
            step_bytes.push(out2);
            if mode_idx == 0 {
                oracle_outputs.push(ref2);
            }

            // Step 3: Diverging batched 2-sequence step (reuses the cached tokens=2, seqs=2 CUDA Graph bucket!).
            let b3 = make_batch(
                &cfg,
                vec![7, 55],
                vec![11, 11],
                vec![0, 1],
                vec![12, 12],
                vec![1, 1],
                &[lease_a.page_table(), lease_b.page_table()],
                vec![lease_a.slot_id().unwrap(), lease_b.slot_id().unwrap()],
            );
            let out3 = run_engine_step(&pkg, &mut engine, &b3);
            let ref3 = oracle.forward_step(&b3);
            assert!(max_abs_diff(&bytes_to_f32(&out3), &ref3) < 1e-5);
            step_bytes.push(out3);
            if mode_idx == 0 {
                oracle_outputs.push(ref3);
            }

            drop(lease_a);
            let _ = pool.poll(session.cache_mut()).unwrap();
            // Checkpoint lease_b on active stream and verify PerSeq slot_fence propagates to lease_from!
            let (ckpt_b, ckpt_plan) = pool
                .checkpoint(session.cache_mut(), &mut lease_b, Some(s0))
                .unwrap();
            assert!(
                ckpt_b.slot_fence().is_some(),
                "GPU PerSeq checkpoint on active stream must carry a live EventFence"
            );
            assert!(!ckpt_plan.wait_events.is_empty());
            let (lease_c, from_plan) = pool
                .lease_from(session.cache_mut(), &ckpt_b, lease_b.filled_len(), 16)
                .unwrap();
            assert!(
                !from_plan.wait_events.is_empty(),
                "lease_from a PerSeq checkpoint must propagate slot_fence into CopyPlan.wait_events"
            );
            drop(lease_c);
            drop(ckpt_b);
            drop(lease_b);
            let _ = pool.poll(session.cache_mut()).unwrap();
        }
        session
            .shutdown()
            .expect("shutdown eager/graph parity cache session");

        if !eager {
            assert_eq!(
                EngineDebug::new(&engine).captured_graph_count(),
                2,
                "expected exactly 2 graph buckets: (tokens=10,seqs=1) and (tokens=2,seqs=2)"
            );
        }
        mode_outputs.push(step_bytes);
    }

    // Strict byte-for-byte identity across eager, cubin CUDA Graph, and .nv_fatbin CUDA Graph!
    assert_eq!(
        mode_outputs[0], mode_outputs[1],
        "Toy eager and CUDA Graph outputs must be byte-for-byte identical"
    );
    assert_eq!(
        mode_outputs[0], mode_outputs[2],
        "Toy .cubin and .nv_fatbin outputs must be byte-for-byte identical"
    );
    assert_eq!(oracle_outputs.len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_swap_graph_preserves_weight_ptrs_zero_disk_reads_and_rejects_bad_artifacts() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("swap_graph");
    let (init_art, cubin_art, alt_art, so_art) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    let base_bundle = ToyKernelBundle {
        init: init_art.clone(),
        step: cubin_art.clone(),
    };
    let pkg = ToyModelPackage::try_new(cfg.clone(), base_bundle.clone()).unwrap();
    let base_graph = build_toy_step_graph(&cfg, &base_bundle).unwrap();
    let verified_base = verify(base_graph.clone()).unwrap();

    let mut engine = Engine::load(
        ctx.clone(),
        verified_base,
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            weight_bindings: pkg.weight_bindings(),
            ..EngineConfig::default()
        },
    )
    .expect("load Toy engine");

    let disk_after_load = store.bytes_read_from_disk();
    assert!(
        disk_after_load > 0,
        "initial load must read weights from safetensors"
    );
    let weight_ptrs_before = engine.weight_device_ptrs();
    let state_ptrs_before = engine.state_pools().state_device_ptrs();

    let specs = state_specs_from_graph(&pkg.reference_graph());
    let fp = layout_fingerprint(&specs, "toy-load-over").unwrap();
    let ns = KeyNamespace::new("tenant-load-over", fp).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);

    let mut session = CacheSession::open(engine.state_pools_arc(), CacheSessionConfig::ephemeral())
        .expect("open swap_graph cache session");
    let (mut lease, plan) = pool.lease(session.cache_mut(), 24).unwrap();
    engine.apply_copy_plan_async(&plan).unwrap();
    oracle.apply_state_copies(&plan.page_copies, plan.slot_copy, &plan.zero_slots);

    // Run step 1 on original kernel.
    let b1 = make_batch(
        &cfg,
        vec![2, 4, 6, 8, 10, 12],
        (0..6).collect(),
        vec![0; 6],
        vec![6],
        vec![6],
        &[lease.page_table()],
        vec![lease.slot_id().unwrap()],
    );
    let out1 = run_engine_step(&pkg, &mut engine, &b1);
    let ref1 = oracle.forward_step(&b1);
    assert!(max_abs_diff(&bytes_to_f32(&out1), &ref1) < 1e-5);
    lease.advance_filled_tokens(&[2, 4, 6, 8, 10, 12]).unwrap();

    // Negative check 1: swap_graph with 1-byte corrupted sha256 must fail cleanly and leave engine intact!
    let mut bad_sha_art = alt_art.clone();
    bad_sha_art.sha256.replace_range(
        0..1,
        if alt_art.sha256.starts_with('a') {
            "b"
        } else {
            "a"
        },
    );
    let bad_sha_cand = build_alt_residual_candidate(&cfg, &bad_sha_art);
    let bad_sha_graph = apply_patch(&base_graph, &bad_sha_cand.op, &bad_sha_cand.patch).unwrap();
    let err_sha = engine
        .swap_graph(bad_sha_graph, std::slice::from_ref(&dir))
        .expect_err("corrupted sha256 must be rejected by swap_graph");
    assert_eq!(err_sha.category, ErrorCategory::KernelArtifact);

    // Negative check 2: swap_graph with tampered parameter width (U64 instead of U32) must fail via cuFuncGetParamInfo!
    let mut bad_abi_cand = build_alt_residual_candidate(&cfg, &alt_art);
    if let LaunchAction::Kernel { ref mut args, .. } = bad_abi_cand.patch.launches[0].action {
        args[3] = KernelArg::Dim {
            expr: DimExpr::Param(ParamIdx(3)) * u64::from(cfg.hidden_size),
            dtype: DType::U64,
        };
    }
    let bad_abi_graph = apply_patch(&base_graph, &bad_abi_cand.op, &bad_abi_cand.patch).unwrap();
    let err_abi = engine
        .swap_graph(bad_abi_graph, std::slice::from_ref(&dir))
        .expect_err("tampered param width must be rejected by cuFuncGetParamInfo");
    assert_eq!(err_abi.category, ErrorCategory::KernelArtifact);
    assert!(err_abi.to_string().contains("param[3]"));

    // Negative check 3: structural state-layout change must be rejected by swap_graph.
    let mut structural_cfg = cfg.clone();
    structural_cfg.tokens_per_page = 16;
    let bad_struct_graph =
        verify(build_toy_step_graph(&structural_cfg, &base_bundle).unwrap()).unwrap();
    let err_struct = engine
        .swap_graph(bad_struct_graph, std::slice::from_ref(&dir))
        .expect_err("changed state spec must be rejected by swap_graph");
    assert_eq!(err_struct.category, ErrorCategory::Verify);

    // Negative check 4: modified load-time Derive initialization must be rejected by swap_graph.
    let mut bad_derive_cfg = cfg.clone();
    bad_derive_cfg.derive_head_scale = 1.0;
    let bad_derive_graph =
        verify(build_toy_step_graph(&bad_derive_cfg, &base_bundle).unwrap()).unwrap();
    let err_derive = engine
        .swap_graph(bad_derive_graph, std::slice::from_ref(&dir))
        .expect_err("modified Derive program must be rejected by swap_graph");
    assert_eq!(err_derive.category, ErrorCategory::Verify);

    // Atomicity check: after 4 rejected swap_graph attempts, the original profile must still run cleanly!
    let b_mid = make_batch(
        &cfg,
        vec![14],
        vec![6],
        vec![0],
        vec![7],
        vec![1],
        &[lease.page_table()],
        vec![lease.slot_id().unwrap()],
    );
    let out_mid = run_engine_step(&pkg, &mut engine, &b_mid);
    let ref_mid = oracle.forward_step(&b_mid);
    assert!(max_abs_diff(&bytes_to_f32(&out_mid), &ref_mid) < 1e-5);
    lease.advance_filled_tokens(&[14]).unwrap();

    let stale_prog = engine.program_handle(TOY_STEP_PROGRAM).unwrap();
    let stale_buf = engine.buffer_handle(BUF_LOGITS_OUT).unwrap();
    let stale_var = engine.var_handle("tokens").unwrap();

    // Valid step-boundary `swap_graph` with alternate residual_add kernel!
    let good_cand = build_alt_residual_candidate(&cfg, &alt_art);
    let spliced = apply_patch(&base_graph, &good_cand.op, &good_cand.patch).unwrap();
    engine
        .swap_graph(spliced, std::slice::from_ref(&dir))
        .expect("valid swap_graph must succeed");

    let fresh_prog = engine.program_handle(TOY_STEP_PROGRAM).unwrap();
    assert_eq!(
        engine
            .enqueue(
                stale_prog,
                &BTreeMap::from([("tokens".to_owned(), 1), ("seqs".to_owned(), 1)]),
            )
            .err()
            .expect("stale ProgramHandle must be rejected")
            .category,
        ErrorCategory::CallerApi
    );
    let mut dummy = [0u8; 4];
    assert_eq!(
        engine
            .read_output_handle(stale_buf, &mut dummy)
            .expect_err("stale BufferHandle must be rejected")
            .category,
        ErrorCategory::CallerApi
    );
    assert_eq!(
        engine
            .enqueue_handles(fresh_prog, &[(stale_var, 1)])
            .err()
            .expect("stale VarHandle must be rejected")
            .category,
        ErrorCategory::CallerApi
    );

    assert_eq!(engine.weight_device_ptrs(), weight_ptrs_before);
    assert_eq!(engine.state_pools().state_device_ptrs(), state_ptrs_before);
    assert_eq!(store.bytes_read_from_disk(), disk_after_load);

    let b2 = make_batch(
        &cfg,
        vec![15],
        vec![7],
        vec![0],
        vec![8],
        vec![1],
        &[lease.page_table()],
        vec![lease.slot_id().unwrap()],
    );
    let out2 = run_engine_step(&pkg, &mut engine, &b2);
    let ref2 = oracle.forward_step(&b2);
    assert!(max_abs_diff(&bytes_to_f32(&out2), &ref2) < 1e-5);
    lease.advance_filled_tokens(&[15]).unwrap();

    let so_bundle = ToyKernelBundle {
        init: init_art,
        step: so_art,
    };
    let verified_so = verify(build_toy_step_graph(&cfg, &so_bundle).unwrap()).unwrap();
    engine
        .swap_graph(verified_so, std::slice::from_ref(&dir))
        .expect("recompiled step module with unchanged init module must swap_graph cleanly");
    assert_eq!(engine.weight_device_ptrs(), weight_ptrs_before);
    assert_eq!(engine.state_pools().state_device_ptrs(), state_ptrs_before);
    assert_eq!(store.bytes_read_from_disk(), disk_after_load);

    let b3 = make_batch(
        &cfg,
        vec![19],
        vec![8],
        vec![0],
        vec![9],
        vec![1],
        &[lease.page_table()],
        vec![lease.slot_id().unwrap()],
    );
    let out3 = run_engine_step(&pkg, &mut engine, &b3);
    let ref3 = oracle.forward_step(&b3);
    assert!(max_abs_diff(&bytes_to_f32(&out3), &ref3) < 1e-5);

    drop(lease);
    let _ = pool.poll(session.cache_mut()).unwrap();
    session
        .shutdown()
        .expect("shutdown swap_graph cache session");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_vericache_pipelined_one_hop_h2d_roundtrip_matches_per_page_sha256_and_logits() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("vericache_h2d");
    let (init_art, cubin_art, _, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    let pkg = ToyModelPackage::try_new(
        cfg.clone(),
        ToyKernelBundle {
            init: init_art,
            step: cubin_art,
        },
    )
    .unwrap();
    let verified = verify(pkg.reference_graph()).unwrap();
    let mut engine = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            weight_bindings: pkg.weight_bindings(),
            ..EngineConfig::default()
        },
    )
    .expect("load Toy engine");

    let specs = state_specs_from_graph(&pkg.reference_graph());
    let frame_size = recommended_frame_size(&specs).unwrap();
    assert_eq!(frame_size, 4096);
    let fp = layout_fingerprint(&specs, "toy-f32-ref").unwrap();
    let ns = KeyNamespace::new("tenant-gpu-gate", fp).unwrap();

    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns.clone()).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);
    let prompt_tokens: Vec<u32> = (1..=32).collect();

    let state_pools = engine.state_pools_arc();
    let mut session = CacheSession::open(
        std::sync::Arc::clone(&state_pools),
        CacheSessionConfig::new(8),
    )
    .expect("open vericache h2d session");
    let s0 = session
        .register_compute_stream(engine.compute_stream_ref())
        .expect("register compute stream");

    // 1. Run 32-token prompt (= 4 full KV pages + 1 PerSeq slot) and capture continuous
    //    reference next-token logits before GPU -> Host DRAM cascade demotion.
    let (mut lease_orig, plan_orig) = pool.lease(session.cache_mut(), 40).unwrap();
    engine.apply_copy_plan_async(&plan_orig).unwrap();
    oracle.apply_state_copies(
        &plan_orig.page_copies,
        plan_orig.slot_copy,
        &plan_orig.zero_slots,
    );
    let b_prompt = make_batch(
        &cfg,
        prompt_tokens.clone(),
        (0..32).collect(),
        vec![0; 32],
        vec![32],
        vec![32],
        &[lease_orig.page_table()],
        vec![lease_orig.slot_id().unwrap()],
    );
    let out_prompt = run_engine_step(&pkg, &mut engine, &b_prompt);
    let ref_prompt = oracle.forward_step(&b_prompt);
    assert!(max_abs_diff(&bytes_to_f32(&out_prompt), &ref_prompt) < 1e-5);
    lease_orig.advance_filled_tokens(&prompt_tokens).unwrap();

    // Capture reference next-token logits at position 32.
    let b_next_orig = make_batch(
        &cfg,
        vec![27],
        vec![32],
        vec![0],
        vec![33],
        vec![1],
        &[lease_orig.page_table()],
        vec![lease_orig.slot_id().unwrap()],
    );
    let expected_next_logits_bytes = run_engine_step(&pkg, &mut engine, &b_next_orig);
    let ref_next = oracle.forward_step(&b_next_orig);
    assert!(max_abs_diff(&bytes_to_f32(&expected_next_logits_bytes), &ref_next) < 1e-5);
    drop(lease_orig);
    let _ = pool.poll(session.cache_mut()).unwrap();

    // 2. Run clean 32-token prompt, freeze all 4 full KV pages + PerSeq slot natively on
    //    GPU VMM via multi-arena VeriCache (`PAGED_ARENA` + `PER_SEQ_ARENA`)!
    let (mut lease_src, plan_src) = pool.lease(session.cache_mut(), 40).unwrap();
    engine.apply_copy_plan_async(&plan_src).unwrap();
    let b_prompt2 = make_batch(
        &cfg,
        prompt_tokens.clone(),
        (0..32).collect(),
        vec![0; 32],
        vec![32],
        vec![32],
        &[lease_src.page_table()],
        vec![lease_src.slot_id().unwrap()],
    );
    let _ = run_engine_step(&pkg, &mut engine, &b_prompt2);
    lease_src.advance_filled_tokens(&prompt_tokens).unwrap();

    let src_pages: Vec<u32> = lease_src.page_table()[..4].to_vec();
    let src_slot = lease_src.slot_id().unwrap();
    let (orig_page_shas, orig_slot_sha) = {
        let kv_pool = StatePoolDebug::new(state_pools.state(KV_STATE_NAME).unwrap());
        let rec_pool = StatePoolDebug::new(state_pools.state(REC_STATE_NAME).unwrap());
        let orig_page_shas: Vec<String> = src_pages
            .iter()
            .map(|&pid| sha256_hex(&kv_pool.read_span(StateSpan::PagedFrame(pid)).unwrap()))
            .collect();
        let orig_slot_sha = sha256_hex(
            &rec_pool
                .read_span(StateSpan::PerSeqPlane {
                    plane: REC_STATE_NAME,
                    slot: src_slot,
                })
                .unwrap(),
        );
        (orig_page_shas, orig_slot_sha)
    };

    // Retire lease zero-copy -> freezes all 4 KV pages AND PerSeq slot in place on GPU VMM!
    let ckpt = pool
        .retire(session.cache_mut(), lease_src, 32, Some(s0))
        .expect("retire 32-token Toy prompt");
    engine.synchronize_compute().unwrap();
    for _ in 0..10_000 {
        let _ = pool.poll(session.cache_mut()).unwrap();
        if ckpt.is_published() {
            break;
        }
        std::thread::yield_now();
    }
    assert!(ckpt.is_published());

    // Drop checkpoint, cascade-evict GPU HBM pages & PerSeq slot into Host DRAM, and wipe ALL GPU VMM memory!
    drop(ckpt);
    let _ = pool.poll(session.cache_mut()).unwrap();
    let all_pages: Vec<u32> = (0..16).collect();
    let evicted = veriengine_testing::gpu::evict_all_cold_pages_and_wipe_vmm(
        &mut session,
        &all_pages,
        &[src_slot],
    )
    .expect("evict cold pages and wipe VMM");
    assert!(
        evicted >= 5,
        "expected all 4 GPU KV pages + 1 PerSeq slot demoted to Host DRAM, got {evicted}"
    );

    // 3. Rehydrate all 4 KV pages + PerSeq slot natively via Pool::hydrate_from_cache (Host DRAM -> GPU VMM),
    //    verify exact per-page & per-slot SHA-256 parity and byte-for-byte logits!
    let hyd = pool
        .hydrate_from_cache(session.cache_mut(), None, &prompt_tokens, 32, 40, Some(s0))
        .expect("hydrate 4 KV pages + PerSeq slot from Host DRAM");
    assert_eq!(hyd.hydrated_tokens, 32);
    assert_eq!(hyd.cache_hit_pages, 4);
    assert_eq!(hyd.hit_tiers, vec![Some(TierKind::Dram); 4]);
    assert_eq!(hyd.per_seq_hit_tier, Some(TierKind::Dram));
    session
        .apply_copy_plan_async(&hyd.copy_plan, engine.compute_stream_ref())
        .unwrap();
    engine.synchronize_compute().unwrap();

    let lease_hydrated = hyd.lease;
    let dst_pages = &lease_hydrated.page_table()[..4];
    let dst_slot = lease_hydrated.slot_id().expect("PerSeq destination slot");

    {
        let kv_pool = StatePoolDebug::new(state_pools.state(KV_STATE_NAME).unwrap());
        let rec_pool = StatePoolDebug::new(state_pools.state(REC_STATE_NAME).unwrap());
        let hydrated_page_shas: Vec<String> = dst_pages
            .iter()
            .map(|&pid| sha256_hex(&kv_pool.read_span(StateSpan::PagedFrame(pid)).unwrap()))
            .collect();
        let hydrated_slot_sha = sha256_hex(
            &rec_pool
                .read_span(StateSpan::PerSeqPlane {
                    plane: REC_STATE_NAME,
                    slot: dst_slot,
                })
                .unwrap(),
        );
        assert_eq!(
            hydrated_page_shas, orig_page_shas,
            "every hydrated KV page SHA-256 must match original GPU page exactly"
        );
        assert_eq!(
            hydrated_slot_sha, orig_slot_sha,
            "hydrated PerSeq slot SHA-256 must match original GPU slot exactly"
        );
    }

    let b_next_hyd = make_batch(
        &cfg,
        vec![27],
        vec![32],
        vec![0],
        vec![33],
        vec![1],
        &[lease_hydrated.page_table()],
        vec![dst_slot],
    );
    let hydrated_next_logits_bytes = run_engine_step(&pkg, &mut engine, &b_next_hyd);
    assert_eq!(
        hydrated_next_logits_bytes, expected_next_logits_bytes,
        "post-hydration next-token logits must match continuous GPU run byte-for-byte"
    );

    drop(lease_hydrated);
    let _ = pool.poll(session.cache_mut()).unwrap();
    session
        .shutdown()
        .expect("VeriCache external-VMM cascade roundtrip session must succeed");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_verify_record_test_and_64b_span_diff_pinpoints_tampered_call() {
    use veriengine::Diagnostic;
    use veriengine::app::ModelRuntimeBundle;
    use veriengine::model::{ChatMessage, ModelTokenizer, SamplingParams};
    use veriengine_testing::gpu::{
        GpuLogitsRunner, GpuModelRunner, GpuSpanDiffRunner, VeriCacheRunConfig,
        dump_prompt_call_tensors,
    };
    use veriengine_testing::verify::{
        BatchInvariantConfig, CorpusTier, LogitsEvalConfig, RecordConfig, RecordSampling,
        SpanDiffConfig, Verdict, evaluate_batch_invariant, evaluate_logits, load_builtin_corpus,
        read_logits_baseline, record_baseline, run_span_diff, write_logits_baseline,
    };

    struct ToyTestTokenizer {
        vocab_size: usize,
    }

    impl ModelTokenizer for ToyTestTokenizer {
        fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic> {
            let mut raw = Vec::new();
            for m in messages {
                raw.extend_from_slice(m.content.as_bytes());
            }
            let modulo = self.vocab_size - 1;
            Ok(raw
                .iter()
                .take(12)
                .map(|&b| ((b as usize % modulo) + 1) as u32)
                .collect())
        }

        fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic> {
            let modulo = self.vocab_size - 1;
            Ok(text
                .bytes()
                .take(12)
                .map(|b| ((b as usize % modulo) + 1) as u32)
                .collect())
        }

        fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic> {
            Ok(format!("{tokens:?}"))
        }
    }

    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("verify_span_diff");
    let (init_art, cubin_art, alt_art, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();

    let bundle_kernels = ToyKernelBundle {
        init: init_art,
        step: cubin_art,
    };
    let pkg = ToyModelPackage::try_new(cfg.clone(), bundle_kernels.clone()).unwrap();
    let base_graph = build_toy_step_graph(&cfg, &bundle_kernels).unwrap();
    let verified_base = verify(base_graph.clone()).unwrap();

    let tokenizer = ToyTestTokenizer {
        vocab_size: cfg.vocab_size as usize,
    };
    let runtime_bundle = ModelRuntimeBundle::new(Box::new(pkg), st_path, cfg.vocab_size as usize)
        .with_eos_token_ids(vec![0])
        .with_artifact_roots(vec![dir.clone()])
        .with_layout_tag("toy-f32-ref")
        .with_batch_limits(cfg.max_batch_tokens as usize, cfg.max_batch_seqs as usize)
        .with_state_capacity(32, 8)
        .with_state_dtypes(BTreeMap::from([
            (KV_STATE_NAME.to_owned(), DType::F32),
            (REC_STATE_NAME.to_owned(), DType::F32),
        ]))
        .with_device(0);

    // 1. Record frozen `.logits` baseline over built-in smoke corpus (16 conversations).
    let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
    let prompts: Vec<Vec<u32>> = corpus
        .entries
        .iter()
        .map(|e| tokenizer.encode_conversation(&e.messages).unwrap())
        .collect();
    let mut ref_side = GpuModelRunner::load(&runtime_bundle, Some(verified_base.clone()), false)
        .expect("load Toy GpuModelRunner");
    let rec = record_baseline(
        &mut GpuLogitsRunner::new(&mut ref_side),
        &corpus,
        &prompts,
        &RecordConfig {
            top_k: 20,
            sampling: RecordSampling {
                temperature: 0.0,
                seed: 42,
                record_batch_size: 4,
                noise_batch_size: 1,
            },
            max_output_tokens_override: Some(6),
        },
    )
    .expect("record smoke baseline on Toy");
    let logits_path = dir.join("toy_smoke.logits");
    let logits_sha = write_logits_baseline(&logits_path, &rec.baseline).unwrap();
    let (loaded_baseline, _) = read_logits_baseline(&logits_path, Some(&logits_sha)).unwrap();

    // 2. Equivalent alternate residual kernel -> logits check PASS!
    let alt_cand = build_alt_residual_candidate(&cfg, &alt_art);
    let verified_alt = apply_patch(&base_graph, &alt_cand.op, &alt_cand.patch).unwrap();
    let mut alt_side = GpuModelRunner::load(&runtime_bundle, Some(verified_alt), false).unwrap();
    let mut alt_logits = GpuLogitsRunner::new(&mut alt_side);
    let alt_eval = evaluate_logits(
        &mut alt_logits,
        &loaded_baseline,
        &LogitsEvalConfig::default(),
    )
    .unwrap();
    assert_eq!(
        alt_eval.verdict,
        Verdict::Pass,
        "equivalent alternate kernel must pass logits check"
    );
    assert_eq!(
        alt_eval.mean_kl, 0.0,
        "bit-identical alternate residual kernel must report exact 0.0 KL"
    );
    let alt_eval_bs1 = evaluate_logits(
        &mut alt_logits,
        &loaded_baseline,
        &LogitsEvalConfig {
            batch_size: 1,
            kl_budget: None,
        },
    )
    .unwrap();
    assert_eq!(
        alt_eval_bs1.verdict,
        Verdict::Pass,
        "cross-batch bs=1 replay must PASS under self-calibrated bs=4 vs bs=1 noise threshold: {alt_eval_bs1:?}"
    );

    // 3. Tamper 1 scalar constant (`inv_sqrt_d`) inside `paged_attn` launch 1 (`toy_paged_attn`, call index 2)!
    let mut tampered_graph = base_graph.clone();
    assert!(
        mutate_op_launches(&mut tampered_graph, "paged_attn", |launches| {
            if let LaunchAction::Kernel { ref mut args, .. } = launches[1].action {
                *args.last_mut().unwrap() = KernelArg::const_f32(3.5);
            }
        }),
        "paged_attn op must exist in toy graph"
    );
    let verified_tampered = verify(tampered_graph).unwrap();

    let mut bad_side =
        GpuModelRunner::load(&runtime_bundle, Some(verified_tampered.clone()), false).unwrap();
    let bad_eval = evaluate_logits(
        &mut GpuLogitsRunner::new(&mut bad_side),
        &loaded_baseline,
        &LogitsEvalConfig::default(),
    )
    .unwrap();
    assert_eq!(
        bad_eval.verdict,
        Verdict::Fail,
        "tampered paged_attn scale must fail logits check"
    );

    // 4. 64B write-set Span differential replay swaps A -> B via swap_graph (0 disk reads)
    //    and accurately pinpoints call index 2 (`paged_attn`)!
    let mut diff_side = GpuSpanDiffRunner::new(
        &runtime_bundle,
        verified_base,
        verified_tampered,
        &[1, 5, 9, 13, 17, 21],
        &[],
    )
    .expect("initialize GpuSpanDiffRunner");
    let mut diff_cfg = SpanDiffConfig::new(TOY_STEP_PROGRAM);
    diff_cfg.state_dtypes = runtime_bundle.state_dtypes.clone();
    let diff_out = run_span_diff(&mut diff_side, &diff_cfg).expect("run 64B span diff");

    assert_eq!(diff_side.load_stats().disk_bytes_read_during_swap, 0);
    assert!(diff_side.load_stats().weight_ptrs_preserved);
    assert_eq!(diff_out.report.verdict, Verdict::Fail);
    let div = diff_out
        .report
        .diverging_span
        .as_ref()
        .expect("diverging span must be localized");
    assert_eq!(div.a_call_range, 2..3);
    assert_eq!(div.b_call_range, 2..3);
    assert_eq!(div.b_ops, vec!["paged_attn".to_owned()]);
    assert!(div.isolated_replay_confirmed);

    // 5. Multi-turn `GpuModelRunner::run_multi_turn_with_vericache` with GPU -> Host DRAM cascade
    //    eviction between turns must rehydrate exact 16-token prefix and match `run_single_turn`!
    let turn1_prompt: Vec<u32> = (1..=16).collect();
    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend_from_slice(&[25, 26, 27, 28]);
    let greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 7,
    };
    let baseline_t2 = ref_side
        .run_single_turn(&turn2_prompt, 4, &greedy)
        .expect("single-turn turn2 baseline");
    let vc_report = ref_side
        .run_multi_turn_with_vericache(
            &[turn1_prompt, turn2_prompt],
            4,
            &greedy,
            &VeriCacheRunConfig {
                dram_frames: 16,
                per_seq_dram_frames: None,
                nvme_dir: None,
                nvme_frames: 0,
                per_seq_nvme_frames: None,
                tenant_id: "toy-multi-turn-gate".to_owned(),
                evict_gpu_between_turns: true,
            },
        )
        .expect("multi-turn VeriCache GPU -> DRAM cascade");
    assert_eq!(vc_report.turns.len(), 2);
    assert!(vc_report.turns[0].published_pages >= 2);
    assert_eq!(vc_report.turns[1].hydrated_tokens, 16);
    assert!(vc_report.turns[1].dram_hit_pages >= 2);
    assert_eq!(vc_report.turns[1].output_tokens, baseline_t2.output_tokens);
    assert!(
        max_abs_diff(
            &vc_report.turns[1].first_step_logits,
            &baseline_t2.first_step_logits,
        ) < 1e-5,
        "multi-turn hydrated logits must match single-turn baseline"
    );

    // 6. Multi-turn DRAM + Local NVMe cascade spill parity regression gate:
    //    Turn 1 has 50 tokens (not a multiple of tokens_per_page=8 -> publishes 6 full KV pages
    //    + PerSeq slot aligned at token 48) into dram_frames=3 + nvme_frames=32.
    //    Turn 2 shares the 48-token prefix + 4 new suffix tokens and must hit BOTH DRAM and NVMe
    //    (proving hot-tier-first hydration eliminates sequential-scan LRU thrashing) with exact
    //    output-token and logits parity against cold GPU recomputation!
    let shared_48: Vec<u32> = (0..48u32).map(|i| (i % 60) + 1).collect();
    let mut cascade_t1 = shared_48.clone();
    cascade_t1.extend_from_slice(&[5, 6]); // 50 tokens (non-page-aligned)
    let mut cascade_t2 = shared_48;
    cascade_t2.extend_from_slice(&[11, 12, 13, 14]); // 52 tokens (+ 4 output = 56 <= 64)
    let cold_cascade_t2 = ref_side
        .run_single_turn(&cascade_t2, 4, &greedy)
        .expect("single-turn cascade baseline");
    let nvme_dir = dir.join("vericache_nvme");
    let cascade_report = ref_side
        .run_multi_turn_with_vericache(
            &[cascade_t1, cascade_t2],
            4,
            &greedy,
            &VeriCacheRunConfig {
                dram_frames: 3,
                per_seq_dram_frames: None,
                nvme_dir: Some(nvme_dir),
                nvme_frames: 32,
                per_seq_nvme_frames: None,
                tenant_id: "toy-dram-nvme-cascade".to_owned(),
                evict_gpu_between_turns: true,
            },
        )
        .expect("multi-turn VeriCache GPU -> DRAM -> NVMe cascade");
    assert_eq!(cascade_report.nvme_frames, 32);
    assert_eq!(cascade_report.turns[1].hydrated_tokens, 48);
    assert!(
        cascade_report.turns[1].dram_hit_pages > 0,
        "hot-tier-first hydration must hit resident DRAM frames without LRU thrashing (got dram_hits={}, nvme_hits={})",
        cascade_report.turns[1].dram_hit_pages,
        cascade_report.turns[1].nvme_hit_pages,
    );
    assert!(
        cascade_report.turns[1].nvme_hit_pages > 0,
        "cascade spill under dram_frames=3 must also exercise NVMe hydration (got dram_hits={}, nvme_hits={})",
        cascade_report.turns[1].dram_hit_pages,
        cascade_report.turns[1].nvme_hit_pages,
    );
    assert_eq!(
        cascade_report.turns[1].output_tokens, cold_cascade_t2.output_tokens,
        "DRAM+NVMe hydrated output tokens must match cold GPU recomputation exactly"
    );
    assert!(
        max_abs_diff(
            &cascade_report.turns[1].first_step_logits,
            &cold_cascade_t2.first_step_logits,
        ) < 1e-5,
        "DRAM+NVMe hydrated logits must match cold GPU recomputation"
    );

    // 7. Generated-page PerSeq publish + multi-turn assistant continuation hydration:
    //    Turn 1 has 10 prompt tokens + 8 generated tokens (crossing the 16-token full page
    //    boundary during autoregressive decode). Turn 2 feeds [turn1_prompt + turn1_output + suffix]
    //    and must hydrate all 16 tokens (both KV pages 0..2 AND PerSeq at length 16) with exact
    //    logits parity against cold single-turn execution.
    let gen_t1_prompt: Vec<u32> = (1..=10).collect();
    let cold_gen_t1 = ref_side
        .run_single_turn(&gen_t1_prompt, 8, &greedy)
        .expect("single-turn turn1 generation");
    assert_eq!(cold_gen_t1.output_tokens.len(), 8);
    let mut gen_t2_prompt = gen_t1_prompt.clone();
    gen_t2_prompt.extend_from_slice(&cold_gen_t1.output_tokens);
    gen_t2_prompt.extend_from_slice(&[42, 43]);
    let cold_gen_t2 = ref_side
        .run_single_turn(&gen_t2_prompt, 4, &greedy)
        .expect("single-turn turn2 continuation baseline");
    let gen_vc_report = ref_side
        .run_multi_turn_with_vericache(
            &[gen_t1_prompt, gen_t2_prompt],
            8,
            &greedy,
            &VeriCacheRunConfig {
                dram_frames: 16,
                per_seq_dram_frames: None,
                nvme_dir: None,
                nvme_frames: 0,
                per_seq_nvme_frames: None,
                tenant_id: "toy-generated-perseq-gate".to_owned(),
                evict_gpu_between_turns: true,
            },
        )
        .expect("multi-turn generated PerSeq hydration");
    assert_eq!(
        gen_vc_report.turns[0].output_tokens,
        cold_gen_t1.output_tokens
    );
    assert_eq!(
        gen_vc_report.turns[1].hydrated_tokens, 16,
        "turn 2 must hydrate across full page formed during turn 1 generation"
    );
    assert!(
        max_abs_diff(
            &gen_vc_report.turns[1].first_step_logits,
            &cold_gen_t2.first_step_logits,
        ) < 1e-5,
        "turn 2 continuation logits after generated-page hydration must match cold run"
    );

    // 8. Exercise prompt + single-token step `evaluate_batch_invariant` on Toy F32 across
    //    variable-length prompts (mixed & reversed batches vs bs=1, packed within max_batch_tokens=32).
    //    Note: Toy uses cuBLASLt SGEMM whose M=1 vs M=4 heuristics may differ by ~1 ULP (5.96e-8),
    //    so verify tight numerical agreement while confirming the gate executes both paths end-to-end.
    let bi_prompts: Vec<Vec<u32>> = [2usize, 3, 4, 5, 6, 8, 10, 14]
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            (0..n as u32)
                .map(|k| ((i as u32 * 7 + k) % 60) + 1)
                .collect()
        })
        .collect();
    let bi_prompt_refs: Vec<&[u32]> = bi_prompts.iter().map(Vec::as_slice).collect();
    let bi_report = evaluate_batch_invariant(
        &mut GpuLogitsRunner::new(&mut ref_side),
        &bi_prompt_refs,
        &BatchInvariantConfig {
            max_prompts: 8,
            mixed_batch_size: 4,
        },
    )
    .expect("run batch_invariant gate on Toy");
    assert_eq!(bi_report.prompts_checked, 8);
    assert_eq!(bi_report.mixed_batch_size, 4);
    assert!(
        bi_report.max_abs_diff_mixed < 1e-5
            && bi_report.max_abs_diff_reversed < 1e-5
            && bi_report.step_max_abs_diff_mixed < 1e-5
            && bi_report.step_max_abs_diff_reversed < 1e-5,
        "Toy F32 mixed/reversed batch diff exceeded 1e-5 tolerance: {bi_report:?}"
    );
    let expected_bi_verdict = if bi_report.mismatch_elements_mixed == 0
        && bi_report.mismatch_elements_reversed == 0
        && bi_report.step_mismatch_elements_mixed == 0
        && bi_report.step_mismatch_elements_reversed == 0
    {
        Verdict::Pass
    } else {
        Verdict::Fail
    };
    assert_eq!(bi_report.verdict, expected_bi_verdict);

    // 9. Exercise extracted `veriengine_cli::dump_prompt_call_tensors` free function on GPU.
    let dump_prompt: Vec<u32> = vec![3, 7, 11, 15, 19];
    let dump_baseline = ref_side
        .run_single_turn(&dump_prompt, 1, &greedy)
        .expect("single-turn baseline for dump_prompt_call_tensors");
    let dump_dir = dir.join("call_tensor_dumps");
    let (dump_logits, dumps) =
        dump_prompt_call_tensors(&mut ref_side, &dump_prompt, &dump_dir, &[0, 2])
            .expect("dump_prompt_call_tensors must succeed on GPU");
    assert!(
        !dumps.is_empty(),
        "dump_prompt_call_tensors must emit at least one call tensor dump"
    );
    assert!(
        dump_dir.join("manifest.json").is_file(),
        "dump_prompt_call_tensors must write manifest.json"
    );
    for entry in &dumps {
        assert!(
            dump_dir.join(&entry.file_name).is_file(),
            "dumped tensor file {} must exist",
            entry.file_name
        );
    }
    assert!(
        max_abs_diff(&dump_logits, &dump_baseline.first_step_logits) < 1e-5,
        "dump_prompt_call_tensors logits must match run_single_turn"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_gpu_scheduler_vericache_per_seq_checkpoint_pressure_and_step_trace_sink() {
    use std::sync::{Arc, Mutex};

    use veriengine::app::ModelRuntimeBundle;
    use veriengine::model::{History, SamplingParams};
    use veriengine::policy::{
        AbortFlag, BackendInfo, BackendPoolStats, BaselineParams, BaselineScheduler,
        ExecutionBackend, FatalEngineError, FinishReason, PoolError, PrefixProbe, QueuedRequest,
        RequestId, SchedulerFactory, StepExecOutput, StepItem, TenantId, TerminalState,
    };
    use veriengine_testing::bench::{StepTraceSink, StepTraceWriter, read_step_trace};
    use veriengine_testing::gpu::{GpuModelRunner, GpuSchedulerConfig, spawn_gpu_scheduler_with};

    struct ProbeSpyBackend<B> {
        inner: B,
        probes: Arc<Mutex<Vec<PrefixProbe>>>,
    }

    impl<B: ExecutionBackend> ExecutionBackend for ProbeSpyBackend<B> {
        type Lease = B::Lease;
        type Checkpoint = B::Checkpoint;

        fn info(&self) -> &BackendInfo {
            self.inner.info()
        }

        fn pool_stats(&self, active_leases: &[&Self::Lease]) -> BackendPoolStats {
            self.inner.pool_stats(active_leases)
        }

        fn probe_prefix(
            &self,
            prompt_tokens: &[u32],
            media_spans: &[veriengine::model::MediaSpan],
            max_tokens: usize,
        ) -> PrefixProbe {
            let probe = self
                .inner
                .probe_prefix(prompt_tokens, media_spans, max_tokens);
            if let Ok(mut log) = self.probes.lock() {
                log.push(probe.clone());
            }
            probe
        }

        fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
            self.inner.poll_cache()
        }

        fn evict_cold(
            &mut self,
            target_pages: usize,
            target_slots: usize,
        ) -> Result<usize, FatalEngineError> {
            self.inner.evict_cold(target_pages, target_slots)
        }

        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
            self.inner.lease_cold(capacity_tokens)
        }

        fn hydrate_prefix(
            &mut self,
            prompt_tokens: &[u32],
            media_spans: &[veriengine::model::MediaSpan],
            max_hydrate_tokens: usize,
            capacity_tokens: usize,
        ) -> Result<(Self::Lease, usize), PoolError> {
            self.inner.hydrate_prefix(
                prompt_tokens,
                media_spans,
                max_hydrate_tokens,
                capacity_tokens,
            )
        }

        fn grow_lease(
            &mut self,
            lease: &mut Self::Lease,
            new_capacity_tokens: usize,
        ) -> Result<(), PoolError> {
            self.inner.grow_lease(lease, new_capacity_tokens)
        }

        fn fork_lease(
            &mut self,
            src: &mut Self::Lease,
            prefix_tokens: usize,
            new_capacity_tokens: usize,
        ) -> Result<Self::Lease, PoolError> {
            self.inner
                .fork_lease(src, prefix_tokens, new_capacity_tokens)
        }

        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError> {
            self.inner.seal_full_pages(lease)
        }

        fn checkpoint_lease(
            &mut self,
            lease: &mut Self::Lease,
            token_len: usize,
        ) -> Result<Self::Checkpoint, PoolError> {
            self.inner.checkpoint_lease(lease, token_len)
        }

        fn release_lease(
            &mut self,
            lease: Self::Lease,
            seal_before_release: bool,
        ) -> Result<(), FatalEngineError> {
            self.inner.release_lease(lease, seal_before_release)
        }

        fn execute_step(
            &mut self,
            items: &[StepItem<'_, Self::Lease>],
        ) -> Result<StepExecOutput, FatalEngineError> {
            self.inner.execute_step(items)
        }

        fn poll_params_toml(&mut self) -> Option<String> {
            self.inner.poll_params_toml()
        }
    }

    struct ProbeSpyFactory {
        params: BaselineParams,
        probes: Arc<Mutex<Vec<PrefixProbe>>>,
    }

    impl SchedulerFactory for ProbeSpyFactory {
        type Scheduler<B: ExecutionBackend> = BaselineScheduler<ProbeSpyBackend<B>>;

        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
            BaselineScheduler::new(
                ProbeSpyBackend {
                    inner: backend,
                    probes: self.probes,
                },
                self.params,
            )
        }
    }

    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("gpu_scheduler_trace");
    let (init_art, cubin_art, _, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();

    let bundle_kernels = ToyKernelBundle {
        init: init_art,
        step: cubin_art,
    };
    let make_bundle = |per_seq_slots: u32| -> ModelRuntimeBundle {
        let pkg = ToyModelPackage::try_new(cfg.clone(), bundle_kernels.clone()).unwrap();
        ModelRuntimeBundle::new(Box::new(pkg), st_path.clone(), cfg.vocab_size as usize)
            .with_eos_token_ids(vec![0])
            .with_artifact_roots(vec![dir.clone()])
            .with_layout_tag("toy-f32-scheduler")
            .with_batch_limits(cfg.max_batch_tokens as usize, cfg.max_batch_seqs as usize)
            .with_state_capacity(32, per_seq_slots)
            .with_state_dtypes(BTreeMap::from([
                (KV_STATE_NAME.to_owned(), DType::F32),
                (REC_STATE_NAME.to_owned(), DType::F32),
            ]))
            .with_device(0)
    };

    // Offline single-turn greedy baselines for two distinct prompts and a multi-turn continuation.
    let prompt_a: Vec<u32> = (1..=16).collect();
    let mut prompt_a_turn2 = prompt_a.clone();
    prompt_a_turn2.extend_from_slice(&[25, 26, 27, 28]);
    let prompt_b: Vec<u32> = (20..=37).collect();
    let prompt_c: Vec<u32> = (30..=47).collect();
    let prompt_d: Vec<u32> = (40..=57).collect();
    let max_out = 4usize;

    let (expected_a, expected_a_t2, expected_b) = {
        let ref_bundle = make_bundle(8);
        let mut runner =
            GpuModelRunner::load(&ref_bundle, None, false).expect("load baseline runner");
        let greedy = SamplingParams::greedy();
        let out_a = runner
            .run_single_turn(&prompt_a, max_out, &greedy)
            .expect("baseline prompt_a")
            .output_tokens;
        let out_a_t2 = runner
            .run_single_turn(&prompt_a_turn2, max_out, &greedy)
            .expect("baseline prompt_a_turn2")
            .output_tokens;
        let out_b = runner
            .run_single_turn(&prompt_b, max_out, &greedy)
            .expect("baseline prompt_b")
            .output_tokens;
        (out_a, out_a_t2, out_b)
    };

    // Spawn GPU scheduler via `spawn_gpu_scheduler_with` with tight `per_seq_slots = 4`
    // (3 usable slots after NULL_SLOT_ID=0), VeriCache DRAM enabled, ProbeSpyFactory observing
    // live `GpuBackend::probe_prefix` hits, and StepTraceWriter injected via Box<dyn StepTraceSink>.
    let trace_dir = dir.join("step_trace");
    let trace_sink: Box<dyn StepTraceSink> =
        Box::new(StepTraceWriter::create_in_dir(&trace_dir).expect("create StepTraceWriter"));
    let sched_bundle = make_bundle(4);
    let observed_probes = Arc::new(Mutex::new(Vec::new()));
    let spy_factory = ProbeSpyFactory {
        params: BaselineParams {
            max_batch_tokens: sched_bundle.max_batch_tokens.max(1),
            max_batch_seqs: sched_bundle.max_batch_seqs.max(1),
            max_prompt_chunk_tokens: sched_bundle.max_batch_tokens.max(1),
            min_prefix_cache_tokens: 1,
            ..BaselineParams::default()
        },
        probes: Arc::clone(&observed_probes),
    };
    let handle = spawn_gpu_scheduler_with(
        sched_bundle,
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 16,
            vericache_tenant_id: "toy-sched-tenant".to_owned(),
            ..GpuSchedulerConfig::default()
        },
        spy_factory,
        Some(trace_sink),
        None,
    )
    .expect("spawn_gpu_scheduler_with must succeed on Toy");
    assert!(
        handle.capabilities().requires_turn_boundaries,
        "Toy declares PerSeq state so GpuScheduler must advertise requires_turn_boundaries=true"
    );

    let run_requests = |reqs: Vec<QueuedRequest>| -> BTreeMap<RequestId, Vec<u32>> {
        let mut remaining: BTreeMap<RequestId, Vec<u32>> =
            reqs.iter().map(|r| (r.id, Vec::new())).collect();
        let mut completed: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
        for req in reqs {
            handle.submit(req).expect("submit request");
        }
        while !remaining.is_empty() {
            let step = handle
                .recv_step()
                .expect("scheduler must stay alive while requests are pending");
            for upd in step.updates {
                if let Some(buf) = remaining.get_mut(&upd.id) {
                    buf.extend(upd.tokens.iter().map(|t| t.token_id));
                }
                if let Some(term) = upd.terminal {
                    assert!(
                        matches!(
                            term,
                            TerminalState::Finished(FinishReason::Length | FinishReason::Stop)
                        ),
                        "unexpected terminal state for {}: {term:?}",
                        upd.id
                    );
                    if let Some(tokens) = remaining.remove(&upd.id) {
                        completed.insert(upd.id, tokens);
                    }
                }
            }
        }
        completed
    };

    let make_req = |id: u64, prompt: Vec<u32>, history: History| QueuedRequest {
        id: RequestId(id),
        tenant_id: TenantId("toy-sched-tenant".to_owned()),
        prompt_tokens: prompt,
        max_tokens: max_out,
        history,
        sampling: SamplingParams::greedy(),
        want_logprobs: false,
        logit_mask: None,
        abort: AbortFlag::new(),
        media_spans: Vec::new(),
        custom_inputs: Arc::new(BTreeMap::new()),
    };

    // 1. Seed multiple distinct prompts sequentially under tight `per_seq_slots = 4` so
    //    PER_SEQ_ARENA fills with cold snapshots and exercises checkpoint capacity reclamation.
    let r1 = run_requests(vec![make_req(1, prompt_a.clone(), History::Flat)]);
    assert_eq!(r1[&RequestId(1)], expected_a);

    let _ = run_requests(vec![make_req(2, prompt_c, History::Flat)]);
    let _ = run_requests(vec![make_req(3, prompt_d, History::Flat)]);

    // 2. Concurrent batch of turn-2 continuation (reusing prompt_a's 16-token History::Boundary
    //    KV + PerSeq prefix from VeriCache DRAM) alongside distinct prompt_b!
    let conc = run_requests(vec![
        make_req(
            4,
            prompt_a_turn2,
            History::Boundary {
                turn_end_tokens: vec![prompt_a.len()],
            },
        ),
        make_req(5, prompt_b, History::Flat),
    ]);
    assert_eq!(
        conc[&RequestId(4)],
        expected_a_t2,
        "multi-turn History::Boundary continuation in GpuScheduler must match single-turn baseline"
    );
    assert_eq!(
        conc[&RequestId(5)],
        expected_b,
        "concurrent distinct prompt in GpuScheduler must have zero crosstalk"
    );

    // 3. Shutdown scheduler cleanly, verify live `GpuBackend::probe_prefix` hit the 16-token
    //    (2-page) cached prefix on Turn 2, and verify step_trace.jsonl was finalized.
    handle.shutdown();
    let max_probe_hit_tokens = observed_probes
        .lock()
        .unwrap()
        .iter()
        .map(|p| p.hit_tokens)
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_probe_hit_tokens, 16,
        "live GpuBackend::probe_prefix must detect the 16-token cached prefix on Turn 2"
    );
    let trace_path = trace_dir.join("step_trace.jsonl");
    let rows = read_step_trace(&trace_path)
        .expect("step_trace.jsonl must be flushed cleanly on GpuScheduler shutdown");
    assert!(
        rows.len() >= 10,
        "expected >= 10 recorded scheduler steps, got {}",
        rows.len()
    );
    for row in &rows {
        assert_eq!(row.q_lens.len(), row.seq_lens.len());
        assert!(!row.q_lens.is_empty());
    }
    assert!(
        rows.iter().any(|r| r.q_lens.len() >= 2),
        "concurrent batch must record at least one multi-sequence step in step_trace.jsonl"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_workspace_reuse_bucketing_policy_hot_reload_workload_bench_and_sandbox() {
    use veriengine::app::ModelRuntimeBundle;
    use veriengine::model::{History, SamplingParams};
    use veriengine::policy::{
        AbortFlag, FinishReason, QueuedRequest, RequestId, TenantId, TerminalState,
    };
    use veriengine::step::verify_swap_graph_compatible;
    use veriengine_testing::bench::{
        BenchConfig, StepTraceSink, StepTraceWriter, WorkloadSynthConfig, format_workload_toml,
        parse_workload_toml, read_step_trace, run_bench_suite, synthesize_workload,
    };
    use veriengine_testing::gpu::{
        GpuBenchSide, GpuModelRunner, GpuSchedulerConfig, SandboxOutcome,
        run_candidate_sandbox_subprocess, spawn_gpu_scheduler,
    };
    use veriengine_testing::opt::{GraphPass, OptRecipe, compile_recipe};

    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
    let target_sm = ctx.sm_tag();
    let l2_size = ctx.l2_cache_size_bytes();
    let dir = work_dir("e2e_bench_sandbox");
    let (init_art, cubin_art, _, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig {
        max_context_tokens: 128,
        max_batch_seqs: 8,
        max_batch_tokens: 64,
        ..ToyModelConfig::default()
    };
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("toy.safetensors");
    weights
        .write_safetensors_file(&cfg, &st_path)
        .expect("write Toy safetensors");

    let make_pkg = || {
        ToyModelPackage::try_new(
            cfg.clone(),
            ToyKernelBundle {
                init: init_art.clone(),
                step: cubin_art.clone(),
            },
        )
        .expect("build ToyModelPackage")
    };
    let make_bundle = || {
        ModelRuntimeBundle::new(
            Box::new(make_pkg()),
            st_path.clone(),
            cfg.vocab_size as usize,
        )
        .with_eos_token_ids(vec![0])
        .with_artifact_roots(vec![dir.clone()])
        .with_layout_tag("toy-f32-bench")
        .with_batch_limits(cfg.max_batch_tokens as usize, cfg.max_batch_seqs as usize)
        .with_state_capacity(64, 12)
        .with_state_dtypes(BTreeMap::from([
            (KV_STATE_NAME.to_owned(), DType::F32),
            (REC_STATE_NAME.to_owned(), DType::F32),
        ]))
        .with_device(0)
    };

    // 1. Workspace lifetime reuse on Toy: verify real arena shrinkage & exact bit-identical logits.
    let ref_pkg = make_pkg();
    let base_graph = verify(ref_pkg.reference_graph()).expect("verify Toy reference graph");
    let store = SafetensorsDir::open(&st_path).expect("open Toy safetensors");
    let mut eng_reused = Engine::load(
        ctx.clone(),
        base_graph.clone(),
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            disable_workspace_reuse: false,
            weight_bindings: ref_pkg.weight_bindings(),
            ..EngineConfig::default()
        },
    )
    .expect("load reused Toy Engine");
    let mut eng_unshared = Engine::load(
        ctx.clone(),
        base_graph.clone(),
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            disable_workspace_reuse: true,
            weight_bindings: ref_pkg.weight_bindings(),
            ..EngineConfig::default()
        },
    )
    .expect("load unshared Toy Engine");
    let (ws_arena, ws_unshared) = eng_reused.workspace_memory_stats();
    eprintln!("Toy workspace reuse: unshared={ws_unshared} B -> arena={ws_arena} B");
    assert!(
        ws_arena < ws_unshared,
        "Toy workspace reuse must shrink device arena ({ws_arena} < {ws_unshared})"
    );
    let test_batch = StepBatch {
        tokens: vec![1, 2, 3, 4],
        positions: vec![0, 1, 2, 3],
        token_seq_indices: vec![0, 0, 0, 0],
        seq_lens: vec![4],
        query_lens: vec![4],
        page_tables: BTreeMap::from([(
            KV_STATE_NAME.to_owned(),
            pack_page_tables(&[&[0]], cfg.max_pages_per_seq() as usize),
        )]),
        slot_ids: BTreeMap::from([(REC_STATE_NAME.to_owned(), vec![1])]),
        seq_media_spans: Vec::new(),
        seq_custom_inputs: Vec::new(),
    };
    let logits_reused = run_engine_step(&ref_pkg, &mut eng_reused, &test_batch);
    let logits_unshared = run_engine_step(&ref_pkg, &mut eng_unshared, &test_batch);
    assert_eq!(
        logits_reused, logits_unshared,
        "workspace lifetime reuse on Toy must be bit-identical"
    );
    drop(eng_reused);
    drop(eng_unshared);

    // 2. Single-token CUDA Graph shape bucketing (`[1, 2, 4]`) + step-boundary `params.toml` hot
    //    reload + extended `StepTrace` (`program`, `step_us`) -> `workload.toml` synthesis.
    let prompts: Vec<Vec<u32>> = vec![(1..=12).collect(), (15..=26).collect(), (30..=41).collect()];
    let max_out = 6usize;
    let baseline_outputs: Vec<Vec<u32>> = {
        let b = make_bundle();
        let mut runner = GpuModelRunner::load(&b, None, false).expect("load baseline runner");
        let greedy = SamplingParams::greedy();
        prompts
            .iter()
            .map(|p| {
                runner
                    .run_single_turn(p, max_out, &greedy)
                    .expect("baseline single turn")
                    .output_tokens
            })
            .collect()
    };

    let bad_params_path = dir.join("bad_startup_params.toml");
    fs::write(&bad_params_path, "max_batch_tokens = 0\n").unwrap();
    let bad_startup = spawn_gpu_scheduler(
        make_bundle(),
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            policy_params_path: Some(bad_params_path),
            ..GpuSchedulerConfig::default()
        },
        None,
    );
    assert!(
        bad_startup.is_err(),
        "malformed initial params.toml must fail fast at spawn_gpu_scheduler startup"
    );

    let params_path = dir.join("params.toml");
    fs::write(
        &params_path,
        r#"
max_batch_tokens = 64
max_batch_seqs = 8
max_prompt_chunk_tokens = 16
max_queue_depth = 64
prioritize_generating = true
min_prefix_cache_tokens = 8
fetch_vs_recompute_ratio = 0.85
max_waiting_steps_before_boost = 16
per_tenant_max_active = 0
evict_batch_pages = 8
"#,
    )
    .expect("write initial params.toml");

    let trace_dir = dir.join("trace_bucketed");
    let trace_sink: Box<dyn StepTraceSink> =
        Box::new(StepTraceWriter::create_in_dir(&trace_dir).expect("StepTraceWriter"));
    let handle = spawn_gpu_scheduler(
        make_bundle(),
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            policy_params_path: Some(params_path.clone()),
            single_token_batch_buckets: vec![1, 2, 4],
            ..GpuSchedulerConfig::default()
        },
        Some(trace_sink),
    )
    .expect("spawn bucketed GpuScheduler");

    // Submit 3 concurrent requests so single-token steps run at `bs = 3` -> padded to bucket `4`!
    let mut remaining: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
    for (idx, p) in prompts.iter().enumerate() {
        let id = RequestId((idx as u64) + 1);
        remaining.insert(id, Vec::new());
        handle
            .submit(QueuedRequest {
                id,
                tenant_id: TenantId("bucket-test".to_owned()),
                prompt_tokens: p.clone(),
                max_tokens: max_out,
                history: History::Flat,
                sampling: SamplingParams::greedy(),
                want_logprobs: false,
                logit_mask: None,
                abort: AbortFlag::new(),
                media_spans: Vec::new(),
                custom_inputs: std::sync::Arc::new(BTreeMap::new()),
            })
            .expect("submit concurrent request");
    }

    // Mid-run hot reload: write a malformed TOML first (must be safely ignored), then a valid update.
    let mut steps_seen = 0usize;
    let mut completed: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
    while !remaining.is_empty() {
        if steps_seen == 1 {
            fs::write(&params_path, "max_batch_tokens = 0\n").unwrap();
        } else if steps_seen == 2 {
            fs::write(
                &params_path,
                r#"
max_batch_tokens = 64
max_batch_seqs = 8
max_prompt_chunk_tokens = 32
max_queue_depth = 64
prioritize_generating = true
min_prefix_cache_tokens = 8
fetch_vs_recompute_ratio = 0.85
max_waiting_steps_before_boost = 16
per_tenant_max_active = 0
evict_batch_pages = 8
"#,
            )
            .unwrap();
        }
        let step = handle.recv_step().expect("scheduler active");
        steps_seen += 1;
        for upd in step.updates {
            if let Some(buf) = remaining.get_mut(&upd.id) {
                buf.extend(upd.tokens.iter().map(|t| t.token_id));
            }
            if let Some(term) = upd.terminal {
                assert!(matches!(
                    term,
                    TerminalState::Finished(FinishReason::Length | FinishReason::Stop)
                ));
                if let Some(toks) = remaining.remove(&upd.id) {
                    completed.insert(upd.id, toks);
                }
            }
        }
    }
    handle.shutdown();

    for (idx, expected) in baseline_outputs.iter().enumerate() {
        let id = RequestId((idx as u64) + 1);
        assert_eq!(
            &completed[&id], expected,
            "bucketed (bs=3 -> bucket=4) concurrent request {id} must match unpadded greedy baseline"
        );
    }

    // Synthesize `workload.toml` from recorded step_trace.jsonl.
    let trace_path = trace_dir.join("step_trace.jsonl");
    let trace_bytes = fs::read(&trace_path).expect("read step_trace.jsonl");
    let rows = read_step_trace(&trace_path).expect("parse step_trace.jsonl");
    assert!(!rows.is_empty());
    assert!(
        rows.iter().all(|r| r.program == TOY_STEP_PROGRAM),
        "every step trace row must record program={TOY_STEP_PROGRAM}"
    );
    assert!(
        rows.iter().any(|r| r.step_us > 0),
        "live GpuScheduler step trace must record positive step_us"
    );
    let workload = synthesize_workload(
        &rows,
        Some(&trace_bytes),
        &WorkloadSynthConfig {
            max_fidelity_rel_error: 0.25,
            ..WorkloadSynthConfig::default()
        },
    )
    .expect("synthesize workload.toml");
    assert!(workload.workload.fidelity_available);
    let wl_toml = format_workload_toml(&workload).expect("format workload.toml");
    let wl_roundtrip = parse_workload_toml(&wl_toml, "workload.toml").expect("parse workload.toml");
    assert_eq!(wl_roundtrip.buckets.len(), workload.buckets.len());

    // 3. Real `templates/kernel/build.py` -> real `.cubin` + `candidate.json` -> subprocess sandbox
    //    (using `env!("CARGO_BIN_EXE_veriengine")`) -> `veriengine bench` (8x L2 flush + CUPTI + confirm + guard)!
    let templates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("templates parent");
    let cand_blobs_dir = dir.join("cand_blobs");
    let cand_json_path = dir.join("vec4_candidate.json");
    let build_out = Command::new("python3")
        .arg(templates_root.join("kernel/build.py"))
        .args([
            "--arch",
            &target_sm,
            "--src",
            templates_root
                .join("kernel/src/residual_add.cu")
                .to_str()
                .unwrap(),
            "--entry",
            "toy_residual_add_vec4",
            "--target-op",
            "residual_add",
            "--block-x",
            "32",
            "--hidden",
            &cfg.hidden_size.to_string(),
            "--out-dir",
            cand_blobs_dir.to_str().unwrap(),
            "--candidate-out",
            cand_json_path.to_str().unwrap(),
        ])
        .output()
        .expect("run templates/kernel/build.py");
    assert!(
        build_out.status.success(),
        "templates/kernel/build.py failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );

    let veriengine_bin = Path::new(env!("CARGO_BIN_EXE_veriengine"));
    let good_sb = run_candidate_sandbox_subprocess(
        base_graph.graph(),
        &cand_json_path,
        &[dir.clone(), cand_blobs_dir.clone()],
        0,
        20,
        Some(veriengine_bin),
    )
    .expect("run good candidate in sandbox subprocess");
    assert!(
        matches!(good_sb.outcome, SandboxOutcome::Passed { shapes_tested } if shapes_tested >= 1),
        "valid vec4 candidate must pass sandbox subprocess: {:?}",
        good_sb.outcome
    );

    // Also compile an OptRecipe enabling PDL and verify `swap_graph` compatibility!
    let pdl_recipe = OptRecipe {
        name: "toy_pdl".to_owned(),
        description: "Enable PDL on Toy step kernels".to_owned(),
        passes: vec![GraphPass::SetPdl {
            op: None,
            launch_index: None,
            enable: true,
        }],
    };
    let pdl_graph =
        compile_recipe(base_graph.graph(), &pdl_recipe, None).expect("compile PDL recipe");
    verify_swap_graph_compatible(base_graph.graph(), pdl_graph.graph())
        .expect("PDL recipe must stay swap_graph compatible");

    let mut bench_bundle = make_bundle();
    bench_bundle.artifact_roots.push(cand_blobs_dir.clone());
    let mut bench_runner = GpuModelRunner::load(&bench_bundle, Some(pdl_graph.clone()), false)
        .expect("load bench runner");
    let mut side = GpuBenchSide::new(
        &mut bench_runner,
        pdl_graph,
        target_sm.clone(),
        "toy-pdl".to_owned(),
        1,
        3,
    );
    let vec4_cand: OpCandidate =
        serde_json::from_str(&fs::read_to_string(&cand_json_path).unwrap()).unwrap();
    let (bench_rep, _confirmed) = run_bench_suite(
        &mut side,
        &wl_roundtrip,
        &[("vec4_add".to_owned(), vec4_cand)],
        &BenchConfig {
            correctness_max_abs: 1e-4,
            guard_max_regression_ratio: 1.50,
            when_var: Some("tokens".to_owned()),
            ..BenchConfig::default()
        },
    )
    .expect("run_bench_suite on H20 GPU");
    eprintln!(
        "Toy bench: baseline={:.6}s confirmed={:.6}s cupti={} l2_flush={}B kernels={} cand={:?}",
        bench_rep.baseline_gpu_seconds,
        bench_rep.confirmed_gpu_seconds,
        side.cupti_source(),
        side.last_l2_flush_bytes(),
        bench_rep.profile_summary.kernel_count,
        bench_rep.candidates
    );
    assert!(bench_rep.guard.passed, "tail guard must pass");
    assert!(
        side.last_l2_flush_bytes() >= l2_size * 8,
        "bench must flush >= 8x L2 cache"
    );
    assert_ne!(
        side.cupti_source(),
        "none",
        "CUPTI must be active during bench"
    );
    assert!(
        bench_rep.profile_summary.kernel_count > 0,
        "CUPTI profile analysis must collect real Toy kernel records"
    );
    assert!(
        bench_rep.candidates[0].correctness_ok && bench_rep.candidates[0].max_abs_diff < 1e-5,
        "vec4 candidate logits must match baseline within 1e-5: {:?}",
        bench_rep.candidates[0]
    );
    assert_eq!(
        bench_rep.latency_table.entries.len(),
        wl_roundtrip.buckets.len()
    );

    // 4. Adversarial Subprocess Sandbox Tests (trap, infinite-loop timeout, NaN output) —
    //    verify all 3 are cleanly isolated/rejected AND parent CUDA context remains unpoisoned!
    let make_bad_cand = |tag: &str, body: &str| -> PathBuf {
        let cu = dir.join(format!("bad_{tag}.cu"));
        let cubin = dir.join(format!("bad_{tag}.cubin"));
        let src = format!(
            r#"
#include <stdint.h>
extern "C" __global__ void bad_res_{tag}(const float* a, const float* b, float* out, uint32_t count) {{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {{
        {body}
    }}
}}
"#
        );
        fs::write(&cu, src).unwrap();
        let nv = Command::new("nvcc")
            .args(["-cubin", &format!("-arch={target_sm}"), "-o"])
            .arg(&cubin)
            .arg(&cu)
            .output()
            .expect("compile adversarial sandbox kernel");
        assert!(
            nv.status.success(),
            "nvcc bad_{tag} failed: {}",
            String::from_utf8_lossy(&nv.stderr)
        );
        let sha = sha256_hex(&fs::read(&cubin).unwrap());
        let total = DimExpr::Param(ParamIdx(3)) * u64::from(cfg.hidden_size);
        let cand = OpCandidate {
            op: "residual_add".to_owned(),
            patch: OpPatch {
                provenance: PatchProvenance {
                    target_sm: target_sm.clone(),
                    repro_cmd: format!("bad_{tag}"),
                },
                modules: vec![ModuleDecl {
                    name: format!("bad_mod_{tag}"),
                    sha256: sha,
                    source: format!("bad_{tag}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.clone(),
                }],
                locals: Vec::new(),
                launches: vec![LaunchSpec {
                    action: LaunchAction::Kernel {
                        module: ModuleId(0),
                        entry: format!("bad_res_{tag}"),
                        grid: [
                            total.clone().ceil_div(32),
                            DimExpr::Const(1),
                            DimExpr::Const(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: DimExpr::Const(0),
                        cluster: None,
                        pdl: false,
                        args: vec![
                            KernelArg::param(ParamIdx(0)),
                            KernelArg::param(ParamIdx(1)),
                            KernelArg::param(ParamIdx(2)),
                            KernelArg::dim_u32(total),
                        ],
                    },
                    when: None,
                }],
            },
        };
        let p = dir.join(format!("bad_{tag}.json"));
        fs::write(&p, serde_json::to_string_pretty(&cand).unwrap()).unwrap();
        p
    };

    let trap_cand = make_bad_cand(
        "trap",
        "if (idx == 0) { __trap(); } out[idx] = a[idx] + b[idx];",
    );
    let hang_cand = make_bad_cand(
        "hang",
        "unsigned long long t0 = clock64(); while (clock64() - t0 < 500000000000ULL) { out[idx] = (float)(clock64() & 1ULL); }",
    );
    let nan_cand = make_bad_cand("nan", "out[idx] = __int_as_float(0x7fc00000);");

    let sb_trap = run_candidate_sandbox_subprocess(
        base_graph.graph(),
        &trap_cand,
        std::slice::from_ref(&dir),
        0,
        15,
        Some(veriengine_bin),
    )
    .expect("sandbox trap subprocess");
    assert!(
        matches!(
            sb_trap.outcome,
            SandboxOutcome::Rejected { .. } | SandboxOutcome::Crashed { .. }
        ),
        "__trap() kernel must be rejected/contained by sandbox: {:?}",
        sb_trap.outcome
    );

    let sb_hang = run_candidate_sandbox_subprocess(
        base_graph.graph(),
        &hang_cand,
        std::slice::from_ref(&dir),
        0,
        2,
        Some(veriengine_bin),
    )
    .expect("sandbox hang subprocess");
    assert!(
        matches!(sb_hang.outcome, SandboxOutcome::Timeout { .. }),
        "infinite-loop kernel must be killed on timeout by sandbox: {:?}",
        sb_hang.outcome
    );

    let sb_nan = run_candidate_sandbox_subprocess(
        base_graph.graph(),
        &nan_cand,
        std::slice::from_ref(&dir),
        0,
        15,
        Some(veriengine_bin),
    )
    .expect("sandbox nan subprocess");
    assert!(
        matches!(
            &sb_nan.outcome,
            SandboxOutcome::Rejected { category, detail, .. }
                if category == "Verify" && detail.contains("non-finite")
        ),
        "NaN kernel must be rejected by finiteness check: {:?}",
        sb_nan.outcome
    );

    // Crucial: parent CUDA context (`bench_runner`) MUST remain completely healthy and produce
    // exact greedy outputs after all 3 adversarial child processes trapped/hung/NaN'd!
    let post_sandbox_out = bench_runner
        .run_single_turn(&prompts[0], max_out, &SamplingParams::greedy())
        .expect("parent CUDA context must stay healthy after adversarial sandbox runs");
    assert_eq!(
        post_sandbox_out.output_tokens, baseline_outputs[0],
        "parent CUDA context output must match exact baseline after adversarial sandbox failures"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_cli_e2e_stateful_sandbox_grid_truncation_and_bench() {
    use veriengine_testing::opt::baseline_patch_for_op;

    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("cli_e2e_full");
    let (init_art, cubin_art, _, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig {
        max_context_tokens: 128,
        ..ToyModelConfig::default()
    };
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("toy.safetensors");
    weights
        .write_safetensors_file(&cfg, &st_path)
        .expect("write Toy safetensors");

    let pkg = ToyModelPackage::try_new(
        cfg.clone(),
        ToyKernelBundle {
            init: init_art,
            step: cubin_art,
        },
    )
    .expect("ToyModelPackage");
    let base_graph = pkg.reference_graph();
    let base_graph_path = dir.join("base_graph.json");
    fs::write(
        &base_graph_path,
        serde_json::to_string_pretty(&base_graph).unwrap(),
    )
    .unwrap();

    let veriengine_bin = Path::new(env!("CARGO_BIN_EXE_veriengine"));
    let templates_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("templates parent");

    // 1. Stateful op sandboxing via real `veriengine sandbox` CLI binary:
    //    `paged_attn` (Paged KV + SeqLens) and `recurrent_mix` (PerSeq + SlotIds).
    let attn_cand = OpCandidate {
        op: "paged_attn".to_owned(),
        patch: baseline_patch_for_op(&base_graph, "paged_attn").expect("attn patch"),
    };
    let attn_cand_path = dir.join("paged_attn_cand.json");
    fs::write(
        &attn_cand_path,
        serde_json::to_string_pretty(&attn_cand).unwrap(),
    )
    .unwrap();
    let sb_attn = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .args([
            "sandbox",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--candidate",
            attn_cand_path.to_str().unwrap(),
            "--artifact-root",
            dir.to_str().unwrap(),
            "--timeout-secs",
            "20",
        ])
        .output()
        .expect("run veriengine sandbox paged_attn");
    assert!(
        sb_attn.status.success(),
        "stateful paged_attn must pass veriengine sandbox:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sb_attn.stdout),
        String::from_utf8_lossy(&sb_attn.stderr)
    );

    let rec_cand = OpCandidate {
        op: "recurrent_mix".to_owned(),
        patch: baseline_patch_for_op(&base_graph, "recurrent_mix").expect("rec patch"),
    };
    let rec_cand_path = dir.join("recurrent_mix_cand.json");
    fs::write(
        &rec_cand_path,
        serde_json::to_string_pretty(&rec_cand).unwrap(),
    )
    .unwrap();
    let sb_rec = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .args([
            "sandbox",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--candidate",
            rec_cand_path.to_str().unwrap(),
            "--artifact-root",
            dir.to_str().unwrap(),
            "--timeout-secs",
            "20",
        ])
        .output()
        .expect("run veriengine sandbox recurrent_mix");
    assert!(
        sb_rec.status.success(),
        "stateful recurrent_mix must pass veriengine sandbox:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sb_rec.stdout),
        String::from_utf8_lossy(&sb_rec.stderr)
    );

    // Adversarial PerSeq kernel that emits NaN ONLY when `slot != 0` — proves sandbox fills
    // `InputRole::SlotIds` with active slot `1` rather than bypassing the kernel via `slot == 0`!
    let bad_rec_cu = dir.join("bad_rec_active_slot.cu");
    let bad_rec_cubin = dir.join("bad_rec_active_slot.cubin");
    fs::write(
        &bad_rec_cu,
        r#"
#include <stdint.h>
extern "C" __global__ void bad_rec_active(
    const float* ug,
    const uint32_t* seq_idx,
    const uint32_t* slot_ids,
    float* rec_state,
    float* out,
    uint32_t tokens,
    uint32_t seqs,
    uint32_t hidden,
    uint32_t slot_stride_elems,
    float decay
) {
    uint32_t s = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (s >= seqs || d >= hidden) return;
    uint32_t slot = slot_ids[s];
    for (uint32_t t = 0u; t < tokens; ++t) {
        if (seq_idx[t] != s) continue;
        out[t * hidden + d] = (slot != 0u) ? __int_as_float(0x7fc00000) : 0.0f;
    }
    if (slot != 0u) {
        rec_state[slot * slot_stride_elems + d] = decay * ug[0];
    }
}
"#,
    )
    .unwrap();
    let nv_rec = Command::new("nvcc")
        .args(["-cubin", &format!("-arch={target_sm}"), "-o"])
        .arg(&bad_rec_cubin)
        .arg(&bad_rec_cu)
        .output()
        .expect("nvcc bad_rec_active");
    assert!(nv_rec.status.success());
    let mut bad_rec_cand = rec_cand;
    let bad_rec_sha = sha256_hex(&fs::read(&bad_rec_cubin).unwrap());
    bad_rec_cand.patch.modules = vec![ModuleDecl {
        name: "bad_rec_mod".to_owned(),
        sha256: bad_rec_sha,
        source: "bad_rec_active_slot.cubin".to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: target_sm.clone(),
    }];
    if let LaunchAction::Kernel {
        ref mut module,
        ref mut entry,
        ..
    } = bad_rec_cand.patch.launches[0].action
    {
        *module = ModuleId(0);
        *entry = "bad_rec_active".to_owned();
    }
    let bad_rec_path = dir.join("bad_rec_cand.json");
    fs::write(
        &bad_rec_path,
        serde_json::to_string_pretty(&bad_rec_cand).unwrap(),
    )
    .unwrap();
    let sb_bad_rec = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .args([
            "sandbox",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--candidate",
            bad_rec_path.to_str().unwrap(),
            "--artifact-root",
            dir.to_str().unwrap(),
            "--timeout-secs",
            "20",
        ])
        .output()
        .expect("run veriengine sandbox bad_rec");
    assert_eq!(
        sb_bad_rec.status.code(),
        Some(1),
        "sandbox must reject PerSeq NaN on active slot != 0 (stdout: {})",
        String::from_utf8_lossy(&sb_bad_rec.stdout)
    );

    // 2. End-to-end `veriengine bench --json` CLI invocation -> `splice_and_tile.py` -> `veriengine recipe`
    //    AND verify multi-sequence grid-truncation bug (exact on seq 0, broken on seq >= 1) FAILS `veriengine bench`!
    let cand_blobs_dir = dir.join("cand_blobs");
    let vec4_cand_path = dir.join("vec4_add.json");
    let build_out = Command::new("python3")
        .arg(templates_root.join("kernel/build.py"))
        .args([
            "--arch",
            &target_sm,
            "--src",
            templates_root
                .join("kernel/src/residual_add.cu")
                .to_str()
                .unwrap(),
            "--entry",
            "toy_residual_add_vec4",
            "--target-op",
            "residual_add",
            "--block-x",
            "32",
            "--hidden",
            &cfg.hidden_size.to_string(),
            "--out-dir",
            cand_blobs_dir.to_str().unwrap(),
            "--candidate-out",
            vec4_cand_path.to_str().unwrap(),
        ])
        .output()
        .expect("build vec4 candidate");
    assert!(build_out.status.success());

    // Copy vec4 blob into `dir` so `VERIENGINE_TOY_ARTIFACTS` resolves it cleanly.
    let vec4_parsed: OpCandidate =
        serde_json::from_str(&fs::read_to_string(&vec4_cand_path).unwrap()).unwrap();
    let vec4_sha = &vec4_parsed.patch.modules[0].sha256;
    fs::copy(cand_blobs_dir.join(vec4_sha), dir.join(vec4_sha)).unwrap();

    let table_path = dir.join("bench_table.json");
    let out_graph_path = dir.join("confirmed_graph.json");
    let bench_ok = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .env("VERIENGINE_TOY_WEIGHTS", &st_path)
        .args([
            "--json",
            "bench",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--candidate",
            vec4_cand_path.to_str().unwrap(),
            "--warmup",
            "1",
            "--samples",
            "2",
            "--export-table",
            table_path.to_str().unwrap(),
            "--out-graph",
            out_graph_path.to_str().unwrap(),
        ])
        .output()
        .expect("run veriengine bench CLI");
    assert!(
        bench_ok.status.success(),
        "veriengine bench CLI failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&bench_ok.stdout),
        String::from_utf8_lossy(&bench_ok.stderr)
    );
    assert!(table_path.is_file());
    assert!(out_graph_path.is_file());
    let bench_json_path = dir.join("bench_out.json");
    fs::write(&bench_json_path, &bench_ok.stdout).unwrap();

    // Feed real `veriengine bench --json` output into `templates/step-graph/splice_and_tile.py` -> `veriengine recipe`!
    let cand_map_path = dir.join("cand_map.json");
    fs::write(
        &cand_map_path,
        serde_json::json!({ "vec4_add": vec4_cand_path.display().to_string() }).to_string(),
    )
    .unwrap();
    let tiled_recipe_path = dir.join("tiled_recipe.toml");
    let st_out = Command::new("python3")
        .arg(templates_root.join("step-graph/splice_and_tile.py"))
        .args([
            "--bench-json",
            bench_json_path.to_str().unwrap(),
            "--op",
            "residual_add",
            "--candidate-map",
            cand_map_path.to_str().unwrap(),
            "--out",
            tiled_recipe_path.to_str().unwrap(),
        ])
        .output()
        .expect("run splice_and_tile.py");
    assert!(
        st_out.status.success(),
        "splice_and_tile.py failed:\nstderr: {}",
        String::from_utf8_lossy(&st_out.stderr)
    );
    let rec_cli = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .args([
            "verify",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--recipe",
            tiled_recipe_path.to_str().unwrap(),
        ])
        .output()
        .expect("run veriengine verify --recipe on splice_and_tile output");
    assert!(
        rec_cli.status.success(),
        "veriengine verify --recipe on splice_and_tile output failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rec_cli.stdout),
        String::from_utf8_lossy(&rec_cli.stderr)
    );

    // Multi-sequence grid truncation bug: exact on token 0 (`idx < hidden`), zeroes `idx >= hidden`!
    let trunc_cu = dir.join("trunc_res.cu");
    let trunc_cubin = dir.join("trunc_res.cubin");
    fs::write(
        &trunc_cu,
        format!(
            r#"
#include <stdint.h>
extern "C" __global__ void trunc_residual_add(const float* a, const float* b, float* out, uint32_t count) {{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {{
        out[idx] = (idx < {}u) ? (a[idx] + b[idx]) : 0.0f;
    }}
}}
"#,
            cfg.hidden_size
        ),
    )
    .unwrap();
    let nv_trunc = Command::new("nvcc")
        .args(["-cubin", &format!("-arch={target_sm}"), "-o"])
        .arg(&trunc_cubin)
        .arg(&trunc_cu)
        .output()
        .expect("nvcc trunc_res");
    assert!(nv_trunc.status.success());
    let trunc_sha = sha256_hex(&fs::read(&trunc_cubin).unwrap());
    let total = DimExpr::Param(ParamIdx(3)) * u64::from(cfg.hidden_size);
    let trunc_cand = OpCandidate {
        op: "residual_add".to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                target_sm: target_sm.clone(),
                repro_cmd: "trunc_res".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: "trunc_mod".to_owned(),
                sha256: trunc_sha,
                source: "trunc_res.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: target_sm.clone(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                action: LaunchAction::Kernel {
                    module: ModuleId(0),
                    entry: "trunc_residual_add".to_owned(),
                    grid: [
                        total.clone().ceil_div(32),
                        DimExpr::Const(1),
                        DimExpr::Const(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: DimExpr::Const(0),
                    cluster: None,
                    pdl: false,
                    args: vec![
                        KernelArg::param(ParamIdx(0)),
                        KernelArg::param(ParamIdx(1)),
                        KernelArg::param(ParamIdx(2)),
                        KernelArg::dim_u32(total),
                    ],
                },
                when: None,
            }],
        },
    };
    let trunc_cand_path = dir.join("trunc_cand.json");
    fs::write(
        &trunc_cand_path,
        serde_json::to_string_pretty(&trunc_cand).unwrap(),
    )
    .unwrap();
    let bench_trunc = Command::new(veriengine_bin)
        .env("VERIENGINE_TARGET_ARCH", &target_sm)
        .env("VERIENGINE_TOY_ARTIFACTS", &dir)
        .env("VERIENGINE_TOY_WEIGHTS", &st_path)
        .args([
            "bench",
            "--graph",
            base_graph_path.to_str().unwrap(),
            "--candidate",
            trunc_cand_path.to_str().unwrap(),
            "--skip-sandbox",
            "--warmup",
            "1",
            "--samples",
            "1",
        ])
        .output()
        .expect("run veriengine bench trunc_cand");
    assert_eq!(
        bench_trunc.status.code(),
        Some(1),
        "veriengine bench MUST fail (exit 1) when seq >= 1 logits are corrupted:\nstdout: {}",
        String::from_utf8_lossy(&bench_trunc.stdout)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_gpu_backend_grow_fork_evict_nvme_and_request_trace() {
    use std::sync::{Arc, Mutex};

    use veriengine::app::ModelRuntimeBundle;
    use veriengine::model::{Capabilities, History, SamplingParams};
    use veriengine::policy::{
        AbortFlag, BackendInfo, BackendPoolStats, BaselineParams, BaselineScheduler,
        ExecutionBackend, FatalEngineError, FinishReason, PageTier, PoolError, PrefixProbe,
        QueuedRequest, RequestId, RequestLedger, Scheduler, SchedulerFactory, SchedulerMetrics,
        StateLease, StepExecOutput, StepItem, TenantId, TerminalState,
    };
    use veriengine_testing::gpu::{GpuModelRunner, GpuSchedulerConfig, spawn_gpu_scheduler_with};
    use veriengine_testing::sim::{
        AnonymizedRequestTraceWriter, RequestTraceSink, parse_request_trace_jsonl,
    };

    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("gpu_backend_primitives");
    let (init_art, cubin_art, _, _) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let weights = ToyWeights::deterministic(&cfg);
    let st_path = dir.join("model.safetensors");
    weights.write_safetensors_file(&cfg, &st_path).unwrap();

    let bundle_kernels = ToyKernelBundle {
        init: init_art,
        step: cubin_art,
    };
    let make_bundle = |kv_pool_pages: u32, per_seq_slots: u32| -> ModelRuntimeBundle {
        let pkg = ToyModelPackage::try_new(cfg.clone(), bundle_kernels.clone()).unwrap();
        ModelRuntimeBundle::new(Box::new(pkg), st_path.clone(), cfg.vocab_size as usize)
            .with_eos_token_ids(vec![0])
            .with_artifact_roots(vec![dir.clone()])
            .with_layout_tag("toy-f32-backend-prim")
            .with_batch_limits(cfg.max_batch_tokens as usize, cfg.max_batch_seqs as usize)
            .with_state_capacity(kv_pool_pages, per_seq_slots)
            .with_state_dtypes(BTreeMap::from([
                (KV_STATE_NAME.to_owned(), DType::F32),
                (REC_STATE_NAME.to_owned(), DType::F32),
            ]))
            .with_device(0)
    };

    // Part A: Exercise `GpuBackend::{grow_lease, fork_lease, evict_cold (delta semantics)}`
    // directly through a custom generic `Scheduler<B: ExecutionBackend>` on real GPU hardware.
    let shared_prefix: Vec<u32> = (1..=10).collect(); // 10 tokens (1 full page of 8 + 2-token partial tail!)
    let mut parent_prompt = shared_prefix.clone();
    parent_prompt.extend_from_slice(&[21, 22, 23, 24]); // 14 tokens
    let mut child_prompt = shared_prefix.clone();
    child_prompt.extend_from_slice(&[31, 32, 33, 34, 35]); // 15 tokens
    let max_out = 4usize;

    let (expected_parent, expected_child) = {
        let b = make_bundle(32, 8);
        let mut runner = GpuModelRunner::load(&b, None, false).expect("load baseline runner");
        let greedy = SamplingParams::greedy();
        let p = runner
            .run_single_turn(&parent_prompt, max_out, &greedy)
            .expect("baseline parent")
            .output_tokens;
        let c = runner
            .run_single_turn(&child_prompt, max_out, &greedy)
            .expect("baseline child")
            .output_tokens;
        (p, c)
    };

    struct GrowForkScheduler<B: ExecutionBackend> {
        backend: B,
        prefix_len: usize,
        reqs: Vec<QueuedRequest>,
        done: bool,
        evicted_delta: Arc<Mutex<usize>>,
        metrics: SchedulerMetrics,
    }

    impl<B: ExecutionBackend> Scheduler for GrowForkScheduler<B> {
        fn capabilities(&self) -> Capabilities {
            self.backend.info().capabilities.clone()
        }

        fn submit(&mut self, req: QueuedRequest) {
            self.reqs.push(req);
        }

        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
            self.metrics.logical_step += 1;
            if self.done || self.reqs.len() < 2 {
                return Ok(());
            }
            let r_parent = self.reqs.remove(0);
            let r_child = self.reqs.remove(0);
            ledger
                .admit(r_parent.id)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
            ledger
                .admit(r_child.id)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;

            // 1. Verify `evict_cold(1, 0)` delta semantics even when `free_pages > 1`:
            //    seal 2 cold pages first, release the warm-up lease, then assert `evict_cold(1, 0)`
            //    actually frees >= 1 page while `free_pages > 1`!
            let mut warm = self
                .backend
                .lease_cold(16)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            let empty_custom = Arc::new(BTreeMap::new());
            let warm_tokens: Vec<u32> = (40..56).collect();
            let _ = self.backend.execute_step(&[StepItem {
                id: r_parent.id,
                lease: &warm,
                chunk_tokens: &warm_tokens,
                start_pos: 0,
                produces_output: false,
                sampling: SamplingParams::greedy(),
                generated_so_far: 0,
                draft_tokens: &[],
                media_spans: &[],
                custom_inputs: &empty_custom,
            }])?;
            warm.advance_filled_tokens(&warm_tokens)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            self.backend.release_lease(warm, true)?;
            let stats_before_evict = self.backend.pool_stats(&[]);
            assert!(
                stats_before_evict.free_pages > 1 && stats_before_evict.cached_pages >= 2,
                "expected free_pages > 1 and cached_pages >= 2 before delta evict_cold, got {stats_before_evict:?}"
            );
            let freed = self.backend.evict_cold(1, 0)?;
            let stats_after_evict = self.backend.pool_stats(&[]);
            assert!(
                freed >= 1 && stats_after_evict.free_pages > stats_before_evict.free_pages,
                "evict_cold(1, 0) must evict >= 1 additional page even when free_pages > 1: freed={freed}, before={stats_before_evict:?}, after={stats_after_evict:?}"
            );
            if let Ok(mut guard) = self.evicted_delta.lock() {
                *guard = freed;
            }

            // 2. Allocate tight parent lease sized ONLY for `prefix_len` (10 tokens = 2 pages),
            //    ingest the shared prefix, then exercise BOTH `fork_lease` (with partial tail +
            //    PerSeq slot copy!) and `grow_lease` (expanding parent from 2 pages to 3 pages)!
            let mut parent_lease = self
                .backend
                .lease_cold(self.prefix_len)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            let prefix_slice = &r_parent.prompt_tokens[..self.prefix_len];
            let _ = self.backend.execute_step(&[StepItem {
                id: r_parent.id,
                lease: &parent_lease,
                chunk_tokens: prefix_slice,
                start_pos: 0,
                produces_output: false,
                sampling: SamplingParams::greedy(),
                generated_so_far: 0,
                draft_tokens: &[],
                media_spans: &[],
                custom_inputs: &empty_custom,
            }])?;
            parent_lease
                .advance_filled_tokens(prefix_slice)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;

            let child_cap = r_child.prompt_tokens.len() + r_child.max_tokens;
            let mut child_lease = self
                .backend
                .fork_lease(&mut parent_lease, self.prefix_len, child_cap)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            assert_eq!(child_lease.filled_len(), self.prefix_len);

            let parent_cap = r_parent.prompt_tokens.len() + r_parent.max_tokens;
            self.backend
                .grow_lease(&mut parent_lease, parent_cap)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            assert!(parent_lease.capacity_tokens() >= parent_cap);

            // 3. Ingest divergent suffixes in one concurrent batch and generate `max_out` tokens!
            let p_suffix = &r_parent.prompt_tokens[self.prefix_len..];
            let c_suffix = &r_child.prompt_tokens[self.prefix_len..];
            let out0 = self.backend.execute_step(&[
                StepItem {
                    id: r_parent.id,
                    lease: &parent_lease,
                    chunk_tokens: p_suffix,
                    start_pos: self.prefix_len,
                    produces_output: true,
                    sampling: r_parent.sampling,
                    generated_so_far: 0,
                    draft_tokens: &[],
                    media_spans: &[],
                    custom_inputs: &empty_custom,
                },
                StepItem {
                    id: r_child.id,
                    lease: &child_lease,
                    chunk_tokens: c_suffix,
                    start_pos: self.prefix_len,
                    produces_output: true,
                    sampling: r_child.sampling,
                    generated_so_far: 0,
                    draft_tokens: &[],
                    media_spans: &[],
                    custom_inputs: &empty_custom,
                },
            ])?;
            parent_lease
                .advance_filled_tokens(p_suffix)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
            child_lease
                .advance_filled_tokens(c_suffix)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;

            let mut p_tok = out0.emitted_tokens[0][0];
            let mut c_tok = out0.emitted_tokens[1][0];
            ledger
                .emit_token(r_parent.id, p_tok)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
            ledger
                .emit_token(r_child.id, c_tok)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;

            for step_i in 1..r_parent.max_tokens {
                let p_in = [p_tok.token_id];
                let c_in = [c_tok.token_id];
                let step_out = self.backend.execute_step(&[
                    StepItem {
                        id: r_parent.id,
                        lease: &parent_lease,
                        chunk_tokens: &p_in,
                        start_pos: parent_lease.filled_len(),
                        produces_output: true,
                        sampling: r_parent.sampling,
                        generated_so_far: step_i,
                        draft_tokens: &[],
                        media_spans: &[],
                        custom_inputs: &empty_custom,
                    },
                    StepItem {
                        id: r_child.id,
                        lease: &child_lease,
                        chunk_tokens: &c_in,
                        start_pos: child_lease.filled_len(),
                        produces_output: true,
                        sampling: r_child.sampling,
                        generated_so_far: step_i,
                        draft_tokens: &[],
                        media_spans: &[],
                        custom_inputs: &empty_custom,
                    },
                ])?;
                parent_lease
                    .advance_filled_tokens(&p_in)
                    .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
                child_lease
                    .advance_filled_tokens(&c_in)
                    .map_err(|e| FatalEngineError::new(ErrorCategory::CudaDriver, e.to_string()))?;
                p_tok = step_out.emitted_tokens[0][0];
                c_tok = step_out.emitted_tokens[1][0];
                ledger
                    .emit_token(r_parent.id, p_tok)
                    .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
                ledger
                    .emit_token(r_child.id, c_tok)
                    .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
            }

            ledger
                .finish(r_parent.id, FinishReason::Length)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
            ledger
                .finish(r_child.id, FinishReason::Length)
                .map_err(|e| FatalEngineError::new(ErrorCategory::CallerApi, e.to_string()))?;
            self.backend.release_lease(parent_lease, false)?;
            self.backend.release_lease(child_lease, false)?;
            self.done = true;
            self.metrics.finished_total += 2;
            Ok(())
        }

        fn metrics(&self) -> SchedulerMetrics {
            self.metrics
        }
    }

    struct GrowForkFactory {
        prefix_len: usize,
        evicted_delta: Arc<Mutex<usize>>,
    }

    impl SchedulerFactory for GrowForkFactory {
        type Scheduler<B: ExecutionBackend> = GrowForkScheduler<B>;

        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
            Ok(GrowForkScheduler {
                backend,
                prefix_len: self.prefix_len,
                reqs: Vec::new(),
                done: false,
                evicted_delta: self.evicted_delta,
                metrics: SchedulerMetrics::default(),
            })
        }
    }

    let evicted_delta = Arc::new(Mutex::new(0usize));
    let gf_handle = spawn_gpu_scheduler_with(
        make_bundle(24, 8),
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 16,
            vericache_tenant_id: "gf-tenant".to_owned(),
            ..GpuSchedulerConfig::default()
        },
        GrowForkFactory {
            prefix_len: shared_prefix.len(),
            evicted_delta: Arc::clone(&evicted_delta),
        },
        None,
        None,
    )
    .expect("spawn GrowForkScheduler on GPU");

    gf_handle
        .submit(QueuedRequest {
            id: RequestId(1),
            tenant_id: TenantId("gf-tenant".to_owned()),
            prompt_tokens: parent_prompt,
            max_tokens: max_out,
            history: History::Flat,
            sampling: SamplingParams::greedy(),
            want_logprobs: false,
            logit_mask: None,
            abort: AbortFlag::new(),
            media_spans: Vec::new(),
            custom_inputs: Arc::new(BTreeMap::new()),
        })
        .unwrap();
    gf_handle
        .submit(QueuedRequest {
            id: RequestId(2),
            tenant_id: TenantId("gf-tenant".to_owned()),
            prompt_tokens: child_prompt,
            max_tokens: max_out,
            history: History::Flat,
            sampling: SamplingParams::greedy(),
            want_logprobs: false,
            logit_mask: None,
            abort: AbortFlag::new(),
            media_spans: Vec::new(),
            custom_inputs: Arc::new(BTreeMap::new()),
        })
        .unwrap();

    let mut gf_outputs: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
    let mut gf_done = 0usize;
    while gf_done < 2 {
        let step = gf_handle.recv_step().expect("grow/fork step outputs");
        for upd in step.updates {
            gf_outputs
                .entry(upd.id)
                .or_default()
                .extend(upd.tokens.iter().map(|t| t.token_id));
            if let Some(term) = upd.terminal {
                assert!(matches!(
                    term,
                    TerminalState::Finished(FinishReason::Length)
                ));
                gf_done += 1;
            }
        }
    }
    gf_handle.shutdown();
    assert!(*evicted_delta.lock().unwrap() >= 1);
    assert_eq!(
        gf_outputs[&RequestId(1)],
        expected_parent,
        "grow_lease parent tokens must match cold GPU baseline bit-for-bit"
    );
    assert_eq!(
        gf_outputs[&RequestId(2)],
        expected_child,
        "fork_lease child tokens (with partial tail + PerSeq slot copy) must match cold GPU baseline bit-for-bit"
    );

    // Part B: Live `BaselineScheduler<GpuBackend>` with 2-hop NVMe hydration, generated-page
    // PerSeq continuation, AND live `AnonymizedRequestTraceWriter` (`RequestTraceSink`).
    struct HydrateSpyBackend<B> {
        inner: B,
        probes: Arc<Mutex<Vec<PrefixProbe>>>,
        hydrated: Arc<Mutex<Vec<usize>>>,
    }

    impl<B: ExecutionBackend> ExecutionBackend for HydrateSpyBackend<B> {
        type Lease = B::Lease;
        type Checkpoint = B::Checkpoint;

        fn info(&self) -> &BackendInfo {
            self.inner.info()
        }

        fn pool_stats(&self, active_leases: &[&Self::Lease]) -> BackendPoolStats {
            self.inner.pool_stats(active_leases)
        }

        fn probe_prefix(
            &self,
            prompt_tokens: &[u32],
            media_spans: &[veriengine::model::MediaSpan],
            max_tokens: usize,
        ) -> PrefixProbe {
            let p = self
                .inner
                .probe_prefix(prompt_tokens, media_spans, max_tokens);
            if let Ok(mut g) = self.probes.lock() {
                g.push(p.clone());
            }
            p
        }

        fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
            self.inner.poll_cache()
        }

        fn evict_cold(
            &mut self,
            target_pages: usize,
            target_slots: usize,
        ) -> Result<usize, FatalEngineError> {
            self.inner.evict_cold(target_pages, target_slots)
        }

        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
            self.inner.lease_cold(capacity_tokens)
        }

        fn hydrate_prefix(
            &mut self,
            prompt_tokens: &[u32],
            media_spans: &[veriengine::model::MediaSpan],
            max_hydrate_tokens: usize,
            capacity_tokens: usize,
        ) -> Result<(Self::Lease, usize), PoolError> {
            let res = self.inner.hydrate_prefix(
                prompt_tokens,
                media_spans,
                max_hydrate_tokens,
                capacity_tokens,
            )?;
            if let Ok(mut g) = self.hydrated.lock() {
                g.push(res.1);
            }
            Ok(res)
        }

        fn grow_lease(
            &mut self,
            lease: &mut Self::Lease,
            new_capacity_tokens: usize,
        ) -> Result<(), PoolError> {
            self.inner.grow_lease(lease, new_capacity_tokens)
        }

        fn fork_lease(
            &mut self,
            src: &mut Self::Lease,
            prefix_tokens: usize,
            new_capacity_tokens: usize,
        ) -> Result<Self::Lease, PoolError> {
            self.inner
                .fork_lease(src, prefix_tokens, new_capacity_tokens)
        }

        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError> {
            self.inner.seal_full_pages(lease)
        }

        fn checkpoint_lease(
            &mut self,
            lease: &mut Self::Lease,
            token_len: usize,
        ) -> Result<Self::Checkpoint, PoolError> {
            self.inner.checkpoint_lease(lease, token_len)
        }

        fn release_lease(
            &mut self,
            lease: Self::Lease,
            seal_before_release: bool,
        ) -> Result<(), FatalEngineError> {
            self.inner.release_lease(lease, seal_before_release)
        }

        fn execute_step(
            &mut self,
            items: &[StepItem<'_, Self::Lease>],
        ) -> Result<StepExecOutput, FatalEngineError> {
            self.inner.execute_step(items)
        }

        fn poll_params_toml(&mut self) -> Option<String> {
            self.inner.poll_params_toml()
        }
    }

    struct HydrateSpyFactory {
        params: BaselineParams,
        probes: Arc<Mutex<Vec<PrefixProbe>>>,
        hydrated: Arc<Mutex<Vec<usize>>>,
    }

    impl SchedulerFactory for HydrateSpyFactory {
        type Scheduler<B: ExecutionBackend> = BaselineScheduler<HydrateSpyBackend<B>>;

        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
            BaselineScheduler::new(
                HydrateSpyBackend {
                    inner: backend,
                    probes: self.probes,
                    hydrated: self.hydrated,
                },
                self.params,
            )
        }
    }

    let shared_48: Vec<u32> = (0..48u32).map(|i| (i % 60) + 1).collect();
    let mut nvme_t1 = shared_48.clone();
    nvme_t1.extend_from_slice(&[5, 6]); // 50 tokens -> 6 full pages (48 tokens)
    let mut nvme_t2 = shared_48;
    nvme_t2.extend_from_slice(&[11, 12, 13, 14]); // 52 tokens
    let filler_1: Vec<u32> = (0..48u32).map(|i| ((i + 17) % 60) + 1).collect();
    let filler_2: Vec<u32> = (0..48u32).map(|i| ((i + 35) % 60) + 1).collect();

    let gen_t1_prompt: Vec<u32> = (1..=10).collect();
    let (expected_nvme_t2, expected_gen_t1, gen_t2_prompt, expected_gen_t2) = {
        let b = make_bundle(32, 8);
        let mut runner = GpuModelRunner::load(&b, None, false).expect("load nvme baseline");
        let greedy = SamplingParams::greedy();
        let t2 = runner
            .run_single_turn(&nvme_t2, 4, &greedy)
            .expect("baseline nvme_t2")
            .output_tokens;
        let g1 = runner
            .run_single_turn(&gen_t1_prompt, 8, &greedy)
            .expect("baseline gen_t1")
            .output_tokens;
        let mut g2_prompt = gen_t1_prompt.clone();
        g2_prompt.extend_from_slice(&g1);
        g2_prompt.extend_from_slice(&[42, 43]);
        let g2 = runner
            .run_single_turn(&g2_prompt, 4, &greedy)
            .expect("baseline gen_t2")
            .output_tokens;
        (t2, g1, g2_prompt, g2)
    };

    let req_trace_dir = dir.join("req_trace");
    let req_sink: Box<dyn RequestTraceSink> = Box::new(
        AnonymizedRequestTraceWriter::create_in_dir(&req_trace_dir)
            .expect("create AnonymizedRequestTraceWriter"),
    );
    let nvme_dir = dir.join("gpu_sched_nvme");
    let probes = Arc::new(Mutex::new(Vec::new()));
    let hydrated = Arc::new(Mutex::new(Vec::new()));
    let nvme_bundle = make_bundle(8, 4);
    let nvme_handle = spawn_gpu_scheduler_with(
        nvme_bundle,
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 3,
            vericache_nvme_dir: Some(nvme_dir),
            vericache_nvme_frames: 32,
            vericache_tenant_id: "nvme-sched-tenant".to_owned(),
            ..GpuSchedulerConfig::default()
        },
        HydrateSpyFactory {
            params: BaselineParams {
                max_batch_tokens: cfg.max_batch_tokens as usize,
                max_batch_seqs: cfg.max_batch_seqs as usize,
                max_prompt_chunk_tokens: cfg.max_batch_tokens as usize,
                min_prefix_cache_tokens: 8,
                evict_batch_pages: 4,
                ..BaselineParams::default()
            },
            probes: Arc::clone(&probes),
            hydrated: Arc::clone(&hydrated),
        },
        None,
        Some(req_sink),
    )
    .expect("spawn NVMe + RequestTraceSink GpuScheduler");

    let run_one = |id: u64, prompt: Vec<u32>, out_toks: usize| -> Vec<u32> {
        nvme_handle
            .submit(QueuedRequest {
                id: RequestId(id),
                tenant_id: TenantId("nvme-sched-tenant".to_owned()),
                prompt_tokens: prompt,
                max_tokens: out_toks,
                history: History::Flat,
                sampling: SamplingParams::greedy(),
                want_logprobs: false,
                logit_mask: None,
                abort: AbortFlag::new(),
                media_spans: Vec::new(),
                custom_inputs: Arc::new(BTreeMap::new()),
            })
            .unwrap();
        let mut out = Vec::new();
        loop {
            let step = nvme_handle.recv_step().expect("nvme scheduler active");
            for upd in step.updates {
                if upd.id == RequestId(id) {
                    out.extend(upd.tokens.iter().map(|t| t.token_id));
                    if let Some(term) = upd.terminal {
                        assert!(matches!(
                            term,
                            TerminalState::Finished(FinishReason::Length | FinishReason::Stop)
                        ));
                        return out;
                    }
                }
            }
        }
    };

    // 1. Seed Turn 1 (48-token prefix = 6 pages), then push 2 unrelated 48-token prompts through
    //    the tight 8-page GPU pool + 3-frame DRAM tier so Turn 1 spills into Local NVMe!
    let _ = run_one(101, nvme_t1, 4);
    let _ = run_one(102, filler_1, 2);
    let _ = run_one(103, filler_2, 2);

    // 2. Turn 2 MUST probe `PageTier::LocalNvme`, hydrate 48 tokens via 2-hop NVMe -> DRAM -> GPU
    //    through `GpuBackend::hydrate_prefix`, and match cold greedy output bit-for-bit!
    let got_nvme_t2 = run_one(104, nvme_t2, 4);
    assert_eq!(
        got_nvme_t2, expected_nvme_t2,
        "2-hop NVMe hydration via GpuBackend::hydrate_prefix must match cold baseline"
    );

    // 3. Generated-page PerSeq checkpointing through BaselineScheduler<GpuBackend>:
    //    Turn G1 (10 prompt + 8 generated) crosses page boundary 16 during decode; Turn G2 must
    //    hydrate all 16 tokens and match cold greedy output bit-for-bit!
    let got_gen_t1 = run_one(105, gen_t1_prompt, 8);
    assert_eq!(got_gen_t1, expected_gen_t1);
    let got_gen_t2 = run_one(106, gen_t2_prompt, 4);
    assert_eq!(
        got_gen_t2, expected_gen_t2,
        "generated-page PerSeq hydration in BaselineScheduler<GpuBackend> must match cold baseline"
    );

    nvme_handle.shutdown();

    let saw_nvme_tier = probes
        .lock()
        .unwrap()
        .iter()
        .any(|p| p.page_tiers.contains(&PageTier::LocalNvme));
    assert!(
        saw_nvme_tier,
        "live GpuBackend::probe_prefix must observe PageTier::LocalNvme after GPU+DRAM spill: {:?}",
        probes.lock().unwrap()
    );
    let hydrated_log = hydrated.lock().unwrap().clone();
    assert!(
        hydrated_log.contains(&48),
        "GpuBackend::hydrate_prefix must hydrate 48 tokens from NVMe+DRAM cascade: {hydrated_log:?}"
    );
    assert!(
        hydrated_log.contains(&16),
        "GpuBackend::hydrate_prefix must hydrate 16 tokens across generated PerSeq page: {hydrated_log:?}"
    );

    // Verify RequestTraceSink wrote and flushed `request_trace.jsonl` cleanly on shutdown!
    let req_trace_path = req_trace_dir.join("request_trace.jsonl");
    let raw_jsonl = fs::read_to_string(&req_trace_path).expect("read request_trace.jsonl");
    let parsed_events =
        parse_request_trace_jsonl(&raw_jsonl, "request_trace.jsonl").expect("parse request trace");
    assert_eq!(parsed_events.len(), 6, "expected 6 recorded request events");
    assert_eq!(parsed_events[0].request_id, 101);
    assert_eq!(parsed_events[0].prompt_tokens, 50);
    assert_eq!(parsed_events[0].tenant_id, "nvme-sched-tenant");
    assert_eq!(parsed_events[5].request_id, 106);
    assert!(
        parsed_events
            .windows(2)
            .all(|w| w[0].arrival_us <= w[1].arrival_us),
        "recorded request arrival_us must be monotonically non-decreasing: {parsed_events:?}"
    );
    assert!(
        parsed_events.last().unwrap().arrival_us > 0,
        "SchedulerLoop request observer must stamp real elapsed arrival_us > 0"
    );

    let _ = fs::remove_dir_all(&dir);
}

const HYBRID_MTP_MM_CU: &str = r#"
#include <stdint.h>

__device__ __forceinline__ float step_recurrence(
    float acc,
    float prev_kv,
    uint32_t tok,
    uint32_t pos,
    float vb
) {
    return acc * 0.5f + prev_kv * 0.25f + (float)((tok & 31u) + 1u) + vb
         + (float)((pos & 7u) + 1u) * 0.125f;
}

__device__ __forceinline__ uint32_t pred_token(float next_acc, uint32_t tok, uint32_t pos) {
    return (((uint32_t)(next_acc * 16.0f)) ^ (pos * 5u + tok * 3u)) & 31u;
}

extern "C" __global__ void hybrid_step_k0(
    const uint32_t* tokens,
    const uint32_t* positions,
    const uint32_t* query_lens,
    const uint32_t* page_table,
    const uint32_t* slot_ids,
    const float* vision_bias,
    float* kv_pool,
    float* rec_pool,
    float* logits_out,
    uint32_t seqs,
    uint32_t max_pages
) {
    if (threadIdx.x != 0) return;
    uint32_t s = blockIdx.x;
    if (s >= seqs) return;
    uint32_t tok_start = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        tok_start += query_lens[i];
    }
    uint32_t q_len = query_lens[s];
    uint32_t sid = slot_ids[s];
    if (sid == 0u) {
        for (uint32_t k = 0u; k < q_len; ++k) {
            uint32_t t = tok_start + k;
            for (uint32_t v = 0u; v < 32u; ++v) {
                logits_out[t * 32u + v] = 0.0f;
            }
        }
        return;
    }
    for (uint32_t k = 0u; k < q_len; ++k) {
        uint32_t t = tok_start + k;
        uint32_t tok = tokens[t];
        uint32_t pos = positions[t];
        float vb = vision_bias[t];
        float acc = (pos == 0u) ? 0.0f : rec_pool[sid * 1024u];
        float prev_kv = 0.0f;
        if (pos > 0u) {
            uint32_t p_idx = (pos - 1u) / 4u;
            uint32_t p_off = (pos - 1u) & 3u;
            uint32_t phys = page_table[s * max_pages + p_idx];
            prev_kv = kv_pool[phys * 1024u + p_off * 4u];
        }
        float next_acc = step_recurrence(acc, prev_kv, tok, pos, vb);
        uint32_t cur_phys = page_table[s * max_pages + (pos / 4u)];
        kv_pool[cur_phys * 1024u + (pos & 3u) * 4u] = next_acc;
        rec_pool[sid * 1024u] = next_acc;
        uint32_t pred = pred_token(next_acc, tok, pos);
        for (uint32_t v = 0u; v < 32u; ++v) {
            logits_out[t * 32u + v] = (v == pred) ? 10.0f : 0.0f;
        }
    }
}

extern "C" __global__ void hybrid_step_k3(
    const uint32_t* tokens,
    const uint32_t* positions,
    const uint32_t* query_lens,
    const uint32_t* page_table,
    const uint32_t* slot_ids,
    const float* vision_bias,
    float* kv_pool,
    float* rec_pool,
    float* logits_out,
    uint32_t* draft_out,
    uint32_t seqs,
    uint32_t max_pages
) {
    if (threadIdx.x != 0) return;
    uint32_t s = blockIdx.x;
    if (s >= seqs) return;
    uint32_t tok_start = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        tok_start += query_lens[i];
    }
    uint32_t q_len = query_lens[s];
    uint32_t sid = slot_ids[s];
    if (sid == 0u) {
        for (uint32_t k = 0u; k < q_len; ++k) {
            uint32_t t = tok_start + k;
            for (uint32_t v = 0u; v < 32u; ++v) {
                logits_out[t * 32u + v] = 0.0f;
            }
            draft_out[t * 3u + 0u] = 0u;
            draft_out[t * 3u + 1u] = 0u;
            draft_out[t * 3u + 2u] = 0u;
        }
        return;
    }
    for (uint32_t k = 0u; k < q_len; ++k) {
        uint32_t t = tok_start + k;
        uint32_t tok = tokens[t];
        uint32_t pos = positions[t];
        float vb = vision_bias[t];
        float acc = (pos == 0u) ? 0.0f : rec_pool[sid * 1024u];
        float prev_kv = 0.0f;
        if (pos > 0u) {
            uint32_t p_idx = (pos - 1u) / 4u;
            uint32_t p_off = (pos - 1u) & 3u;
            uint32_t phys = page_table[s * max_pages + p_idx];
            prev_kv = kv_pool[phys * 1024u + p_off * 4u];
        }
        float next_acc = step_recurrence(acc, prev_kv, tok, pos, vb);
        uint32_t cur_phys = page_table[s * max_pages + (pos / 4u)];
        kv_pool[cur_phys * 1024u + (pos & 3u) * 4u] = next_acc;
        rec_pool[sid * 1024u] = next_acc;
        uint32_t pred = pred_token(next_acc, tok, pos);
        for (uint32_t v = 0u; v < 32u; ++v) {
            logits_out[t * 32u + v] = (v == pred) ? 10.0f : 0.0f;
        }
        // Simulate next 3 greedy steps in registers to form MTP draft proposals.
        float sim_acc = next_acc;
        float sim_kv = next_acc;
        uint32_t sim_tok = pred;
        uint32_t d[3];
        for (uint32_t j = 0u; j < 3u; ++j) {
            uint32_t sim_pos = pos + 1u + j;
            float na = step_recurrence(sim_acc, sim_kv, sim_tok, sim_pos, 0.0f);
            uint32_t p = pred_token(na, sim_tok, sim_pos);
            d[j] = p;
            sim_acc = na;
            sim_kv = na;
            sim_tok = p;
        }
        // Exercise all 3 acceptance regimes deterministically:
        // pos % 3 == 0 -> 3/3 exact accept; pos % 3 == 1 -> 1/3 partial reject; pos % 3 == 2 -> 0/3 reject.
        uint32_t regime = pos % 3u;
        if (regime == 1u) {
            d[1] = (d[1] + 1u) & 31u;
        } else if (regime == 2u) {
            d[0] = (d[0] + 1u) & 31u;
        }
        draft_out[t * 3u + 0u] = d[0];
        draft_out[t * 3u + 1u] = d[1];
        draft_out[t * 3u + 2u] = d[2];
    }
}
"#;

#[test]
fn toy_hybrid_mtp_speculative_and_multimodal_media_span_gpu_gate() {
    use std::sync::{Arc, Mutex};

    use veriengine::app::ModelRuntimeBundle;
    use veriengine::model::{
        BatchRole, Capabilities, History, InputRole, MediaModality, MediaSpan, OutputRole,
        SamplingParams, ServingBindings, StepDispatch,
    };
    use veriengine::policy::{
        AbortFlag, BackendInfo, BackendPoolStats, BaselineParams, BaselineScheduler,
        ExecutionBackend, FatalEngineError, FinishReason, PoolError, PrefixProbe, QueuedRequest,
        RequestId, SchedulerFactory, StepExecOutput, StepItem, TenantId, TerminalState,
    };
    use veriengine::step::{Access, StepBuilder, StepGraph};
    use veriengine::weights::{WeightBindings, write_safetensors};
    use veriengine_testing::gpu::{
        GpuSchedulerConfig, spawn_gpu_scheduler, spawn_gpu_scheduler_with,
    };

    let ctx =
        CudaContext::new(0).expect("GPU 0 must be available for hybrid MTP + multimodal test");
    let target_sm = ctx.sm_tag();
    drop(ctx);

    let dir = work_dir("mtp_mm_gpu");
    let cu_path = dir.join("hybrid_mtp_mm.cu");
    let cubin_path = dir.join("hybrid_mtp_mm.cubin");
    fs::write(&cu_path, HYBRID_MTP_MM_CU).expect("write hybrid_mtp_mm.cu");
    let nvcc_out = Command::new("nvcc")
        .args([
            "-cubin",
            "-arch",
            &target_sm,
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .output()
        .expect("nvcc must be available for gpu_toy");
    assert!(
        nvcc_out.status.success(),
        "nvcc failed:\n{}",
        String::from_utf8_lossy(&nvcc_out.stderr)
    );
    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));

    let wt_path = dir.join("dummy.safetensors");
    write_safetensors(
        &wt_path,
        &BTreeMap::from([("dummy".to_owned(), (DType::F32, vec![1], vec![0u8; 4]))]),
    )
    .expect("write dummy safetensors");

    struct HybridMtpMmPkg {
        with_drafts: bool,
        cubin_sha: String,
        target_sm: String,
    }

    impl HybridMtpMmPkg {
        const MAX_CTX: usize = 64;
        const TPP: u32 = 4;
        const MAX_PAGES: usize = 16;
        const MAX_TOKS: u64 = 64;
        const MAX_SEQS: u64 = 8;
        const VOCAB: u64 = 32;
    }

    impl ModelPackage for HybridMtpMmPkg {
        fn package_id(&self) -> &str {
            if self.with_drafts {
                "hybrid-mtp-mm-k3"
            } else {
                "hybrid-mtp-mm-k0"
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: Self::MAX_CTX,
                tool_parser_hint: None,
                requires_turn_boundaries: true,
                max_speculative_tokens: if self.with_drafts { 3 } else { 0 },
                supported_modalities: vec![MediaModality::Image],
                batch_invariant: false,
            }
        }

        fn serving_bindings(&self) -> ServingBindings {
            let mut sb = ServingBindings::new()
                .input(InputRole::TokenIds, "in_tokens")
                .input(InputRole::Positions, "in_positions")
                .input(InputRole::QueryLens, "in_query_lens")
                .input(
                    InputRole::PageTable {
                        state: "kv".to_owned(),
                    },
                    "in_page_table",
                )
                .input(
                    InputRole::SlotIds {
                        state: "rec".to_owned(),
                    },
                    "in_slot_ids",
                )
                .input(
                    InputRole::Custom("vision_bias".to_owned()),
                    "in_vision_bias",
                )
                .output(OutputRole::Logits, "out_logits")
                .program_batch("step", BatchRole::tokens_and_seqs("tokens", "seqs"));
            if self.with_drafts {
                sb = sb.output(OutputRole::DraftTokens, "out_draft_tokens");
            }
            sb
        }

        fn weight_bindings(&self) -> WeightBindings {
            WeightBindings::new()
        }

        fn reference_graph(&self) -> StepGraph {
            let mut b = StepBuilder::new();
            let v_tok = b.var("tokens", Self::MAX_TOKS);
            let v_seq = b.var("seqs", Self::MAX_SEQS);
            let in_tok = b.input("in_tokens", DType::U32, [v_tok]);
            let in_pos = b.input("in_positions", DType::U32, [v_tok]);
            let in_ql = b.input("in_query_lens", DType::U32, [v_seq]);
            let in_pt = b.input(
                "in_page_table",
                DType::U32,
                [DimExpr::var(v_seq) * (Self::MAX_PAGES as u64)],
            );
            let in_sid = b.input("in_slot_ids", DType::U32, [v_seq]);
            let in_vb = b.input("in_vision_bias", DType::F32, [v_tok]);
            let st_kv = b.paged_state("kv", 16, Self::TPP);
            let st_rec = b.per_seq_state("rec", 16);
            let out_logits = b.output(
                "out_logits",
                DType::F32,
                [DimExpr::var(v_tok), DimExpr::Const(Self::VOCAB)],
            );
            let m = b.module(
                "hybrid_mod",
                &self.cubin_sha,
                "hybrid_mtp_mm.cubin",
                ModuleKind::Cubin,
                &self.target_sm,
            );
            if self.with_drafts {
                let out_draft = b.output(
                    "out_draft_tokens",
                    DType::U32,
                    [DimExpr::var(v_tok), DimExpr::Const(3)],
                );
                let op = b.op("hybrid_k3", |o| {
                    let p_tok = o.buf("tok", DType::U32, Access::In);
                    let p_pos = o.buf("pos", DType::U32, Access::In);
                    let p_ql = o.buf("ql", DType::U32, Access::In);
                    let p_pt = o.buf("pt", DType::U32, Access::In);
                    let p_sid = o.buf("sid", DType::U32, Access::In);
                    let p_vb = o.buf("vb", DType::F32, Access::In);
                    let p_kv = o.state("kv", Access::InOut);
                    let p_rec = o.state("rec", Access::InOut);
                    let p_log = o.buf("logits", DType::F32, Access::Out);
                    let p_dr = o.buf("draft", DType::U32, Access::Out);
                    let d_seq = o.dim("seqs");
                    o.kernel_1d(
                        m,
                        "hybrid_step_k3",
                        DimExpr::Param(d_seq),
                        32,
                        vec![
                            KernelArg::param(p_tok),
                            KernelArg::param(p_pos),
                            KernelArg::param(p_ql),
                            KernelArg::param(p_pt),
                            KernelArg::param(p_sid),
                            KernelArg::param(p_vb),
                            KernelArg::param(p_kv),
                            KernelArg::param(p_rec),
                            KernelArg::param(p_log),
                            KernelArg::param(p_dr),
                            KernelArg::dim_u32(d_seq),
                            KernelArg::dim_u32(DimExpr::Const(Self::MAX_PAGES as u64)),
                        ],
                    );
                });
                b.step_program("step", true, |p| {
                    p.call(op, |c| {
                        c.buf(in_tok)
                            .buf(in_pos)
                            .buf(in_ql)
                            .buf(in_pt)
                            .buf(in_sid)
                            .buf(in_vb)
                            .state(st_kv)
                            .state(st_rec)
                            .buf(out_logits)
                            .buf(out_draft)
                            .dim(v_seq);
                    });
                });
            } else {
                let op = b.op("hybrid_k0", |o| {
                    let p_tok = o.buf("tok", DType::U32, Access::In);
                    let p_pos = o.buf("pos", DType::U32, Access::In);
                    let p_ql = o.buf("ql", DType::U32, Access::In);
                    let p_pt = o.buf("pt", DType::U32, Access::In);
                    let p_sid = o.buf("sid", DType::U32, Access::In);
                    let p_vb = o.buf("vb", DType::F32, Access::In);
                    let p_kv = o.state("kv", Access::InOut);
                    let p_rec = o.state("rec", Access::InOut);
                    let p_log = o.buf("logits", DType::F32, Access::Out);
                    let d_seq = o.dim("seqs");
                    o.kernel_1d(
                        m,
                        "hybrid_step_k0",
                        DimExpr::Param(d_seq),
                        32,
                        vec![
                            KernelArg::param(p_tok),
                            KernelArg::param(p_pos),
                            KernelArg::param(p_ql),
                            KernelArg::param(p_pt),
                            KernelArg::param(p_sid),
                            KernelArg::param(p_vb),
                            KernelArg::param(p_kv),
                            KernelArg::param(p_rec),
                            KernelArg::param(p_log),
                            KernelArg::dim_u32(d_seq),
                            KernelArg::dim_u32(DimExpr::Const(Self::MAX_PAGES as u64)),
                        ],
                    );
                });
                b.step_program("step", true, |p| {
                    p.call(op, |c| {
                        c.buf(in_tok)
                            .buf(in_pos)
                            .buf(in_ql)
                            .buf(in_pt)
                            .buf(in_sid)
                            .buf(in_vb)
                            .state(st_kv)
                            .state(st_rec)
                            .buf(out_logits)
                            .dim(v_seq);
                    });
                });
            }
            b.build()
        }

        fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
            out.set_var("tokens", batch.tokens.len() as u64);
            out.set_var("seqs", batch.seq_lens.len() as u64);
            out.set_u32_slice("in_tokens", &batch.tokens);
            out.set_u32_slice("in_positions", &batch.positions);
            out.set_u32_slice("in_query_lens", &batch.query_lens);
            if let Some(pt) = batch.page_tables.get("kv") {
                out.set_u32_slice("in_page_table", pt);
            }
            if let Some(sids) = batch.slot_ids.get("rec") {
                out.set_u32_slice("in_slot_ids", sids);
            }
            let mut vb = vec![0.0f32; batch.tokens.len()];
            let mut tok_cursor = 0usize;
            for (s, &ql) in batch.query_lens.iter().enumerate() {
                let q = ql as usize;
                if let (Some(spans), Some(custom)) =
                    (batch.seq_media_spans.get(s), batch.seq_custom_inputs.get(s))
                    && let Some(raw_bytes) = custom.get("vision_bias")
                {
                    let floats: Vec<f32> = raw_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect();
                    let mut float_offset = 0usize;
                    for span in spans {
                        for local_k in 0..q {
                            let pos = batch.positions[tok_cursor + local_k] as usize;
                            if pos >= span.start_pos && pos < span.end_pos() {
                                let idx = float_offset + (pos - span.start_pos);
                                if let Some(&val) = floats.get(idx) {
                                    vb[tok_cursor + local_k] = val;
                                }
                            }
                        }
                        float_offset += span.token_len;
                    }
                }
                tok_cursor += q;
            }
            out.set_f32_slice("in_vision_bias", &vb);
            StepDispatch::program("step")
        }
    }

    let make_bundle = |with_drafts: bool| {
        ModelRuntimeBundle::new(
            Box::new(HybridMtpMmPkg {
                with_drafts,
                cubin_sha: cubin_sha.clone(),
                target_sm: target_sm.clone(),
            }),
            &wt_path,
            32,
        )
        .with_artifact_roots(vec![dir.clone()])
        .with_batch_limits(64, 8)
        .with_state_capacity(64, 16)
        .with_device(0)
    };

    // Part 1: Hybrid Paged + PerSeq K=3 MTP speculative decoding (all 3 acceptance regimes +
    // uniform-query shape bucketing [1, 2, 4]) vs K=0 autoregressive greedy baseline.
    let prompts = [
        vec![1u32, 4, 7, 10, 13],
        vec![2u32, 5, 8, 11, 14, 17],
        vec![3u32, 6, 9, 12, 15, 18, 21],
    ];
    let max_out = 12usize;

    let run_batch = |with_drafts: bool| -> (BTreeMap<RequestId, Vec<u32>>, u64, u64) {
        let handle = spawn_gpu_scheduler(
            make_bundle(with_drafts),
            None,
            GpuSchedulerConfig {
                eager_mode: false,
                supports_sampling: true,
                vericache_dram_frames: 16,
                vericache_tenant_id: "mtp-test".to_owned(),
                single_token_batch_buckets: vec![1, 2, 4],
                ..GpuSchedulerConfig::default()
            },
            None,
        )
        .expect("spawn hybrid scheduler");
        assert_eq!(
            handle.capabilities().max_speculative_tokens,
            if with_drafts { 3 } else { 0 }
        );
        for (idx, p) in prompts.iter().enumerate() {
            handle
                .submit(QueuedRequest {
                    id: RequestId((idx + 1) as u64),
                    tenant_id: TenantId("mtp-test".to_owned()),
                    prompt_tokens: p.clone(),
                    max_tokens: max_out,
                    history: History::Flat,
                    sampling: SamplingParams::greedy(),
                    want_logprobs: false,
                    logit_mask: None,
                    abort: AbortFlag::new(),
                    media_spans: Vec::new(),
                    custom_inputs: Arc::new(BTreeMap::new()),
                })
                .expect("submit mtp request");
        }
        let mut out: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
        let mut done = 0usize;
        let mut last_drafted = 0u64;
        let mut last_accepted = 0u64;
        while done < prompts.len() {
            let step = handle.recv_step().expect("step output");
            last_drafted = step.metrics.spec_drafted_tokens;
            last_accepted = step.metrics.spec_accepted_tokens;
            for upd in step.updates {
                out.entry(upd.id)
                    .or_default()
                    .extend(upd.tokens.iter().map(|t| t.token_id));
                if let Some(term) = upd.terminal {
                    assert!(matches!(
                        term,
                        TerminalState::Finished(FinishReason::Length)
                    ));
                    done += 1;
                }
            }
        }
        handle.shutdown();
        (out, last_drafted, last_accepted)
    };

    let (base_out, base_drafted, _) = run_batch(false);
    let (spec_out, spec_drafted, spec_accepted) = run_batch(true);
    assert_eq!(base_drafted, 0);
    assert!(
        spec_drafted > 0 && spec_accepted > 0 && spec_accepted < spec_drafted,
        "expected both accepted and rejected drafts across 3 regimes: drafted={spec_drafted}, accepted={spec_accepted}"
    );
    for idx in 1..=prompts.len() {
        let rid = RequestId(idx as u64);
        assert_eq!(
            spec_out[&rid], base_out[&rid],
            "K=3 hybrid Paged+PerSeq speculative output diverged from K=0 baseline for seq {idx}"
        );
    }

    // Part 2: Native multimodal MediaSpan + InputRole::Custom VeriCache isolation on GPU.
    struct MmSpyBackend<B> {
        inner: B,
        hydrated: Arc<Mutex<Vec<usize>>>,
    }
    impl<B: ExecutionBackend> ExecutionBackend for MmSpyBackend<B> {
        type Lease = B::Lease;
        type Checkpoint = B::Checkpoint;
        fn info(&self) -> &BackendInfo {
            self.inner.info()
        }
        fn pool_stats(&self, active: &[&Self::Lease]) -> BackendPoolStats {
            self.inner.pool_stats(active)
        }
        fn probe_prefix(
            &self,
            prompt_tokens: &[u32],
            media_spans: &[MediaSpan],
            max_tokens: usize,
        ) -> PrefixProbe {
            self.inner
                .probe_prefix(prompt_tokens, media_spans, max_tokens)
        }
        fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
            self.inner.poll_cache()
        }
        fn evict_cold(
            &mut self,
            target_pages: usize,
            target_slots: usize,
        ) -> Result<usize, FatalEngineError> {
            self.inner.evict_cold(target_pages, target_slots)
        }
        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
            self.inner.lease_cold(capacity_tokens)
        }
        fn hydrate_prefix(
            &mut self,
            prompt_tokens: &[u32],
            media_spans: &[MediaSpan],
            max_hydrate_tokens: usize,
            capacity_tokens: usize,
        ) -> Result<(Self::Lease, usize), PoolError> {
            let res = self.inner.hydrate_prefix(
                prompt_tokens,
                media_spans,
                max_hydrate_tokens,
                capacity_tokens,
            )?;
            self.hydrated.lock().unwrap().push(res.1);
            Ok(res)
        }
        fn grow_lease(
            &mut self,
            lease: &mut Self::Lease,
            new_capacity_tokens: usize,
        ) -> Result<(), PoolError> {
            self.inner.grow_lease(lease, new_capacity_tokens)
        }
        fn fork_lease(
            &mut self,
            src: &mut Self::Lease,
            prefix_tokens: usize,
            new_capacity_tokens: usize,
        ) -> Result<Self::Lease, PoolError> {
            self.inner
                .fork_lease(src, prefix_tokens, new_capacity_tokens)
        }
        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError> {
            self.inner.seal_full_pages(lease)
        }
        fn checkpoint_lease(
            &mut self,
            lease: &mut Self::Lease,
            token_len: usize,
        ) -> Result<Self::Checkpoint, PoolError> {
            self.inner.checkpoint_lease(lease, token_len)
        }
        fn release_lease(
            &mut self,
            lease: Self::Lease,
            seal_before_release: bool,
        ) -> Result<(), FatalEngineError> {
            self.inner.release_lease(lease, seal_before_release)
        }
        fn execute_step(
            &mut self,
            items: &[StepItem<'_, Self::Lease>],
        ) -> Result<StepExecOutput, FatalEngineError> {
            self.inner.execute_step(items)
        }
    }
    struct MmSpyFactory {
        params: BaselineParams,
        hydrated: Arc<Mutex<Vec<usize>>>,
    }
    impl SchedulerFactory for MmSpyFactory {
        type Scheduler<B: ExecutionBackend> = BaselineScheduler<MmSpyBackend<B>>;
        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
            BaselineScheduler::new(
                MmSpyBackend {
                    inner: backend,
                    hydrated: self.hydrated,
                },
                self.params,
            )
        }
    }

    let hydrated_log = Arc::new(Mutex::new(Vec::<usize>::new()));
    let mm_handle = spawn_gpu_scheduler_with(
        make_bundle(false),
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 16,
            vericache_tenant_id: "mm-tenant".to_owned(),
            ..GpuSchedulerConfig::default()
        },
        MmSpyFactory {
            params: BaselineParams {
                max_batch_tokens: 64,
                max_batch_seqs: 8,
                max_prompt_chunk_tokens: 64,
                min_prefix_cache_tokens: 4,
                ..BaselineParams::default()
            },
            hydrated: Arc::clone(&hydrated_log),
        },
        None,
        None,
    )
    .expect("spawn multimodal GPU scheduler");

    let shared_prompt = vec![10u32, 31, 31, 31, 31, 20, 21, 22, 23];
    let encode_bias = |vals: &[f32]| -> Arc<BTreeMap<String, Vec<u8>>> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Arc::new(BTreeMap::from([("vision_bias".to_owned(), bytes)]))
    };
    let span_a = vec![MediaSpan {
        start_pos: 1,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xAA; 32],
    }];
    let span_b = vec![MediaSpan {
        start_pos: 1,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xBB; 32],
    }];
    let run_mm =
        |id: u64, spans: Vec<MediaSpan>, custom: Arc<BTreeMap<String, Vec<u8>>>| -> Vec<u32> {
            mm_handle
                .submit(QueuedRequest {
                    id: RequestId(id),
                    tenant_id: TenantId("mm-tenant".to_owned()),
                    prompt_tokens: shared_prompt.clone(),
                    max_tokens: 6,
                    history: History::Boundary {
                        turn_end_tokens: vec![8],
                    },
                    sampling: SamplingParams::greedy(),
                    want_logprobs: false,
                    logit_mask: None,
                    abort: AbortFlag::new(),
                    media_spans: spans,
                    custom_inputs: custom,
                })
                .expect("submit mm req");
            let mut toks = Vec::new();
            loop {
                let step = mm_handle.recv_step().expect("mm step");
                for upd in step.updates {
                    if upd.id == RequestId(id) {
                        toks.extend(upd.tokens.iter().map(|t| t.token_id));
                        if upd.terminal.is_some() {
                            return toks;
                        }
                    }
                }
            }
        };

    let out_a1 = run_mm(1, span_a.clone(), encode_bias(&[1.0, 2.0, 3.0, 4.0]));
    let out_b = run_mm(2, span_b, encode_bias(&[11.0, 12.0, 13.0, 14.0]));
    let out_a2 = run_mm(3, span_a, encode_bias(&[1.0, 2.0, 3.0, 4.0]));
    mm_handle.shutdown();

    assert_ne!(
        out_a1, out_b,
        "identical placeholder tokens with distinct MediaSpan payloads must NOT collide in VeriCache"
    );
    assert_eq!(
        out_a2, out_a1,
        "repeat request with matching MediaSpan must hydrate exact image-conditioned state"
    );
    let hyds = hydrated_log.lock().unwrap().clone();
    assert!(
        hyds.contains(&8),
        "expected 8-token VeriCache hydration on repeat Image A, got {hyds:?}"
    );
    assert_eq!(
        hyds.len(),
        1,
        "Image B must NOT hydrate Image A's cached prefix; hydrated log = {hyds:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

fn toy_oracle_generate(
    cfg: &ToyModelConfig,
    weights: &ToyWeights,
    prompt: &[u32],
    max_tokens: usize,
) -> Vec<u32> {
    let mut oracle = ToyOracle::new(cfg.clone(), weights.clone());
    let vocab = cfg.vocab_size as usize;
    let tpp = cfg.tokens_per_page as usize;
    let max_pages = (prompt.len() + max_tokens).div_ceil(tpp);
    let pages: Vec<u32> = (0..max_pages as u32).collect();
    oracle.apply_state_copies(&[], None, &[1]);

    let prefill_batch = make_batch(
        cfg,
        prompt.to_vec(),
        (0..prompt.len() as u32).collect(),
        vec![0u32; prompt.len()],
        vec![prompt.len() as u32],
        vec![prompt.len() as u32],
        &[&pages],
        vec![1],
    );
    let prefill_logits = oracle.forward_step(&prefill_batch);
    let argmax = |slice: &[f32]| -> u32 {
        slice
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as u32)
            .expect("non-empty logits")
    };
    let mut out = Vec::with_capacity(max_tokens);
    let last_off = (prompt.len() - 1) * vocab;
    let mut next_tok = argmax(&prefill_logits[last_off..last_off + vocab]);
    out.push(next_tok);

    for step_idx in 1..max_tokens {
        let pos = (prompt.len() + step_idx - 1) as u32;
        let dec_batch = make_batch(
            cfg,
            vec![next_tok],
            vec![pos],
            vec![0],
            vec![pos + 1],
            vec![1],
            &[&pages],
            vec![1],
        );
        let logits = oracle.forward_step(&dec_batch);
        next_tok = argmax(&logits[..vocab]);
        out.push(next_tok);
    }
    out
}

fn mutate_toy_weights(base: &ToyWeights) -> ToyWeights {
    let mut next = base.clone();
    for v in &mut next.lm_head_raw {
        *v = -*v;
    }
    for (idx, v) in next.embed.iter_mut().enumerate() {
        *v = if idx % 2 == 0 { -*v } else { *v * 0.5 + 0.125 };
    }
    for v in &mut next.l0_wo {
        *v = -*v;
    }
    next
}

fn write_malformed_toy_checkpoints(
    cfg: &ToyModelConfig,
    weights: &ToyWeights,
    bad_weight_dir: &Path,
    bad_staging_dir: &Path,
) {
    use veriengine::weights::write_safetensors;
    fs::create_dir_all(bad_weight_dir).expect("create bad_weight_dir");
    fs::create_dir_all(bad_staging_dir).expect("create bad_staging_dir");

    let to_bytes =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let v = u64::from(cfg.vocab_size);
    let d = u64::from(cfg.hidden_size);
    let mut base_map = BTreeMap::new();
    base_map.insert(
        "model.embed.weight".to_owned(),
        (DType::F32, vec![v, d], to_bytes(&weights.embed)),
    );
    base_map.insert(
        "model.layers.0.attn.w_q.weight".to_owned(),
        (DType::F32, vec![d, d], to_bytes(&weights.l0_wq)),
    );
    base_map.insert(
        "model.layers.0.attn.w_k.weight".to_owned(),
        (DType::F32, vec![d, d], to_bytes(&weights.l0_wk)),
    );
    base_map.insert(
        "model.layers.0.attn.w_v.weight".to_owned(),
        (DType::F32, vec![d, d], to_bytes(&weights.l0_wv)),
    );
    base_map.insert(
        "model.layers.0.attn.w_o.weight".to_owned(),
        (DType::F32, vec![d, d], to_bytes(&weights.l0_wo)),
    );
    base_map.insert(
        "model.layers.1.rec.w_in.weight".to_owned(),
        (DType::F32, vec![2 * d, d], to_bytes(&weights.l1_win)),
    );
    base_map.insert(
        "model.layers.1.rec.w_out.weight".to_owned(),
        (DType::F32, vec![d, d], to_bytes(&weights.l1_wout)),
    );
    base_map.insert(
        "lm_head.weight".to_owned(),
        (DType::F32, vec![v, d], to_bytes(&weights.lm_head_raw)),
    );

    // 1. Corrupt Weight(External) shape: truncated `model.embed.weight`.
    let mut bad_w = base_map.clone();
    bad_w.insert(
        "model.embed.weight".to_owned(),
        (
            DType::F32,
            vec![v - 1, d],
            to_bytes(&weights.embed[..((v - 1) * d) as usize]),
        ),
    );
    write_safetensors(bad_weight_dir.join("model.safetensors"), &bad_w)
        .expect("write bad weight checkpoint");

    // 2. Corrupt Staging/Derive source: omit `lm_head.weight`.
    let mut bad_s = base_map;
    bad_s.remove("lm_head.weight");
    write_safetensors(bad_staging_dir.join("model.safetensors"), &bad_s)
        .expect("write missing staging checkpoint");
}

fn verify_toy_workspace_ptr_invariance(
    ctx: std::sync::Arc<CudaContext>,
    dir: &Path,
    cfg: &ToyModelConfig,
    weights_path: &Path,
    bundle: &ToyKernelBundle,
    alt_art: &ToyKernelArtifact,
) {
    let pkg = ToyModelPackage::try_new(cfg.clone(), bundle.clone()).expect("pkg");
    let verified = verify(pkg.reference_graph()).expect("verify");
    let store = SafetensorsDir::open(weights_path).expect("open weights");
    let mut engine = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.to_path_buf()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            batch_invariant: true,
            weight_bindings: pkg.weight_bindings(),
            ..EngineConfig::default()
        },
    )
    .expect("load engine");

    let initial_ws_ptr = EngineDebug::new(&engine)
        .workspace_arena_ptr()
        .expect("workspace arena must be mapped");
    assert_ne!(initial_ws_ptr.0, 0);
    let batch = make_batch(
        cfg,
        vec![1, 2, 3, 4],
        vec![0, 1, 2, 3],
        vec![0, 0, 0, 0],
        vec![4],
        vec![4],
        &[&[0]],
        vec![0],
    );
    let before = run_engine_step(&pkg, &mut engine, &batch);

    let alt_cand = build_alt_residual_candidate(cfg, alt_art);
    let patched_verified = apply_patch(&pkg.reference_graph(), &alt_cand.op, &alt_cand.patch)
        .expect("apply alt patch");
    engine
        .swap_graph(patched_verified, &[dir.to_path_buf()])
        .expect("swap_graph");
    assert_eq!(
        EngineDebug::new(&engine).workspace_arena_ptr(),
        Some(initial_ws_ptr),
        "workspace arena VA must remain identical across Engine::swap_graph"
    );
    let after = run_engine_step(&pkg, &mut engine, &batch);
    assert_eq!(before, after, "alt kernel swap must remain bit-identical");
}

fn collect_toy_requests(
    handle: &veriengine_testing::sim::SchedulerHandle,
    ids: &[u64],
    abort_after_first: Option<(u64, veriengine::policy::AbortFlag)>,
) -> BTreeMap<u64, (Vec<u32>, veriengine::policy::TerminalState)> {
    let mut toks: BTreeMap<u64, Vec<u32>> = ids.iter().map(|&id| (id, Vec::new())).collect();
    let mut terms = BTreeMap::new();
    let mut aborted_once = false;
    while terms.len() < ids.len() {
        let step = handle.recv_step().expect("scheduler step");
        for upd in step.updates {
            let entry = toks.entry(upd.id.0).or_default();
            entry.extend(upd.tokens.iter().map(|t| t.token_id));
            if let Some((abort_id, ref flag)) = abort_after_first
                && !aborted_once
                && upd.id.0 == abort_id
                && !entry.is_empty()
            {
                flag.abort();
                aborted_once = true;
            }
            if let Some(term) = upd.terminal {
                terms.insert(upd.id.0, term);
            }
        }
    }
    ids.iter()
        .map(|&id| (id, (toks.remove(&id).unwrap(), terms.remove(&id).unwrap())))
        .collect()
}

fn make_toy_req(
    id: u64,
    tenant: &str,
    prompt: Vec<u32>,
    max_tokens: usize,
    history: veriengine::model::History,
    abort: veriengine::policy::AbortFlag,
) -> veriengine::policy::QueuedRequest {
    use std::sync::Arc;
    veriengine::policy::QueuedRequest {
        id: veriengine::policy::RequestId(id),
        tenant_id: veriengine::policy::TenantId(tenant.to_owned()),
        prompt_tokens: prompt,
        max_tokens,
        history,
        sampling: veriengine::model::SamplingParams::greedy(),
        want_logprobs: false,
        logit_mask: None,
        abort,
        media_spans: Vec::new(),
        custom_inputs: Arc::new(BTreeMap::new()),
    }
}

struct ToyResilienceFixtures<'a> {
    cfg: &'a ToyModelConfig,
    base_weights: &'a ToyWeights,
    refreshed_weights: &'a ToyWeights,
    artifact_dir: &'a Path,
    initial_dir: &'a Path,
    refreshed_dir: &'a Path,
    bad_weight_dir: &'a Path,
    bad_staging_dir: &'a Path,
    ref_graph: &'a veriengine::step::VerifiedStepGraph,
    alt_graph: &'a veriengine::step::VerifiedStepGraph,
    bad_caps_graph: &'a veriengine::step::VerifiedStepGraph,
    prompt_a: &'a [u32],
    expected_base_a: &'a [u32],
    expected_refreshed_a: &'a [u32],
}

fn verify_toy_refresh_and_swap(
    handle: &veriengine_testing::sim::SchedulerHandle,
    rt_ctrl: &veriengine::app::RuntimeController,
    fx: &ToyResilienceFixtures<'_>,
    clean_status: &veriengine::app::RuntimeStatusSnapshot,
) {
    use veriengine::model::History;
    use veriengine::policy::AbortFlag;

    let pre_refresh_status = rt_ctrl.refresh_status().expect("pre-refresh status");
    assert_eq!(pre_refresh_status.weight_epoch, 0);
    assert_eq!(pre_refresh_status.graph_generation, 1);
    assert!(pre_refresh_status.batch_invariant);
    assert!(pre_refresh_status.vram_total_bytes > 0);
    assert!(pre_refresh_status.rss_bytes > 0);
    assert!(
        pre_refresh_status
            .system_fingerprint
            .ends_with("-e0-g1-bi1")
    );
    assert!(
        pre_refresh_status.dram_cached_blocks > 0,
        "expected cached prefix blocks demoted into VeriCache DRAM before refresh: {pre_refresh_status:?}"
    );

    // 1. Atomic rejection of malformed Weight(External) AND Staging checkpoints without mutating VRAM.
    let err_w = rt_ctrl
        .refresh_weights_from_dir(fx.bad_weight_dir)
        .expect_err("truncated Weight(External) checkpoint must fail");
    assert_eq!(err_w.category, ErrorCategory::WeightArtifact);
    let err_s = rt_ctrl
        .refresh_weights_from_dir(fx.bad_staging_dir)
        .expect_err("missing Staging/Derive checkpoint must fail");
    assert_eq!(err_s.category, ErrorCategory::WeightArtifact);
    assert_eq!(rt_ctrl.status().weight_epoch, 0);

    // 2. Concurrent valid weight refresh while an active request is genuinely mid-generation
    //    (after its first token has been emitted, guaranteeing active_user_leases == 1).
    handle
        .submit(make_toy_req(
            20,
            "rl-tenant",
            fx.prompt_a.to_vec(),
            6,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
            AbortFlag::new(),
        ))
        .expect("submit pre-refresh req");
    let mut pre_toks = Vec::new();
    let mut refresh_thread = None;
    loop {
        let step = handle.recv_step().expect("pre-refresh step");
        let mut done = false;
        for upd in step.updates {
            if upd.id.0 == 20 {
                pre_toks.extend(upd.tokens.iter().map(|t| t.token_id));
                if !pre_toks.is_empty() && refresh_thread.is_none() {
                    let ctrl_bg = rt_ctrl.clone();
                    let ref_dir_owned = fx.refreshed_dir.to_path_buf();
                    refresh_thread = Some(std::thread::spawn(move || {
                        ctrl_bg.refresh_weights_from_dir(&ref_dir_owned)
                    }));
                }
                if upd.terminal.is_some() {
                    done = true;
                }
            }
        }
        if done {
            break;
        }
    }
    let post_refresh_status = refresh_thread
        .expect("refresh must have been triggered mid-flight")
        .join()
        .expect("refresh thread")
        .expect("valid weight refresh must succeed");
    assert_eq!(
        pre_toks, fx.expected_base_a,
        "in-flight request active during refresh must finish with pre-refresh weights"
    );
    assert_eq!(post_refresh_status.weight_epoch, 1);
    assert_eq!(post_refresh_status.dram_cached_blocks, 0);
    assert_eq!(post_refresh_status.free_pages, clean_status.free_pages);
    assert_eq!(post_refresh_status.free_slots, clean_status.free_slots);
    assert!(
        post_refresh_status
            .system_fingerprint
            .ends_with("-e1-g1-bi1")
    );

    // Identical prompt MUST miss invalidated epoch-0 prefix and match refreshed oracle.
    handle
        .submit(make_toy_req(
            21,
            "rl-tenant",
            fx.prompt_a.to_vec(),
            6,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
            AbortFlag::new(),
        ))
        .expect("submit post-refresh req");
    let post_out = collect_toy_requests(handle, &[21], None);
    assert_eq!(post_out[&21].0, fx.expected_refreshed_a);
    assert_ne!(post_out[&21].0, fx.expected_base_a);

    // 3. Reject capability/state-altering swap_graph, then apply valid hot-swap (gen -> 2).
    let swap_err = rt_ctrl
        .swap_graph(
            fx.bad_caps_graph.clone(),
            vec![fx.artifact_dir.to_path_buf()],
        )
        .expect_err("state-geometry altering swap_graph must be rejected cleanly");
    assert_eq!(swap_err.category, ErrorCategory::Verify);
    assert_eq!(rt_ctrl.status().graph_generation, 1);
    let swap_status = rt_ctrl
        .swap_graph(fx.alt_graph.clone(), vec![fx.artifact_dir.to_path_buf()])
        .expect("valid alt-residual swap_graph must succeed");
    assert_eq!(swap_status.graph_generation, 2);
    assert!(swap_status.system_fingerprint.ends_with("-e1-g2-bi1"));

    handle
        .submit(make_toy_req(
            22,
            "rl-tenant",
            fx.prompt_a.to_vec(),
            6,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
            AbortFlag::new(),
        ))
        .expect("submit post-swap req");
    let swap_out = collect_toy_requests(handle, &[22], None);
    assert_eq!(swap_out[&22].0, fx.expected_refreshed_a);
}

fn verify_toy_multi_wave_soak(
    handle: &veriengine_testing::sim::SchedulerHandle,
    rt_ctrl: &veriengine::app::RuntimeController,
    fx: &ToyResilienceFixtures<'_>,
    clean_status: &veriengine::app::RuntimeStatusSnapshot,
) {
    use veriengine::model::History;
    use veriengine::policy::{AbortFlag, FinishReason, TerminalState};

    let vram_baseline = rt_ctrl
        .refresh_status()
        .expect("baseline vram")
        .vram_used_bytes;
    let prompt_b = vec![2u32, 6, 10, 14, 18, 22, 26, 30, 5, 9];
    let expected_ref_b = toy_oracle_generate(fx.cfg, fx.refreshed_weights, &prompt_b, 6);
    let expected_base_b = toy_oracle_generate(fx.cfg, fx.base_weights, &prompt_b, 6);
    for wave in 0..2u64 {
        let base_id = 100 + wave * 10;
        let abort_flag = AbortFlag::new();
        handle
            .submit(make_toy_req(
                base_id,
                "soak-a",
                fx.prompt_a.to_vec(),
                6,
                History::Boundary {
                    turn_end_tokens: vec![8],
                },
                AbortFlag::new(),
            ))
            .expect("submit soak a");
        handle
            .submit(make_toy_req(
                base_id + 1,
                "soak-b",
                prompt_b.clone(),
                6,
                History::Flat,
                AbortFlag::new(),
            ))
            .expect("submit soak b");
        handle
            .submit(make_toy_req(
                base_id + 2,
                "soak-c",
                prompt_b.clone(),
                8,
                History::Flat,
                abort_flag.clone(),
            ))
            .expect("submit soak abort");
        let wave_out = collect_toy_requests(
            handle,
            &[base_id, base_id + 1, base_id + 2],
            Some((base_id + 2, abort_flag)),
        );
        let (exp_a, exp_b) = if wave == 0 {
            (fx.expected_refreshed_a, expected_ref_b.as_slice())
        } else {
            (fx.expected_base_a, expected_base_b.as_slice())
        };
        assert_eq!(wave_out[&base_id].0, exp_a);
        assert_eq!(wave_out[&(base_id + 1)].0, exp_b);
        assert!(matches!(
            wave_out[&(base_id + 2)].1,
            TerminalState::Aborted | TerminalState::Finished(FinishReason::Length)
        ));
        if wave == 0 {
            let st = rt_ctrl
                .refresh_weights_from_dir(fx.initial_dir)
                .expect("second weight refresh back to base");
            assert_eq!(st.weight_epoch, 2);
            let st2 = rt_ctrl
                .swap_graph(fx.ref_graph.clone(), vec![fx.artifact_dir.to_path_buf()])
                .expect("second graph swap back to reference");
            assert_eq!(st2.graph_generation, 3);
        }
    }

    let final_st = rt_ctrl
        .refresh_weights_from_dir(fx.initial_dir)
        .expect("final soak cleanup refresh");
    assert_eq!(final_st.weight_epoch, 3);
    assert_eq!(final_st.active_slots, 0);
    assert!(!final_st.draining);
    assert_eq!(final_st.dram_cached_blocks, 0);
    assert_eq!(final_st.free_pages, clean_status.free_pages);
    assert_eq!(final_st.free_slots, clean_status.free_slots);
    assert!(
        final_st.vram_used_bytes <= vram_baseline.saturating_add(4 * 1024 * 1024),
        "VRAM grew unexpectedly across soak: baseline={vram_baseline}, final={}",
        final_st.vram_used_bytes
    );
}

#[test]
fn toy_gpu_resilience_rl_refresh_hot_swap_batch_invariant_and_soak() {
    use veriengine::app::{ModelRuntimeBundle, RuntimeController};
    use veriengine::model::History;
    use veriengine::policy::{
        AbortFlag, BaselineParams, BaselineSchedulerFactory, FinishReason, TerminalState,
    };
    use veriengine_testing::gpu::{GpuSchedulerConfig, spawn_gpu_scheduler_with};

    let ctx = CudaContext::new(0).expect("GPU 0 must be available for resilience/RL gate");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("resilience_rl_soak");
    let (init_art, cubin_art, alt_art, _so_art) = compile_toy_kernels(&dir, &target_sm);

    let cfg = ToyModelConfig::default();
    let base_weights = ToyWeights::deterministic(&cfg);
    let refreshed_weights = mutate_toy_weights(&base_weights);
    let prompt_a = vec![1u32, 5, 9, 13, 17, 21, 25, 29, 3, 7];
    let prompt_b = vec![4u32, 8, 12, 16, 20, 24, 28, 2, 6, 10];
    let expected_base_a = toy_oracle_generate(&cfg, &base_weights, &prompt_a, 6);
    let expected_base_b = toy_oracle_generate(&cfg, &base_weights, &prompt_b, 6);
    let expected_refreshed_a = toy_oracle_generate(&cfg, &refreshed_weights, &prompt_a, 6);
    assert_ne!(
        expected_base_a, expected_refreshed_a,
        "mutated weights must produce distinct argmax trajectory"
    );

    let initial_dir = dir.join("weights_initial");
    let refreshed_dir = dir.join("weights_refreshed");
    let bad_weight_dir = dir.join("weights_bad_shape");
    let bad_staging_dir = dir.join("weights_missing_staging");
    fs::create_dir_all(&initial_dir).expect("mkdir initial");
    fs::create_dir_all(&refreshed_dir).expect("mkdir refreshed");
    let initial_st = initial_dir.join("model.safetensors");
    base_weights
        .write_safetensors_file(&cfg, &initial_st)
        .expect("write initial weights");
    refreshed_weights
        .write_safetensors_file(&cfg, refreshed_dir.join("model.safetensors"))
        .expect("write refreshed weights");
    write_malformed_toy_checkpoints(&cfg, &base_weights, &bad_weight_dir, &bad_staging_dir);

    let bundle_kernels = ToyKernelBundle {
        init: init_art,
        step: cubin_art,
    };
    verify_toy_workspace_ptr_invariance(ctx, &dir, &cfg, &initial_st, &bundle_kernels, &alt_art);

    let pkg = ToyModelPackage::try_new(cfg.clone(), bundle_kernels.clone()).expect("pkg");
    let raw_ref_graph = pkg.reference_graph();
    let ref_verified = verify(raw_ref_graph.clone()).expect("verify ref graph");
    let alt_cand = build_alt_residual_candidate(&cfg, &alt_art);
    let alt_verified =
        apply_patch(&raw_ref_graph, &alt_cand.op, &alt_cand.patch).expect("alt graph");
    let bad_caps_verified = verify(
        build_toy_step_graph(
            &ToyModelConfig {
                tokens_per_page: 4,
                ..cfg.clone()
            },
            &bundle_kernels,
        )
        .expect("build bad_caps graph"),
    )
    .expect("verify bad_caps graph");

    let rt_ctrl = RuntimeController::new();
    let sched_bundle = ModelRuntimeBundle::new(Box::new(pkg), &initial_st, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.clone()])
        .with_batch_limits(cfg.max_batch_tokens as usize, cfg.max_batch_seqs as usize)
        .with_state_capacity(9, 6);
    let sched_cfg = GpuSchedulerConfig {
        eager_mode: false,
        supports_sampling: true,
        vericache_dram_frames: 32,
        vericache_per_seq_dram_frames: Some(16),
        vericache_tenant_id: "rl-tenant".to_owned(),
        single_token_batch_buckets: vec![1, 2, 4],
        batch_invariant: true,
        runtime_controller: Some(rt_ctrl.clone()),
        ..GpuSchedulerConfig::default()
    };
    let handle = spawn_gpu_scheduler_with(
        sched_bundle,
        None,
        sched_cfg,
        BaselineSchedulerFactory::new(BaselineParams {
            max_batch_tokens: cfg.max_batch_tokens as usize,
            max_batch_seqs: cfg.max_batch_seqs as usize,
            max_prompt_chunk_tokens: cfg.max_batch_tokens as usize,
            min_prefix_cache_tokens: 4,
            ..BaselineParams::default()
        })
        .expect("baseline factory"),
        None,
        None,
    )
    .expect("spawn resilience sched");
    assert!(handle.capabilities().batch_invariant);
    let clean_status = rt_ctrl.refresh_status().expect("clean initial status");
    assert_eq!(clean_status.active_slots, 0);
    assert_eq!(clean_status.dram_cached_blocks, 0);
    assert!(clean_status.free_pages > 0 && clean_status.free_slots > 0);

    // Concurrent multi-tenant batch_invariant + mid-flight abort zero-cross-talk + VeriCache seed.
    let abort_c = AbortFlag::new();
    handle
        .submit(make_toy_req(
            1,
            "rl-tenant",
            prompt_a.clone(),
            6,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
            AbortFlag::new(),
        ))
        .expect("submit A");
    handle
        .submit(make_toy_req(
            2,
            "tenant-b",
            prompt_b,
            6,
            History::Flat,
            AbortFlag::new(),
        ))
        .expect("submit B");
    handle
        .submit(make_toy_req(
            3,
            "tenant-c",
            prompt_a.clone(),
            8,
            History::Flat,
            abort_c.clone(),
        ))
        .expect("submit C");
    let bi_out = collect_toy_requests(&handle, &[1, 2, 3], Some((3, abort_c)));
    assert_eq!(bi_out[&1].0, expected_base_a);
    assert_eq!(bi_out[&2].0, expected_base_b);
    assert!(matches!(
        bi_out[&3].1,
        TerminalState::Aborted | TerminalState::Finished(FinishReason::Length)
    ));

    // Drive GPU pool pressure with 4 distinct 20-token prompts (tokens_per_page=8 -> each seals
    // 2 pages + 2 PerSeq slots = 8 pages + 8 slots on top of req 1's 1 page + 1 slot, strictly
    // exceeding the 7 usable GPU pages and 3 usable PerSeq slots so cold blocks spill to DRAM).
    for (idx, seed) in [3u32, 7, 11, 15].into_iter().enumerate() {
        let p: Vec<u32> = (0..20u32)
            .map(|k| (seed + k * 3) % cfg.vocab_size)
            .collect();
        handle
            .submit(make_toy_req(
                10 + idx as u64,
                "rl-tenant",
                p,
                6,
                History::Boundary {
                    turn_end_tokens: vec![8, 16],
                },
                AbortFlag::new(),
            ))
            .expect("submit DRAM spill pressure req");
    }
    let spill_out = collect_toy_requests(&handle, &[10, 11, 12, 13], None);
    for id in [10u64, 11, 12, 13] {
        assert_eq!(
            spill_out[&id].1,
            TerminalState::Finished(FinishReason::Length),
            "DRAM spill pressure request {id} must finish cleanly"
        );
    }

    let fx = ToyResilienceFixtures {
        cfg: &cfg,
        base_weights: &base_weights,
        refreshed_weights: &refreshed_weights,
        artifact_dir: &dir,
        initial_dir: &initial_dir,
        refreshed_dir: &refreshed_dir,
        bad_weight_dir: &bad_weight_dir,
        bad_staging_dir: &bad_staging_dir,
        ref_graph: &ref_verified,
        alt_graph: &alt_verified,
        bad_caps_graph: &bad_caps_verified,
        prompt_a: &prompt_a,
        expected_base_a: &expected_base_a,
        expected_refreshed_a: &expected_refreshed_a,
    };
    verify_toy_refresh_and_swap(&handle, &rt_ctrl, &fx, &clean_status);
    verify_toy_multi_wave_soak(&handle, &rt_ctrl, &fx, &clean_status);

    handle.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
