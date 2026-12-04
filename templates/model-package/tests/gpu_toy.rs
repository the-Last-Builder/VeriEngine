//! Explicit single-GPU end-to-end verification suite for the 2-layer exact-oracle Toy model.
//!
//! Covers:
//! 1. `eager` vs `CUDA Graph` byte-for-byte parity + exact `ToyOracle` numerical match
//!    across multi-page prompt ingestion, single-token steps, and `Pool::fork`;
//! 2. `load_over` step-boundary kernel hot swap with unchanged weight device pointers and 0 disk reads;
//! 3. `VeriCache` `with_gpu_read_batch_pipelined` 1-hop H2D roundtrip with per-page & per-slot SHA-256 parity;
//! 4. Load-time rejection of 1-byte `sha256` corruption and 1-parameter ABI width tampering.
//!
//! These tests NEVER skip silently when a GPU or `nvcc` is missing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use makos_contract::{ModelPackage, StepBatch, StepInputs};
use makos_cuda::{
    CudaContext, CudaError, Engine, EngineConfig, RankAssignment, RegisteredHostSlab,
    SafetensorsDir, StatePoolCapacity, Tensors, sha256_hex,
};
use makos_model_package_template::{
    BUF_LOGITS_OUT, KV_STATE_NAME, REC_STATE_NAME, TOY_GRAPH_NAME, TOY_STEP_PROGRAM,
    ToyKernelArtifact, ToyKernelBundle, ToyModelConfig, ToyModelPackage, ToyOracle, ToyWeights,
    build_alt_residual_candidate, build_toy_step_graph, pack_page_tables,
};
use makos_pool::{
    KeyNamespace, Pool, PoolConfig, PrefixHasher, layout_fingerprint, recommended_frame_size,
};
use makos_step::{
    DType, ErrorCategory, LaunchArg, ModuleKind, ScalarExpr, splice_and_verify, verify,
};
use vericache::{CpuOnlyRuntime, DefaultPolicy, NoTransport, StorageConfig, VeriCache};

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("makos-toy-gpu-{}-{tag}", std::process::id()));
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
        let verified = verify(pkg.build_reference_graphs()[TOY_GRAPH_NAME].clone()).unwrap();
        let mut engine = Engine::load(
            ctx.clone(),
            verified,
            &StatePoolCapacity::new(16, 4),
            &store,
            EngineConfig {
                artifact_roots: vec![dir.clone()],
                ranks: RankAssignment::single_gpu(),
                eager_mode: eager,
            },
        )
        .expect("load Toy engine");
        assert_eq!(
            engine.freed_derive_source_count(),
            1,
            "Derive must load and immediately free the temporary lm_head_src buffer"
        );

        let pool = Pool::new(PoolConfig::from_specs(&pkg.state_specs(), 16, 4).unwrap()).unwrap();
        let mut oracle = ToyOracle::new(cfg.clone(), weights.clone());
        let mut step_bytes = Vec::new();

        // Step 1: 10-token prompt crossing the 8-token KV page boundary.
        let (mut lease_a, plan_a) = pool.lease(24).unwrap();
        engine.resident().apply_copy_plan(&plan_a).unwrap();
        oracle.apply_copy_plan(&plan_a);
        let b1 = make_batch(
            &cfg,
            vec![1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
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
        lease_a.advance_filled(10).unwrap();
        step_bytes.push(out1);
        if mode_idx == 0 {
            oracle_outputs.push(ref1);
        }

        // Fork lease_a at length 10 -> lease_b (shares frozen page 0, copies partial page 1 + PerSeq slot).
        let (mut lease_b, fork_plan) = pool.fork(&mut lease_a, 10, 24).unwrap();
        engine.resident().apply_copy_plan(&fork_plan).unwrap();
        oracle.apply_copy_plan(&fork_plan);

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
        // Forked sequences feeding the same token must produce identical logits!
        let v = cfg.vocab_size as usize;
        assert_eq!(
            out2[..v * 4],
            out2[v * 4..],
            "forked sequences must match byte-for-byte"
        );
        lease_a.advance_filled(11).unwrap();
        lease_b.advance_filled(11).unwrap();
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

        if !eager {
            assert_eq!(
                engine.captured_graph_count(),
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
fn toy_load_over_preserves_weight_ptrs_zero_disk_reads_and_rejects_bad_artifacts() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_toy tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("load_over");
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
    let base_graph = build_toy_step_graph(&cfg, &base_bundle);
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
        },
    )
    .expect("load Toy engine");

    let disk_after_load = store.bytes_read_from_disk();
    assert!(
        disk_after_load > 0,
        "initial load must read weights from safetensors"
    );
    let weight_ptrs_before = engine.resident().weight_device_ptrs();
    let state_ptrs_before = engine.resident().state_device_ptrs();

    let pool = Pool::new(PoolConfig::from_specs(&pkg.state_specs(), 16, 4).unwrap()).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);
    let (mut lease, plan) = pool.lease(24).unwrap();
    engine.resident().apply_copy_plan(&plan).unwrap();
    oracle.apply_copy_plan(&plan);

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
    lease.advance_filled(6).unwrap();

    // Negative check 1: load_over with 1-byte corrupted sha256 must fail cleanly and leave engine intact!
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
    let bad_sha_graph = splice_and_verify(&base_graph, &bad_sha_cand).unwrap();
    let err_sha = engine
        .load_over(bad_sha_graph, std::slice::from_ref(&dir))
        .expect_err("corrupted sha256 must be rejected by load_over");
    assert_eq!(err_sha.category, ErrorCategory::KernelArtifact);

    // Negative check 2: load_over with tampered parameter width (U64 instead of U32) must fail via cuFuncGetParamInfo!
    let mut bad_abi_cand = build_alt_residual_candidate(&cfg, &alt_art);
    bad_abi_cand.implementation.launches[0].args[3] = LaunchArg::Scalar {
        expr: ScalarExpr::mul_const(ScalarExpr::var("tokens"), u64::from(cfg.hidden_size)),
        dtype: DType::U64, // kernel expects uint32_t (4 bytes)!
    };
    let bad_abi_graph = splice_and_verify(&base_graph, &bad_abi_cand).unwrap();
    let err_abi = engine
        .load_over(bad_abi_graph, std::slice::from_ref(&dir))
        .expect_err("tampered param width must be rejected by cuFuncGetParamInfo");
    assert_eq!(err_abi.category, ErrorCategory::KernelArtifact);
    assert!(err_abi.to_string().contains("param[3]"));

    // Negative check 3: structural state-layout change must be rejected by load_over.
    let mut structural_cfg = cfg.clone();
    structural_cfg.tokens_per_page = 16;
    let bad_struct_graph = verify(build_toy_step_graph(&structural_cfg, &base_bundle)).unwrap();
    let err_struct = engine
        .load_over(bad_struct_graph, std::slice::from_ref(&dir))
        .expect_err("changed state spec must be rejected by load_over");
    assert_eq!(err_struct.category, ErrorCategory::Verify);

    // Negative check 4: modified load-time Derive initialization (changing `derive_head_scale`)
    // must be rejected by load_over so derived weights are never silently reused with stale values.
    let mut bad_derive_cfg = cfg.clone();
    bad_derive_cfg.derive_head_scale = 1.0;
    let bad_derive_graph = verify(build_toy_step_graph(&bad_derive_cfg, &base_bundle)).unwrap();
    let err_derive = engine
        .load_over(bad_derive_graph, std::slice::from_ref(&dir))
        .expect_err("modified Derive program must be rejected by load_over");
    assert_eq!(err_derive.category, ErrorCategory::Verify);

    // Atomicity check: after 4 rejected load_over attempts, the original profile must still run
    // cleanly and match the exact oracle!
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
    lease.advance_filled(7).unwrap();

    // Capture gen-1 handles prior to valid load_over so we can verify stale handles are rejected.
    let stale_prog = engine.program_handle(TOY_STEP_PROGRAM).unwrap();
    let stale_buf = engine.buffer_handle(BUF_LOGITS_OUT).unwrap();
    let stale_var = engine.var_handle("tokens").unwrap();

    // Valid step-boundary `load_over` with alternate residual_add kernel!
    let good_cand = build_alt_residual_candidate(&cfg, &alt_art);
    let spliced = splice_and_verify(&base_graph, &good_cand).unwrap();
    engine
        .load_over(spliced, std::slice::from_ref(&dir))
        .expect("valid load_over must succeed");

    // Verify stale gen-1 ProgramHandle / BufferHandle / VarHandle are rejected after load_over.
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

    // Gate assertions: identical weight & VMM state addresses, and ZERO additional disk reads!
    assert_eq!(
        engine.resident().weight_device_ptrs(),
        weight_ptrs_before,
        "load_over must preserve every resident weight device address"
    );
    assert_eq!(
        engine.resident().state_device_ptrs(),
        state_ptrs_before,
        "load_over must preserve every VMM state pool address"
    );
    assert_eq!(
        store.bytes_read_from_disk(),
        disk_after_load,
        "load_over must read 0 bytes from disk"
    );

    // Continue next step after load_over using preserved KV + PerSeq state -> must match exact oracle!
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
    lease.advance_filled(8).unwrap();

    // Valid full step-module replacement via `load_over`: swap the ENTIRE `toy_mod` binary from
    // `toy_kernels.cubin` to `libtoy_kernels.so` (different sha256 & kind) while keeping
    // `toy_init_mod` unchanged -> must succeed with identical pointers and 0 disk reads!
    let so_bundle = ToyKernelBundle {
        init: init_art,
        step: so_art,
    };
    let verified_so = verify(build_toy_step_graph(&cfg, &so_bundle)).unwrap();
    engine
        .load_over(verified_so, std::slice::from_ref(&dir))
        .expect("recompiled step module with unchanged init module must load_over cleanly");
    assert_eq!(engine.resident().weight_device_ptrs(), weight_ptrs_before);
    assert_eq!(engine.resident().state_device_ptrs(), state_ptrs_before);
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
    let verified = verify(pkg.build_reference_graphs()[TOY_GRAPH_NAME].clone()).unwrap();
    let mut engine = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::new(16, 4),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
        },
    )
    .expect("load Toy engine");

    let specs = pkg.state_specs();
    let frame_size = recommended_frame_size(&specs).unwrap();
    assert_eq!(frame_size, 4096);
    let fp = layout_fingerprint(&specs, "toy-f32-ref").unwrap();
    let ns = KeyNamespace::new("tenant-gpu-gate", fp).unwrap();

    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap()).unwrap();
    let mut oracle = ToyOracle::new(cfg.clone(), weights);

    // 1. Run 32-token prompt (= 4 full KV pages of 8 tokens each + 1 PerSeq slot).
    //    With a 6-frame VeriCache Host DRAM slab (`half_dram = 3`), hydrating 4 KV pages forces
    //    `with_gpu_read_batch_pipelined` across 2 overlapping chunks (`slot 0` and `slot 1`)!
    let prompt_tokens: Vec<u32> = (1..=32).collect();
    let (mut lease_orig, plan_orig) = pool.lease(40).unwrap();
    engine.resident().apply_copy_plan(&plan_orig).unwrap();
    oracle.apply_copy_plan(&plan_orig);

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
    lease_orig.advance_filled(32).unwrap();

    // Compute reference next-token output directly from `lease_orig` BEFORE offloading.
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

    // Lease a clean second prompt at length 32 so `rec_slot` is at exact length 32 before offload.
    drop(lease_orig);
    let (mut lease_src, plan_src) = pool.lease(40).unwrap();
    engine.resident().apply_copy_plan(&plan_src).unwrap();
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
    lease_src.advance_filled(32).unwrap();

    let src_pages: Vec<u32> = lease_src.page_table()[..4].to_vec();
    let src_slot = lease_src.slot_id().unwrap();

    let (orig_page_shas, orig_slot_sha, page_bytes, slot_bytes) = {
        let kv_pool = engine.resident().state(KV_STATE_NAME).unwrap();
        let rec_pool = engine.resident().state(REC_STATE_NAME).unwrap();
        let orig_page_shas: Vec<String> = src_pages
            .iter()
            .map(|&pid| sha256_hex(&kv_pool.read_page_to_host(pid).unwrap()))
            .collect();
        let orig_slot_sha = sha256_hex(&rec_pool.read_slot_to_host(src_slot).unwrap());
        let page_bytes = kv_pool.page_span(src_pages[0]).unwrap().1 as u64;
        let slot_bytes = rec_pool.slot_span(src_slot).unwrap().1 as u64;
        (orig_page_shas, orig_slot_sha, page_bytes, slot_bytes)
    };

    // Derive deterministic VeriCache ObjectKeys per page (streaming PrefixHasher) + PerSeq slot.
    let mut hasher = PrefixHasher::new();
    let mut page_keys = Vec::new();
    for page_idx in 0..4usize {
        hasher.update_tokens(&prompt_tokens[page_idx * 8..(page_idx + 1) * 8]);
        let keys = ns
            .chunk_keys_for_paged_page(
                KV_STATE_NAME,
                hasher.digest(),
                page_idx as u64,
                page_bytes,
                frame_size,
            )
            .unwrap();
        page_keys.extend(keys);
    }
    let slot_keys = ns
        .chunk_keys_for_per_seq_slot(REC_STATE_NAME, hasher.digest(), 32, slot_bytes, frame_size)
        .unwrap();

    // Run VeriCache Host DRAM session (6 frames -> half_dram = 3, forcing multi-chunk slot 0 + slot 1
    // double-buffered pipelining when hydrating 4 KV pages) with scoped unwind-safe pinning!
    let resident = engine.resident_arc();
    let vc_cfg = StorageConfig::new(0, frame_size, 6);
    VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
        vc_cfg,
        Vec::new(),
        DefaultPolicy::default(),
        |cache| {
            let region = cache.host_slab_region();
            assert_eq!(region.frame_size, frame_size);
            assert_eq!(region.num_frames, 6);
            assert!(!cache.is_host_pinned());
            assert!(
                !RegisteredHostSlab::is_cuda_registered_host_ptr(
                    resident.context(),
                    region.base_addr,
                )
                .expect("query pointer attribute before pin")
            );

            // Verify scoped pin cleans up cleanly on early `Err` return (unregistered + flag reset).
            let err_exit: Result<(), CudaError> = resident.with_pinned_vericache_host_slab(cache, |pinned_cache| {
                assert!(pinned_cache.is_host_pinned());
                assert!(
                    RegisteredHostSlab::is_cuda_registered_host_ptr(
                        resident.context(),
                        region.base_addr,
                    )
                    .expect("query pointer attribute while pinned")
                );
                Err(CudaError::caller_api("test", "ok", "forced_err", "verify scoped unwind cleanup"))
            });
            assert_eq!(err_exit.unwrap_err().category, ErrorCategory::CallerApi);
            assert!(!cache.is_host_pinned());
            assert!(
                !RegisteredHostSlab::is_cuda_registered_host_ptr(
                    resident.context(),
                    region.base_addr,
                )
                .expect("query pointer attribute after error-path unpin")
            );

            // Full publish -> wipe -> multi-chunk 1-hop pipelined H2D hydrate -> compute step inside pin scope.
            resident
                .with_pinned_vericache_host_slab(cache, |pinned_cache| {
                    assert!(pinned_cache.is_host_pinned());
                    let dup_err = resident
                        .with_pinned_vericache_host_slab(pinned_cache, |_| Ok(()))
                        .expect_err("nested double-pin must be rejected");
                    assert_eq!(dup_err.category, ErrorCategory::CallerApi);
                    assert!(
                        RegisteredHostSlab::is_cuda_registered_host_ptr(
                            resident.context(),
                            region.base_addr,
                        )
                        .expect("query pointer attribute while pinned"),
                        "CUDA driver must report VeriCache Host DRAM slab as registered pinned host memory"
                    );

                    // Publish 4 KV pages + 1 PerSeq slot via pinned D2H into VeriCache Host DRAM.
                    let pub_pages = resident
                        .publish_pages_to_vericache(pinned_cache, KV_STATE_NAME, &src_pages, &page_keys)
                        .expect("publish KV pages to VeriCache");
                    assert_eq!(pub_pages, page_keys.len());
                    let pub_slot = resident
                        .publish_per_seq_slot_to_vericache(
                            pinned_cache,
                            REC_STATE_NAME,
                            src_slot,
                            &slot_keys,
                        )
                        .expect("publish PerSeq slot to VeriCache");
                    assert_eq!(pub_slot, slot_keys.len());

                    // Explicitly wipe GPU source pages & slot, then release `lease_src`.
                    {
                        let kv_pool = resident.state(KV_STATE_NAME).unwrap();
                        let rec_pool = resident.state(REC_STATE_NAME).unwrap();
                        resident
                            .with_transfer_stream(|stream| {
                                for &pid in &src_pages {
                                    kv_pool.zero_page_async(pid, stream)?;
                                }
                                rec_pool.zero_slot_async(src_slot, stream)?;
                                stream.synchronize()
                            })
                            .unwrap();
                    }
                    drop(lease_src);

                    // Reserve destination pages/slot via Pool::begin_hydrate typestate.
                    let (hydrating, hyd_plan) = pool.begin_hydrate(None, 32, 40).unwrap();
                    resident.apply_copy_plan(&hyd_plan).unwrap();
                    let dst_pages = hydrating.destination_pages().to_vec();
                    let dst_slot = hydrating
                        .destination_slot()
                        .expect("PerSeq destination slot");
                    assert_eq!(dst_pages.len(), 4);

                    // Multi-chunk 1-hop pipelined H2D hydration (chunk 0 on slot 0, chunk 1 on slot 1)!
                    let page_hits = resident
                        .hydrate_pages_from_vericache(
                            pinned_cache,
                            KV_STATE_NAME,
                            &dst_pages,
                            &page_keys,
                        )
                        .expect("hydrate KV pages via with_gpu_read_batch_pipelined");
                    assert!(page_hits.iter().all(|h| h.is_some()));

                    let slot_hits = resident
                        .hydrate_per_seq_slot_from_vericache(
                            pinned_cache,
                            REC_STATE_NAME,
                            dst_slot,
                            &slot_keys,
                        )
                        .expect("hydrate PerSeq slot via with_gpu_read_batch_pipelined");
                    assert!(slot_hits.iter().all(|h| h.is_some()));

                    // Verify exact per-page and per-slot SHA-256 directly from hydrated GPU VMM memory!
                    {
                        let kv_pool = resident.state(KV_STATE_NAME).unwrap();
                        let rec_pool = resident.state(REC_STATE_NAME).unwrap();
                        let hydrated_page_shas: Vec<String> = dst_pages
                            .iter()
                            .map(|&pid| sha256_hex(&kv_pool.read_page_to_host(pid).unwrap()))
                            .collect();
                        let hydrated_slot_sha =
                            sha256_hex(&rec_pool.read_slot_to_host(dst_slot).unwrap());
                        assert_eq!(
                            hydrated_page_shas, orig_page_shas,
                            "every hydrated KV page SHA-256 must match original GPU page exactly"
                        );
                        assert_eq!(
                            hydrated_slot_sha, orig_slot_sha,
                            "hydrated PerSeq slot SHA-256 must match original GPU slot exactly"
                        );
                    }

                    // Transition Hydrating -> Lease and run next token step while slab remains pinned
                    // (proving Arc<ResidentResources> decouples VeriCache transfers from &mut Engine)!
                    let lease_hydrated = hydrating.finish();
                    let b_next_hyd = make_batch(
                        &cfg,
                        vec![27],
                        vec![32],
                        vec![0],
                        vec![33],
                        vec![1],
                        &[lease_hydrated.page_table()],
                        vec![lease_hydrated.slot_id().unwrap()],
                    );
                    let hydrated_next_logits_bytes = run_engine_step(&pkg, &mut engine, &b_next_hyd);
                    assert_eq!(
                        hydrated_next_logits_bytes, expected_next_logits_bytes,
                        "post-hydration next-token logits must match continuous GPU run byte-for-byte"
                    );
                    Ok(())
                })
                .expect("scoped pinned VeriCache 1-hop H2D roundtrip must succeed");

            assert!(!cache.is_host_pinned());
            assert!(
                !RegisteredHostSlab::is_cuda_registered_host_ptr(
                    resident.context(),
                    region.base_addr,
                )
                .expect("query pointer attribute after unpin"),
                "CUDA driver must report VeriCache Host DRAM slab unregistered after scoped unpin"
            );
            Ok(())
        },
    )
    .expect("VeriCache 1-hop H2D roundtrip session must succeed");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn toy_verify_record_test_and_64b_span_diff_pinpoints_tampered_call() {
    use makos_cli::{GpuModelSide, GpuSpanDiffSide, ModelRuntimeBundle, ModelTokenizer};
    use makos_verify::{
        ChatMessage, CorpusTier, E2eEvalConfig, RecordConfig, RecordSampling, SpanDiffConfig,
        Verdict, VerifyError, evaluate_e2e_logits, load_builtin_corpus, read_baseline_parquet,
        record_baseline, run_span_diff, write_baseline_parquet,
    };

    struct ToyTestTokenizer {
        vocab_size: usize,
        eos: [u32; 1],
    }

    impl ModelTokenizer for ToyTestTokenizer {
        fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, VerifyError> {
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

        fn encode_text(&self, text: &str) -> Result<Vec<u32>, VerifyError> {
            let modulo = self.vocab_size - 1;
            Ok(text
                .bytes()
                .take(12)
                .map(|b| ((b as usize % modulo) + 1) as u32)
                .collect())
        }

        fn decode_tokens(&self, tokens: &[u32]) -> Result<String, VerifyError> {
            Ok(format!("{tokens:?}"))
        }

        fn eos_token_ids(&self) -> &[u32] {
            &self.eos
        }

        fn vocab_size(&self) -> usize {
            self.vocab_size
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
    let base_graph = build_toy_step_graph(&cfg, &bundle_kernels);
    let verified_base = verify(base_graph.clone()).unwrap();

    let runtime_bundle = ModelRuntimeBundle {
        package: Box::new(pkg),
        tokenizer: Box::new(ToyTestTokenizer {
            vocab_size: cfg.vocab_size as usize,
            eos: [0],
        }),
        default_graph_name: TOY_GRAPH_NAME.to_owned(),
        weights_path: st_path,
        artifact_roots: vec![dir.clone()],
        layout_tag: "toy-f32-ref".to_owned(),
        max_batch_tokens: cfg.max_batch_tokens as usize,
        max_batch_seqs: cfg.max_batch_seqs as usize,
        kv_pool_pages: 32,
        per_seq_slots: 8,
        state_dtypes: BTreeMap::from([
            (KV_STATE_NAME.to_owned(), DType::F32),
            (REC_STATE_NAME.to_owned(), DType::F32),
        ]),
        device_ordinal: 0,
    };

    // 1. Record frozen Parquet baseline over built-in smoke corpus (16 conversations).
    let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
    let prompts: Vec<Vec<u32>> = corpus
        .entries
        .iter()
        .map(|e| {
            runtime_bundle
                .tokenizer
                .encode_conversation(&e.messages)
                .unwrap()
        })
        .collect();
    let mut ref_side = GpuModelSide::load(&runtime_bundle, Some(verified_base.clone()), false)
        .expect("load Toy GpuModelSide");
    let rec = record_baseline(
        &mut ref_side,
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
    let pq_path = dir.join("toy_smoke.parquet");
    let pq_sha = write_baseline_parquet(&pq_path, &rec.baseline).unwrap();
    let (loaded_baseline, _) = read_baseline_parquet(&pq_path, Some(&pq_sha)).unwrap();

    // 2. Equivalent alternate residual kernel -> e2e-logits PASS!
    let alt_cand = build_alt_residual_candidate(&cfg, &alt_art);
    let verified_alt = splice_and_verify(&base_graph, &alt_cand).unwrap();
    let mut alt_side = GpuModelSide::load(&runtime_bundle, Some(verified_alt), false).unwrap();
    let alt_eval =
        evaluate_e2e_logits(&mut alt_side, &loaded_baseline, &E2eEvalConfig::default()).unwrap();
    assert_eq!(
        alt_eval.verdict,
        Verdict::Pass,
        "equivalent alternate kernel must pass e2e-logits"
    );

    // 3. Tamper 1 scalar constant (`inv_sqrt_d`) inside `paged_attn` launch 1 (`toy_paged_attn`, call index 2)!
    let mut tampered_graph = base_graph.clone();
    let attn_op = tampered_graph.ops.get_mut("paged_attn").unwrap();
    let last_arg = attn_op.implementation.launches[1].args.last_mut().unwrap();
    *last_arg = LaunchArg::const_f32(3.5);
    let verified_tampered = verify(tampered_graph).unwrap();

    let mut bad_side =
        GpuModelSide::load(&runtime_bundle, Some(verified_tampered.clone()), false).unwrap();
    let bad_eval =
        evaluate_e2e_logits(&mut bad_side, &loaded_baseline, &E2eEvalConfig::default()).unwrap();
    assert_eq!(
        bad_eval.verdict,
        Verdict::Fail,
        "tampered paged_attn scale must fail e2e-logits"
    );

    // 4. 64B write-set Span differential replay swaps A -> B via load_over (0 disk reads)
    //    and accurately pinpoints call index 2 (`paged_attn`)!
    let mut diff_side = GpuSpanDiffSide::new(
        &runtime_bundle,
        verified_base,
        verified_tampered,
        &[1, 5, 9, 13, 17, 21],
        &[],
    )
    .expect("initialize GpuSpanDiffSide");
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

    let _ = fs::remove_dir_all(&dir);
}
