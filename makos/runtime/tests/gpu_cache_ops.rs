#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit single-GPU integration tests for `makos-runtime::cache_ops`:
//! - Non-blocking `step_reclaim_capacity` stall detection when all GPU blocks are pinned;
//! - Bounded `prepare_gpu_capacity` leaving innocent DRAM blocks intact under pinned GPU pressure;
//! - `evict_all_cold_pages_and_wipe_vmm` enforcing the all-empty VMM safety interlock with zero spin;
//! - `ensure_nvme_staging_slot` freeing a staging block even under tight `dram_frames == 1` + NVMe.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use makos_cuda::{
    CudaContext, Engine, EngineConfig, RankAssignment, ResidentCacheConfig, SafetensorsDir,
    StatePoolCapacity, sha256_hex, write_safetensors,
};
use makos_pool::{
    KeyNamespace, PAGED_ARENA, Pool, PoolConfig, StateSpec, TierKind, layout_fingerprint,
};
use makos_runtime::{
    ReclaimStepOutcome, ensure_nvme_staging_slot, evict_all_cold_pages_and_wipe_vmm,
    prepare_gpu_capacity, step_reclaim_capacity,
};
use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, ErrorCategory, InputRole,
    LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam,
    OutputRole, ParamAccess, ParamKind, ProgramDecl, ProgramKind, ScalarExpr, StateDecl, StateKind,
    StepBuilder,
};

const NOOP_KERNEL_CU: &str = r#"
#include <stdint.h>
extern "C" __global__ void noop_step(
    const uint32_t* ids,
    float* out,
    uint8_t* kv
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = (float)ids[0] + (float)kv[0];
    }
}
"#;

fn compile_noop_cubin(dir: &Path, target_sm: &str) -> (PathBuf, String) {
    let cu_path = dir.join("noop_step.cu");
    let cubin_path = dir.join("noop_step.cubin");
    fs::write(&cu_path, NOOP_KERNEL_CU).expect("write noop_step.cu");
    let status = Command::new("nvcc")
        .arg(format!("-arch={target_sm}"))
        .arg("-cubin")
        .arg("-o")
        .arg(&cubin_path)
        .arg(&cu_path)
        .status()
        .expect("invoke nvcc");
    assert!(status.success(), "nvcc failed to compile noop_step.cubin");
    let sha = sha256_hex(&fs::read(&cubin_path).expect("read noop_step.cubin"));
    (cubin_path, sha)
}

#[test]
fn cache_ops_tight_dram_nvme_and_pinned_gpu_non_spinning_reclamation() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_cache_ops");
    let target_sm = ctx.sm_tag();
    let dir = std::env::temp_dir().join(format!("makos-runtime-cache-ops-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let (_cubin_path, cubin_sha) = compile_noop_cubin(&dir, &target_sm);

    let verified = StepBuilder::new()
        .var("n_tok", 16)
        .buffer(
            "in_ids",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::TokenIds),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                export: false,
            },
        )
        .buffer(
            "out_logits",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 16),
                export: false,
            },
        )
        .state(
            "kv_cache",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 1024,
                    tokens_per_page: 4,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m0",
            ModuleDecl {
                sha256: cubin_sha,
                source: "noop_step.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm,
            },
        )
        .op(
            "noop_op",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "ids".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                    OpParam {
                        name: "kv".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "noop_step".to_owned(),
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
                                name: "ids".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "kv".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "run_step",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: Some(BatchRole {
                        tokens_var: "n_tok".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "noop_op".to_owned(),
                    args: BTreeMap::from([
                        (
                            "ids".to_owned(),
                            CallArg::Buffer {
                                name: "in_ids".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "out".to_owned(),
                            CallArg::Buffer {
                                name: "out_logits".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "kv".to_owned(),
                            CallArg::State {
                                name: "kv_cache".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .verify()
        .expect("verify noop graph");

    let st_path = dir.join("empty.safetensors");
    write_safetensors(&st_path, &BTreeMap::new()).expect("write empty safetensors");
    let store = SafetensorsDir::open(&st_path).expect("open empty safetensors");
    let engine = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::new(4, 0),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: true,
            ..EngineConfig::default()
        },
    )
    .expect("load Engine");

    let specs = vec![StateSpec::Paged {
        name: "kv_cache".to_owned(),
        bytes_per_token: 1024,
        tokens_per_page: 4,
    }];
    let fp = layout_fingerprint(&specs, "cache-ops-test").expect("fingerprint");
    let ns = KeyNamespace::new("tenant-cache-ops", fp).expect("namespace");
    let pool =
        Pool::new(PoolConfig::from_specs(&specs, 4, 0).expect("pool cfg"), ns).expect("build Pool");

    let nvme_dir = dir.join("tight_nvme");
    fs::create_dir_all(&nvme_dir).expect("create tight nvme dir");
    let resident = engine.resident_arc();

    resident
        .with_cache_session(
            ResidentCacheConfig::new(1).with_nvme(&nvme_dir, 2),
            |session| {
                let s0 = session.register_engine_compute_stream(&engine)?;

                // 1. Seed 3 distinct cold pages through GPU -> DRAM(1) -> NVMe(2) cascade so DRAM
                //    is completely full (`published_blocks == 1`, `free_blocks == 0`) AND NVMe holds
                //    2 resident blocks.
                for tag in 1..=3u32 {
                    let (mut lease, plan) =
                        pool.lease(session.cache_mut(), 4).expect("lease seed page");
                    engine.apply_copy_plan_async(&plan)?;
                    lease
                        .advance_filled_tokens(&[tag, tag + 10, tag + 20, tag + 30])
                        .expect("advance 4 tokens");
                    let ckpt = pool
                        .retire(session.cache_mut(), lease, 4, Some(s0))
                        .expect("retire seed page");
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while !ckpt.is_published() {
                        assert!(
                            Instant::now() < deadline,
                            "timed out sealing seed page {tag}"
                        );
                        let _ = session.poll()?;
                        std::thread::yield_now();
                    }
                    drop(ckpt);
                    let _ = session.poll()?;
                    let evicted = evict_all_cold_pages_and_wipe_vmm(session, &[0, 1, 2, 3], &[])?;
                    assert!(evicted >= 1);
                }

                let dram_stats = session
                    .cache()
                    .tier_stats(PAGED_ARENA, TierKind::Dram)
                    .expect("dram stats");
                let nvme_stats = session
                    .cache()
                    .tier_stats(PAGED_ARENA, TierKind::Nvme)
                    .expect("nvme stats");
                assert_eq!(dram_stats.published_blocks, 1);
                assert_eq!(dram_stats.free_blocks, 0);
                assert!(
                    nvme_stats.published_blocks >= 1,
                    "expected >= 1 block spilled to NVMe, got {nvme_stats:?}"
                );

                // 2. Pin ALL 4 GPU pages via an active lease (`free_blocks == 0`, all pinned).
                let (pinned_lease, plan) = pool
                    .lease(session.cache_mut(), 16)
                    .expect("lease all 4 GPU pages");
                engine.apply_copy_plan_async(&plan)?;
                assert_eq!(
                    session
                        .cache()
                        .tier_stats(PAGED_ARENA, TierKind::Gpu)
                        .expect("gpu stats")
                        .free_blocks,
                    0
                );

                // Non-blocking single-step reclamation reports Stalled immediately without blocking.
                let step_outcome = step_reclaim_capacity(session, PAGED_ARENA, TierKind::Gpu, 4)?;
                assert_eq!(step_outcome, ReclaimStepOutcome::Stalled);

                // Bounded prepare_gpu_capacity returns quickly (< 500ms) and leaves DRAM intact.
                let t0 = Instant::now();
                prepare_gpu_capacity(session, 4, 0)?;
                assert!(
                    t0.elapsed() < Duration::from_millis(500),
                    "prepare_gpu_capacity spun on pinned GPU blocks: {:?}",
                    t0.elapsed()
                );
                assert_eq!(
                    session
                        .cache()
                        .tier_stats(PAGED_ARENA, TierKind::Dram)
                        .expect("dram stats after prepare")
                        .published_blocks,
                    1,
                    "prepare_gpu_capacity must not spill DRAM when all GPU victims are pinned"
                );

                // evict_all_cold_pages_and_wipe_vmm returns CudaDriver interlock error quickly.
                let t1 = Instant::now();
                let wipe_err = evict_all_cold_pages_and_wipe_vmm(session, &[0, 1, 2, 3], &[])
                    .expect_err("pinned GPU pages must fail safety interlock");
                assert_eq!(wipe_err.category, ErrorCategory::CudaDriver);
                assert!(
                    t1.elapsed() < Duration::from_millis(500),
                    "evict_all_cold_pages_and_wipe_vmm spun on pinned GPU blocks: {:?}",
                    t1.elapsed()
                );

                // 3. Release GPU lease and verify ensure_nvme_staging_slot frees 1 DRAM slot even
                //    when `dram_frames == 1`!
                drop(pinned_lease);
                let _ = session.poll()?;
                ensure_nvme_staging_slot(session, PAGED_ARENA)?;
                assert_eq!(
                    session
                        .cache()
                        .tier_stats(PAGED_ARENA, TierKind::Dram)
                        .expect("dram stats after staging")
                        .free_blocks,
                    1,
                    "ensure_nvme_staging_slot must free 1 staging slot even when dram_frames == 1"
                );
                Ok(())
            },
        )
        .expect("cache_ops tight-dram/pinned stress session");

    let _ = fs::remove_dir_all(&dir);
}
