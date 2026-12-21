#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit single-GPU integration tests for `veriengine-runtime::cache_ops`:
//! - Non-blocking `step_reclaim_capacity` stall detection when all GPU blocks are pinned;
//! - Bounded `prepare_gpu_capacity` leaving innocent DRAM blocks intact under pinned GPU pressure;
//! - `evict_all_cold_pages_and_wipe_vmm` enforcing the all-empty VMM safety interlock with zero spin;
//! - `ensure_nvme_staging_slot` freeing a staging block even under tight `dram_frames == 1` + NVMe.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use veriengine_cuda::{
    CacheSession, CacheSessionConfig, CudaContext, Engine, EngineConfig, RankAssignment,
    StatePoolCapacity,
};
use veriengine_pool::{
    KeyNamespace, PAGED_ARENA, Pool, PoolConfig, StateSpec, TierKind, layout_fingerprint,
};
use veriengine_runtime::{
    ReclaimStepOutcome, ensure_nvme_staging_slot, evict_all_cold_pages_and_wipe_vmm,
    prepare_gpu_capacity, step_reclaim_capacity,
};
use veriengine_step::{
    Access, DType, DimExpr, ErrorCategory, KernelArg, ModuleKind, StateKind, StepBuilder,
    sha256_hex,
};
use veriengine_weights::{SafetensorsDir, write_safetensors};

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
    let dir = std::env::temp_dir().join(format!(
        "veriengine-runtime-cache-ops-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let (_cubin_path, cubin_sha) = compile_noop_cubin(&dir, &target_sm);

    let mut b = StepBuilder::new();
    let v_tok = b.var("n_tok", 16);
    let in_ids = b.input("in_ids", DType::U32, [v_tok]);
    let out_logits = b.output("out_logits", DType::F32, [DimExpr::from(v_tok), 4.into()]);
    let kv_cache = b.state(
        "kv_cache",
        StateKind::Paged {
            bytes_per_token: 1024,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let m0 = b.module(
        "m0",
        cubin_sha,
        "noop_step.cubin",
        ModuleKind::Cubin,
        target_sm,
    );
    let noop_op = b.op("noop_op", |o| {
        let ids = o.buf("ids", DType::U32, Access::In);
        let out = o.buf("out", DType::F32, Access::Out);
        let kv = o.state("kv", Access::InOut);
        o.kernel_1d(
            m0,
            "noop_step",
            1,
            32,
            vec![
                KernelArg::param(ids),
                KernelArg::param(out),
                KernelArg::param(kv),
            ],
        );
    });
    b.step_program("run_step", false, |p| {
        p.call(noop_op, |c| {
            c.buf(in_ids).buf(out_logits).state(kv_cache);
        });
    });
    let verified = b.verify().expect("verify noop graph");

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
    let mut session = CacheSession::open(
        engine.state_pools_arc(),
        CacheSessionConfig::new(1).with_nvme(&nvme_dir, 2),
    )
    .expect("open tight-dram/pinned stress session");
    let s0 = session
        .register_compute_stream(engine.compute_stream_ref())
        .expect("register compute stream");

    // 1. Seed 3 distinct cold pages through GPU -> DRAM(1) -> NVMe(2) cascade so DRAM
    //    is completely full (`published_blocks == 1`, `free_blocks == 0`) AND NVMe holds
    //    2 resident blocks.
    for tag in 1..=3u32 {
        let (mut lease, plan) = pool.lease(session.cache_mut(), 4).expect("lease seed page");
        engine
            .apply_copy_plan_async(&plan)
            .expect("apply seed copy plan");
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
            let _ = session.poll().expect("poll seed seal");
            std::thread::yield_now();
        }
        drop(ckpt);
        let _ = session.poll().expect("poll after drop ckpt");
        let evicted = evict_all_cold_pages_and_wipe_vmm(&mut session, &[0, 1, 2, 3], &[])
            .expect("evict cold pages and wipe VMM");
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
    engine
        .apply_copy_plan_async(&plan)
        .expect("apply pinned copy plan");
    assert_eq!(
        session
            .cache()
            .tier_stats(PAGED_ARENA, TierKind::Gpu)
            .expect("gpu stats")
            .free_blocks,
        0
    );

    // Non-blocking single-step reclamation reports Stalled immediately without blocking.
    let step_outcome = step_reclaim_capacity(&mut session, PAGED_ARENA, TierKind::Gpu, 4)
        .expect("step_reclaim_capacity");
    assert_eq!(step_outcome, ReclaimStepOutcome::Stalled);

    // Bounded prepare_gpu_capacity returns quickly (< 500ms) and leaves DRAM intact.
    let t0 = Instant::now();
    prepare_gpu_capacity(&mut session, 4, 0).expect("prepare_gpu_capacity");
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
    let wipe_err = evict_all_cold_pages_and_wipe_vmm(&mut session, &[0, 1, 2, 3], &[])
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
    let _ = session.poll().expect("poll after releasing pinned lease");
    ensure_nvme_staging_slot(&mut session, PAGED_ARENA).expect("ensure_nvme_staging_slot");
    assert_eq!(
        session
            .cache()
            .tier_stats(PAGED_ARENA, TierKind::Dram)
            .expect("dram stats after staging")
            .free_blocks,
        1,
        "ensure_nvme_staging_slot must free 1 staging slot even when dram_frames == 1"
    );
    session.shutdown().expect("shutdown cache session");

    let _ = fs::remove_dir_all(&dir);
}
