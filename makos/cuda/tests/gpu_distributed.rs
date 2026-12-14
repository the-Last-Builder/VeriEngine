#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit multi-GPU and Hopper-feature integration tests for `makos-cuda`.
//!
//! Covers:
//! 1. Multi-process `libnccl.so.2` (`dlopen`) collectives (`AllReduce`, `Broadcast`, `AllGather`,
//!    `ReduceScatter`, `AllToAll`, `RingSendRecv`) and grouped bidirectional P2P `Send`/`Recv`
//!    in eager mode and 100-step captured CUDA Graph replay;
//! 2. Cross-process `SCM_RIGHTS` POSIX-FD exportable CUDA VMM `BufferKind::Peer` direct loads and
//!    forbidden `LDGMC`/multicast SASS rejection on peer ops;
//! 3. `cuMulticast*` NVLS `BufferKind::Multicast` end-to-end with `verikernel compile`
//!    `.vkcert.json` provenance admission (positive + missing/tampered negative) and `swap_graph`
//!    multicast VA preservation;
//! 4. Hopper FP8 `cuBLASLt` (`scale_a`/`scale_b`/`fast_accum`) and canonical-`M` bitwise
//!    `batch_invariant` output equality across `M = 1, 8, 32`;
//! 5. Dynamic `TensorMapDecl` symbolic dimension updates across bucketed CUDA Graph captures.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use makos_cuda::debug::EngineDebug;
use makos_cuda::{
    CudaContext, EmptyTensors, Engine, EngineConfig, RankAssignment, StatePoolCapacity,
    UnixGroupBootstrap,
};
use makos_step::{
    Access, CollectiveOp, DType, DimExpr, ErrorCategory, KernelArg, ModuleKind, OpResource,
    ResourceSlice, StepBuilder, SwizzleMode, TensorMapDecl, VerifiedStepGraph, sha256_hex,
};
use makos_weights::WeightBindings;

const WORKER_ROLE_ENV: &str = "MAKOS_DIST_WORKER_ROLE";
const WORKER_RANK_ENV: &str = "MAKOS_DIST_RANK";
const WORKER_DIR_ENV: &str = "MAKOS_DIST_WORK_DIR";
const BOOTSTRAP_TIMEOUT: Duration = Duration::from_secs(30);

const PEER_AND_EPILOGUE_CU: &str = r#"
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void peer_combine_f32(
    const float* const* peer_ptrs,
    float* out_y,
    uint32_t rank,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        uint32_t remote = 1u - rank;
        float local_v = peer_ptrs[rank][i];
        float remote_v = peer_ptrs[remote][i];
        out_y[i] = local_v + 10.0f * remote_v;
    }
}

extern "C" __global__ void scale_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    uint32_t count,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * scale);
    }
}
"#;

const FORBIDDEN_MULTIMEM_PTX: &str = r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry bad_peer_multimem(
    .param .u64 p_peer_tbl,
    .param .u64 p_out
)
{
    .reg .f32 %f<2>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [p_peer_tbl];
    ld.param.u64 %rd1, [p_out];
    ld.global.u64 %rd2, [%rd0];
    multimem.ld_reduce.relaxed.sys.global.add.f32 %f0, [%rd2];
    st.global.f32 [%rd1], %f0;
    ret;
}
"#;

const DYNAMIC_TMA_CU: &str = r#"
#include <cuda.h>
#include <stdint.h>

extern "C" __global__ void tma_copy_2d_f32(
    const __grid_constant__ CUtensorMap tm,
    float* out
) {
    __shared__ alignas(128) float smem[256];
    __shared__ alignas(8) uint64_t mbar;
    uint32_t tid = threadIdx.x;
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mbar_ptr));
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t x_coord = 0u;
        uint32_t y_coord = blockIdx.x * 16u;
        asm volatile(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], 1024;\n\t"
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%1], [%2, {%3, %4}], [%0];\n\t"
            :: "r"(mbar_ptr), "r"(smem_ptr), "l"(&tm), "r"(x_coord), "r"(y_coord) : "memory");
    }
    uint32_t done = 0u;
    while (!done) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], 0;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t"
            "}\n\t"
            : "=r"(done) : "r"(mbar_ptr) : "memory");
    }
    __syncthreads();
    uint32_t base = blockIdx.x * 256u;
    for (uint32_t i = tid; i < 256u; i += blockDim.x) {
        out[base + i] = smem[i];
    }
}
"#;

const NVLS_W2_PTX: &str = r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_nvls_allreduce_bf16_w2(
    .param .u64 p_x_mc,
    .param .u64 p_out_mc,
    .param .u32 n,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mc_cnt,
    .param .u64 p_cnt_local
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<14>;

    ld.param.u64 %rd0, [p_x_mc];
    ld.param.u64 %rd1, [p_out_mc];
    ld.param.u32 %r0, [p_rank];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd3, [p_mc_cnt];
    ld.param.u64 %rd4, [p_cnt_local];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd2, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u32 %r3, [%rd6];
    add.u32 %r4, %r3, 1;
    add.u32 %r5, %r3, 2;
    mul.lo.u32 %r6, %r4, 2;
    mul.lo.u32 %r7, %r5, 2;

    bar.sync 0;
    setp.eq.u32 %p0, %r2, 0;
    @!%p0 bra L_ENTRY_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_ENTRY:
    ld.acquire.sys.global.u32 %r8, [%rd8];
    sub.u32 %r9, %r8, %r6;
    setp.lt.s32 %p1, %r9, 0;
    @%p1 bra L_SPIN_ENTRY;
L_ENTRY_DONE:
    bar.sync 0;

    mul.lo.u32 %r10, %r1, 512;
    mad.lo.u32 %r11, %r0, 256, %r10;
    mad.lo.u32 %r12, %r2, 8, %r11;
    mul.wide.u32 %rd9, %r12, 2;
    add.u64 %rd10, %rd0, %rd9;
    add.u64 %rd11, %rd1, %rd9;
    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%r13, %r14, %r15, %r16}, [%rd10];
    multimem.st.relaxed.sys.global.v4.bf16x2 [%rd11], {%r13, %r14, %r15, %r16};

    bar.sync 0;
    @!%p0 bra L_EXIT_DONE;
    multimem.red.release.sys.global.add.u32 [%rd7], 1;
L_SPIN_EXIT:
    ld.acquire.sys.global.u32 %r17, [%rd8];
    sub.u32 %r18, %r17, %r7;
    setp.lt.s32 %p2, %r18, 0;
    @%p2 bra L_SPIN_EXIT;
    st.global.u32 [%rd6], %r5;
L_EXIT_DONE:
    bar.sync 0;
    fence.proxy.alias;
    ret;
}
"#;

const NVLS_W2_SPEC_JSON: &str = r#"{
  "op_name": "nvls_allreduce_bf16_w2",
  "dims": {
    "N": { "min": 512, "max": 512, "eq": 512, "multiple_of": 512 },
    "W": { "min": null, "max": null, "eq": 2, "multiple_of": null }
  },
  "params": [
    {
      "kind": "buffer",
      "name": "x",
      "dtype": "bf16",
      "shape": ["W", "N"],
      "access": "in",
      "null_slot_protected": false,
      "value_range": { "min": -4.0, "max": 4.0 }
    },
    {
      "kind": "buffer",
      "name": "out",
      "dtype": "bf16",
      "shape": ["W", "N"],
      "access": "out",
      "null_slot_protected": false
    },
    {
      "kind": "scalar",
      "name": "n",
      "dtype": "u32",
      "binds_dim": "N",
      "positive": true
    }
  ],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "tolerance": { "abs_tol": 0.25, "rel_tol": 0.02, "scale": "magnitude" }
  },
  "math": [
    {
      "op": "reduce",
      "out": "out",
      "input": "x",
      "kind": "sum",
      "eps": null,
      "axis": 0,
      "keepdims": true
    }
  ]
}"#;

const NVLS_W2_LAUNCH_JSON: &str = r#"{
  "entry": "k_nvls_allreduce_bf16_w2",
  "target_sm": "sm_90a",
  "cuda_minor_version": 0,
  "block": [32, 1, 1],
  "grid": ["N / 512", "1", "1"],
  "static_smem_bytes": 0,
  "dynamic_smem_bytes": 0,
  "max_smem_limit": 98304,
  "cluster_ctas": 1,
  "non_portable_cluster_optin": false,
  "pdl": false,
  "pdl_dependent": [],
  "arg_map": [],
  "multi_gpu": {
    "world_dim": "W",
    "rank_param": "p_rank",
    "buffer_views": {
      "p_x_mc": { "kind": "multicast", "buffer": "x" },
      "p_out_mc": { "kind": "multicast", "buffer": "out" }
    },
    "sync_channels": {
      "mc_bar": {
        "max_ctas": 64,
        "epoch_param": "p_epoch",
        "kind": "multicast_counter",
        "mc_param": "p_mc_cnt",
        "local_buf_param": "p_cnt_local"
      }
    }
  }
}"#;

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("makos-dist-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test work dir");
    dir
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn f32_to_bf16_u16(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_u16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_u16(v).to_le_bytes());
    }
    out
}

fn bytes_to_bf16_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_u16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

/// Encodes exact small normal FP8 E4M3 values (bias=7, 4-bit exponent, 3-bit mantissa).
fn encode_fp8_e4m3_exact(val: f32) -> u8 {
    if val == 0.0 {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let bits = val.abs().to_bits();
    let exp_f32 = ((bits >> 23) & 0xff) as i32 - 127;
    let exp_e4m3 = exp_f32 + 7;
    assert!(
        (1..=15).contains(&exp_e4m3),
        "test value {val} outside normal FP8 E4M3 range"
    );
    let mant = ((bits >> 20) & 0x7) as u8;
    sign | ((exp_e4m3 as u8) << 3) | mant
}

fn decode_fp8_e4m3(byte: u8) -> f32 {
    if (byte & 0x7f) == 0 {
        return 0.0;
    }
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = i32::from((byte >> 3) & 0x0f);
    let mant = f32::from(byte & 0x07);
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn compile_cu_to_cubin(dir: &Path, stem: &str, src: &str, arch: &str) -> (PathBuf, String) {
    let cu_path = dir.join(format!("{stem}.cu"));
    let cubin_path = dir.join(format!("{stem}.cubin"));
    fs::write(&cu_path, src).expect("write .cu source");
    let out = Command::new("nvcc")
        .args(["-cubin", &format!("-arch={arch}"), "-o"])
        .arg(&cubin_path)
        .arg(&cu_path)
        .output()
        .expect("invoke nvcc");
    assert!(
        out.status.success(),
        "nvcc failed for {stem}:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));
    (cubin_path, sha)
}

fn compile_ptx_to_cubin(dir: &Path, stem: &str, ptx: &str, arch: &str) -> (PathBuf, String) {
    let ptx_path = dir.join(format!("{stem}.ptx"));
    let cubin_path = dir.join(format!("{stem}.cubin"));
    fs::write(&ptx_path, ptx).expect("write .ptx source");
    let out = Command::new("ptxas")
        .args(["-O3", &format!("-arch={arch}"), "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("invoke ptxas");
    assert!(
        out.status.success(),
        "ptxas failed for {stem}:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));
    (cubin_path, sha)
}

fn find_verikernel_bin() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let target_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("target/<profile> dir");
    let bin = target_dir.join("verikernel");
    assert!(
        bin.is_file(),
        "verikernel binary missing at `{}` (run `cargo build -p verikernel-cli` first)",
        bin.display()
    );
    bin
}

fn compile_nvls_with_verikernel(dir: &Path) -> (PathBuf, String) {
    let ptx_path = dir.join("nvls_w2.ptx");
    let spec_path = dir.join("nvls_w2.spec.json");
    let launch_path = dir.join("nvls_w2.launch.json");
    let cubin_path = dir.join("nvls_w2.cubin");
    fs::write(&ptx_path, NVLS_W2_PTX).expect("write nvls ptx");
    fs::write(&spec_path, NVLS_W2_SPEC_JSON).expect("write nvls spec");
    fs::write(&launch_path, NVLS_W2_LAUNCH_JSON).expect("write nvls launch");

    let out = Command::new(find_verikernel_bin())
        .args([
            "compile",
            "--ptx",
            ptx_path.to_str().expect("utf8 ptx path"),
            "--spec",
            spec_path.to_str().expect("utf8 spec path"),
            "--launch",
            launch_path.to_str().expect("utf8 launch path"),
            "--out-cubin",
            cubin_path.to_str().expect("utf8 cubin path"),
            "--json",
        ])
        .output()
        .expect("invoke verikernel compile");
    assert!(
        out.status.success(),
        "verikernel compile failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let cert_path = PathBuf::from(format!("{}.vkcert.json", cubin_path.display()));
    assert!(cert_path.is_file(), "sibling .vkcert.json must be emitted");
    let cert: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&cert_path).expect("read vkcert"))
            .expect("parse vkcert");
    assert_eq!(cert["multicast_verified"], serde_json::json!(true));
    assert_eq!(cert["solver"], serde_json::json!("dual"));
    let sha = sha256_hex(&fs::read(&cubin_path).expect("read nvls cubin"));
    (cubin_path, sha)
}

const WORKER_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(25);

fn spawn_two_rank_workers(role: &str, dir: &Path) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut handles = Vec::new();
    for rank in 0u32..2u32 {
        let log_path = dir.join(format!("{role}_rank{rank}.log"));
        let log_out = File::create(&log_path).expect("create rank log file");
        let log_err = log_out.try_clone().expect("clone rank log fd");
        // Keep all allocated GPUs visible (like `torchrun` LOCAL_RANK) so NCCL NVLink P2P,
        // POSIX-FD VMM import, and NVLS multicast see the peer topology; each child opens ONLY
        // `CudaContext::new(rank as i32)`.
        let child = Command::new(&exe)
            .args(["--exact", "dist_worker_entrypoint", "--nocapture"])
            .env(WORKER_ROLE_ENV, role)
            .env(WORKER_RANK_ENV, rank.to_string())
            .env(WORKER_DIR_ENV, dir)
            .env("NCCL_DEBUG", "WARN")
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err))
            .spawn()
            .expect("spawn distributed rank worker");
        handles.push((rank, log_path, child, None::<ExitStatus>));
    }

    let deadline = Instant::now() + WORKER_WATCHDOG_TIMEOUT;
    let mut timed_out = false;
    loop {
        let mut all_done = true;
        for (_, _, child, status_slot) in &mut handles {
            if status_slot.is_none() {
                if let Some(st) = child.try_wait().expect("try_wait rank worker") {
                    *status_slot = Some(st);
                } else {
                    all_done = false;
                }
            }
        }
        if all_done {
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            for (_, _, child, status_slot) in &mut handles {
                if status_slot.is_none() {
                    let _ = child.kill();
                    *status_slot = child.wait().ok();
                }
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let mut failures = Vec::new();
    for (rank, log_path, _, status_slot) in handles {
        let log_text = fs::read_to_string(&log_path).unwrap_or_default();
        let ok = !timed_out && status_slot.is_some_and(|st| st.success());
        if !ok {
            let (code, sig) = status_slot.map_or((None, None), |st| (st.code(), st.signal()));
            failures.push(format!(
                "rank {rank} (timed_out={timed_out}, code={code:?}, signal={sig:?}):\n{log_text}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "distributed worker role `{role}` failed:\n{}",
        failures.join("\n---\n")
    );
}

fn make_group_bootstrap(
    dir: &Path,
    group: &str,
    rank: u32,
) -> BTreeMap<String, UnixGroupBootstrap> {
    let boot = UnixGroupBootstrap::bind_or_connect(dir, group, rank, 2, BOOTSTRAP_TIMEOUT)
        .expect("connect UnixGroupBootstrap");
    BTreeMap::from([(group.to_owned(), boot)])
}

#[test]
fn dist_worker_entrypoint() {
    let Ok(role) = std::env::var(WORKER_ROLE_ENV) else {
        return;
    };
    let rank: u32 = std::env::var(WORKER_RANK_ENV)
        .expect("MAKOS_DIST_RANK")
        .parse()
        .expect("u32 rank");
    let dir = PathBuf::from(std::env::var(WORKER_DIR_ENV).expect("MAKOS_DIST_WORK_DIR"));
    match role.as_str() {
        "nccl_collectives" => worker_nccl_collectives(rank, &dir),
        "nccl_p2p" => worker_nccl_p2p(rank, &dir),
        "peer_vmm" => worker_peer_vmm(rank, &dir),
        "nvls_multicast" => worker_nvls_multicast(rank, &dir),
        other => panic!("unknown worker role `{other}`"),
    }
}

// ============================================================================
// 1. NCCL Collectives + Grouped P2P (Eager + 100-Step CUDA Graph Replay)
// ============================================================================

fn build_all_collectives_graph() -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let tp = b.group("tp", 2);
    let x_ar = b.input("x_ar", DType::F32, [16]);
    let y_ar = b.output("y_ar", DType::F32, [16]);
    let x_bc = b.input("x_bc", DType::F32, [16]);
    let y_bc = b.output("y_bc", DType::F32, [16]);
    let x_ag = b.input("x_ag", DType::F32, [8]);
    let y_ag = b.output("y_ag", DType::F32, [16]);
    let x_rs = b.input("x_rs", DType::F32, [16]);
    let y_rs = b.output("y_rs", DType::F32, [8]);
    let x_a2a = b.input("x_a2a", DType::F32, [16]);
    let y_a2a = b.output("y_a2a", DType::F32, [16]);
    let x_ring = b.input("x_ring", DType::F32, [16]);
    let y_ring = b.output("y_ring", DType::F32, [16]);

    let op_ar = b.op("op_ar", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::AllReduce,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            16,
        );
    });
    let op_bc = b.op("op_bc", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::Broadcast { root: 1 },
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            16,
        );
    });
    let op_ag = b.op("op_ag", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::AllGather,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            8,
        );
    });
    let op_rs = b.op("op_rs", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::ReduceScatter,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            8,
        );
    });
    let op_a2a = b.op("op_a2a", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::AllToAll,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            8,
        );
    });
    let op_ring = b.op("op_ring", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::RingSendRecv { delta: 1 },
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            16,
        );
    });

    b.step_program("collectives", true, |p| {
        p.call(op_ar, |c| {
            c.buf(x_ar).buf(y_ar);
        });
        p.call(op_bc, |c| {
            c.buf(x_bc).buf(y_bc);
        });
        p.call(op_ag, |c| {
            c.buf(x_ag).buf(y_ag);
        });
        p.call(op_rs, |c| {
            c.buf(x_rs).buf(y_rs);
        });
        p.call(op_a2a, |c| {
            c.buf(x_a2a).buf(y_a2a);
        });
        p.call(op_ring, |c| {
            c.buf(x_ring).buf(y_ring);
        });
    });
    b.verify().expect("all-collectives graph must verify")
}

fn verify_collectives_outputs(eng: &Engine, rank: u32) {
    let mut y_ar = vec![0u8; 64];
    let mut y_bc = vec![0u8; 64];
    let mut y_ag = vec![0u8; 64];
    let mut y_rs = vec![0u8; 32];
    let mut y_a2a = vec![0u8; 64];
    let mut y_ring = vec![0u8; 64];
    eng.read_output("y_ar", &mut y_ar).unwrap();
    eng.read_output("y_bc", &mut y_bc).unwrap();
    eng.read_output("y_ag", &mut y_ag).unwrap();
    eng.read_output("y_rs", &mut y_rs).unwrap();
    eng.read_output("y_a2a", &mut y_a2a).unwrap();
    eng.read_output("y_ring", &mut y_ring).unwrap();

    let got_ar = bytes_to_f32(&y_ar);
    let got_bc = bytes_to_f32(&y_bc);
    let got_ag = bytes_to_f32(&y_ag);
    let got_rs = bytes_to_f32(&y_rs);
    let got_a2a = bytes_to_f32(&y_a2a);
    let got_ring = bytes_to_f32(&y_ring);

    for i in 0..16 {
        let fi = i as f32;
        assert!((got_ar[i] - (100.0 + 2.0 * fi)).abs() < 1e-5);
        assert!((got_bc[i] - (200.0 + fi)).abs() < 1e-5);
        let expect_ring = if rank == 0 { 1000.0 + fi } else { 500.0 + fi };
        assert!((got_ring[i] - expect_ring).abs() < 1e-5);
    }
    for i in 0..8 {
        let fi = i as f32;
        assert!((got_ag[i] - (10.0 + fi)).abs() < 1e-5);
        assert!((got_ag[8 + i] - (20.0 + fi)).abs() < 1e-5);
        let rs_idx = (rank as usize) * 8 + i;
        assert!((got_rs[i] - (300.0 + 2.0 * (rs_idx as f32))).abs() < 1e-5);
        let expect_from_0 = (rank as f32) * 10.0 + fi;
        let expect_from_1 = 50.0 + (rank as f32) * 10.0 + fi;
        assert!((got_a2a[i] - expect_from_0).abs() < 1e-5);
        assert!((got_a2a[8 + i] - expect_from_1).abs() < 1e-5);
    }
}

fn worker_nccl_collectives(rank: u32, dir: &Path) {
    let ctx = CudaContext::new(rank as i32).expect("open rank GPU");
    let ranks = RankAssignment::single_gpu()
        .with_group("tp", rank, 2)
        .unwrap();

    let x_ar: Vec<f32> = (0..16)
        .map(|i| (rank as f32) * 100.0 + (i as f32))
        .collect();
    let x_bc: Vec<f32> = (0..16)
        .map(|i| (rank as f32) * 200.0 + (i as f32))
        .collect();
    let x_ag: Vec<f32> = (0..8)
        .map(|i| (rank as f32 + 1.0) * 10.0 + (i as f32))
        .collect();
    let x_rs: Vec<f32> = (0..16).map(|i| 150.0 + (i as f32)).collect();
    let x_a2a: Vec<f32> = (0..16)
        .map(|i| (rank as f32) * 50.0 + ((i / 8) as f32) * 10.0 + ((i % 8) as f32))
        .collect();
    let x_ring: Vec<f32> = (0..16)
        .map(|i| if rank == 0 { 500.0 } else { 1000.0 } + (i as f32))
        .collect();

    for (eager_mode, steps, tag) in [(true, 2usize, "eager"), (false, 100usize, "graph")] {
        eprintln!("[rank {rank}] collectives phase={tag} load");
        let sub_dir = dir.join(tag);
        fs::create_dir_all(&sub_dir).expect("create sub_dir");
        let mut eng = Engine::load(
            ctx.clone(),
            build_all_collectives_graph(),
            &StatePoolCapacity::default(),
            &EmptyTensors,
            EngineConfig {
                ranks: ranks.clone(),
                eager_mode,
                bootstrap: make_group_bootstrap(&sub_dir, "tp", rank),
                ..EngineConfig::default()
            },
        )
        .expect("load collectives engine");

        eng.stage_input("x_ar", &f32_to_bytes(&x_ar)).unwrap();
        eng.stage_input("x_bc", &f32_to_bytes(&x_bc)).unwrap();
        eng.stage_input("x_ag", &f32_to_bytes(&x_ag)).unwrap();
        eng.stage_input("x_rs", &f32_to_bytes(&x_rs)).unwrap();
        eng.stage_input("x_a2a", &f32_to_bytes(&x_a2a)).unwrap();
        eng.stage_input("x_ring", &f32_to_bytes(&x_ring)).unwrap();

        let prog = eng.program_handle("collectives").unwrap();
        eprintln!("[rank {rank}] collectives phase={tag} running {steps} steps");
        for _ in 0..steps {
            let pending = eng.enqueue_handles(prog, &[]).unwrap();
            eng.synchronize(pending).unwrap();
        }
        verify_collectives_outputs(&eng, rank);
        if !eager_mode {
            assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 1);
        }
        eprintln!("[rank {rank}] collectives phase={tag} ok");
    }

    // Explicitly verify `Engine::abort_comms` on an idle 2-rank engine without racing peer steps.
    let abort_dir = dir.join("abort_check");
    fs::create_dir_all(&abort_dir).expect("create abort_dir");
    let eng_abort = Engine::load(
        ctx,
        build_all_collectives_graph(),
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            ranks,
            eager_mode: true,
            bootstrap: make_group_bootstrap(&abort_dir, "tp", rank),
            ..EngineConfig::default()
        },
    )
    .expect("load abort-check engine");
    eng_abort.abort_comms();
    drop(eng_abort);
    eprintln!("[rank {rank}] collectives abort_comms ok");
}

fn build_p2p_stage_graph(peer: u32, send_first: bool) -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let pp = b.group("pp", 2);
    let x_send = b.input("x_send", DType::F32, [16]);
    let y_recv = b.output("y_recv", DType::F32, [16]);
    let op_p2p = b.op("op_p2p", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        if send_first {
            o.send(pp, peer, ResourceSlice::param(s), 16);
            o.recv(pp, peer, ResourceSlice::param(d), 16);
        } else {
            o.recv(pp, peer, ResourceSlice::param(d), 16);
            o.send(pp, peer, ResourceSlice::param(s), 16);
        }
    });
    b.step_program("p2p_exchange", true, |p| {
        p.call(op_p2p, |c| {
            c.buf(x_send).buf(y_recv);
        });
    });
    b.verify().expect("p2p graph verifies")
}

fn worker_nccl_p2p(rank: u32, dir: &Path) {
    let ctx = CudaContext::new(rank as i32).expect("open rank GPU");
    let peer = 1u32 - rank;
    let ranks = RankAssignment::single_gpu()
        .with_group("pp", rank, 2)
        .unwrap();
    let send_vals: Vec<f32> = (0..16)
        .map(|i| (rank as f32 + 1.0) * 100.0 + (i as f32))
        .collect();
    let expect_recv: Vec<f32> = (0..16)
        .map(|i| (peer as f32 + 1.0) * 100.0 + (i as f32))
        .collect();

    for (eager_mode, steps, tag) in [(true, 2usize, "p2p_eager"), (false, 100usize, "p2p_graph")] {
        eprintln!("[rank {rank}] p2p phase={tag} load");
        let sub_dir = dir.join(tag);
        fs::create_dir_all(&sub_dir).expect("create p2p sub_dir");
        let mut eng = Engine::load(
            ctx.clone(),
            build_p2p_stage_graph(peer, rank == 0),
            &StatePoolCapacity::default(),
            &EmptyTensors,
            EngineConfig {
                ranks: ranks.clone(),
                eager_mode,
                bootstrap: make_group_bootstrap(&sub_dir, "pp", rank),
                ..EngineConfig::default()
            },
        )
        .expect("load p2p engine");
        eng.stage_input("x_send", &f32_to_bytes(&send_vals))
            .unwrap();
        let prog = eng.program_handle("p2p_exchange").unwrap();
        for _ in 0..steps {
            let pending = eng.enqueue_handles(prog, &[]).unwrap();
            eng.synchronize(pending).unwrap();
        }
        let mut got = vec![0u8; 64];
        eng.read_output("y_recv", &mut got).unwrap();
        for (a, b) in bytes_to_f32(&got).iter().zip(&expect_recv) {
            assert!((a - b).abs() < 1e-5, "p2p mismatch: got {a}, expect {b}");
        }
        if !eager_mode {
            assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 1);
        }
        eprintln!("[rank {rank}] p2p phase={tag} ok");
    }

    eprintln!("[rank {rank}] p2p self-peer negative check");

    // Negative check on both ranks: self-peer Send (`peer == local_rank`) fails with CallerApi.
    let mut b = StepBuilder::new();
    let pp = b.group("pp", 2);
    let x = b.input("x", DType::F32, [4]);
    let y = b.output("y", DType::F32, [4]);
    let bad = b.op("bad_self_send", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.send(pp, rank, ResourceSlice::param(s), 4);
        o.recv(pp, peer, ResourceSlice::param(d), 4);
    });
    b.step_program("self_p2p", true, |p| {
        p.call(bad, |c| {
            c.buf(x).buf(y);
        });
    });
    let bad_graph = b
        .verify()
        .expect("bad self-peer graph verifies structurally");
    let sub_dir = dir.join("p2p_self_neg");
    fs::create_dir_all(&sub_dir).expect("create neg dir");
    let err = Engine::load(
        ctx,
        bad_graph,
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            ranks,
            bootstrap: make_group_bootstrap(&sub_dir, "pp", rank),
            ..EngineConfig::default()
        },
    )
    .err()
    .expect("self-peer Send must be rejected");
    assert_eq!(err.category, ErrorCategory::Verify);
}

#[test]
fn nccl_collectives_and_grouped_p2p_eager_and_cuda_graph_100_steps() {
    let dir = work_dir("nccl_all");
    spawn_two_rank_workers("nccl_collectives", &dir);
    spawn_two_rank_workers("nccl_p2p", &dir);
    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. SCM_RIGHTS Exportable VMM Peer Table + Forbidden Peer SASS Rejection
// ============================================================================

fn worker_peer_vmm(rank: u32, dir: &Path) {
    let ctx = CudaContext::new(rank as i32).expect("open rank GPU");
    let target_sm = ctx.sm_tag();
    let cubin_path = dir.join("peer_ops.cubin");
    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read peer_ops.cubin"));

    let mut b = StepBuilder::new();
    let tp = b.group("tp", 2);
    let x_local = b.input("x_local", DType::F32, [32]);
    b.export_buffer(x_local);
    let p_tbl = b.peer_table("p_tbl", tp, x_local);
    let sync_in = b.input("sync_in", DType::F32, [4]);
    let sync_out = b.workspace("sync_out", DType::F32, [4]);
    let out_y = b.output("out_y", DType::F32, [32]);
    let m0 = b.module(
        "m_peer",
        cubin_sha,
        "peer_ops.cubin",
        ModuleKind::Cubin,
        target_sm,
    );
    let op_bar = b.op("op_bar", |o| {
        let s = o.buf("s", DType::F32, Access::In);
        let d = o.buf("d", DType::F32, Access::Out);
        o.collective(
            CollectiveOp::AllReduce,
            tp,
            ResourceSlice::param(s),
            ResourceSlice::param(d),
            4,
        );
    });
    let op_peer = b.op("op_peer", |o| {
        let tbl = o.buf("tbl", DType::U64, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let r = o.dim("r");
        o.kernel_1d(
            m0,
            "peer_combine_f32",
            1,
            32,
            vec![
                KernelArg::param(tbl),
                KernelArg::param(y),
                KernelArg::dim_u32(r),
                KernelArg::dim_u32(32),
            ],
        );
    });
    b.step_program("peer_step", true, |p| {
        p.call(op_bar, |c| {
            c.buf(sync_in).buf(sync_out);
        });
        p.call(op_peer, |c| {
            c.buf(p_tbl).buf(out_y).dim(DimExpr::Rank(tp));
        });
    });
    let verified = b.verify().expect("peer graph must verify");
    let ranks = RankAssignment::single_gpu()
        .with_group("tp", rank, 2)
        .unwrap();
    let mut eng = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.to_path_buf()],
            ranks,
            bootstrap: make_group_bootstrap(dir, "tp", rank),
            ..EngineConfig::default()
        },
    )
    .expect("load peer engine");
    eprintln!("[rank {rank}] peer_vmm engine loaded");

    let local_vals: Vec<f32> = (0..32)
        .map(|i| (rank as f32 + 1.0) * 10.0 + (i as f32) * 0.25)
        .collect();
    let remote_vals: Vec<f32> = (0..32)
        .map(|i| ((1 - rank) as f32 + 1.0) * 10.0 + (i as f32) * 0.25)
        .collect();
    eng.stage_input("x_local", &f32_to_bytes(&local_vals))
        .unwrap();
    eng.stage_input("sync_in", &f32_to_bytes(&[1.0; 4]))
        .unwrap();

    let prog = eng.program_handle("peer_step").unwrap();
    for _ in 0..4 {
        let pending = eng.enqueue_handles(prog, &[]).unwrap();
        eng.synchronize(pending).unwrap();
    }
    let mut got = vec![0u8; 32 * 4];
    eng.read_output("out_y", &mut got).unwrap();
    for (i, &v) in bytes_to_f32(&got).iter().enumerate() {
        let expect = local_vals[i] + 10.0 * remote_vals[i];
        assert!(
            (v - expect).abs() < 1e-4,
            "rank {rank} peer[{i}] got {v}, expect {expect}"
        );
    }
}

#[test]
fn vmm_posix_fd_peer_table_cross_gpu_read_and_forbidden_multimem_sass_rejection() {
    let dir = work_dir("peer_vmm");
    let ctx = CudaContext::new(0).expect("GPU 0 required");
    let sm = ctx.sm_tag();
    let _ = compile_cu_to_cubin(&dir, "peer_ops", PEER_AND_EPILOGUE_CU, &sm);
    spawn_two_rank_workers("peer_vmm", &dir);

    // Negative check: kernel containing `multimem.ld_reduce` (`LDGMC` SASS) bound to a
    // `BufferKind::Peer` op must be rejected at `Engine::load` with `ErrorCategory::KernelArtifact`.
    let (_, bad_sha) = compile_ptx_to_cubin(&dir, "bad_peer_mc", FORBIDDEN_MULTIMEM_PTX, "sm_90a");
    let mut b = StepBuilder::new();
    let tp = b.group("tp", 1);
    let x = b.input("x", DType::F32, [4]);
    b.export_buffer(x);
    let p_tbl = b.peer_table("p_tbl", tp, x);
    let out_y = b.output("out_y", DType::F32, [4]);
    let m_bad = b.module(
        "m_bad",
        bad_sha,
        "bad_peer_mc.cubin",
        ModuleKind::Cubin,
        "sm_90a",
    );
    let op_bad = b.op("op_bad", |o| {
        let tbl = o.buf("tbl", DType::U64, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        o.kernel_1d(
            m_bad,
            "bad_peer_multimem",
            1,
            1,
            vec![KernelArg::param(tbl), KernelArg::param(y)],
        );
    });
    b.step_program("bad_step", true, |p| {
        p.call(op_bad, |c| {
            c.buf(p_tbl).buf(out_y);
        });
    });
    let err = Engine::load(
        ctx,
        b.verify().expect("bad peer graph verifies"),
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            ..EngineConfig::default()
        },
    )
    .err()
    .expect("forbidden LDGMC/multicast SASS on Peer op must fail Engine::load");
    assert_eq!(err.category, ErrorCategory::KernelArtifact);
    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. NVLS Multicast + .vkcert.json Provenance Admission + swap_graph
// ============================================================================

fn build_nvls_graph(
    nvls_sha: &str,
    nvls_file: &str,
    epi_sha: &str,
    epi_sm: &str,
    group_size: u32,
    out_scale: f32,
) -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let tp = b.group("tp", group_size);
    let x_in = b.input("x_in", DType::BF16, [512]);
    b.export_buffer(x_in);
    let ws_sum = b.workspace("ws_sum", DType::BF16, [512]);
    b.export_buffer(ws_sum);
    let epoch = b.carry("epoch", DType::U32, [64]);
    let cnt_local = b.carry("cnt_local", DType::U32, [64]);
    b.export_buffer(cnt_local);
    let mc_x = b.multicast_buffer("mc_x", tp, x_in);
    let mc_sum = b.multicast_buffer("mc_sum", tp, ws_sum);
    let mc_cnt = b.multicast_buffer("mc_cnt", tp, cnt_local);
    let out_y = b.output("out_y", DType::BF16, [512]);

    let m_nvls = b.module("m_nvls", nvls_sha, nvls_file, ModuleKind::Cubin, "sm_90a");
    let m_epi = b.module(
        "m_epi",
        epi_sha,
        "peer_ops.cubin",
        ModuleKind::Cubin,
        epi_sm,
    );

    let op_nvls = b.op("op_nvls", |o| {
        let p_x_mc = o.buf("p_x_mc", DType::BF16, Access::In);
        let p_out_mc = o.buf("p_out_mc", DType::BF16, Access::Out);
        let p_rank = o.dim("p_rank");
        let p_epoch = o.buf("p_epoch", DType::U32, Access::InOut);
        let p_mc_cnt = o.buf("p_mc_cnt", DType::U32, Access::InOut);
        let p_cnt_local = o.buf("p_cnt_local", DType::U32, Access::In);
        o.kernel_1d(
            m_nvls,
            "k_nvls_allreduce_bf16_w2",
            1,
            32,
            vec![
                KernelArg::param(p_x_mc),
                KernelArg::param(p_out_mc),
                KernelArg::dim_u32(512),
                KernelArg::dim_u32(p_rank),
                KernelArg::param(p_epoch),
                KernelArg::param(p_mc_cnt),
                KernelArg::param(p_cnt_local),
            ],
        );
    });
    let op_scale = b.op("op_scale", |o| {
        let s = o.buf("s", DType::BF16, Access::In);
        let d = o.buf("d", DType::BF16, Access::Out);
        o.kernel_1d(
            m_epi,
            "scale_bf16",
            2,
            256,
            vec![
                KernelArg::param(s),
                KernelArg::param(d),
                KernelArg::dim_u32(512),
                KernelArg::const_f32(out_scale),
            ],
        );
    });

    b.step_program("nvls_step", true, |p| {
        p.call(op_nvls, |c| {
            c.buf(mc_x)
                .buf(mc_sum)
                .dim(DimExpr::Rank(tp))
                .buf(epoch)
                .buf(mc_cnt)
                .buf(cnt_local);
        });
        p.call(op_scale, |c| {
            c.buf(ws_sum).buf(out_y);
        });
    });
    b.verify().expect("NVLS graph must verify")
}

fn worker_nvls_multicast(rank: u32, dir: &Path) {
    let ctx = CudaContext::new(rank as i32).expect("open rank GPU");
    let epi_sm = ctx.sm_tag();
    let nvls_sha = sha256_hex(&fs::read(dir.join("nvls_w2.cubin")).expect("read nvls_w2.cubin"));
    let epi_sha = sha256_hex(&fs::read(dir.join("peer_ops.cubin")).expect("read peer_ops.cubin"));

    let g1 = build_nvls_graph(&nvls_sha, "nvls_w2.cubin", &epi_sha, &epi_sm, 2, 1.0);
    let g2 = build_nvls_graph(&nvls_sha, "nvls_w2.cubin", &epi_sha, &epi_sm, 2, 2.0);
    let ranks = RankAssignment::single_gpu()
        .with_group("tp", rank, 2)
        .unwrap();

    let mut eng = Engine::load(
        ctx,
        g1,
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.to_path_buf()],
            ranks,
            bootstrap: make_group_bootstrap(dir, "tp", rank),
            ..EngineConfig::default()
        },
    )
    .expect("load NVLS multicast engine");
    eprintln!("[rank {rank}] nvls_multicast engine loaded");

    let x0: Vec<f32> = (0..512).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
    let x1: Vec<f32> = (0..512).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let my_x = if rank == 0 { &x0 } else { &x1 };
    eng.stage_input("x_in", &bf16_to_bytes(my_x)).unwrap();

    let prog = eng.program_handle("nvls_step").unwrap();
    for _ in 0..8 {
        let pending = eng.enqueue_handles(prog, &[]).unwrap();
        eng.synchronize(pending).unwrap();
    }
    assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 1);
    let mut got1 = vec![0u8; 512 * 2];
    eng.read_output("out_y", &mut got1).unwrap();
    for (i, &v) in bytes_to_bf16_f32(&got1).iter().enumerate() {
        let expect = x0[i] + x1[i];
        assert!(
            (v - expect).abs() <= 0.05,
            "rank {rank} pre-swap nvls[{i}] got {v}, expect {expect}"
        );
    }

    // Verify `swap_graph` preserves permanent NVLS multicast virtual addresses verbatim!
    let mc_before = eng.multicast_device_ptrs();
    assert_eq!(mc_before.len(), 3);
    eng.swap_graph(g2, &[dir.to_path_buf()])
        .expect("swap_graph with NVLS multicast must succeed");
    assert_eq!(
        eng.multicast_device_ptrs(),
        mc_before,
        "swap_graph must preserve permanent multicast device pointers"
    );

    let prog2 = eng.program_handle("nvls_step").unwrap();
    for _ in 0..4 {
        let pending = eng.enqueue_handles(prog2, &[]).unwrap();
        eng.synchronize(pending).unwrap();
    }
    let mut got2 = vec![0u8; 512 * 2];
    eng.read_output("out_y", &mut got2).unwrap();
    for (i, &v) in bytes_to_bf16_f32(&got2).iter().enumerate() {
        let expect = 2.0 * (x0[i] + x1[i]);
        assert!(
            (v - expect).abs() <= 0.1,
            "rank {rank} post-swap nvls[{i}] got {v}, expect {expect}"
        );
    }
}

#[test]
fn nvls_multicast_verikernel_cert_admission_execution_and_swap_graph() {
    let dir = work_dir("nvls_mc");
    let ctx = CudaContext::new(0).expect("GPU 0 required");
    assert!(
        ctx.multicast_supported(),
        "H20 / Hopper GPU must report CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED"
    );
    let sm = ctx.sm_tag();
    let (_, epi_sha) = compile_cu_to_cubin(&dir, "peer_ops", PEER_AND_EPILOGUE_CU, &sm);
    let (nvls_cubin, nvls_sha) = compile_nvls_with_verikernel(&dir);

    // Negative admission check 1: missing sibling `.vkcert.json` rejected with `KernelArtifact`.
    let uncert_cubin = dir.join("uncert.cubin");
    fs::copy(&nvls_cubin, &uncert_cubin).expect("copy cubin without cert");
    let g_missing = build_nvls_graph(&nvls_sha, "uncert.cubin", &epi_sha, &sm, 1, 1.0);
    let err_missing = Engine::load(
        ctx.clone(),
        g_missing,
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            ..EngineConfig::default()
        },
    )
    .err()
    .expect("missing .vkcert.json must be rejected");
    assert_eq!(err_missing.category, ErrorCategory::KernelArtifact);

    // Negative admission check 2: tampered `.vkcert.json` (`solver: "z3"` / `multicast_verified: false`).
    let uncert_cert = PathBuf::from(format!("{}.vkcert.json", uncert_cubin.display()));
    let bad_cert = serde_json::json!({
        "format_version": 1u32,
        "cubin_sha256": nvls_sha,
        "entry": "k_nvls_allreduce_bf16_w2",
        "target_sm": "sm_90a",
        "solver": "z3",
        "multicast_verified": true,
    });
    fs::write(
        &uncert_cert,
        serde_json::to_string_pretty(&bad_cert).unwrap(),
    )
    .unwrap();
    let g_tampered = build_nvls_graph(&nvls_sha, "uncert.cubin", &epi_sha, &sm, 1, 1.0);
    let err_tampered = Engine::load(
        ctx,
        g_tampered,
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            ..EngineConfig::default()
        },
    )
    .err()
    .expect("non-dual .vkcert.json must be rejected");
    assert_eq!(err_tampered.category, ErrorCategory::KernelArtifact);

    // Positive 2-process NVLS execution + CUDA Graph replay + swap_graph multicast VA preservation.
    spawn_two_rank_workers("nvls_multicast", &dir);
    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. Hopper FP8 cuBLASLt (scale_a/scale_b/fast_accum) + Bitwise batch_invariant
// ============================================================================

fn build_fp8_gemm_graph(fast_accum: bool) -> VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let m = b.var("m", 64);
    let a = b.input("a", DType::FP8E4M3, [DimExpr::Var(m), DimExpr::Const(64)]);
    let b_mat = b.input("b", DType::FP8E4M3, [64, 64]);
    let s_a = b.input("s_a", DType::F32, [1]);
    let s_b = b.input("s_b", DType::F32, [1]);
    let d = b.output("d", DType::BF16, [DimExpr::Var(m), DimExpr::Const(64)]);

    let op_gemm = b.op("fp8_gemm", |o| {
        let pa = o.buf("a", DType::FP8E4M3, Access::In);
        let pb = o.buf("b", DType::FP8E4M3, Access::In);
        let psa = o.buf("s_a", DType::F32, Access::In);
        let psb = o.buf("s_b", DType::F32, Access::In);
        let pd = o.buf("d", DType::BF16, Access::Out);
        let pm = o.dim("m");
        o.gemm(
            ResourceSlice::param(pa),
            ResourceSlice::param(pb),
            ResourceSlice::param(pd),
            pm,
            64,
            64,
        )
        .trans_b(true)
        .scale_a(ResourceSlice::param(psa))
        .scale_b(ResourceSlice::param(psb))
        .fast_accum(fast_accum);
    });
    b.step_program("fp8_step", true, |p| {
        p.call(op_gemm, |c| {
            c.buf(a).buf(b_mat).buf(s_a).buf(s_b).buf(d).dim(m);
        });
    });
    b.verify().expect("FP8 GEMM graph must verify")
}

#[test]
fn hopper_fp8_cublaslt_scales_fast_accum_and_bitwise_batch_invariant() {
    let ctx = CudaContext::new(0).expect("GPU 0 required");
    let palette: [f32; 8] = [-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5];
    let a_bytes: Vec<u8> = (0..(32 * 64))
        .map(|i| encode_fp8_e4m3_exact(palette[(i * 7 + (i / 64) * 3) % palette.len()]))
        .collect();
    let b_bytes: Vec<u8> = (0..(64 * 64))
        .map(|i| encode_fp8_e4m3_exact(palette[(i * 5 + (i / 64)) % palette.len()]))
        .collect();
    let scale_a = 0.5f32;
    let scale_b = 0.25f32;

    // 1. Verify FP8 E4M3 x FP8 E4M3 -> BF16 with scale_a, scale_b, fast_accum=true vs CPU FP32 ref.
    let mut eng_fast = Engine::load(
        ctx.clone(),
        build_fp8_gemm_graph(true),
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            ranks: RankAssignment::single_gpu(),
            weight_bindings: WeightBindings::new(),
            ..EngineConfig::default()
        },
    )
    .expect("load FP8 fast_accum engine");
    eng_fast.stage_input("a", &a_bytes[..(8 * 64)]).unwrap();
    eng_fast.stage_input("b", &b_bytes).unwrap();
    eng_fast.stage_input("s_a", &scale_a.to_le_bytes()).unwrap();
    eng_fast.stage_input("s_b", &scale_b.to_le_bytes()).unwrap();
    let prog = eng_fast.program_handle("fp8_step").unwrap();
    let p = eng_fast
        .enqueue(prog, &BTreeMap::from([("m".to_owned(), 8u64)]))
        .unwrap();
    eng_fast.synchronize(p).unwrap();
    let mut out_fast = vec![0u8; 8 * 64 * 2];
    eng_fast.read_output("d", &mut out_fast).unwrap();
    let got_fast = bytes_to_bf16_f32(&out_fast);
    for row in 0..8 {
        for col in 0..64 {
            let mut acc = 0.0f32;
            for k in 0..64 {
                acc +=
                    decode_fp8_e4m3(a_bytes[row * 64 + k]) * decode_fp8_e4m3(b_bytes[col * 64 + k]);
            }
            let expected = acc * scale_a * scale_b;
            let got = got_fast[row * 64 + col];
            assert!(
                (got - expected).abs() <= 0.15,
                "FP8 GEMM mismatch at ({row},{col}): got {got}, expected {expected}"
            );
        }
    }

    // 2. Verify `batch_invariant: true` yields bitwise-identical row-0 BF16 bytes across M=1, 8, 32
    //    in both eager and CUDA Graph modes.
    for eager_mode in [true, false] {
        let mut eng_inv = Engine::load(
            ctx.clone(),
            build_fp8_gemm_graph(true),
            &StatePoolCapacity::default(),
            &EmptyTensors,
            EngineConfig {
                ranks: RankAssignment::single_gpu(),
                eager_mode,
                batch_invariant: true,
                ..EngineConfig::default()
            },
        )
        .expect("load batch_invariant FP8 engine");
        eng_inv.stage_input("b", &b_bytes).unwrap();
        eng_inv.stage_input("s_a", &scale_a.to_le_bytes()).unwrap();
        eng_inv.stage_input("s_b", &scale_b.to_le_bytes()).unwrap();
        let prog_inv = eng_inv.program_handle("fp8_step").unwrap();

        let mut row0_by_m: Vec<(u64, Vec<u8>)> = Vec::new();
        for m_val in [1u64, 8u64, 32u64] {
            eng_inv
                .stage_input("a", &a_bytes[..(m_val as usize * 64)])
                .unwrap();
            let pending = eng_inv
                .enqueue(prog_inv, &BTreeMap::from([("m".to_owned(), m_val)]))
                .unwrap();
            eng_inv.synchronize(pending).unwrap();
            let mut d_bytes = vec![0u8; (m_val as usize) * 64 * 2];
            eng_inv.read_output("d", &mut d_bytes).unwrap();
            row0_by_m.push((m_val, d_bytes[..128].to_vec()));
        }
        assert_eq!(
            row0_by_m[0].1, row0_by_m[1].1,
            "eager={eager_mode}: row 0 must be bitwise identical for M=1 vs M=8"
        );
        assert_eq!(
            row0_by_m[0].1, row0_by_m[2].1,
            "eager={eager_mode}: row 0 must be bitwise identical for M=1 vs M=32"
        );
    }
}

// ============================================================================
// 5. Dynamic TensorMapDecl Across Bucketed CUDA Graph Captures
// ============================================================================

#[test]
fn dynamic_tensormap_symbolic_dim_updates_across_cuda_graph_buckets() {
    let dir = work_dir("dyn_tma");
    let ctx = CudaContext::new(0).expect("GPU 0 required");
    let (_, tma_sha) = compile_cu_to_cubin(&dir, "dyn_tma", DYNAMIC_TMA_CU, "sm_90a");

    let mut b = StepBuilder::new();
    let m = b.var("m", 64);
    let src = b.input("src", DType::F32, [64, 16]);
    let dst = b.output("dst", DType::F32, [512]);
    let m_tma = b.module(
        "m_tma",
        tma_sha,
        "dyn_tma.cubin",
        ModuleKind::Cubin,
        "sm_90a",
    );
    let op_tma = b.op("op_tma", |o| {
        let p_src = o.buf("src", DType::F32, Access::In);
        let p_dst = o.buf("dst", DType::F32, Access::Out);
        let p_m = o.dim("m");
        o.kernel_1d(
            m_tma,
            "tma_copy_2d_f32",
            2,
            32,
            vec![
                KernelArg::TensorMap(TensorMapDecl {
                    base: OpResource::Param(p_src),
                    dtype: DType::F32,
                    dims: vec![DimExpr::Const(16), DimExpr::Param(p_m)],
                    box_dims: vec![16, 16],
                    strides: vec![DimExpr::Const(64)],
                    swizzle: SwizzleMode::None,
                }),
                KernelArg::param(p_dst),
            ],
        );
    });
    b.step_program("tma_step", true, |p| {
        p.call(op_tma, |c| {
            c.buf(src).buf(dst).dim(m);
        });
    });

    let mut eng = Engine::load(
        ctx,
        b.verify().expect("dynamic TMA graph must verify"),
        &StatePoolCapacity::default(),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            ..EngineConfig::default()
        },
    )
    .expect("load dynamic TMA engine");

    let src_vals: Vec<f32> = (0..(64 * 16)).map(|i| (i + 1) as f32).collect();
    eng.stage_input("src", &f32_to_bytes(&src_vals)).unwrap();
    let prog = eng.program_handle("tma_step").unwrap();

    // Run M=16 (capture 1), M=64 (capture 2), M=16 (replay 1), M=64 (replay 2).
    for (step_idx, m_val) in [16u64, 64u64, 16u64, 64u64].into_iter().enumerate() {
        let pending = eng
            .enqueue(prog, &BTreeMap::from([("m".to_owned(), m_val)]))
            .unwrap();
        eng.synchronize(pending).unwrap();
        let mut out_bytes = vec![0u8; 512 * 4];
        eng.read_output("dst", &mut out_bytes).unwrap();
        let got = bytes_to_f32(&out_bytes);
        for (i, &val) in got.iter().enumerate().take(256) {
            assert_eq!(
                val,
                (i + 1) as f32,
                "step {step_idx} m={m_val} CTA0[{i}] mismatch"
            );
        }
        for i in 0..256 {
            let expected = if m_val == 16 {
                0.0
            } else {
                (256 + i + 1) as f32
            };
            assert_eq!(
                got[256 + i],
                expected,
                "step {step_idx} m={m_val} CTA1[{i}] mismatch"
            );
        }
    }
    assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 2);
    let _ = fs::remove_dir_all(&dir);
}
