#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit single-GPU integration tests for `veriengine-cuda`.
//!
//! These tests NEVER skip silently when a GPU or `nvcc` is absent; run them only on a host
//! with an allocated NVIDIA GPU (for example, via `script/vast` or `just check gpu`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use vericache::{PolicyConfig, SealMode, TenantId, TenantQuota, TransferOpts};
use veriengine_cuda::artifact::scan_peer_sass_forbidden;
use veriengine_cuda::cupti::{
    CuptiSession, CuptiTimestampSource, is_tracing_active, live_attributed_graph_nodes,
    live_cupti_attr_entries,
};
use veriengine_cuda::debug::{EngineDebug, L2CacheFlusher, StatePoolDebug};
use veriengine_cuda::{
    CacheSession, CacheSessionConfig, CapacityOutcome, CudaContext, DeviceTensors, EmptyTensors,
    Engine, EngineConfig, RankAssignment, StatePoolCapacity, StateSpan,
};
use veriengine_pool::{
    CopyPlan, KeyNamespace, ObjectKey, PAGED_ARENA, Pool, PoolConfig, PrefixHasher, StateSpec,
    TierKind, layout_fingerprint,
};
use veriengine_step::{
    Access, DType, DimExpr, ErrorCategory, KernelArg, ModuleKind, OpResource, PackField,
    PackStruct, ResourceSlice, StateKind, StepBuilder, SwizzleMode, TensorMapDecl, sha256_hex,
};
use veriengine_weights::{SafetensorsDir, WeightBind, WeightBindings, write_safetensors};

const TEST_KERNELS_CU: &str = r#"
#include <stdint.h>

struct AddPack {
    const float* a;
    const float* b;
    float* out;
    uint32_t n;
    uint32_t _pad;
};

extern "C" __global__ void scale_add_f32(
    const float* x,
    const float* w,
    float* out,
    uint32_t n,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * scale + w[i];
    }
}

extern "C" __global__ void pack_add_f32(AddPack p) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) {
        p.out[i] = p.a[i] + p.b[i];
    }
}

extern "C" __global__ void pack_add_alt_f32(AddPack p) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) {
        float lhs = p.a[i];
        float rhs = p.b[i];
        p.out[i] = rhs + lhs;
    }
}

extern "C" __global__ void fill_state_u32(
    uint32_t* state_base,
    const uint32_t* page_ids,
    uint32_t words_per_page,
    uint32_t page_stride_words,
    uint32_t val
) {
    uint32_t page = page_ids[0];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words_per_page) {
        state_base[page * page_stride_words + i] = val + i;
    }
}

extern "C" __global__ void copy_scale_f32(
    const float* src,
    float* dst,
    uint32_t count,
    float factor
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = src[i] * factor;
    }
}

extern "C" __global__ void smem_probe_f32(
    const float* in_x,
    float* out_y,
    uint32_t smem_floats
) {
    extern __shared__ float smem[];
    if (threadIdx.x == 0) {
        smem[0] = in_x[0];
        smem[smem_floats - 1] = in_x[0] + 1.0f;
        out_y[0] = smem[0] + smem[smem_floats - 1];
    }
}
"#;

fn work_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("veriengine-cuda-gpu-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn compile_cubin_and_fatbin(dir: &Path, target_sm: &str) -> (PathBuf, String, PathBuf, String) {
    let cu_path = dir.join("kernels.cu");
    let cubin_path = dir.join("kernels.cubin");
    let so_path = dir.join("libkernels.so");
    fs::write(&cu_path, TEST_KERNELS_CU).expect("write kernels.cu");

    let arch_flag = format!("-arch={target_sm}");
    let out_cubin = Command::new("nvcc")
        .args(["-cubin", &arch_flag, "-o"])
        .arg(&cubin_path)
        .arg(&cu_path)
        .output()
        .expect("nvcc must be installed to run GPU tests");
    assert!(
        out_cubin.status.success(),
        "nvcc -cubin failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_cubin.stdout),
        String::from_utf8_lossy(&out_cubin.stderr)
    );

    let out_so = Command::new("nvcc")
        .args(["-shared", "-Xcompiler", "-fPIC", &arch_flag, "-o"])
        .arg(&so_path)
        .arg(&cu_path)
        .output()
        .expect("nvcc -shared must succeed");
    assert!(
        out_so.status.success(),
        "nvcc -shared failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_so.stdout),
        String::from_utf8_lossy(&out_so.stderr)
    );

    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));
    let so_sha = sha256_hex(&fs::read(&so_path).expect("read so"));
    (cubin_path, cubin_sha, so_path, so_sha)
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| {
            let bits = u16::from_le_bytes(c);
            f32::from_bits(u32::from(bits) << 16)
        })
        .collect()
}

#[test]
fn cubin_and_fatbin_parity_plus_sha256_abi_and_sm_rejections() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("cubin_fatbin_abi");
    let (cubin_path, cubin_sha, so_path, so_sha) = compile_cubin_and_fatbin(&dir, &target_sm);

    // Create safetensors checkpoint with weight vector `w` of 16 f32s.
    let w_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let st_path = dir.join("model.safetensors");
    let mut st_map = BTreeMap::new();
    st_map.insert(
        "w.vec".to_owned(),
        (DType::F32, vec![16], f32_to_bytes(&w_vals)),
    );
    write_safetensors(&st_path, &st_map).expect("write safetensors");
    let store = SafetensorsDir::open(&st_path).expect("open safetensors");

    let build_graph = |mod_path: &Path,
                       mod_sha: &str,
                       mod_kind: ModuleKind,
                       mod_sm: &str,
                       n_dtype: DType,
                       drop_last_arg: bool| {
        let mut b = StepBuilder::new();
        let elems = b.var("elems", 16);
        let in_x = b.input("in_x", DType::F32, [elems]);
        let w_bias = b.weight("w_bias", DType::F32, [16]);
        let out_y = b.output("out_y", DType::F32, [elems]);
        let m0 = b.module(
            "m0",
            mod_sha,
            mod_path.file_name().unwrap().to_string_lossy().into_owned(),
            mod_kind,
            mod_sm,
        );
        let scale_add = b.op("scale_add", |o| {
            let x = o.buf("x", DType::F32, Access::In);
            let w = o.buf("w", DType::F32, Access::In);
            let y = o.buf("y", DType::F32, Access::Out);
            let n = o.dim("n");
            let mut args = vec![
                KernelArg::param(x),
                KernelArg::param(w),
                KernelArg::param(y),
                KernelArg::Dim {
                    expr: DimExpr::param(n),
                    dtype: n_dtype,
                },
                KernelArg::const_f32(2.5),
            ];
            if drop_last_arg {
                args.pop();
            }
            o.kernel_1d(m0, "scale_add_f32", 1, 32, args);
        });
        b.step_program("run", true, |p| {
            p.call(scale_add, |c| {
                c.buf(in_x).buf(w_bias).buf(out_y).dim(elems);
            });
        });
        b.verify().expect("graph verifies")
    };

    let x_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let x_bytes = f32_to_bytes(&x_vals);
    let vars = BTreeMap::from([("elems".to_owned(), 16u64)]);
    let weight_bindings = WeightBindings::new().bind("w_bias", WeightBind::tensor("w.vec"));
    let make_cfg = || EngineConfig {
        artifact_roots: vec![dir.clone()],
        ranks: RankAssignment::single_gpu(),
        weight_bindings: weight_bindings.clone(),
        eager_mode: false,
        ..EngineConfig::default()
    };

    // 1. Bare .cubin execution.
    let g_cubin = build_graph(
        &cubin_path,
        &cubin_sha,
        ModuleKind::Cubin,
        &target_sm,
        DType::U32,
        false,
    );
    let mut eng_cubin = Engine::load(
        ctx.clone(),
        g_cubin,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .expect("load cubin engine");
    eng_cubin.stage_input("in_x", &x_bytes).unwrap();
    let prog = eng_cubin.program_handle("run").unwrap();
    let pending = eng_cubin.enqueue(prog, &vars).unwrap();
    eng_cubin.synchronize(pending).unwrap();
    let mut out_cubin = vec![0u8; 64];
    eng_cubin.read_output("out_y", &mut out_cubin).unwrap();

    // 2. ELF .nv_fatbin (.so) execution -> must match .cubin byte-for-byte.
    let g_so = build_graph(
        &so_path,
        &so_sha,
        ModuleKind::NvFatbin,
        &target_sm,
        DType::U32,
        false,
    );
    let mut eng_so = Engine::load(
        ctx.clone(),
        g_so,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .expect("load .nv_fatbin engine");
    eng_so.stage_input("in_x", &x_bytes).unwrap();
    let prog_so = eng_so.program_handle("run").unwrap();
    let pending_so = eng_so.enqueue(prog_so, &vars).unwrap();
    eng_so.synchronize(pending_so).unwrap();
    let mut out_so = vec![0u8; 64];
    eng_so.read_output("out_y", &mut out_so).unwrap();

    assert_eq!(
        out_cubin, out_so,
        "raw .cubin and ELF .nv_fatbin outputs must be byte-identical"
    );
    let got_f32 = bytes_to_f32(&out_cubin);
    for i in 0..16 {
        let expected = x_vals[i] * 2.5 + w_vals[i];
        assert!((got_f32[i] - expected).abs() < 1e-6);
    }

    // 3. Flip 1 hex digit of sha256 -> must fail at load time with ErrorCategory::KernelArtifact.
    let mut bad_sha = cubin_sha.clone();
    bad_sha.replace_range(0..1, if cubin_sha.starts_with('0') { "1" } else { "0" });
    let g_bad_sha = build_graph(
        &cubin_path,
        &bad_sha,
        ModuleKind::Cubin,
        &target_sm,
        DType::U32,
        false,
    );
    let err_sha = Engine::load(
        ctx.clone(),
        g_bad_sha,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .err()
    .expect("corrupted sha256 must fail");
    assert_eq!(err_sha.category, ErrorCategory::KernelArtifact);
    assert!(err_sha.to_string().contains(&cubin_sha));

    // 4. Tamper 1 parameter width (U64 = 8B vs kernel uint32_t = 4B) -> cuFuncGetParamInfo rejects.
    let g_bad_width = build_graph(
        &cubin_path,
        &cubin_sha,
        ModuleKind::Cubin,
        &target_sm,
        DType::U64,
        false,
    );
    let err_width = Engine::load(
        ctx.clone(),
        g_bad_width,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .err()
    .expect("wrong param width must fail");
    assert_eq!(err_width.category, ErrorCategory::KernelArtifact);
    assert!(err_width.to_string().contains("param[3]"));
    assert!(err_width.to_string().contains("8 bytes"));
    assert!(err_width.to_string().contains("4 bytes"));

    // 5. Wrong parameter count (4 args vs 5 kernel params) -> cuFuncGetParamInfo rejects.
    let g_bad_cnt = build_graph(
        &cubin_path,
        &cubin_sha,
        ModuleKind::Cubin,
        &target_sm,
        DType::U32,
        true,
    );
    let err_cnt = Engine::load(
        ctx.clone(),
        g_bad_cnt,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .err()
    .expect("wrong param count must fail");
    assert_eq!(err_cnt.category, ErrorCategory::KernelArtifact);
    assert!(err_cnt.to_string().contains("4 parameters"));
    assert!(err_cnt.to_string().contains("5 parameters"));

    // 6. Incompatible target_sm (e.g., sm_100a on sm_120, or sm_86 on sm_90/sm_120) -> rejected.
    let wrong_sm = if target_sm == "sm_100" {
        "sm_86"
    } else {
        "sm_100a"
    };
    let g_bad_sm = build_graph(
        &cubin_path,
        &cubin_sha,
        ModuleKind::Cubin,
        wrong_sm,
        DType::U32,
        false,
    );
    let err_sm = Engine::load(
        ctx,
        g_bad_sm,
        &StatePoolCapacity::default(),
        &store,
        make_cfg(),
    )
    .err()
    .expect("incompatible target_sm must fail");
    assert_eq!(err_sm.category, ErrorCategory::KernelArtifact);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eager_vs_cuda_graph_single_and_dual_lane_with_cublaslt_f32_bf16_pack_and_when() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("multilane_graph_cublaslt");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    // Two matrices W1[8, 8] and W2[8, 8] (F32) + BF16 matrix W_bf16[8, 8] in safetensors.
    let w1: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let w2: Vec<f32> = (0..64).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
    let w_bf16: Vec<f32> = (0..64).map(|i| ((i % 4) as f32 - 1.5) * 0.5).collect();
    let st_path = dir.join("model.safetensors");
    let mut st_map = BTreeMap::new();
    st_map.insert("w1".to_owned(), (DType::F32, vec![8, 8], f32_to_bytes(&w1)));
    st_map.insert("w2".to_owned(), (DType::F32, vec![8, 8], f32_to_bytes(&w2)));
    st_map.insert(
        "w_bf16".to_owned(),
        (DType::BF16, vec![8, 8], f32_to_bf16_bytes(&w_bf16)),
    );
    write_safetensors(&st_path, &st_map).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    let weight_bindings = WeightBindings::new()
        .bind("w1", WeightBind::tensor("w1"))
        .bind("w2", WeightBind::tensor("w2"))
        .bind("w_bf16", WeightBind::tensor("w_bf16"));

    // Build a graph executing two independent cuBLASLt GEMMs on lane 0 and lane 1 (or both on lane 0),
    // joining into a `PackStruct` + `when`-tiled `pack_add` kernel on lane 0!
    let make_graph = |second_lane: u32| {
        let mut b = StepBuilder::new();
        let rows = b.var("rows", 8);
        let in_a = b.input("in_a", DType::F32, [DimExpr::from(rows), 8.into()]);
        let in_bf16 = b.input("in_bf16", DType::BF16, [DimExpr::from(rows), 8.into()]);
        let w1_buf = b.weight("w1", DType::F32, [8, 8]);
        let w2_buf = b.weight("w2", DType::F32, [8, 8]);
        let w_bf16_buf = b.weight("w_bf16", DType::BF16, [8, 8]);
        let ws1 = b.workspace("ws1", DType::F32, [DimExpr::from(rows), 8.into()]);
        let ws2 = b.workspace("ws2", DType::F32, [DimExpr::from(rows), 8.into()]);
        let out_f32 = b.output("out_f32", DType::F32, [DimExpr::from(rows), 8.into()]);
        let out_bf16 = b.output("out_bf16", DType::BF16, [DimExpr::from(rows), 8.into()]);
        let m0 = b.module(
            "m0",
            cubin_sha.clone(),
            cubin_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            ModuleKind::Cubin,
            target_sm.clone(),
        );
        let gemm_f32 = b.op("gemm_f32", |o| {
            let x = o.buf("x", DType::F32, Access::In);
            let w = o.buf("w", DType::F32, Access::In);
            let y = o.buf("y", DType::F32, Access::Out);
            let m = o.dim("m");
            o.gemm(
                ResourceSlice::param(x),
                ResourceSlice::param(w),
                ResourceSlice::param(y),
                DimExpr::param(m),
                8,
                8,
            )
            .trans_b(true);
        });
        let gemm_bf16 = b.op("gemm_bf16", |o| {
            let x = o.buf("x", DType::BF16, Access::In);
            let w = o.buf("w", DType::BF16, Access::In);
            let y = o.buf("y", DType::BF16, Access::Out);
            let m = o.dim("m");
            o.gemm(
                ResourceSlice::param(x),
                ResourceSlice::param(w),
                ResourceSlice::param(y),
                DimExpr::param(m),
                8,
                8,
            )
            .trans_b(true);
        });
        let add_packed = b.op("add_packed", |o| {
            let a = o.buf("a", DType::F32, Access::In);
            let pb = o.buf("b", DType::F32, Access::In);
            let out = o.buf("out", DType::F32, Access::Out);
            let r = o.dim("rows");
            let pack_args = vec![KernelArg::Pack(PackStruct {
                total_bytes: 32,
                fields: vec![
                    PackField {
                        byte_offset: 0,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(a)),
                    },
                    PackField {
                        byte_offset: 8,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(pb)),
                    },
                    PackField {
                        byte_offset: 16,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(out)),
                    },
                    PackField {
                        byte_offset: 24,
                        width_bytes: 4,
                        value: Box::new(KernelArg::dim_u32(DimExpr::param(r) * 8)),
                    },
                ],
            })];
            o.kernel_1d(m0, "pack_add_f32", 1, 64, pack_args.clone())
                .when(r, 1, 3);
            o.kernel_1d(m0, "pack_add_alt_f32", 1, 64, pack_args)
                .when(r, 4, 8);
        });
        b.step_program("run", true, |p| {
            let c0 = p.call(gemm_f32, |c| {
                c.buf(in_a).buf(w1_buf).buf(ws1).dim(rows);
            });
            let c1 = p.call(gemm_f32, |c| {
                c.lane(second_lane).buf(in_a).buf(w2_buf).buf(ws2).dim(rows);
            });
            let c2 = p.call(add_packed, |c| {
                c.after([c0, c1]).buf(ws1).buf(ws2).buf(out_f32).dim(rows);
            });
            p.call(gemm_bf16, |c| {
                c.lane(second_lane)
                    .after([c2])
                    .buf(in_bf16)
                    .buf(w_bf16_buf)
                    .buf(out_bf16)
                    .dim(rows);
            });
        });
        b.verify().expect("multilane graph verifies")
    };

    for rows in [2usize, 5usize] {
        let x: Vec<f32> = (0..rows * 8)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.5)
            .collect();
        let x_bytes = f32_to_bytes(&x);
        let x_bf16_bytes = f32_to_bf16_bytes(&x);
        let vars = BTreeMap::from([("rows".to_owned(), rows as u64)]);

        let mut results: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for second_lane in [0u32, 1u32] {
            for eager in [true, false] {
                let mut eng = Engine::load(
                    ctx.clone(),
                    make_graph(second_lane),
                    &StatePoolCapacity::default(),
                    &store,
                    EngineConfig {
                        artifact_roots: vec![dir.clone()],
                        ranks: RankAssignment::single_gpu(),
                        weight_bindings: weight_bindings.clone(),
                        eager_mode: eager,

                        ..EngineConfig::default()
                    },
                )
                .expect("load multilane engine");

                let prog = eng.program_handle("run").unwrap();
                eng.stage_input("in_a", &x_bytes).unwrap();
                eng.stage_input("in_bf16", &x_bf16_bytes).unwrap();
                let pending = eng.enqueue(prog, &vars).unwrap();
                eng.synchronize(pending).unwrap();

                if !eager {
                    assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 1);
                    // Replay cached CUDA Graph a second time to verify graph bucket reuse.
                    let pending2 = eng.enqueue(prog, &vars).unwrap();
                    eng.synchronize(pending2).unwrap();
                    assert_eq!(EngineDebug::new(&eng).captured_graph_count(), 1);
                }

                let mut out_f32 = vec![0u8; rows * 32];
                let mut out_bf16 = vec![0u8; rows * 16];
                eng.read_output("out_f32", &mut out_f32).unwrap();
                eng.read_output("out_bf16", &mut out_bf16).unwrap();
                results.push((out_f32, out_bf16));
            }
        }

        // All 4 combinations (eager/graph x 1-lane/2-lane) must be byte-identical!
        for combo in &results[1..] {
            assert_eq!(
                combo.0, results[0].0,
                "F32 mismatch across eager/graph x lane combos (rows={rows})"
            );
            assert_eq!(
                combo.1, results[0].1,
                "BF16 mismatch across eager/graph x lane combos (rows={rows})"
            );
        }

        // Check numerical accuracy against exact CPU matmul!
        let got_f32 = bytes_to_f32(&results[0].0);
        let got_bf16 = bf16_bytes_to_f32(&results[0].1);
        for r in 0..rows {
            for c in 0..8 {
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc_bf = 0.0f32;
                for k in 0..8 {
                    acc1 += x[r * 8 + k] * w1[c * 8 + k];
                    acc2 += x[r * 8 + k] * w2[c * 8 + k];
                    acc_bf += x[r * 8 + k] * w_bf16[c * 8 + k];
                }
                assert!((got_f32[r * 8 + c] - (acc1 + acc2)).abs() < 1e-5);
                assert!((got_bf16[r * 8 + c] - acc_bf).abs() < 0.05);
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vmm_copy_plan_and_device_tensors_in_place_weight_refresh() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("vmm_refresh");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    let mut dev_tensors = DeviceTensors::new(ctx.clone());
    dev_tensors
        .insert_from_host("w.vec", DType::F32, vec![8], &f32_to_bytes(&[1.0; 8]))
        .unwrap();
    assert_eq!(dev_tensors.bytes_read_from_disk(), 0);

    let mut b = StepBuilder::new();
    let n = b.var("n", 8);
    let page_ids = b.input("page_ids", DType::U32, [n]);
    let w_vec = b.weight("w_vec", DType::F32, [8]);
    let w_out = b.output("w_out", DType::F32, [8]);
    let kv_pool = b.state(
        "kv_pool",
        StateKind::Paged {
            bytes_per_token: 16,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let m0 = b.module(
        "m0",
        cubin_sha,
        cubin_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        ModuleKind::Cubin,
        target_sm,
    );
    let fill_page = b.op("fill_page", |o| {
        let st = o.state("st", Access::InOut);
        let pt = o.buf("pt", DType::U32, Access::In);
        o.kernel_1d(
            m0,
            "fill_state_u32",
            1,
            32,
            vec![
                KernelArg::param(st),
                KernelArg::param(pt),
                KernelArg::dim_u32(16),
                KernelArg::dim_u32(1024),
                KernelArg::dim_u32(42),
            ],
        );
    });
    let copy_w = b.op("copy_w", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(8),
                KernelArg::const_f32(1.0),
            ],
        );
    });
    b.step_program("fill", true, |p| {
        p.call(fill_page, |c| {
            c.state(kv_pool).buf(page_ids);
        });
    });
    b.step_program("touch_w", false, |p| {
        p.call(copy_w, |c| {
            c.buf(w_vec).buf(w_out);
        });
    });
    let graph = b.verify().unwrap();

    let weight_bindings = WeightBindings::new().bind("w_vec", WeightBind::tensor("w.vec"));

    let mut eng = Engine::load(
        ctx.clone(),
        graph,
        &StatePoolCapacity::new(4, 0),
        &dev_tensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings,
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .unwrap();

    let orig_w_ptr = eng.weight_device_ptrs()["w_vec"];
    let orig_st_ptr = eng.state_pools().state_device_ptrs()["kv_pool"];
    assert_ne!(orig_w_ptr, 0);
    assert_ne!(orig_st_ptr, 0);

    // Fill page 1 via kernel, then D2D copy page 1 -> page 3 via CopyPlan.
    eng.stage_input("page_ids", &1u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("fill").unwrap();
    let pending = eng
        .enqueue(prog, &BTreeMap::from([("n".to_owned(), 1u64)]))
        .unwrap();
    eng.synchronize(pending).unwrap();

    let plan = CopyPlan {
        page_copies: vec![(1, 3)],
        ..CopyPlan::default()
    };
    eng.state_pools().apply_copy_plan(&plan).unwrap();
    let kv_pool = eng.state_pools().state("kv_pool").unwrap();
    let p1 = StatePoolDebug::new(kv_pool)
        .read_span(StateSpan::PagedFrame(1))
        .unwrap();
    let p3 = StatePoolDebug::new(kv_pool)
        .read_span(StateSpan::PagedFrame(3))
        .unwrap();
    assert_eq!(p1, p3);
    assert_eq!(u32::from_le_bytes([p3[0], p3[1], p3[2], p3[3]]), 42);

    // In-place weight refresh from DeviceTensors preserves device address & updates bytes.
    let mut updated = DeviceTensors::new(ctx);
    updated
        .insert_from_host("w.vec", DType::F32, vec![8], &f32_to_bytes(&[7.5; 8]))
        .unwrap();
    eng.refresh_weights_in_place(&updated, &RankAssignment::single_gpu())
        .unwrap();
    assert_eq!(eng.weight_device_ptrs()["w_vec"], orig_w_ptr);
    let mut w_host = vec![0u8; 32];
    EngineDebug::new(&eng)
        .read_buffer("w_vec", 0, &mut w_host)
        .unwrap();
    assert_eq!(bytes_to_f32(&w_host), vec![7.5; 8]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn derive_per_call_source_liveness_var_handles_and_cuobjdump_sass() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("derive_liveness_and_handles");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    // 1. Verify real `cuobjdump -sass` execution succeeds on a clean compiled `.cubin`.
    let cubin_bytes = fs::read(&cubin_path).unwrap();
    scan_peer_sass_forbidden("m0", "scale_add_f32", &cubin_bytes)
        .expect("real cuobjdump -sass scan on non-multicast kernel must succeed");

    // 2. Build a single Derive program with 3 sequential layers (3 distinct 1 KiB Source buffers ->
    //    3 resident Weight buffers) and verify peak live Source VRAM stays capped at 1 KiB (1 layer),
    //    never 3 KiB!
    let layer_elems = 256usize; // 1024 bytes per layer
    let layer_bytes = (layer_elems * 4) as u64;
    let st_path = dir.join("layers.safetensors");
    let mut st_map = BTreeMap::new();
    for l in 0..3usize {
        let vals: Vec<f32> = (0..layer_elems)
            .map(|i| ((l + 1) as f32) + (i as f32) * 0.25)
            .collect();
        st_map.insert(
            format!("layer{l}.raw"),
            (DType::F32, vec![layer_elems as u64], f32_to_bytes(&vals)),
        );
    }
    write_safetensors(&st_path, &st_map).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    let mut b = StepBuilder::new();
    let elems = b.var("elems", layer_elems as u64);
    let in_x = b.input("in_x", DType::F32, [elems]);
    let out_y = b.output("out_y", DType::F32, [elems]);
    let m0 = b.module(
        "m0",
        cubin_sha,
        cubin_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        ModuleKind::Cubin,
        target_sm,
    );
    let derive_copy = b.op("derive_copy", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            2,
            128,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(layer_elems as u64),
                KernelArg::const_f32(2.0),
            ],
        );
    });
    let scale_add = b.op("scale_add", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let w = o.buf("w", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let n = o.dim("n");
        o.kernel_1d(
            m0,
            "scale_add_f32",
            DimExpr::ceil_div(DimExpr::param(n), 128),
            128,
            vec![
                KernelArg::param(x),
                KernelArg::param(w),
                KernelArg::param(y),
                KernelArg::dim_u32(DimExpr::param(n)),
                KernelArg::const_f32(1.0),
            ],
        );
    });

    let mut weight_bindings = WeightBindings::new();
    let mut layer_pairs = Vec::new();
    for l in 0..3usize {
        let src_name = format!("src_{l}");
        let src = b.staging(&src_name, DType::F32, [layer_elems as u64]);
        let dst = b.weight_derived(format!("w_{l}"), DType::F32, [layer_elems as u64]);
        weight_bindings
            .bindings
            .insert(src_name, WeightBind::tensor(format!("layer{l}.raw")));
        layer_pairs.push((src, dst));
    }
    let w_2 = layer_pairs[2].1;
    b.init_program("derive_all", |p| {
        for &(src, dst) in &layer_pairs {
            p.call(derive_copy, |c| {
                c.buf(src).buf(dst);
            });
        }
    });
    b.step_program("run", true, |p| {
        p.call(scale_add, |c| {
            c.buf(in_x).buf(w_2).buf(out_y).dim(elems);
        });
    });
    let verified = b.verify().expect("3-layer derive graph verifies");

    let mut eng = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::default(),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings,
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load 3-layer derive engine");

    let (freed_sources, peak_source_bytes) = EngineDebug::new(&eng).derive_stats();
    assert_eq!(freed_sources, 3);
    assert_eq!(
        peak_source_bytes, layer_bytes as usize,
        "peak live Derive Source VRAM must equal a single layer, never 3x"
    );

    // Verify every derived weight buffer holds exact `src * 2.0`.
    for l in 0..3usize {
        let mut host = vec![0u8; layer_bytes as usize];
        EngineDebug::new(&eng)
            .read_buffer(&format!("w_{l}"), 0, &mut host)
            .unwrap();
        let got = bytes_to_f32(&host);
        for (i, &v) in got.iter().enumerate() {
            let expected = (((l + 1) as f32) + (i as f32) * 0.25) * 2.0;
            assert!((v - expected).abs() < 1e-6);
        }
    }

    // 4. Verify zero-string-lookup `stage_input_handle` + `enqueue_handles`, >8 concurrent
    //    `PendingStep` pipelining (never aliasing step events), and rejection of undeclared var typos.
    let prog = eng.program_handle("run").unwrap();
    let elems_h = eng.var_handle("elems").unwrap();
    let in_h = eng.buffer_handle("in_x").unwrap();
    let out_h = eng.buffer_handle("out_y").unwrap();
    eng.stage_input_handle(in_h, &f32_to_bytes(&[10.0; 16]))
        .unwrap();

    let typo_err = eng
        .enqueue(
            prog,
            &BTreeMap::from([("elems".to_owned(), 16u64), ("typo_var".to_owned(), 1u64)]),
        )
        .err()
        .expect("undeclared var typo must be rejected");
    assert_eq!(typo_err.category, ErrorCategory::CallerApi);

    let mut inflight = Vec::new();
    for step_idx in 0..12usize {
        let base_val = 10.0 + step_idx as f32;
        eng.stage_input_handle(in_h, &f32_to_bytes(&[base_val; 16]))
            .expect("zero-stall async input staging must succeed");
        inflight.push(
            eng.enqueue_handles(prog, &[(elems_h, 16)])
                .expect("enqueue_handles must grow step_events beyond 8 without aliasing"),
        );
    }
    for pending in inflight {
        eng.synchronize(pending).unwrap();
    }
    let mut out_raw = vec![0u8; 16 * 4];
    eng.read_output_handle(out_h, &mut out_raw).unwrap();
    let out_vals = bytes_to_f32(&out_raw);
    for (i, &v) in out_vals.iter().enumerate() {
        let expected = 21.0 + (3.0 + (i as f32) * 0.25) * 2.0;
        assert!((v - expected).abs() < 1e-5);
    }

    // 5. Verify Engine::refresh_weights_in_place recomputes derived weights at identical addresses!
    let w_ptrs_before = eng.weight_device_ptrs();
    let mut updated_dev = DeviceTensors::new(Arc::clone(eng.context()));
    for l in 0..3usize {
        let vals: Vec<f32> = (0..layer_elems)
            .map(|i| ((l + 10) as f32) + (i as f32) * 0.5)
            .collect();
        updated_dev
            .insert_from_host(
                format!("layer{l}.raw"),
                DType::F32,
                vec![layer_elems as u64],
                &f32_to_bytes(&vals),
            )
            .unwrap();
    }
    eng.refresh_weights_in_place(&updated_dev, &RankAssignment::single_gpu())
        .expect("Engine::refresh_weights_in_place must re-run Derive programs");
    assert_eq!(eng.weight_device_ptrs(), w_ptrs_before);
    let mut w2_host = vec![0u8; layer_bytes as usize];
    EngineDebug::new(&eng)
        .read_buffer("w_2", 0, &mut w2_host)
        .unwrap();
    let w2_got = bytes_to_f32(&w2_host);
    for (i, &v) in w2_got.iter().enumerate() {
        let expected = (12.0 + (i as f32) * 0.5) * 2.0;
        assert!((v - expected).abs() < 1e-5);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn extended_smem_max_sharded_5mib_double_buf_engine_send_and_pending_limit_no_mutation() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("hardening_core");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    // 1. Create a 5 MiB (1,310,720 f32) checkpoint weight (> DEFAULT_STAGING_CHUNK_BYTES = 4 MiB)
    //    to exercise multi-window double-buffered H2D slot flipping + parallel pread + single-GPU
    //    `WeightBind::Shard` (`topology.groups["tp"] = 1` with `RankAssignment::single_gpu()`).
    let big_elems = 5 * 1024 * 1024 / 4; // 1_310_720 f32s = 5 MiB
    let big_bytes = (big_elems * 4) as u64;
    let big_vals: Vec<f32> = (0..big_elems)
        .map(|i| ((i % 97) as f32) * 0.125 - 6.0)
        .collect();
    let st_path = dir.join("big.safetensors");
    let mut st_map = BTreeMap::new();
    st_map.insert(
        "big.w".to_owned(),
        (
            DType::F32,
            vec![1024, (big_elems / 1024) as u64],
            f32_to_bytes(&big_vals),
        ),
    );
    write_safetensors(&st_path, &st_map).unwrap();
    let store = SafetensorsDir::open(&st_path).unwrap();

    let weight_bindings =
        WeightBindings::new().bind("w_big", WeightBind::tensor("big.w").shard("tp", 0));

    // Two ops targeting the SAME `CUfunction` (`smem_probe_f32`): `op_a_64k` (64 KiB) is visited
    // BEFORE `op_z_52k` (52 KiB) in alphabetical order; max aggregation must preserve 64 KiB.
    let build_graph = |tp_size: u32| {
        let mut b = StepBuilder::new();
        let _tp = b.group("tp", tp_size);
        let in_x = b.input("in_x", DType::F32, [1]);
        let w_big = b.weight(
            "w_big",
            DType::F32,
            [(big_elems as u64) / u64::from(tp_size)],
        );
        let out_a = b.output("out_a", DType::F32, [1]);
        let out_z = b.output("out_z", DType::F32, [1]);
        let m0 = b.module(
            "m0",
            cubin_sha.clone(),
            cubin_path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            ModuleKind::Cubin,
            target_sm.clone(),
        );
        let op_a_64k = b.op("op_a_64k", |o| {
            let x = o.buf("x", DType::F32, Access::In);
            let y = o.buf("y", DType::F32, Access::Out);
            let smem_bytes = 64 * 1024u64;
            o.kernel_1d(
                m0,
                "smem_probe_f32",
                1,
                32,
                vec![
                    KernelArg::param(x),
                    KernelArg::param(y),
                    KernelArg::dim_u32(smem_bytes / 4),
                ],
            )
            .shared_mem(smem_bytes);
        });
        let op_z_52k = b.op("op_z_52k", |o| {
            let x = o.buf("x", DType::F32, Access::In);
            let y = o.buf("y", DType::F32, Access::Out);
            let smem_bytes = 52 * 1024u64;
            o.kernel_1d(
                m0,
                "smem_probe_f32",
                1,
                32,
                vec![
                    KernelArg::param(x),
                    KernelArg::param(y),
                    KernelArg::dim_u32(smem_bytes / 4),
                ],
            )
            .shared_mem(smem_bytes);
        });
        b.step_program("run", true, |p| {
            p.call(op_a_64k, |c| {
                c.buf(in_x).buf(out_a);
            });
            p.call(op_z_52k, |c| {
                c.buf(in_x).buf(out_z);
            });
        });
        b.step_program("touch_w", false, |p| {
            p.call(op_z_52k, |c| {
                c.buf(w_big).buf(out_z);
            });
        });
        b.verify().expect("smem + sharded weight graph must verify")
    };

    // Multi-GPU topology (`tp = 2`) with `RankAssignment::single_gpu()` MUST fail cleanly.
    let err_tp2 = Engine::load(
        ctx.clone(),
        build_graph(2),
        &StatePoolCapacity::default(),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings: weight_bindings.clone(),
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .err()
    .expect("tp=2 graph with single_gpu() ranks must be rejected");
    assert_eq!(err_tp2.category, ErrorCategory::CallerApi);

    // Single-GPU topology (`tp = 1`) with `RankAssignment::single_gpu()` loads the 5 MiB weight cleanly.
    let mut eng = Engine::load(
        ctx,
        build_graph(1),
        &StatePoolCapacity::default(),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings,
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("tp=1 sharded 5 MiB weight + 64 KiB/52 KiB smem graph must load");
    assert_eq!(store.bytes_read_from_disk(), big_bytes);

    // Spot-check first, middle (past 4 MiB boundary), and last floats of the 5 MiB resident weight.
    for idx in [0usize, 1_048_576, big_elems - 1] {
        let mut raw = [0u8; 4];
        EngineDebug::new(&eng)
            .read_buffer("w_big", idx * 4, &mut raw)
            .unwrap();
        assert_eq!(f32::from_le_bytes(raw), big_vals[idx]);
    }

    // 2. Move `Engine` onto a dedicated worker thread (`Engine: Send`) and run BOTH 64 KiB and
    //    52 KiB shared-memory ops on the same `CUfunction`, then test 256-PendingStep rejection
    //    atomicity (the 257th call must NOT mutate GPU output!).
    let (out_a_val, out_z_val, post_reject_val) = std::thread::spawn(move || {
        let prog = eng.program_handle("run").unwrap();
        let in_h = eng.buffer_handle("in_x").unwrap();
        let out_a_h = eng.buffer_handle("out_a").unwrap();
        let out_z_h = eng.buffer_handle("out_z").unwrap();

        eng.stage_input_handle(in_h, &10.0f32.to_le_bytes())
            .unwrap();
        let p = eng.enqueue_handles(prog, &[]).unwrap();
        eng.synchronize(p).unwrap();

        let mut buf_a = [0u8; 4];
        let mut buf_z = [0u8; 4];
        eng.read_output_handle(out_a_h, &mut buf_a).unwrap();
        eng.read_output_handle(out_z_h, &mut buf_z).unwrap();

        // Hold 256 live PendingStep handles producing output `21.0` (10 + 11).
        let mut inflight = Vec::with_capacity(256);
        for _ in 0..256 {
            inflight.push(eng.enqueue_handles(prog, &[]).unwrap());
        }
        // Stage a distinct input `999.0` and attempt a 257th enqueue -> MUST reject BEFORE launch!
        eng.stage_input_handle(in_h, &999.0f32.to_le_bytes())
            .unwrap();
        let limit_err = eng
            .enqueue_handles(prog, &[])
            .err()
            .expect("257th live PendingStep must fail with CallerApi");
        assert_eq!(limit_err.category, ErrorCategory::CallerApi);

        for pending in inflight {
            eng.synchronize(pending).unwrap();
        }
        let mut after_buf = [0u8; 4];
        eng.read_output_handle(out_a_h, &mut after_buf).unwrap();

        (
            f32::from_le_bytes(buf_a),
            f32::from_le_bytes(buf_z),
            f32::from_le_bytes(after_buf),
        )
    })
    .join()
    .expect("worker thread executing moved Engine must succeed");

    assert!((out_a_val - 21.0).abs() < 1e-6);
    assert!((out_z_val - 21.0).abs() < 1e-6);
    assert!(
        (post_reject_val - 21.0).abs() < 1e-6,
        "rejected 257th enqueue must not have launched GPU work (got {post_reject_val})"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tma_pdl_cluster_peer_sass_rejection_weight_once_refresh_and_multiframe_vericache() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let (major, _) = ctx.compute_capability();
    let target_sm = ctx.sm_tag();
    let dir = work_dir("advanced_gpu_paths");

    // 1. Multi-TU `.nv_fatbin` (.so compiled from 2 separate .cu files) + weight-dependent `Once`
    //    refresh + multi-frame VeriCache GPU chunking (`page_bytes = 8192`, `frame_size = 4096` ->
    //    2 chunks/page) + TMA / PDL / cluster on sm_90+ GPUs.
    let tu1_cu = dir.join("tu1.cu");
    let tu2_cu = dir.join("tu2.cu");
    let multi_so = dir.join("libmulti_tu.so");
    fs::write(
        &tu1_cu,
        r#"
#include <cuda.h>
#include <stdint.h>

extern "C" __global__ void tma_pdl_probe(
    const __grid_constant__ CUtensorMap tm,
    const float* w_once,
    float* out_y
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_y[0] = w_once[0] + (float)sizeof(tm);
    }
}

extern "C" __global__ void basic_probe(
    const float* w_bound,
    const float* w_once,
    float* out_y
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_y[0] = w_once[0] + w_bound[0];
    }
}
"#,
    )
    .unwrap();
    fs::write(
        &tu2_cu,
        r#"
#include <stdint.h>

extern "C" __global__ void once_from_weight(
    const float* w_bound,
    float* c_table
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16) {
        c_table[i] = w_bound[i] * 3.0f + 1.0f;
    }
}

extern "C" __global__ void fill_big_page_u32(
    uint32_t* kv_state,
    const uint32_t* page_id_in,
    uint32_t words_per_page
) {
    uint32_t pid = page_id_in[0];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words_per_page) {
        kv_state[pid * words_per_page + i] = (pid + 1u) * 10000u + i;
    }
}
"#,
    )
    .unwrap();

    let arch_flag = format!("-arch={target_sm}");
    let out_so = Command::new("nvcc")
        .args(["-shared", "-Xcompiler", "-fPIC", &arch_flag, "-o"])
        .arg(&multi_so)
        .arg(&tu1_cu)
        .arg(&tu2_cu)
        .output()
        .expect("nvcc must compile multi-TU .so");
    assert!(
        out_so.status.success(),
        "nvcc multi-TU failed:\n{}",
        String::from_utf8_lossy(&out_so.stderr)
    );
    let so_sha = sha256_hex(&fs::read(&multi_so).unwrap());

    // Initial bound weight `w.base` = [2.0; 16] (64 bytes, 16-byte aligned for 2D TMA 4x4 f32).
    let mut dev_t = DeviceTensors::new(ctx.clone());
    dev_t
        .insert_from_host("w.base", DType::F32, vec![4, 4], &f32_to_bytes(&[2.0; 16]))
        .unwrap();

    let use_sm90 = major >= 9;
    let mut b = StepBuilder::new();
    let page_id = b.input("page_id", DType::U32, [1]);
    let w_base = b.weight("w_base", DType::F32, [4, 4]);
    let c_from_w = b.carry("c_from_w", DType::F32, [16]);
    let out_y = b.output("out_y", DType::F32, [1]);
    // 8192 bytes per page (= 2 x 4096 VeriCache frames -> multi-chunk GPU hydration!).
    let big_kv = b.state(
        "big_kv",
        StateKind::Paged {
            bytes_per_token: 1024,
            tokens_per_page: 8,
        },
        false,
        None,
    );
    let m_multi = b.module(
        "m_multi",
        so_sha,
        multi_so.file_name().unwrap().to_string_lossy().into_owned(),
        ModuleKind::NvFatbin,
        target_sm.clone(),
    );
    let once_init = b.op("once_init", |o| {
        let w = o.buf("w", DType::F32, Access::In);
        let c = o.buf("c", DType::F32, Access::Out);
        o.kernel_1d(
            m_multi,
            "once_from_weight",
            1,
            32,
            vec![KernelArg::param(w), KernelArg::param(c)],
        );
    });
    let tma_probe = b.op("tma_probe", |o| {
        let w = o.buf("w", DType::F32, Access::In);
        let c = o.buf("c", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        if use_sm90 {
            let mut launch = o.kernel_1d(
                m_multi,
                "tma_pdl_probe",
                1,
                32,
                vec![
                    KernelArg::TensorMap(TensorMapDecl {
                        base: OpResource::Param(w),
                        dtype: DType::F32,
                        dims: vec![DimExpr::Const(4), DimExpr::Const(4)],
                        box_dims: vec![4, 4],
                        strides: vec![DimExpr::Const(16)],
                        swizzle: SwizzleMode::None,
                    }),
                    KernelArg::param(c),
                    KernelArg::param(y),
                ],
            );
            launch.cluster([1, 1, 1]).pdl(true);
        } else {
            o.kernel_1d(
                m_multi,
                "basic_probe",
                1,
                32,
                vec![
                    KernelArg::param(w),
                    KernelArg::param(c),
                    KernelArg::param(y),
                ],
            );
        }
    });
    let fill_big_kv = b.op("fill_big_kv", |o| {
        let st = o.state("st", Access::InOut);
        let pid = o.buf("pid", DType::U32, Access::In);
        o.kernel_1d(
            m_multi,
            "fill_big_page_u32",
            16,
            128,
            vec![
                KernelArg::param(st),
                KernelArg::param(pid),
                KernelArg::dim_u32(2048),
            ],
        );
    });
    b.init_program("init_once", |p| {
        p.call(once_init, |c| {
            c.buf(w_base).buf(c_from_w);
        });
    });
    b.step_program("step_tma", true, |p| {
        p.call(tma_probe, |c| {
            c.buf(w_base).buf(c_from_w).buf(out_y);
        });
        p.call(fill_big_kv, |c| {
            c.state(big_kv).buf(page_id);
        });
    });
    let verified = b
        .verify()
        .expect("multi-TU TMA/PDL/cluster + Init graph must verify");

    let weight_bindings = WeightBindings::new().bind("w_base", WeightBind::tensor("w.base"));

    let mut eng = Engine::load(
        ctx.clone(),
        verified,
        &StatePoolCapacity::new(4, 0),
        &dev_t,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings,
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load multi-TU engine");

    eng.stage_input("page_id", &0u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("step_tma").unwrap();
    let p = eng.enqueue_handles(prog, &[]).unwrap();
    eng.synchronize(p).unwrap();
    let mut y_bytes = [0u8; 4];
    eng.read_output("out_y", &mut y_bytes).unwrap();
    let expected_first = if use_sm90 { 7.0 + 128.0 } else { 7.0 + 2.0 };
    assert!((f32::from_le_bytes(y_bytes) - expected_first).abs() < 1e-6);

    // `Engine::refresh_weights_in_place` updates BOTH `w_base` and `c_from_w` in place!
    let mut updated = DeviceTensors::new(ctx.clone());
    updated
        .insert_from_host("w.base", DType::F32, vec![4, 4], &f32_to_bytes(&[5.0; 16]))
        .unwrap();
    eng.refresh_weights_in_place(&updated, &RankAssignment::single_gpu())
        .expect("Engine::refresh_weights_in_place must re-run weight-dependent Once");
    let p2 = eng.enqueue_handles(prog, &[]).unwrap();
    eng.synchronize(p2).unwrap();
    eng.read_output("out_y", &mut y_bytes).unwrap();
    let expected_second = if use_sm90 { 16.0 + 128.0 } else { 16.0 + 5.0 };
    assert!((f32::from_le_bytes(y_bytes) - expected_second).abs() < 1e-6);

    // External-VMM 1:1 VeriCache roundtrip (8192-byte frame -> GPU VRAM -> Host DRAM cascade -> GPU VRAM)!
    let big_kv = eng.state_pools().state("big_kv").unwrap();
    let orig_page0 = StatePoolDebug::new(big_kv)
        .read_span(StateSpan::PagedFrame(0))
        .unwrap();
    assert_eq!(orig_page0.len(), 8192);
    let orig_sha = sha256_hex(&orig_page0);
    let specs = vec![StateSpec::Paged {
        name: "big_kv".to_owned(),
        bytes_per_token: 1024,
        tokens_per_page: 8,
    }];
    let fp = layout_fingerprint(&specs, "external-vmm-8k-test").unwrap();
    let ns = KeyNamespace::new("tenant-mf", fp).unwrap();
    let key0 = ns.derive_full_page_key(PrefixHasher::digest_of(&[1, 2, 3, 4, 5, 6, 7, 8]), 0);

    let state_pools = eng.state_pools_arc();
    let mut session = CacheSession::open(Arc::clone(&state_pools), CacheSessionConfig::new(4))
        .expect("open external-VMM VeriCache session");
    assert_eq!(session.frame_size(), 8192);
    let s0 = session
        .register_compute_stream(eng.compute_stream_ref())
        .expect("register compute stream");
    let res = session
        .cache_mut()
        .alloc_mut(PAGED_ARENA, TierKind::Gpu)
        .expect("alloc GPU page");
    let src_pid = res.slot_index();
    if src_pid != 0 {
        let copy = CopyPlan {
            page_copies: vec![(0, src_pid)],
            ..CopyPlan::default()
        };
        eng.apply_copy_plan_async(&copy).unwrap();
    }
    let outcome = session
        .cache_mut()
        .freeze_async(res, key0, s0, SealMode::InsertIfAbsent)
        .map_err(|(e, _)| e)
        .expect("freeze external GPU page");
    assert!(!outcome.deduplicated);
    let mut published = false;
    for _ in 0..10_000 {
        let _ = session.poll().expect("poll");
        if outcome.block.is_published() {
            published = true;
            break;
        }
        std::thread::yield_now();
    }
    assert!(published, "frozen GPU page must transition to Published");

    // Safety interlock: wipe_vmm_when_gpu_empty must refuse while a BlockRef is still pinned.
    let pinned_err = session
        .wipe_vmm_when_gpu_empty(&[0, 1, 2, 3], &[])
        .expect_err("pinned BlockRef must block VMM wipe");
    assert_eq!(pinned_err.category, ErrorCategory::CudaDriver);

    drop(outcome);
    let _ = session.poll().expect("reap dropped BlockRef");

    // Evict GPU VRAM -> cascade demotes page into Host DRAM, then zero all VMM pages.
    let evicted = drain_paged_gpu_and_wipe(&mut session, &[0, 1, 2, 3])
        .expect("evict cold GPU frames and wipe VMM");
    assert!(evicted >= 1);
    assert_eq!(
        session.probe_local(PAGED_ARENA, &[key0]),
        vec![Some(TierKind::Dram)]
    );

    // Promote from Host DRAM back into external VMM GPU pool and verify SHA-256 parity.
    let promoted = session
        .cache_mut()
        .copy_to_tier_async(
            PAGED_ARENA,
            key0,
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::on_stream(s0),
        )
        .expect("promote Dram -> Gpu");
    for _ in 0..10_000 {
        let _ = session.poll().expect("poll H2D");
        if promoted.block.is_published() {
            break;
        }
        std::thread::yield_now();
    }
    assert!(promoted.block.is_published());
    let hydrated_bytes = StatePoolDebug::new(state_pools.state("big_kv").unwrap())
        .read_span(StateSpan::PagedFrame(promoted.block.slot_index()))
        .unwrap();
    assert_eq!(sha256_hex(&hydrated_bytes), orig_sha);
    drop(promoted);
    let _ = session.poll().expect("cleanup reap");
    session
        .shutdown()
        .expect("external-VMM VeriCache cascade roundtrip shutdown");

    // 2. End-to-end `Engine::load` rejecting a real `nvcc`-compiled `multimem.ld_reduce`
    //    (`LDGMC`) peer kernel via `cuobjdump -sass` on sm_90+ GPUs!
    if use_sm90 {
        let peer_cu = dir.join("peer_bad.cu");
        let peer_cubin = dir.join("peer_bad.cubin");
        fs::write(
            &peer_cu,
            r#"
#include <stdint.h>
extern "C" __global__ void peer_multimem_bad(const uint64_t* peer_tbl, uint32_t* out) {
    uint32_t v;
    asm volatile("multimem.ld_reduce.global.add.u32 %0, [%1];" : "=r"(v) : "l"(peer_tbl));
    *out = v;
}
"#,
        )
        .unwrap();
        let sm_accel = format!("{target_sm}a");
        let out_peer = Command::new("nvcc")
            .args(["-cubin", &format!("-arch={sm_accel}"), "-o"])
            .arg(&peer_cubin)
            .arg(&peer_cu)
            .output()
            .expect("nvcc must compile peer_bad.cu");
        assert!(
            out_peer.status.success(),
            "nvcc peer_bad.cu failed:\n{}",
            String::from_utf8_lossy(&out_peer.stderr)
        );
        let peer_sha = sha256_hex(&fs::read(&peer_cubin).unwrap());
        let mut pb = StepBuilder::new();
        let tp = pb.group("tp", 1);
        let peer_target = pb.inout("peer_target", DType::U32, [4]);
        pb.export_buffer(peer_target);
        let peer_tbl = pb.peer_table("peer_tbl", tp, peer_target);
        let out_u32 = pb.output("out_u32", DType::U32, [1]);
        let m_peer = pb.module(
            "m_peer",
            peer_sha,
            peer_cubin
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            ModuleKind::Cubin,
            sm_accel,
        );
        let bad_peer_op = pb.op("bad_peer_op", |o| {
            let pt = o.buf("pt", DType::U64, Access::In);
            let out = o.buf("o", DType::U32, Access::Out);
            o.kernel_1d(
                m_peer,
                "peer_multimem_bad",
                1,
                32,
                vec![KernelArg::param(pt), KernelArg::param(out)],
            );
        });
        pb.step_program("run_peer", false, |p| {
            p.call(bad_peer_op, |c| {
                c.buf(peer_tbl).buf(out_u32);
            });
        });
        let peer_graph = pb.verify().expect("peer_bad graph verifies statically");

        let peer_err = Engine::load(
            ctx,
            peer_graph,
            &StatePoolCapacity::default(),
            &dev_t,
            EngineConfig {
                artifact_roots: vec![dir.clone()],
                ranks: RankAssignment::single_gpu(),
                eager_mode: true,

                ..EngineConfig::default()
            },
        )
        .err()
        .expect("Engine::load must reject real LDGMC peer kernel via cuobjdump -sass");
        assert_eq!(peer_err.category, ErrorCategory::KernelArtifact);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn call_range_eager_debug_buffers_and_vmm_slice_writeback() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("call_range_debug");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    let mut dev_tensors = DeviceTensors::new(ctx.clone());
    let w1: Vec<f32> = (0..64)
        .map(|i| if i % 9 == 0 { 2.0 } else { 0.0 })
        .collect();
    dev_tensors
        .insert_from_host("w.m1", DType::F32, vec![8, 8], &f32_to_bytes(&w1))
        .unwrap();

    let mut b = StepBuilder::new();
    let rows = b.var("rows", 4);
    let in_a = b.input("in_a", DType::F32, [DimExpr::from(rows), 8.into()]);
    let w1_buf = b.weight("w1", DType::F32, [8, 8]);
    let ws1 = b.workspace("ws1", DType::F32, [DimExpr::from(rows), 8.into()]);
    let out_y = b.output("out_y", DType::F32, [DimExpr::from(rows), 8.into()]);
    let kv_st = b.state(
        "kv_st",
        StateKind::Paged {
            bytes_per_token: 32,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let m0 = b.module(
        "m0",
        cubin_sha,
        cubin_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        ModuleKind::Cubin,
        target_sm,
    );
    let gemm_f32 = b.op("gemm_f32", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let w = o.buf("w", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::Out);
        let m = o.dim("m");
        o.gemm(
            ResourceSlice::param(x),
            ResourceSlice::param(w),
            ResourceSlice::param(y),
            DimExpr::param(m),
            8,
            8,
        )
        .trans_b(true);
    });
    let add_bias = b.op("add_bias", |o| {
        let a = o.buf("a", DType::F32, Access::In);
        let pb = o.buf("b", DType::F32, Access::In);
        let out = o.buf("out", DType::F32, Access::Out);
        let r = o.dim("rows");
        o.kernel_1d(
            m0,
            "scale_add_f32",
            1,
            64,
            vec![
                KernelArg::param(a),
                KernelArg::param(pb),
                KernelArg::param(out),
                KernelArg::dim_u32(DimExpr::param(r) * 8),
                KernelArg::const_f32(1.0),
            ],
        );
    });
    let touch_kv = b.op("touch_kv", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let st = o.state("st", Access::InOut);
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            1,
            32,
            vec![
                KernelArg::param(x),
                KernelArg::param(st),
                KernelArg::dim_u32(0),
                KernelArg::const_f32(1.0),
            ],
        );
    });
    b.step_program("run", true, |p| {
        let c0 = p.call(gemm_f32, |c| {
            c.buf(in_a).buf(w1_buf).buf(ws1).dim(rows);
        });
        p.call(add_bias, |c| {
            c.after([c0]).buf(ws1).buf(in_a).buf(out_y).dim(rows);
        });
    });
    b.step_program("touch_kv", false, |p| {
        p.call(touch_kv, |c| {
            c.buf(in_a).state(kv_st);
        });
    });
    let graph = b.verify().unwrap();

    let weight_bindings = WeightBindings::new().bind("w1", WeightBind::tensor("w.m1"));

    let mut eng = Engine::load(
        ctx,
        graph,
        &StatePoolCapacity::new(4, 2),
        &dev_tensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            weight_bindings,
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load call-range debug engine");

    let run_pid = eng.active_graph().program_id("run").unwrap();
    assert_eq!(
        veriengine_step::graph_ir(eng.active_graph())
            .program(run_pid)
            .unwrap()
            .calls
            .len(),
        2
    );
    assert_eq!(
        EngineDebug::new(&eng).buffer_size_bytes("ws1").unwrap(),
        128
    );

    // Writing immutable resident Weight via debug API must be rejected cleanly.
    assert_eq!(
        EngineDebug::new(&eng)
            .write_buffer("w1", 0, &[0u8; 4])
            .expect_err("Weight debug write must be rejected")
            .category,
        ErrorCategory::CallerApi
    );

    let prog = eng.program_handle("run").unwrap();
    let x: Vec<f32> = (1..=16).map(|i| i as f32 * 0.5).collect();
    let vars = BTreeMap::from([("rows".to_owned(), 2u64)]);
    eng.stage_input("in_a", &f32_to_bytes(&x)).unwrap();

    // Full execution reference.
    let pending = eng.enqueue(prog, &vars).unwrap();
    eng.synchronize(pending).unwrap();
    let mut expected_out = vec![0u8; 64];
    eng.read_output("out_y", &mut expected_out).unwrap();

    // Split execution via run_call_range_eager (0..1 -> read ws1 -> zero -> restore ws1 -> 1..2).
    EngineDebug::new(&eng).zero_workspaces().unwrap();
    let mut zero_check = vec![1u8; 64];
    EngineDebug::new(&eng)
        .read_buffer("ws1", 0, &mut zero_check)
        .unwrap();
    assert!(zero_check.iter().all(|&b| b == 0));

    EngineDebug::run_call_range_eager(&mut eng, prog, &vars, 0..1).unwrap();
    let mut ws1_bytes = vec![0u8; 64];
    EngineDebug::new(&eng)
        .read_buffer("ws1", 0, &mut ws1_bytes)
        .unwrap();
    let ws1_f32 = bytes_to_f32(&ws1_bytes);
    for (i, &val) in ws1_f32.iter().enumerate() {
        assert!((val - x[i] * 2.0).abs() < 1e-5);
    }

    // Zero workspaces, re-inject saved ws1 via write_buffer, run call 1..2 in isolation!
    EngineDebug::new(&eng).zero_workspaces().unwrap();
    EngineDebug::new(&eng)
        .write_buffer("ws1", 0, &ws1_bytes)
        .unwrap();
    EngineDebug::run_call_range_eager(&mut eng, prog, &vars, 1..2).unwrap();
    let mut isolated_out = vec![0u8; 64];
    eng.read_output("out_y", &mut isolated_out).unwrap();
    assert_eq!(isolated_out, expected_out);

    // Verify VmmStatePool slice writeback roundtrip on page 1 at offset 64 via StatePoolDebug.
    let kv = eng.state_pools().state("kv_st").unwrap();
    let patch: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    StatePoolDebug::new(kv)
        .write_span_slice(StateSpan::PagedFrame(1), 64, &patch)
        .unwrap();
    let page_bytes = StatePoolDebug::new(kv)
        .read_span(StateSpan::PagedFrame(1))
        .unwrap();
    assert_eq!(&page_bytes[64..128], patch.as_slice());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn merged_paged_vmm_planes_state_byte_offset_copy_plan_and_vericache_roundtrip() {
    use veriengine_pool::recommended_frame_size;

    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("merged_paged_planes");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    let specs = vec![
        StateSpec::Paged {
            name: "plane_b".to_owned(),
            bytes_per_token: 48,
            tokens_per_page: 4,
        },
        StateSpec::Paged {
            name: "plane_a".to_owned(),
            bytes_per_token: 32,
            tokens_per_page: 4,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    assert_eq!(frame_size, 4096);
    let stride_words = (frame_size / 4) as u64;

    let dev_tensors = DeviceTensors::new(ctx.clone());
    let mut b = StepBuilder::new();
    let n = b.var("n", 1);
    let page_ids = b.input("page_ids", DType::U32, [n]);
    let plane_b = b.state(
        "plane_b",
        StateKind::Paged {
            bytes_per_token: 48,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let plane_a = b.state(
        "plane_a",
        StateKind::Paged {
            bytes_per_token: 32,
            tokens_per_page: 4,
        },
        false,
        None,
    );
    let m0 = b.module(
        "m0",
        cubin_sha,
        cubin_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        ModuleKind::Cubin,
        target_sm,
    );
    let fill_plane_slice = b.op("fill_plane_slice", |o| {
        let st = o.state("st", Access::InOut);
        let pt = o.buf("pt", DType::U32, Access::In);
        let words = o.dim("words");
        let base_val = o.dim("base_val");
        o.kernel_1d(
            m0,
            "fill_state_u32",
            1,
            64,
            vec![
                KernelArg::param(st),
                KernelArg::param(pt),
                KernelArg::dim_u32(DimExpr::param(words)),
                KernelArg::dim_u32(stride_words),
                KernelArg::dim_u32(DimExpr::param(base_val)),
            ],
        );
    });
    b.step_program("fill_planes", true, |p| {
        p.call(fill_plane_slice, |c| {
            c.state(plane_a).buf(page_ids).dim(32).dim(100);
        });
        p.call(fill_plane_slice, |c| {
            c.state(plane_b).buf(page_ids).dim(16).dim(200);
        });
        p.call(fill_plane_slice, |c| {
            c.state_at(plane_b, 64).buf(page_ids).dim(32).dim(300);
        });
    });
    let graph = b
        .verify()
        .expect("multi-plane paged StepGraph with CallArg::State.byte_offset must verify");

    let mut eng = Engine::load(
        ctx,
        graph,
        &StatePoolCapacity::new(4, 0),
        &dev_tensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load multi-plane engine");

    let ptr_a = eng.state_pools().state_base_ptr("plane_a").unwrap();
    let ptr_b = eng.state_pools().state_base_ptr("plane_b").unwrap();
    assert_eq!(
        ptr_b,
        ptr_a + 128,
        "canonical plane packing must place plane_b at 128B offset inside the single merged VMM pool"
    );
    match eng
        .state_pools()
        .paged_pool()
        .expect("merged paged VMM pool")
        .layout()
    {
        veriengine_cuda::VmmStateLayout::Paged {
            tokens_per_page,
            frame_size: fs,
            total_pages,
            planes,
        } => {
            assert_eq!(*tokens_per_page, 4);
            assert_eq!(*fs, 4096);
            assert_eq!(*total_pages, 4);
            assert_eq!(planes["plane_a"].byte_offset, 0);
            assert_eq!(planes["plane_a"].logical_bytes, 128);
            assert_eq!(planes["plane_b"].byte_offset, 128);
            assert_eq!(planes["plane_b"].logical_bytes, 192);
        }
        other => panic!("expected merged Paged layout, got {other:?}"),
    }

    // Write page 0 across both planes + sub-plane byte_offset=64 inside plane_b.
    eng.stage_input("page_ids", &0u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("fill_planes").unwrap();
    let pending = eng
        .enqueue(prog, &BTreeMap::from([("n".to_owned(), 1u64)]))
        .unwrap();
    eng.synchronize(pending).unwrap();

    let paged = eng
        .state_pools()
        .paged_pool()
        .expect("merged paged VMM pool");

    let expected_a: Vec<u8> = (0u32..32).flat_map(|i| (100 + i).to_le_bytes()).collect();
    let mut expected_b: Vec<u8> = (0u32..16).flat_map(|i| (200 + i).to_le_bytes()).collect();
    expected_b.extend((0u32..32).flat_map(|i| (300 + i).to_le_bytes()));
    assert_eq!(
        StatePoolDebug::new(paged)
            .read_span(StateSpan::PagedPlane {
                plane: "plane_a",
                page: 0
            })
            .unwrap(),
        expected_a
    );
    assert_eq!(
        StatePoolDebug::new(paged)
            .read_span(StateSpan::PagedPlane {
                plane: "plane_b",
                page: 0
            })
            .unwrap(),
        expected_b
    );

    // Non-blocking bidirectional stream fence CopyPlan clones BOTH planes from page 0 -> page 1!
    let plan = CopyPlan {
        page_copies: vec![(0, 1)],
        ..CopyPlan::default()
    };
    eng.apply_copy_plan_async(&plan).unwrap();
    eng.synchronize_compute().unwrap();
    assert_eq!(
        StatePoolDebug::new(paged)
            .read_span(StateSpan::PagedPlane {
                plane: "plane_a",
                page: 1
            })
            .unwrap(),
        expected_a
    );
    assert_eq!(
        StatePoolDebug::new(paged)
            .read_span(StateSpan::PagedPlane {
                plane: "plane_b",
                page: 1
            })
            .unwrap(),
        expected_b
    );

    // Unified Pool over CacheSession: seal merged page -> evict to Host DRAM -> wipe GPU
    // -> hydrate_from_ledger -> verify BOTH planes match byte-for-byte!
    let fp = layout_fingerprint(&specs, "multi-plane-test").unwrap();
    let ns = KeyNamespace::new("tenant-mp", fp).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 4, 0).unwrap(), ns).unwrap();
    let state_pools = eng.state_pools_arc();
    {
        let mut session = CacheSession::open(Arc::clone(&state_pools), CacheSessionConfig::new(4))
            .expect("open merged-frame VeriCache session");
        // Re-entrant / concurrent session on the same external VMM slab must be rejected.
        let nested_err =
            match CacheSession::open(Arc::clone(&state_pools), CacheSessionConfig::new(2)) {
                Ok(_) => panic!("nested CacheSession::open must fail with CallerApi"),
                Err(err) => err,
            };
        assert_eq!(nested_err.category, ErrorCategory::CallerApi);

        let s0 = session
            .register_compute_stream(eng.compute_stream_ref())
            .expect("register compute stream");
        let (mut lease, _) = pool.lease(session.cache_mut(), 4).expect("lease 1 page");
        let pid = lease.page_table()[0];
        if pid != 0 {
            eng.apply_copy_plan_async(&CopyPlan {
                page_copies: vec![(0, pid)],
                ..CopyPlan::default()
            })
            .unwrap();
        }
        lease.advance_filled_tokens(&[10, 20, 30, 40]).unwrap();
        let ckpt = pool
            .retire(session.cache_mut(), lease, 4, Some(s0))
            .expect("retire merged page");
        for _ in 0..10_000 {
            let _ = pool.poll(session.cache_mut()).expect("poll");
            if ckpt.is_published() {
                break;
            }
            std::thread::yield_now();
        }
        assert!(ckpt.is_published());
        drop(ckpt);
        let _ = pool.poll(session.cache_mut()).expect("reap lease");
        assert!(
            drain_paged_gpu_and_wipe(&mut session, &[0, 1, 2, 3])
                .expect("demote GPU -> DRAM and wipe VMM")
                >= 1
        );

        let hyd = pool
            .hydrate_from_cache(session.cache_mut(), None, &[10, 20, 30, 40], 4, 4, Some(s0))
            .expect("hydrate merged page from Host DRAM");
        assert_eq!(hyd.hydrated_tokens, 4);
        assert_eq!(hyd.cache_hit_pages, 1);
        assert_eq!(hyd.hit_tiers, vec![Some(TierKind::Dram)]);
        session
            .apply_copy_plan_async(&hyd.copy_plan, eng.compute_stream_ref())
            .unwrap();
        eng.synchronize_compute().unwrap();
        let restored_pid = hyd.lease.page_table()[0];
        let paged_after = state_pools.paged_pool().unwrap();
        assert_eq!(
            StatePoolDebug::new(paged_after)
                .read_span(StateSpan::PagedPlane {
                    plane: "plane_a",
                    page: restored_pid
                })
                .unwrap(),
            expected_a
        );
        assert_eq!(
            StatePoolDebug::new(paged_after)
                .read_span(StateSpan::PagedPlane {
                    plane: "plane_b",
                    page: restored_pid
                })
                .unwrap(),
            expected_b
        );
        drop(hyd);
        let _ = pool.poll(session.cache_mut()).expect("cleanup");
        session
            .shutdown()
            .expect("merged-frame VeriCache roundtrip shutdown");
    }

    // Guard must release after the first session closes so a subsequent session succeeds.
    // Exercise monomorphic `CacheSession` with `PolicyConfig` cascading tiering and `TenantQuota`,
    // plus verify `wipe_vmm_when_gpu_empty` fails immediately with `CudaDriver` while GPU blocks
    // remain pinned/draining.
    {
        let mut session = CacheSession::open(Arc::clone(&state_pools), CacheSessionConfig::new(4))
            .expect("open monomorphic CacheSession");
        session.cache_mut().set_policy(PolicyConfig {
            demote_gpu_to_dram: true,
            demote_dram_to_nvme: false,
        });
        session
            .cache_mut()
            .set_tenant_quota(
                TenantId::DEFAULT,
                PAGED_ARENA,
                TierKind::Gpu,
                TenantQuota {
                    min_guaranteed: 0,
                    soft_limit: 2,
                    hard_limit: 4,
                },
            )
            .expect("set GPU tenant quota");
        let s0 = session
            .register_compute_stream(eng.compute_stream_ref())
            .expect("register compute stream");
        assert_eq!(
            session
                .cache()
                .tier_stats(PAGED_ARENA, TierKind::Gpu)
                .unwrap()
                .total_blocks,
            4
        );

        // Pin all 4 GPU pages (and unlink 1 while pinned so `draining_blocks == 1`).
        let mut pinned = Vec::new();
        for tag in 10..14u8 {
            let g = session
                .cache_mut()
                .alloc_mut(PAGED_ARENA, TierKind::Gpu)
                .expect("alloc gpu page");
            let frozen = session
                .cache_mut()
                .freeze_async(g, ObjectKey([tag; 32]), s0, SealMode::InsertIfAbsent)
                .expect("freeze_async gpu page");
            pinned.push(frozen.block);
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while pinned.iter().any(|b| !b.is_published()) {
            assert!(std::time::Instant::now() < deadline);
            let _ = session.poll().unwrap();
            std::thread::yield_now();
        }
        let _ = session.cache_mut().evict(
            PAGED_ARENA,
            ObjectKey([10u8; 32]),
            TierKind::Gpu,
            vericache::EvictMode::Unlink,
        );

        // Single-step try_ensure_capacity returns TierFull immediately without spinning.
        assert_eq!(
            session
                .try_ensure_capacity(PAGED_ARENA, TierKind::Gpu, 4)
                .unwrap(),
            CapacityOutcome::TierFull
        );

        // Mandatory VMM wipe safety interlock fails immediately while blocks are pinned.
        let wipe_err = session
            .wipe_vmm_when_gpu_empty(&[0, 1, 2, 3], &[])
            .expect_err("pinned GPU pages must fail safety interlock");
        assert_eq!(wipe_err.category, ErrorCategory::CudaDriver);

        // Drop pins -> deterministic 2-band LRU drives GPU -> DRAM cascade and allows wipe.
        drop(pinned);
        let _ = session.poll().unwrap();
        let evicted = drain_paged_gpu_and_wipe(&mut session, &[0, 1, 2, 3]).unwrap();
        assert!(evicted >= 3);
        assert!(
            session
                .cache()
                .tier_stats(PAGED_ARENA, TierKind::Dram)
                .unwrap()
                .published_blocks
                >= 3,
            "GPU -> DRAM cascade must retain demoted blocks in Host DRAM"
        );
        session
            .shutdown()
            .expect("monomorphic CacheSession shutdown");
    }

    let _ = fs::remove_dir_all(&dir);
}

fn drain_paged_gpu_and_wipe(
    session: &mut CacheSession,
    wipe_pages: &[u32],
) -> Result<usize, veriengine_cuda::CudaError> {
    let Some(before) = session.cache().tier_stats(PAGED_ARENA, TierKind::Gpu) else {
        return Ok(0);
    };
    let usable = before
        .total_blocks
        .saturating_sub(before.reserved_prefix_blocks) as usize;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        let _ = session.poll()?;
        if session
            .cache()
            .tier_stats(PAGED_ARENA, TierKind::Gpu)
            .is_some_and(|s| s.free_blocks as usize >= usable)
        {
            break;
        }
        if session.try_ensure_capacity(PAGED_ARENA, TierKind::Gpu, usable)?
            == CapacityOutcome::Ready
        {
            break;
        }
        std::thread::yield_now();
    }
    let _ = session.poll()?;
    let _ =
        session.reclaim_retired_blocks(PAGED_ARENA, TierKind::Gpu, before.total_blocks as usize)?;
    let free_end = session
        .cache()
        .tier_stats(PAGED_ARENA, TierKind::Gpu)
        .map_or(0, |s| s.free_blocks as usize);
    session.wipe_vmm_when_gpu_empty(wipe_pages, &[])?;
    Ok(free_end.saturating_sub(before.free_blocks as usize))
}

#[test]
fn gpu_cupti_eager_graph_multilane_l2_flush_and_workspace_reuse() {
    let ctx = CudaContext::new(0).expect("CUDA device 0 required");
    let target_sm = ctx.sm_tag();
    let l2_size = ctx.l2_cache_size_bytes();
    assert!(l2_size > 0, "device L2 cache size must be > 0");
    let dir = work_dir("cupti_l2_ws");
    let (_, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    // Multi-lane graph with 4 workspaces: ws_a & ws_b live concurrently across lanes 0 and 1
    // through call 2 (which writes ws_c); at call 3 ws_a and ws_b are completely dead so ws_d
    // safely reuses ws_a's arena slot (`ws_arena < ws_unshared`) without aliasing call 2's I/O.
    let mut b = StepBuilder::new();
    let n = b.var("n", 1024);
    let in_x = b.input("in_x", DType::F32, [n]);
    let ws_a = b.workspace("ws_a", DType::F32, [n]);
    let ws_b = b.workspace("ws_b", DType::F32, [n]);
    let ws_c = b.workspace("ws_c", DType::F32, [n]);
    let ws_d = b.workspace("ws_d", DType::F32, [n]);
    let out_y = b.output("out_y", DType::F32, [n]);
    let k = b.module(
        "k",
        cubin_sha,
        "kernels.cubin",
        ModuleKind::Cubin,
        target_sm.clone(),
    );
    let add_copy_op = |b: &mut StepBuilder, name: &str, factor: f32| {
        b.op(name, |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let count = o.dim("n");
            o.kernel_1d(
                k,
                "copy_scale_f32",
                DimExpr::ceil_div(DimExpr::param(count), 32),
                32,
                vec![
                    KernelArg::param(src),
                    KernelArg::param(dst),
                    KernelArg::dim_u32(DimExpr::param(count)),
                    KernelArg::const_f32(factor),
                ],
            );
        })
    };
    let op_left = add_copy_op(&mut b, "op_left", 2.0);
    let op_right = add_copy_op(&mut b, "op_right", 3.0);
    let op_merge = b.op("op_merge", |o| {
        let a = o.buf("a", DType::F32, Access::In);
        let pb = o.buf("b", DType::F32, Access::In);
        let out = o.buf("out", DType::F32, Access::Out);
        let count = o.dim("n");
        o.kernel_1d(
            k,
            "pack_add_f32",
            DimExpr::ceil_div(DimExpr::param(count), 32),
            32,
            vec![KernelArg::Pack(PackStruct {
                total_bytes: 32,
                fields: vec![
                    PackField {
                        byte_offset: 0,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(a)),
                    },
                    PackField {
                        byte_offset: 8,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(pb)),
                    },
                    PackField {
                        byte_offset: 16,
                        width_bytes: 8,
                        value: Box::new(KernelArg::param(out)),
                    },
                    PackField {
                        byte_offset: 24,
                        width_bytes: 4,
                        value: Box::new(KernelArg::dim_u32(DimExpr::param(count))),
                    },
                    PackField {
                        byte_offset: 28,
                        width_bytes: 4,
                        value: Box::new(KernelArg::dim_u32(0)),
                    },
                ],
            })],
        );
    });
    let op_post = add_copy_op(&mut b, "op_post", 0.5);
    let op_final = add_copy_op(&mut b, "op_final", 1.25);
    b.step_program("cupti_probe_main", true, |p| {
        p.call(op_left, |c| {
            c.buf(in_x).buf(ws_a).dim(n);
        });
        let c1 = p.call(op_right, |c| {
            c.lane(1).buf(in_x).buf(ws_b).dim(n);
        });
        p.call(op_merge, |c| {
            c.after([c1]).buf(ws_a).buf(ws_b).buf(ws_c).dim(n);
        });
        p.call(op_post, |c| {
            c.buf(ws_c).buf(ws_d).dim(n);
        });
        p.call(op_final, |c| {
            c.buf(ws_d).buf(out_y).dim(n);
        });
    });
    let graph = b.verify().expect("verify multi-lane graph");

    let input_vals: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let input_bytes = f32_to_bytes(&input_vals);
    let vars = BTreeMap::from([("n".to_owned(), 1024u64)]);

    // 1. Compare workspace-reused Engine vs unshared Engine (exact bit-identical output + real savings).
    let mut eng_unshared = Engine::load(
        ctx.clone(),
        graph.clone(),
        &StatePoolCapacity::new(0, 0),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: true,
            disable_workspace_reuse: true,
            ..EngineConfig::default()
        },
    )
    .expect("load unshared eager engine");
    let (u_arena, u_unshared) = eng_unshared.workspace_memory_stats();
    assert_eq!(
        u_unshared, u_arena,
        "disabled reuse allocates unshared bytes"
    );
    eng_unshared.stage_input("in_x", &input_bytes).unwrap();
    let ph_u = eng_unshared.program_handle("cupti_probe_main").unwrap();
    let p_u = eng_unshared.enqueue(ph_u, &vars).unwrap();
    eng_unshared.synchronize(p_u).unwrap();
    let mut out_unshared = vec![0u8; input_bytes.len()];
    eng_unshared
        .read_output("out_y", &mut out_unshared)
        .unwrap();

    // 2. Eager mode CUPTI trace + 8x L2 flush + workspace lifetime reuse.
    let mut eng_eager = Engine::load(
        ctx.clone(),
        graph.clone(),
        &StatePoolCapacity::new(0, 0),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: true,
            disable_workspace_reuse: false,
            ..EngineConfig::default()
        },
    )
    .expect("load reused eager engine");
    let (ws_arena, ws_unshared) = eng_eager.workspace_memory_stats();
    assert!(
        ws_arena < ws_unshared,
        "workspace reuse must shrink arena ({ws_arena}) below unshared total ({ws_unshared})"
    );
    let mut flusher = L2CacheFlusher::new(ctx.clone()).expect("alloc L2CacheFlusher");
    let flushed = flusher.flush(&eng_eager).expect("8x L2 flush");
    assert!(
        flushed >= l2_size * 8,
        "L2CacheFlusher::flush ({flushed}) must be >= 8 * l2_cache_size ({})",
        l2_size * 8
    );

    assert!(!is_tracing_active());
    eng_eager.stage_input("in_x", &input_bytes).unwrap();
    let ph_e = eng_eager.program_handle("cupti_probe_main").unwrap();
    let eager_session = CuptiSession::start(&eng_eager).expect("begin CUPTI eager trace");
    assert!(is_tracing_active());
    let p_e = eng_eager.enqueue(ph_e, &vars).unwrap();
    eng_eager.synchronize(p_e).unwrap();
    let eager_cap = eager_session
        .finish(&eng_eager)
        .expect("end CUPTI eager trace");
    assert!(!is_tracing_active());
    let mut out_eager = vec![0u8; input_bytes.len()];
    eng_eager.read_output("out_y", &mut out_eager).unwrap();
    assert_eq!(
        out_eager, out_unshared,
        "workspace reuse output must be bit-identical"
    );

    eprintln!(
        "CUPTI eager ({}): records={} dropped={}",
        eager_cap.timestamp_source.as_str(),
        eager_cap.records.len(),
        eager_cap.dropped_records
    );
    assert_eq!(eager_cap.dropped_records, 0);
    if target_sm.starts_with("sm_90") {
        assert_eq!(
            eager_cap.timestamp_source,
            CuptiTimestampSource::ActivitySoftware,
            "Hopper sm_90a must automatically fall back from Blackwell HES to ActivitySoftware"
        );
    }
    let eager_ours: Vec<_> = eager_cap
        .records
        .iter()
        .filter(|r| r.program_name.as_deref() == Some("cupti_probe_main"))
        .collect();
    assert_eq!(
        eager_ours.len(),
        5,
        "all 5 multi-lane calls must be captured in eager mode"
    );
    let mut eager_calls: BTreeMap<usize, (Option<usize>, Option<String>)> = BTreeMap::new();
    for rec in &eager_ours {
        assert!(
            rec.end_ns > rec.start_ns,
            "kernel must have positive duration: {rec:?}"
        );
        let idx = rec.call_idx.expect("eager record must carry call_idx");
        eager_calls.insert(idx, (rec.lane, rec.op_name.clone()));
    }
    assert_eq!(eager_calls.len(), 5);
    assert_eq!(eager_calls[&0], (Some(0), Some("op_left".to_owned())));
    assert_eq!(eager_calls[&1], (Some(1), Some("op_right".to_owned())));
    assert_eq!(eager_calls[&2], (Some(0), Some("op_merge".to_owned())));
    assert_eq!(eager_calls[&3], (Some(0), Some("op_post".to_owned())));
    assert_eq!(eager_calls[&4], (Some(0), Some("op_final".to_owned())));

    // 3. CUDA Graph mode: first capture WITHOUT CUPTI (default-off zero overhead), then enable
    //    CUPTI and verify automatic one-time recapture produces exact multi-lane node attribution!
    let mut eng_graph = Engine::load(
        ctx,
        graph.clone(),
        &StatePoolCapacity::new(0, 0),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            disable_workspace_reuse: false,
            ..EngineConfig::default()
        },
    )
    .expect("load CUDA Graph engine");
    eng_graph.stage_input("in_x", &input_bytes).unwrap();
    let ph_g = eng_graph.program_handle("cupti_probe_main").unwrap();
    // Pre-capture while CUPTI is OFF.
    let p_pre = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_pre).unwrap();

    // Now enable CUPTI -> Engine must recapture automatically for exact graphNodeId attribution!
    let _ = flusher.flush(&eng_graph).expect("8x L2 flush before graph");
    let graph_session = CuptiSession::start(&eng_graph).expect("begin CUPTI graph trace");
    let p_g = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_g).unwrap();
    let graph_cap = graph_session
        .finish(&eng_graph)
        .expect("end CUPTI graph trace");

    let mut out_graph = vec![0u8; input_bytes.len()];
    eng_graph.read_output("out_y", &mut out_graph).unwrap();
    assert_eq!(
        out_graph, out_unshared,
        "CUDA Graph output must be bit-identical"
    );

    eprintln!(
        "CUPTI graph ({}): records={} dropped={}",
        graph_cap.timestamp_source.as_str(),
        graph_cap.records.len(),
        graph_cap.dropped_records
    );
    assert_eq!(graph_cap.dropped_records, 0);
    let graph_ours: Vec<_> = graph_cap
        .records
        .iter()
        .filter(|r| r.program_name.as_deref() == Some("cupti_probe_main"))
        .collect();
    assert_eq!(
        graph_ours.len(),
        5,
        "all 5 multi-lane CUDA Graph nodes must be captured"
    );
    let mut graph_calls: BTreeMap<usize, (Option<usize>, Option<String>)> = BTreeMap::new();
    for rec in &graph_ours {
        assert!(
            rec.end_ns > rec.start_ns,
            "graph node must have positive duration: {rec:?}"
        );
        assert!(
            rec.graph_node_id != 0,
            "CUDA Graph record must carry non-zero graph_node_id: {rec:?}"
        );
        let idx = rec
            .call_idx
            .expect("CUDA Graph record must carry attributed call_idx");
        graph_calls.insert(idx, (rec.lane, rec.op_name.clone()));
    }
    assert_eq!(
        graph_calls, eager_calls,
        "CUDA Graph multi-lane attribution must match eager mode"
    );

    // Verify default-off replay continues cleanly after ending CUPTI trace, and verify live
    // CUDA 13 CUPTI graph-node / ATTR_TABLE pruning + fixed workspace pointer across 12 swaps.
    let p_after = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_after).unwrap();
    verify_cupti_graph_node_pruning_across_swaps(
        eng_graph,
        &graph,
        std::slice::from_ref(&dir),
        &vars,
        &input_bytes,
        &out_unshared,
    );

    let _ = fs::remove_dir_all(&dir);
}

fn verify_cupti_graph_node_pruning_across_swaps(
    mut eng_graph: Engine,
    graph: &veriengine_step::VerifiedStepGraph,
    artifact_roots: &[PathBuf],
    vars: &BTreeMap<String, u64>,
    input_bytes: &[u8],
    expected_out: &[u8],
) {
    let baseline_nodes = live_attributed_graph_nodes();
    let baseline_attrs = live_cupti_attr_entries();
    assert!(
        baseline_nodes >= 5 && baseline_attrs >= 5,
        "expected >= 5 live attributed nodes/attrs after 5-node graph capture, got nodes={baseline_nodes} attrs={baseline_attrs}"
    );
    let initial_ws_ptr = EngineDebug::new(&eng_graph)
        .workspace_arena_ptr()
        .expect("workspace arena must be mapped");
    assert_ne!(initial_ws_ptr.0, 0, "workspace arena VA must be non-zero");

    for round in 0..12usize {
        eng_graph
            .swap_graph(graph.clone(), artifact_roots)
            .expect("swap_graph must succeed across repeated hot-swap rounds");
        assert_eq!(
            EngineDebug::new(&eng_graph).workspace_arena_ptr(),
            Some(initial_ws_ptr),
            "workspace arena device pointer must remain invariant across swap_graph round {round}"
        );
        assert_eq!(
            live_attributed_graph_nodes(),
            0,
            "old CUDA Graph nodes must be pruned immediately on swap_graph round {round}"
        );
        assert_eq!(
            live_cupti_attr_entries(),
            0,
            "orphaned CUPTI ATTR_TABLE entries must be pruned immediately on swap_graph round {round}"
        );

        eng_graph.stage_input("in_x", input_bytes).unwrap();
        let ph = eng_graph.program_handle("cupti_probe_main").unwrap();
        if round % 2 == 0 {
            let sess = CuptiSession::start(&eng_graph).expect("start CUPTI swap round");
            let pending = eng_graph.enqueue(ph, vars).unwrap();
            eng_graph.synchronize(pending).unwrap();
            let cap = sess.finish(&eng_graph).expect("finish CUPTI swap round");
            assert_eq!(cap.dropped_records, 0);
            let ours = cap
                .records
                .iter()
                .filter(|r| r.program_name.as_deref() == Some("cupti_probe_main"))
                .count();
            assert_eq!(ours, 5, "round {round} must attribute all 5 graph nodes");
            assert!(
                live_attributed_graph_nodes() <= baseline_nodes,
                "live graph nodes must stay bounded <= {baseline_nodes}, got {}",
                live_attributed_graph_nodes()
            );
            assert!(
                live_cupti_attr_entries() <= baseline_attrs,
                "live attr entries must stay bounded <= {baseline_attrs}, got {}",
                live_cupti_attr_entries()
            );
        } else {
            let pending = eng_graph.enqueue(ph, vars).unwrap();
            eng_graph.synchronize(pending).unwrap();
        }
        let mut out = vec![0u8; expected_out.len()];
        eng_graph.read_output("out_y", &mut out).unwrap();
        assert_eq!(out, expected_out, "swap round {round} output mismatch");
    }

    drop(eng_graph);
    assert_eq!(
        live_attributed_graph_nodes(),
        0,
        "dropping Engine must prune all live attributed CUDA Graph nodes"
    );
    assert_eq!(
        live_cupti_attr_entries(),
        0,
        "dropping Engine must prune all CUPTI ATTR_TABLE entries"
    );
}

fn build_host_weight_var_zero_graph(
    cubin_sha: String,
    cubin_name: String,
    target_sm: String,
) -> veriengine_step::VerifiedStepGraph {
    let mut b = StepBuilder::new();
    let n = b.var("n", 16);
    let opt = b.var_from_zero("opt", 16);
    let in_x = b.input("in_x", DType::F32, [n]);
    let in_opt = b.input("in_opt", DType::F32, [opt]);
    let w_host = b.host_weight("w_host", DType::F32, [16]);
    let ws_opt = b.workspace("ws_opt", DType::F32, [opt]);
    let ws_acc = b.workspace("ws_acc", DType::F32, [16]);
    let out_y = b.output("out_y", DType::F32, [n]);
    let out_opt = b.output("out_opt", DType::F32, [16]);
    let m0 = b.module("m0", cubin_sha, cubin_name, ModuleKind::Cubin, target_sm);
    let copy_n = b.op("copy_n", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        let len = o.dim("len");
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            DimExpr::ceil_div(DimExpr::param(len), 32),
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(DimExpr::param(len)),
                KernelArg::const_f32(2.0),
            ],
        );
    });
    let copy_16 = b.op("copy_16", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            1,
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(16),
                KernelArg::const_f32(1.0),
            ],
        );
    });
    let copy_opt = b.op("copy_opt", |o| {
        let src = o.buf("src", DType::F32, Access::In);
        let dst = o.buf("dst", DType::F32, Access::Out);
        let len = o.dim("len");
        o.kernel_1d(
            m0,
            "copy_scale_f32",
            DimExpr::ceil_div(DimExpr::param(len), 32),
            32,
            vec![
                KernelArg::param(src),
                KernelArg::param(dst),
                KernelArg::dim_u32(DimExpr::param(len)),
                KernelArg::const_f32(2.0),
            ],
        )
        .when(len, 1, 16);
    });
    let add_host = b.op("add_host", |o| {
        let x = o.buf("x", DType::F32, Access::In);
        let w = o.buf("w", DType::F32, Access::In);
        let y = o.buf("y", DType::F32, Access::InOut);
        let len = o.dim("len");
        o.kernel_1d(
            m0,
            "scale_add_f32",
            DimExpr::ceil_div(DimExpr::param(len), 32),
            32,
            vec![
                KernelArg::param(x),
                KernelArg::param(w),
                KernelArg::param(y),
                KernelArg::dim_u32(DimExpr::param(len)),
                KernelArg::const_f32(1.0),
            ],
        )
        .when(len, 1, 16);
    });
    b.step_program("step", true, |p| {
        p.call(copy_n, |c| {
            c.buf(in_x).buf(out_y).dim(n);
        });
        p.call(copy_16, |c| {
            c.buf(w_host).buf(ws_acc);
        });
        p.call(copy_opt, |c| {
            c.buf(in_opt).buf(ws_opt).dim(opt);
        });
        p.call(add_host, |c| {
            c.buf(ws_opt).buf(w_host).buf(ws_acc).dim(opt);
        });
        p.call(copy_16, |c| {
            c.buf(ws_acc).buf(out_opt);
        });
    });
    b.verify()
        .expect("host_weight + var_from_zero graph verifies")
}

#[test]
fn host_weight_uva_refresh_and_var_from_zero_eager_and_graph() {
    let ctx = CudaContext::new(0).expect("GPU 0 must be available for gpu_runtime tests");
    let target_sm = ctx.sm_tag();
    let dir = work_dir("host_weight_var_zero");
    let (cubin_path, cubin_sha, _, _) = compile_cubin_and_fatbin(&dir, &target_sm);

    let init_w: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 0.5).collect();
    let st_init = dir.join("init.safetensors");
    write_safetensors(
        &st_init,
        &BTreeMap::from([(
            "ple.table".to_owned(),
            (DType::F32, vec![16], f32_to_bytes(&init_w)),
        )]),
    )
    .expect("write init safetensors");
    let store_init = SafetensorsDir::open(&st_init).expect("open init safetensors");
    let graph = build_host_weight_var_zero_graph(
        cubin_sha,
        cubin_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        target_sm,
    );
    let bindings = WeightBindings::new().bind("w_host", WeightBind::tensor("ple.table"));

    let x_vals: Vec<f32> = (0..4).map(|i| (i + 1) as f32).collect();
    let opt_vals: Vec<f32> = (0..6).map(|i| (i as f32) + 0.25).collect();
    let refreshed_w: Vec<f32> = (0..16).map(|i| 100.0 + (i as f32)).collect();
    let st_ref = dir.join("refreshed.safetensors");
    write_safetensors(
        &st_ref,
        &BTreeMap::from([(
            "ple.table".to_owned(),
            (DType::F32, vec![16], f32_to_bytes(&refreshed_w)),
        )]),
    )
    .expect("write refreshed safetensors");
    let store_ref = SafetensorsDir::open(&st_ref).expect("open refreshed safetensors");

    for eager_mode in [true, false] {
        let mut eng = Engine::load(
            Arc::clone(&ctx),
            graph.clone(),
            &StatePoolCapacity::default(),
            &store_init,
            EngineConfig {
                artifact_roots: vec![dir.clone()],
                ranks: RankAssignment::single_gpu(),
                weight_bindings: bindings.clone(),
                eager_mode,
                ..EngineConfig::default()
            },
        )
        .expect("load host_weight engine");
        let orig_uva_ptr = eng.weight_device_ptrs()["w_host"];
        assert_ne!(orig_uva_ptr, 0, "host_weight must expose non-zero UVA ptr");
        let prog = eng.program_handle("step").unwrap();

        // 1. opt = 0: conditional ops skipped cleanly; out_opt equals init_w via UVA read.
        eng.stage_input("in_x", &f32_to_bytes(&x_vals)).unwrap();
        let p0 = eng
            .enqueue(
                prog,
                &BTreeMap::from([("n".to_owned(), 4u64), ("opt".to_owned(), 0u64)]),
            )
            .expect("enqueue opt=0");
        eng.synchronize(p0).unwrap();
        let mut out_y_raw = vec![0u8; 4 * 4];
        let mut out_opt_raw = vec![0u8; 16 * 4];
        eng.read_output("out_y", &mut out_y_raw).unwrap();
        eng.read_output("out_opt", &mut out_opt_raw).unwrap();
        assert_eq!(bytes_to_f32(&out_y_raw), vec![2.0, 4.0, 6.0, 8.0]);
        assert_eq!(bytes_to_f32(&out_opt_raw), init_w);

        // 2. opt = 6: conditional ops run using ws_opt + host_weight UVA reads.
        eng.stage_input("in_opt", &f32_to_bytes(&opt_vals)).unwrap();
        let p1 = eng
            .enqueue(
                prog,
                &BTreeMap::from([("n".to_owned(), 4u64), ("opt".to_owned(), 6u64)]),
            )
            .expect("enqueue opt=6");
        eng.synchronize(p1).unwrap();
        eng.read_output("out_opt", &mut out_opt_raw).unwrap();
        let got_opt = bytes_to_f32(&out_opt_raw);
        for i in 0..16 {
            let expected = if i < 6 {
                opt_vals[i] * 2.0 + init_w[i]
            } else {
                init_w[i]
            };
            assert!((got_opt[i] - expected).abs() < 1e-5);
        }

        // 3. In-place refresh preserves exact UVA pointer and CUDA Graph replay sees new bytes!
        eng.refresh_weights_in_place(&store_ref, &RankAssignment::single_gpu())
            .expect("refresh host_weight in place");
        assert_eq!(
            eng.weight_device_ptrs()["w_host"],
            orig_uva_ptr,
            "host_weight UVA device pointer must remain invariant across refresh_weights_in_place"
        );
        let p2 = eng
            .enqueue(
                prog,
                &BTreeMap::from([("n".to_owned(), 4u64), ("opt".to_owned(), 6u64)]),
            )
            .expect("replay opt=6 after refresh");
        eng.synchronize(p2).unwrap();
        eng.read_output("out_opt", &mut out_opt_raw).unwrap();
        let got_after = bytes_to_f32(&out_opt_raw);
        for i in 0..16 {
            let expected = if i < 6 {
                opt_vals[i] * 2.0 + refreshed_w[i]
            } else {
                refreshed_w[i]
            };
            assert!((got_after[i] - expected).abs() < 1e-5);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
