#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit single-GPU integration tests for `makos-cuda`.
//!
//! These tests NEVER skip silently when a GPU or `nvcc` is absent; run them only on a host
//! with an allocated NVIDIA GPU (for example, via `script/vast` or `just check gpu`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use makos_cuda::{
    CapacityOutcome, CudaContext, CuptiTimestampSource, DeviceTensors, EmptyTensors, Engine,
    EngineConfig, RankAssignment, ResidentCacheConfig, ResidentCacheSession, SafetensorsDir,
    StatePoolCapacity, scan_peer_sass_forbidden, sha256_hex, write_safetensors,
};
use makos_pool::{
    ArenaId, CascadeTiering, CopyPlan, DefaultInboundPolicy, EvictionPolicy, KeyNamespace,
    LruEviction, ObjectKey, PAGED_ARENA, Pool, PoolConfig, PrefixHasher, ProbeAllPeers,
    ResidentEntry, StateSpec, TierKind, layout_fingerprint,
};
use makos_step::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, ErrorCategory, ExternOp,
    InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl,
    OpParam, OutputRole, PackField, PackStruct, ParamAccess, ParamKind, ProgramDecl, ProgramKind,
    ScalarExpr, ShardAxis, StateDecl, StateKind, StepBuilder, SwizzleMode, TensorMapBase,
    TensorMapDecl, WeightBind, WeightShard, WhenRange,
};
use vericache::{SealMode, TransferOpts};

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
    let dir = std::env::temp_dir().join(format!("makos-cuda-gpu-{}-{tag}", std::process::id()));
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
        let mut args = vec![
            LaunchArg::Param {
                name: "x".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            },
            LaunchArg::Param {
                name: "w".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            },
            LaunchArg::Param {
                name: "y".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            },
            LaunchArg::Scalar {
                expr: ScalarExpr::var("elems"),
                dtype: n_dtype,
            },
            LaunchArg::const_f32(2.5),
        ];
        if drop_last_arg {
            args.pop();
        }
        StepBuilder::new()
            .var("elems", 16)
            .buffer(
                "in_x",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("elems"), 4),
                    export: false,
                },
            )
            .buffer(
                "w_bias",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::Tensor {
                            source_name: "w.vec".to_owned(),
                            shard: None,
                        }),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            )
            .buffer(
                "out_y",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("elems"), 4),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: mod_sha.to_owned(),
                    source: mod_path.file_name().unwrap().to_string_lossy().into_owned(),
                    kind: mod_kind,
                    target_sm: mod_sm.to_owned(),
                },
            )
            .op(
                "scale_add",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m0".to_owned(),
                                entry: "scale_add_f32".to_owned(),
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
                            args,
                        }],
                    },
                },
            )
            .program(
                "run",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "elems".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "scale_add".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "in_x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "w_bias".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "out_y".to_owned(),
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
            .expect("graph verifies")
    };

    let x_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let x_bytes = f32_to_bytes(&x_vals);
    let vars = BTreeMap::from([("elems".to_owned(), 16u64)]);
    let cfg = EngineConfig {
        artifact_roots: vec![dir.clone()],
        ranks: RankAssignment::single_gpu(),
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
        cfg.clone(),
    )
    .expect("load cubin engine");
    eng_cubin.write_input("in_x", &x_bytes).unwrap();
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
        cfg.clone(),
    )
    .expect("load .nv_fatbin engine");
    eng_so.write_input("in_x", &x_bytes).unwrap();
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
        cfg.clone(),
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
        cfg.clone(),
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
        cfg.clone(),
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
    let err_sm = Engine::load(ctx, g_bad_sm, &StatePoolCapacity::default(), &store, cfg)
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

    // Build a graph executing two independent cuBLASLt GEMMs on lane 0 and lane 1 (or both on lane 0),
    // joining into a `PackStruct` + `when`-tiled `pack_add` kernel on lane 0!
    let make_graph = |second_lane: u32| {
        let pack_args = vec![LaunchArg::Pack(PackStruct {
            total_bytes: 32,
            fields: vec![
                PackField {
                    byte_offset: 0,
                    width_bytes: 8,
                    value: Box::new(LaunchArg::Param {
                        name: "a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }),
                },
                PackField {
                    byte_offset: 8,
                    width_bytes: 8,
                    value: Box::new(LaunchArg::Param {
                        name: "b".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }),
                },
                PackField {
                    byte_offset: 16,
                    width_bytes: 8,
                    value: Box::new(LaunchArg::Param {
                        name: "out".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }),
                },
                PackField {
                    byte_offset: 24,
                    width_bytes: 4,
                    value: Box::new(LaunchArg::scalar_u32(ScalarExpr::mul_const(
                        ScalarExpr::var("rows"),
                        8,
                    ))),
                },
            ],
        })];

        StepBuilder::new()
            .var("rows", 8)
            .buffer(
                "in_a",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                    export: false,
                },
            )
            .buffer(
                "in_bf16",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 16),
                    export: false,
                },
            )
            .buffer(
                "w1",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::Tensor {
                            source_name: "w1".to_owned(),
                            shard: None,
                        }),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "w2",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::Tensor {
                            source_name: "w2".to_owned(),
                            shard: None,
                        }),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "w_bf16",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::Tensor {
                            source_name: "w_bf16".to_owned(),
                            shard: None,
                        }),
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(128),
                    export: false,
                },
            )
            .buffer(
                "ws1",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                    export: false,
                },
            )
            .buffer(
                "ws2",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                    export: false,
                },
            )
            .buffer(
                "out_f32",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                    export: false,
                },
            )
            .buffer(
                "out_bf16",
                BufferDecl {
                    kind: BufferKind::Output { role: None },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 16),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: cubin_sha.clone(),
                    source: cubin_path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.clone(),
                },
            )
            .op(
                "gemm_f32",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Extern(ExternOp::CublasLtGemm {
                                trans_a: false,
                                trans_b: true,
                                accumulate: false,
                            }),
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [1, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "w".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::scalar_u32(ScalarExpr::var("rows")),
                                LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                            ],
                        }],
                    },
                },
            )
            .op(
                "gemm_bf16",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Extern(ExternOp::CublasLtGemm {
                                trans_a: false,
                                trans_b: true,
                                accumulate: false,
                            }),
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [1, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "w".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::scalar_u32(ScalarExpr::var("rows")),
                                LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                                LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                            ],
                        }],
                    },
                },
            )
            .op(
                "add_packed",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "a".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "b".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![
                            LaunchDecl {
                                target: LaunchTarget::Kernel {
                                    module: "m0".to_owned(),
                                    entry: "pack_add_f32".to_owned(),
                                },
                                grid: [
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [64, 1, 1],
                                shared_mem: ScalarExpr::constant(0),
                                cluster: None,
                                pdl: false,
                                when: Some(WhenRange {
                                    var: "rows".to_owned(),
                                    min: 1,
                                    max: 3,
                                }),
                                args: pack_args.clone(),
                            },
                            LaunchDecl {
                                target: LaunchTarget::Kernel {
                                    module: "m0".to_owned(),
                                    entry: "pack_add_alt_f32".to_owned(),
                                },
                                grid: [
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [64, 1, 1],
                                shared_mem: ScalarExpr::constant(0),
                                cluster: None,
                                pdl: false,
                                when: Some(WhenRange {
                                    var: "rows".to_owned(),
                                    min: 4,
                                    max: 8,
                                }),
                                args: pack_args,
                            },
                        ],
                    },
                },
            )
            .program(
                "run",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "rows".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![
                        CallDecl {
                            op: "gemm_f32".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_a".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "w".to_owned(),
                                    CallArg::Buffer {
                                        name: "w1".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws1".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                        CallDecl {
                            op: "gemm_f32".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_a".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "w".to_owned(),
                                    CallArg::Buffer {
                                        name: "w2".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws2".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: second_lane,
                            after: vec![],
                        },
                        CallDecl {
                            op: "add_packed".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "a".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws1".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "b".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws2".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "out".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_f32".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![0, 1],
                        },
                        CallDecl {
                            op: "gemm_bf16".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_bf16".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "w".to_owned(),
                                    CallArg::Buffer {
                                        name: "w_bf16".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_bf16".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: second_lane,
                            after: vec![2],
                        },
                    ],
                },
            )
            .verify()
            .expect("multilane graph verifies")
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
                        eager_mode: eager,

                        ..EngineConfig::default()
                    },
                )
                .expect("load multilane engine");

                let prog = eng.program_handle("run").unwrap();
                eng.write_input("in_a", &x_bytes).unwrap();
                eng.write_input("in_bf16", &x_bf16_bytes).unwrap();
                let pending = eng.enqueue(prog, &vars).unwrap();
                eng.synchronize(pending).unwrap();

                if !eager {
                    assert_eq!(eng.captured_graph_count(), 1);
                    // Replay cached CUDA Graph a second time to verify graph bucket reuse.
                    let pending2 = eng.enqueue(prog, &vars).unwrap();
                    eng.synchronize(pending2).unwrap();
                    assert_eq!(eng.captured_graph_count(), 1);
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

    let graph = StepBuilder::new()
        .var("n", 8)
        .buffer(
            "page_ids",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: "kv_pool".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(4),
                export: false,
            },
        )
        .buffer(
            "w_vec",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "w.vec".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(32),
                export: false,
            },
        )
        .state(
            "kv_pool",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 16,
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
                source: cubin_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                kind: ModuleKind::Cubin,
                target_sm,
            },
        )
        .op(
            "fill_page",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "pt".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "fill_state_u32".to_owned(),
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
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(16)),
                            LaunchArg::scalar_u32(ScalarExpr::constant(1024)),
                            LaunchArg::scalar_u32(ScalarExpr::constant(42)),
                        ],
                    }],
                },
            },
        )
        .program(
            "fill",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "fill_page".to_owned(),
                    args: BTreeMap::from([
                        (
                            "st".to_owned(),
                            CallArg::State {
                                name: "kv_pool".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "pt".to_owned(),
                            CallArg::Buffer {
                                name: "page_ids".to_owned(),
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
        .unwrap();

    let mut eng = Engine::load(
        ctx.clone(),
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
    .unwrap();

    let orig_w_ptr = eng.resident().weight_device_ptrs()["w_vec"];
    let orig_st_ptr = eng.resident().state_device_ptrs()["kv_pool"];
    assert_ne!(orig_w_ptr, 0);
    assert_ne!(orig_st_ptr, 0);

    // Fill page 1 via kernel, then D2D copy page 1 -> page 3 via CopyPlan.
    eng.write_input("page_ids", &1u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("fill").unwrap();
    let pending = eng
        .enqueue(prog, &BTreeMap::from([("n".to_owned(), 1u64)]))
        .unwrap();
    eng.synchronize(pending).unwrap();

    let plan = CopyPlan {
        page_copies: vec![(1, 3)],
        ..CopyPlan::default()
    };
    eng.resident().apply_copy_plan(&plan).unwrap();
    let p1 = eng
        .resident()
        .state("kv_pool")
        .unwrap()
        .read_page_to_host(1)
        .unwrap();
    let p3 = eng
        .resident()
        .state("kv_pool")
        .unwrap()
        .read_page_to_host(3)
        .unwrap();
    assert_eq!(p1, p3);
    assert_eq!(u32::from_le_bytes([p3[0], p3[1], p3[2], p3[3]]), 42);

    // In-place weight refresh from DeviceTensors preserves device address & updates bytes.
    let mut updated = DeviceTensors::new(ctx);
    updated
        .insert_from_host("w.vec", DType::F32, vec![8], &f32_to_bytes(&[7.5; 8]))
        .unwrap();
    eng.resident()
        .refresh_weights_in_place(&updated, &RankAssignment::single_gpu())
        .unwrap();
    assert_eq!(eng.resident().weight_device_ptrs()["w_vec"], orig_w_ptr);
    let mut w_host = vec![0u8; 32];
    eng.read_buffer_debug("w_vec", 0, &mut w_host).unwrap();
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

    let mut builder = StepBuilder::new()
        .var("elems", layer_elems as u64)
        .buffer(
            "in_x",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("elems"), 4),
                export: false,
            },
        )
        .buffer(
            "out_y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("elems"), 4),
                export: false,
            },
        )
        .module(
            "m0",
            ModuleDecl {
                sha256: cubin_sha,
                source: cubin_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                kind: ModuleKind::Cubin,
                target_sm,
            },
        )
        .op(
            "derive_copy",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "src".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "dst".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "copy_scale_f32".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(2),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "src".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "dst".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(layer_elems as u64)),
                            LaunchArg::const_f32(2.0),
                        ],
                    }],
                },
            },
        )
        .op(
            "scale_add",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "scale_add_f32".to_owned(),
                        },
                        grid: [
                            ScalarExpr::ceil_div(ScalarExpr::var("elems"), 128),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "w".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "y".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::var("elems")),
                            LaunchArg::const_f32(1.0),
                        ],
                    }],
                },
            },
        );

    let mut derive_calls = Vec::new();
    for l in 0..3usize {
        builder = builder
            .buffer(
                format!("src_{l}"),
                BufferDecl {
                    kind: BufferKind::Source {
                        bind: WeightBind::Tensor {
                            source_name: format!("layer{l}.raw"),
                            shard: None,
                        },
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(layer_bytes),
                    export: false,
                },
            )
            .buffer(
                format!("w_{l}"),
                BufferDecl {
                    kind: BufferKind::Weight { bind: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(layer_bytes),
                    export: false,
                },
            );
        derive_calls.push(CallDecl {
            op: "derive_copy".to_owned(),
            args: BTreeMap::from([
                (
                    "src".to_owned(),
                    CallArg::Buffer {
                        name: format!("src_{l}"),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "dst".to_owned(),
                    CallArg::Buffer {
                        name: format!("w_{l}"),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 0,
            after: vec![],
        });
    }

    let verified = builder
        .program(
            "derive_all",
            ProgramDecl {
                kind: ProgramKind::Derive,
                calls: derive_calls,
            },
        )
        .program(
            "run",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "elems".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "scale_add".to_owned(),
                    args: BTreeMap::from([
                        (
                            "x".to_owned(),
                            CallArg::Buffer {
                                name: "in_x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "w".to_owned(),
                            CallArg::Buffer {
                                name: "w_2".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "y".to_owned(),
                            CallArg::Buffer {
                                name: "out_y".to_owned(),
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
        .expect("3-layer derive graph verifies");

    let mut eng = Engine::load(
        ctx,
        verified,
        &StatePoolCapacity::default(),
        &store,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load 3-layer derive engine");

    assert_eq!(eng.freed_derive_source_count(), 3);
    assert_eq!(
        eng.peak_live_derive_source_bytes(),
        layer_bytes as usize,
        "peak live Derive Source VRAM must equal a single layer, never 3x"
    );

    // Verify every derived weight buffer holds exact `src * 2.0`.
    for l in 0..3usize {
        let mut host = vec![0u8; layer_bytes as usize];
        eng.read_buffer_debug(&format!("w_{l}"), 0, &mut host)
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

    // 5. Verify ResidentResources::refresh_weights_in_place refuses stale Derive graphs,
    //    whereas Engine::refresh_weights_in_place recomputes derived weights at identical addresses!
    let w_ptrs_before = eng.resident().weight_device_ptrs();
    let mut updated_dev = DeviceTensors::new(Arc::clone(eng.resident().context()));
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
    assert_eq!(
        eng.resident()
            .refresh_weights_in_place(&updated_dev, &RankAssignment::single_gpu())
            .expect_err("direct resident refresh must refuse graphs with Derive programs")
            .category,
        ErrorCategory::CallerApi
    );
    eng.refresh_weights_in_place(&updated_dev, &RankAssignment::single_gpu())
        .expect("Engine::refresh_weights_in_place must re-run Derive programs");
    assert_eq!(eng.resident().weight_device_ptrs(), w_ptrs_before);
    let mut w2_host = vec![0u8; layer_bytes as usize];
    eng.read_buffer_debug("w_2", 0, &mut w2_host).unwrap();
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
    //    WeightShard (`topology.groups["tp"] = 1` with `RankAssignment::single_gpu()`).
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

    // Two ops targeting the SAME `CUfunction` (`smem_probe_f32`): `op_a_64k` (64 KiB) is visited
    // BEFORE `op_z_52k` (52 KiB) in alphabetical BTreeMap order; max aggregation must preserve 64 KiB.
    let build_graph = |tp_size: u32| {
        let make_smem_op = |smem_bytes: u64| OpDecl {
            params: vec![
                OpParam {
                    name: "x".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "y".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m0".to_owned(),
                        entry: "smem_probe_f32".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(smem_bytes),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "x".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "y".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::scalar_u32(ScalarExpr::constant(smem_bytes / 4)),
                    ],
                }],
            },
        };

        StepBuilder::new()
            .var("n", 1)
            .topology_group("tp", tp_size)
            .buffer(
                "in_x",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(4),
                    export: false,
                },
            )
            .buffer(
                "w_big",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::Tensor {
                            source_name: "big.w".to_owned(),
                            shard: Some(WeightShard {
                                group: "tp".to_owned(),
                                axis: ShardAxis::Row,
                            }),
                        }),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(big_bytes / u64::from(tp_size)),
                    export: false,
                },
            )
            .buffer(
                "out_a",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(4),
                    export: false,
                },
            )
            .buffer(
                "out_z",
                BufferDecl {
                    kind: BufferKind::Output { role: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(4),
                    export: false,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: cubin_sha.clone(),
                    source: cubin_path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.clone(),
                },
            )
            .op("op_a_64k", make_smem_op(64 * 1024))
            .op("op_z_52k", make_smem_op(52 * 1024))
            .program(
                "run",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![
                        CallDecl {
                            op: "op_a_64k".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_x".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_a".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                        CallDecl {
                            op: "op_z_52k".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_x".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_z".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                    ],
                },
            )
            .verify()
            .expect("smem + sharded weight graph must verify")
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
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("tp=1 sharded 5 MiB weight + 64 KiB/52 KiB smem graph must load");
    assert_eq!(store.bytes_read_from_disk(), big_bytes);

    // Spot-check first, middle (past 4 MiB boundary), and last floats of the 5 MiB resident weight.
    for idx in [0usize, 1_048_576, big_elems - 1] {
        let mut raw = [0u8; 4];
        eng.read_buffer_debug("w_big", idx * 4, &mut raw).unwrap();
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
    let (probe_entry, probe_cluster, probe_pdl, probe_args) = if use_sm90 {
        (
            "tma_pdl_probe",
            Some([1, 1, 1]),
            true,
            vec![
                LaunchArg::TensorMap(TensorMapDecl {
                    base: TensorMapBase::Param("w".to_owned()),
                    dtype: DType::F32,
                    dims: vec![4, 4],
                    box_dims: vec![4, 4],
                    strides: vec![16],
                    swizzle: SwizzleMode::None,
                }),
                LaunchArg::Param {
                    name: "c".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
                LaunchArg::Param {
                    name: "y".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ],
        )
    } else {
        (
            "basic_probe",
            None,
            false,
            vec![
                LaunchArg::Param {
                    name: "w".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
                LaunchArg::Param {
                    name: "c".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
                LaunchArg::Param {
                    name: "y".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            ],
        )
    };

    let verified = StepBuilder::new()
        .var("n", 1)
        .buffer(
            "page_id",
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: "big_kv".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(4),
                export: false,
            },
        )
        .buffer(
            "w_base",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "w.base".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        )
        .buffer(
            "c_from_w",
            BufferDecl {
                kind: BufferKind::Carry,
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        )
        .buffer(
            "out_y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(4),
                export: false,
            },
        )
        .state(
            "big_kv",
            StateDecl {
                // 8192 bytes per page (= 2 x 4096 VeriCache frames -> multi-chunk GPU hydration!).
                kind: StateKind::Paged {
                    bytes_per_token: 1024,
                    tokens_per_page: 8,
                },
                export: false,
                shard: None,
            },
        )
        .module(
            "m_multi",
            ModuleDecl {
                sha256: so_sha,
                source: multi_so.file_name().unwrap().to_string_lossy().into_owned(),
                kind: ModuleKind::NvFatbin,
                target_sm: target_sm.clone(),
            },
        )
        .op(
            "once_init",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "c".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m_multi".to_owned(),
                            entry: "once_from_weight".to_owned(),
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
                                name: "w".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "c".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .op(
            "tma_probe",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "c".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m_multi".to_owned(),
                            entry: probe_entry.to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: probe_cluster,
                        pdl: probe_pdl,
                        when: None,
                        args: probe_args,
                    }],
                },
            },
        )
        .op(
            "fill_big_kv",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "pid".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m_multi".to_owned(),
                            entry: "fill_big_page_u32".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(16),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [128, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pid".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(2048)),
                        ],
                    }],
                },
            },
        )
        .program(
            "init_once",
            ProgramDecl {
                kind: ProgramKind::Once,
                calls: vec![CallDecl {
                    op: "once_init".to_owned(),
                    args: BTreeMap::from([
                        (
                            "w".to_owned(),
                            CallArg::Buffer {
                                name: "w_base".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "c".to_owned(),
                            CallArg::Buffer {
                                name: "c_from_w".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                    ]),
                    lane: 0,
                    after: vec![],
                }],
            },
        )
        .program(
            "step_tma",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![
                    CallDecl {
                        op: "tma_probe".to_owned(),
                        args: BTreeMap::from([
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "w_base".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "c".to_owned(),
                                CallArg::Buffer {
                                    name: "c_from_w".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "out_y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "fill_big_kv".to_owned(),
                        args: BTreeMap::from([
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "big_kv".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pid".to_owned(),
                                CallArg::Buffer {
                                    name: "page_id".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                ],
            },
        )
        .verify()
        .expect("multi-TU TMA/PDL/cluster + Once graph must verify");

    let mut eng = Engine::load(
        ctx.clone(),
        verified,
        &StatePoolCapacity::new(4, 0),
        &dev_t,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load multi-TU engine");

    assert!(eng.resident().has_weight_dependent_once());
    eng.stage_input("page_id", &0u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("step_tma").unwrap();
    let p = eng.enqueue_handles(prog, &[]).unwrap();
    eng.synchronize(p).unwrap();
    let mut y_bytes = [0u8; 4];
    eng.read_output("out_y", &mut y_bytes).unwrap();
    let expected_first = if use_sm90 { 7.0 + 128.0 } else { 7.0 + 2.0 };
    assert!((f32::from_le_bytes(y_bytes) - expected_first).abs() < 1e-6);

    // Direct resident refresh must refuse graphs with weight-dependent `Once`, while
    // `Engine::refresh_weights_in_place` updates BOTH `w_base` and `c_from_w` in place!
    let mut updated = DeviceTensors::new(ctx.clone());
    updated
        .insert_from_host("w.base", DType::F32, vec![4, 4], &f32_to_bytes(&[5.0; 16]))
        .unwrap();
    assert_eq!(
        eng.resident()
            .refresh_weights_in_place(&updated, &RankAssignment::single_gpu())
            .expect_err("resident refresh must refuse weight-dependent Once")
            .category,
        ErrorCategory::CallerApi
    );
    eng.refresh_weights_in_place(&updated, &RankAssignment::single_gpu())
        .expect("Engine::refresh_weights_in_place must re-run weight-dependent Once");
    let p2 = eng.enqueue_handles(prog, &[]).unwrap();
    eng.synchronize(p2).unwrap();
    eng.read_output("out_y", &mut y_bytes).unwrap();
    let expected_second = if use_sm90 { 16.0 + 128.0 } else { 16.0 + 5.0 };
    assert!((f32::from_le_bytes(y_bytes) - expected_second).abs() < 1e-6);

    // External-VMM 1:1 VeriCache roundtrip (8192-byte frame -> GPU VRAM -> Host DRAM cascade -> GPU VRAM)!
    let orig_page0 = eng
        .resident()
        .state("big_kv")
        .unwrap()
        .read_page_to_host(0)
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

    let resident = eng.resident_arc();
    resident
        .with_cache_session(ResidentCacheConfig::new(4), |session| {
            assert_eq!(session.frame_size(), 8192);
            let s0 = session
                .register_engine_compute_stream(&eng)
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
                eng.apply_copy_plan_async(&copy)?;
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
            let evicted = drain_paged_gpu_and_wipe(session, &[0, 1, 2, 3])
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
            let hydrated_bytes = resident
                .state("big_kv")
                .unwrap()
                .read_page_to_host(promoted.block.slot_index())?;
            assert_eq!(sha256_hex(&hydrated_bytes), orig_sha);
            drop(promoted);
            let _ = session.poll().expect("cleanup reap");
            Ok(())
        })
        .expect("external-VMM VeriCache cascade roundtrip");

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
        let peer_graph = StepBuilder::new()
            .var("n", 1)
            .topology_group("tp", 1)
            .buffer(
                "peer_tbl",
                BufferDecl {
                    kind: BufferKind::Peer {
                        group: "tp".to_owned(),
                    },
                    dtype: DType::U64,
                    size_bytes: ScalarExpr::constant(8),
                    export: false,
                },
            )
            .buffer(
                "out_u32",
                BufferDecl {
                    kind: BufferKind::Output { role: None },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::constant(4),
                    export: false,
                },
            )
            .module(
                "m_peer",
                ModuleDecl {
                    sha256: peer_sha,
                    source: peer_cubin
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: sm_accel,
                },
            )
            .op(
                "bad_peer_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "pt".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U64 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "o".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m_peer".to_owned(),
                                entry: "peer_multimem_bad".to_owned(),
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
                                    name: "pt".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "o".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "run_peer",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: false,
                        batch_role: Some(BatchRole {
                            tokens_var: "n".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "bad_peer_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "peer_tbl".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "o".to_owned(),
                                CallArg::Buffer {
                                    name: "out_u32".to_owned(),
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
            .expect("peer_bad graph verifies statically");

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

    let graph = StepBuilder::new()
        .var("rows", 4)
        .buffer(
            "in_a",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                export: false,
            },
        )
        .buffer(
            "w1",
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "w.m1".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        )
        .buffer(
            "ws1",
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                export: false,
            },
        )
        .buffer(
            "out_y",
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logits),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("rows"), 32),
                export: false,
            },
        )
        .state(
            "kv_st",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 32,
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
                source: cubin_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                kind: ModuleKind::Cubin,
                target_sm,
            },
        )
        .op(
            "gemm_f32",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "w".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Extern(ExternOp::CublasLtGemm {
                            trans_a: false,
                            trans_b: true,
                            accumulate: false,
                        }),
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [1, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "w".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "y".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::var("rows")),
                            LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                            LaunchArg::scalar_u32(ScalarExpr::constant(8)),
                        ],
                    }],
                },
            },
        )
        .op(
            "add_bias",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "a".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "b".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "scale_add_f32".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "b".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::mul_const(
                                ScalarExpr::var("rows"),
                                8,
                            )),
                            LaunchArg::const_f32(1.0),
                        ],
                    }],
                },
            },
        )
        .op(
            "touch_kv",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "copy_scale_f32".to_owned(),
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
                                name: "x".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(0)),
                            LaunchArg::const_f32(1.0),
                        ],
                    }],
                },
            },
        )
        .program(
            "run",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "rows".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![
                    CallDecl {
                        op: "gemm_f32".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "in_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "w".to_owned(),
                                CallArg::Buffer {
                                    name: "w1".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "ws1".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "add_bias".to_owned(),
                        args: BTreeMap::from([
                            (
                                "a".to_owned(),
                                CallArg::Buffer {
                                    name: "ws1".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "b".to_owned(),
                                CallArg::Buffer {
                                    name: "in_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out".to_owned(),
                                CallArg::Buffer {
                                    name: "out_y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![0],
                    },
                ],
            },
        )
        .program(
            "touch_kv",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: None,
                },
                calls: vec![CallDecl {
                    op: "touch_kv".to_owned(),
                    args: BTreeMap::from([
                        (
                            "x".to_owned(),
                            CallArg::Buffer {
                                name: "in_a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "st".to_owned(),
                            CallArg::State {
                                name: "kv_st".to_owned(),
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
        .unwrap();

    let mut eng = Engine::load(
        ctx,
        graph,
        &StatePoolCapacity::new(4, 2),
        &dev_tensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,

            ..EngineConfig::default()
        },
    )
    .expect("load call-range debug engine");

    assert_eq!(eng.active_graph().programs["run"].calls.len(), 2);
    assert_eq!(eng.buffer_size_bytes("ws1").unwrap(), 128);

    // Writing immutable resident Weight via debug API must be rejected cleanly.
    assert_eq!(
        eng.write_buffer_debug("w1", 0, &[0u8; 4])
            .expect_err("Weight debug write must be rejected")
            .category,
        ErrorCategory::CallerApi
    );

    let prog = eng.program_handle("run").unwrap();
    let x: Vec<f32> = (1..=16).map(|i| i as f32 * 0.5).collect();
    let vars = BTreeMap::from([("rows".to_owned(), 2u64)]);
    eng.write_input("in_a", &f32_to_bytes(&x)).unwrap();

    // Full execution reference.
    let pending = eng.enqueue(prog, &vars).unwrap();
    eng.synchronize(pending).unwrap();
    let mut expected_out = vec![0u8; 64];
    eng.read_output("out_y", &mut expected_out).unwrap();

    // Split execution via run_call_range_eager (0..1 -> read ws1 -> zero -> restore ws1 -> 1..2).
    eng.zero_workspaces().unwrap();
    let mut zero_check = vec![1u8; 64];
    eng.read_buffer_debug("ws1", 0, &mut zero_check).unwrap();
    assert!(zero_check.iter().all(|&b| b == 0));

    eng.run_call_range_eager(prog, &vars, 0..1).unwrap();
    let mut ws1_bytes = vec![0u8; 64];
    eng.read_buffer_debug("ws1", 0, &mut ws1_bytes).unwrap();
    let ws1_f32 = bytes_to_f32(&ws1_bytes);
    for (i, &val) in ws1_f32.iter().enumerate() {
        assert!((val - x[i] * 2.0).abs() < 1e-5);
    }

    // Zero workspaces, re-inject saved ws1 via write_buffer_debug, run call 1..2 in isolation!
    eng.zero_workspaces().unwrap();
    eng.write_buffer_debug("ws1", 0, &ws1_bytes).unwrap();
    eng.run_call_range_eager(prog, &vars, 1..2).unwrap();
    let mut isolated_out = vec![0u8; 64];
    eng.read_output("out_y", &mut isolated_out).unwrap();
    assert_eq!(isolated_out, expected_out);

    // Verify VmmStatePool slice writeback roundtrip on page 1 at offset 64 via ResidentResources.
    let kv = eng.resident().state("kv_st").unwrap();
    let patch: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    kv.write_page_slice_from_host(1, 64, &patch).unwrap();
    let page_bytes = kv.read_page_to_host(1).unwrap();
    assert_eq!(&page_bytes[64..128], patch.as_slice());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn merged_paged_vmm_planes_state_byte_offset_copy_plan_and_vericache_roundtrip() {
    use makos_pool::recommended_frame_size;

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
    let graph = StepBuilder::new()
        .var("n", 1)
        .buffer(
            "page_ids",
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(4),
                export: false,
            },
        )
        .state(
            "plane_b",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 48,
                    tokens_per_page: 4,
                },
                export: false,
                shard: None,
            },
        )
        .state(
            "plane_a",
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 32,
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
                source: cubin_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                kind: ModuleKind::Cubin,
                target_sm,
            },
        )
        .op(
            "fill_plane_slice",
            OpDecl {
                params: vec![
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "pt".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "words".to_owned(),
                        kind: ParamKind::Scalar { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "base_val".to_owned(),
                        kind: ParamKind::Scalar { dtype: DType::U32 },
                        access: ParamAccess::In,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "m0".to_owned(),
                            entry: "fill_state_u32".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [64, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "st".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "pt".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "words".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::scalar_u32(ScalarExpr::constant(stride_words)),
                            LaunchArg::Param {
                                name: "base_val".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        )
        .program(
            "fill_planes",
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: true,
                    batch_role: Some(BatchRole {
                        tokens_var: "n".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![
                    CallDecl {
                        op: "fill_plane_slice".to_owned(),
                        args: BTreeMap::from([
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "plane_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "page_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "words".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(32)),
                            ),
                            (
                                "base_val".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(100)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "fill_plane_slice".to_owned(),
                        args: BTreeMap::from([
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "plane_b".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "page_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "words".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(16)),
                            ),
                            (
                                "base_val".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(200)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                    CallDecl {
                        op: "fill_plane_slice".to_owned(),
                        args: BTreeMap::from([
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "plane_b".to_owned(),
                                    byte_offset: ScalarExpr::constant(64),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "page_ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "words".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(32)),
                            ),
                            (
                                "base_val".to_owned(),
                                CallArg::Scalar(ScalarExpr::constant(300)),
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    },
                ],
            },
        )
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

    let ptr_a = eng.resident().state_base_ptr("plane_a").unwrap();
    let ptr_b = eng.resident().state_base_ptr("plane_b").unwrap();
    assert_eq!(
        ptr_b,
        ptr_a + 128,
        "canonical plane packing must place plane_b at 128B offset inside the single merged VMM pool"
    );
    match eng
        .resident()
        .paged_pool()
        .expect("merged paged VMM pool")
        .layout()
    {
        makos_cuda::VmmStateLayout::Paged {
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
    eng.write_input("page_ids", &0u32.to_le_bytes()).unwrap();
    let prog = eng.program_handle("fill_planes").unwrap();
    let pending = eng
        .enqueue(prog, &BTreeMap::from([("n".to_owned(), 1u64)]))
        .unwrap();
    eng.synchronize(pending).unwrap();

    let paged = eng.resident().paged_pool().expect("merged paged VMM pool");

    let expected_a: Vec<u8> = (0u32..32).flat_map(|i| (100 + i).to_le_bytes()).collect();
    let mut expected_b: Vec<u8> = (0u32..16).flat_map(|i| (200 + i).to_le_bytes()).collect();
    expected_b.extend((0u32..32).flat_map(|i| (300 + i).to_le_bytes()));
    assert_eq!(
        paged.read_plane_page_to_host("plane_a", 0).unwrap(),
        expected_a
    );
    assert_eq!(
        paged.read_plane_page_to_host("plane_b", 0).unwrap(),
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
        paged.read_plane_page_to_host("plane_a", 1).unwrap(),
        expected_a
    );
    assert_eq!(
        paged.read_plane_page_to_host("plane_b", 1).unwrap(),
        expected_b
    );

    // Unified Pool over ResidentCacheSession: seal merged page -> evict to Host DRAM -> wipe GPU
    // -> hydrate_from_ledger -> verify BOTH planes match byte-for-byte!
    let fp = layout_fingerprint(&specs, "multi-plane-test").unwrap();
    let ns = KeyNamespace::new("tenant-mp", fp).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 4, 0).unwrap(), ns).unwrap();
    let resident = eng.resident_arc();
    resident
        .with_cache_session(ResidentCacheConfig::new(4), |session| {
            // Re-entrant / concurrent session on the same external VMM slab must be rejected.
            let nested_err = resident
                .with_cache_session(ResidentCacheConfig::new(2), |_| Ok(()))
                .expect_err("nested with_cache_session must fail with CallerApi");
            assert_eq!(nested_err.category, ErrorCategory::CallerApi);

            let s0 = session
                .register_engine_compute_stream(&eng)
                .expect("register compute stream");
            let (mut lease, _) = pool.lease(session.cache_mut(), 4).expect("lease 1 page");
            let pid = lease.page_table()[0];
            if pid != 0 {
                eng.apply_copy_plan_async(&CopyPlan {
                    page_copies: vec![(0, pid)],
                    ..CopyPlan::default()
                })?;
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
                drain_paged_gpu_and_wipe(session, &[0, 1, 2, 3])
                    .expect("demote GPU -> DRAM and wipe VMM")
                    >= 1
            );

            let hyd = pool
                .hydrate_from_cache(session.cache_mut(), None, &[10, 20, 30, 40], 4, 4, Some(s0))
                .expect("hydrate merged page from Host DRAM");
            assert_eq!(hyd.hydrated_tokens, 4);
            assert_eq!(hyd.cache_hit_pages, 1);
            assert_eq!(hyd.hit_tiers, vec![Some(TierKind::Dram)]);
            eng.apply_copy_plan_async(&hyd.copy_plan)?;
            eng.synchronize_compute()?;
            let restored_pid = hyd.lease.page_table()[0];
            let paged_after = resident.paged_pool().unwrap();
            assert_eq!(
                paged_after
                    .read_plane_page_to_host("plane_a", restored_pid)
                    .unwrap(),
                expected_a
            );
            assert_eq!(
                paged_after
                    .read_plane_page_to_host("plane_b", restored_pid)
                    .unwrap(),
                expected_b
            );
            drop(hyd);
            let _ = pool.poll(session.cache_mut()).expect("cleanup");
            Ok(())
        })
        .expect("merged-frame VeriCache roundtrip");

    // Guard must release after the first session closes so a subsequent session succeeds.
    // Exercise pluggable policy injection (`with_managed_cache_session`) with a custom counting
    // `EvictionPolicy`, plus verify `wipe_vmm_when_gpu_empty` fails immediately with `CudaDriver`
    // while GPU blocks remain pinned/draining.
    struct CountingLru {
        inner: LruEviction,
        inserts: Arc<std::sync::atomic::AtomicUsize>,
        victim_queries: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl EvictionPolicy for CountingLru {
        fn on_insert(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inserts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.on_insert(arena, tier, key);
        }

        fn on_insert_cold(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inserts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.on_insert_cold(arena, tier, key);
        }

        fn on_hit(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inner.on_hit(arena, tier, key);
        }

        fn on_pin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inner.on_pin(arena, tier, key);
        }

        fn on_unpin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inner.on_unpin(arena, tier, key);
        }

        fn on_remove(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
            self.inner.on_remove(arena, tier, key);
        }

        fn select_victims(
            &self,
            arena: ArenaId,
            tier: TierKind,
            count: usize,
            out: &mut Vec<ObjectKey>,
        ) {
            self.victim_queries
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.select_victims(arena, tier, count, out);
        }

        fn on_lag_resync(&mut self, arena: ArenaId, tier: TierKind, resident: &[ResidentEntry]) {
            self.inner.on_lag_resync(arena, tier, resident);
        }
    }

    let inserts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let victim_queries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let custom_evict = CountingLru {
        inner: LruEviction::new(),
        inserts: Arc::clone(&inserts),
        victim_queries: Arc::clone(&victim_queries),
    };
    let mut custom_tiering = CascadeTiering::new();
    custom_tiering.demote_gpu_to_dram = true;

    resident
        .with_managed_cache_session(
            ResidentCacheConfig::new(4),
            custom_evict,
            custom_tiering,
            ProbeAllPeers,
            DefaultInboundPolicy::default(),
            |session| {
                let s0 = session
                    .register_engine_compute_stream(&eng)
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
                        .freeze_async(g, ObjectKey([tag as u64; 4]), s0, SealMode::InsertIfAbsent)
                        .expect("freeze_async gpu page");
                    pinned.push(frozen.block);
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while pinned.iter().any(|b| !b.is_published()) {
                    assert!(std::time::Instant::now() < deadline);
                    let _ = session.poll()?;
                    std::thread::yield_now();
                }
                let _ = session.cache_mut().evict(
                    PAGED_ARENA,
                    ObjectKey([10u64; 4]),
                    TierKind::Gpu,
                    vericache::EvictMode::Unlink,
                );

                // Single-step try_ensure_capacity returns TierFull immediately without spinning.
                assert_eq!(
                    session.try_ensure_capacity(PAGED_ARENA, TierKind::Gpu, 4)?,
                    CapacityOutcome::TierFull
                );

                // Mandatory VMM wipe safety interlock fails immediately while blocks are pinned.
                let wipe_err = session
                    .wipe_vmm_when_gpu_empty(&[0, 1, 2, 3], &[])
                    .expect_err("pinned GPU pages must fail safety interlock");
                assert_eq!(wipe_err.category, ErrorCategory::CudaDriver);

                // Drop pins -> custom eviction policy drives GPU -> DRAM cascade and allows wipe.
                drop(pinned);
                let _ = session.poll()?;
                let evicted = drain_paged_gpu_and_wipe(session, &[0, 1, 2, 3])?;
                assert!(evicted >= 3);
                Ok(())
            },
        )
        .expect("custom EvictionPolicy session and safety interlock");

    assert!(
        inserts.load(std::sync::atomic::Ordering::Relaxed) >= 4,
        "custom EvictionPolicy must observe GPU block insertions"
    );
    assert!(
        victim_queries.load(std::sync::atomic::Ordering::Relaxed) >= 1,
        "custom EvictionPolicy must be invoked to select eviction victims"
    );

    let _ = fs::remove_dir_all(&dir);
}

fn drain_paged_gpu_and_wipe<E, T, L, I>(
    session: &mut ResidentCacheSession<'_, E, T, L, I>,
    wipe_pages: &[u32],
) -> Result<usize, makos_cuda::CudaError>
where
    E: EvictionPolicy,
    T: makos_pool::TieringPolicy,
    L: makos_pool::PeerLocator,
    I: makos_pool::InboundPeerPolicy,
{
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

    let n_expr = || ScalarExpr::var("n");
    let bytes_expr = || ScalarExpr::mul_const(n_expr(), 4);
    let grid_expr = || ScalarExpr::ceil_div(n_expr(), 32);

    let copy_op = |entry: &str, factor: f32| OpDecl {
        params: vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "k".to_owned(),
                    entry: entry.to_owned(),
                },
                grid: [
                    grid_expr(),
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
                        name: "src".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::Param {
                        name: "dst".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                    LaunchArg::scalar_u32(n_expr()),
                    LaunchArg::Scalar {
                        expr: ScalarExpr::constant(factor.to_bits() as u64),
                        dtype: DType::F32,
                    },
                ],
            }],
        },
    };

    let pack_add_op = OpDecl {
        params: vec![
            OpParam {
                name: "a".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "b".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "out".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ],
        implementation: OpImpl {
            scratch: BTreeMap::new(),
            launches: vec![LaunchDecl {
                target: LaunchTarget::Kernel {
                    module: "k".to_owned(),
                    entry: "pack_add_f32".to_owned(),
                },
                grid: [
                    grid_expr(),
                    ScalarExpr::constant(1),
                    ScalarExpr::constant(1),
                ],
                block: [32, 1, 1],
                shared_mem: ScalarExpr::constant(0),
                cluster: None,
                pdl: false,
                when: None,
                args: vec![LaunchArg::Pack(PackStruct {
                    total_bytes: 32,
                    fields: vec![
                        PackField {
                            byte_offset: 0,
                            width_bytes: 8,
                            value: Box::new(LaunchArg::Param {
                                name: "a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            }),
                        },
                        PackField {
                            byte_offset: 8,
                            width_bytes: 8,
                            value: Box::new(LaunchArg::Param {
                                name: "b".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            }),
                        },
                        PackField {
                            byte_offset: 16,
                            width_bytes: 8,
                            value: Box::new(LaunchArg::Param {
                                name: "out".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            }),
                        },
                        PackField {
                            byte_offset: 24,
                            width_bytes: 4,
                            value: Box::new(LaunchArg::scalar_u32(n_expr())),
                        },
                        PackField {
                            byte_offset: 28,
                            width_bytes: 4,
                            value: Box::new(LaunchArg::scalar_u32(ScalarExpr::constant(0))),
                        },
                    ],
                })],
            }],
        },
    };

    // Multi-lane graph with 4 workspaces: ws_a & ws_b live concurrently across lanes 0 and 1
    // through call 2 (which writes ws_c); at call 3 ws_a and ws_b are completely dead so ws_d
    // safely reuses ws_a's arena slot (`ws_arena < ws_unshared`) without aliasing call 2's I/O.
    let graph = makos_step::verify(
        StepBuilder::new()
            .var("n", 1024)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, bytes_expr())
            .workspace("ws_a", DType::F32, bytes_expr())
            .workspace("ws_b", DType::F32, bytes_expr())
            .workspace("ws_c", DType::F32, bytes_expr())
            .workspace("ws_d", DType::F32, bytes_expr())
            .output_buf("out_y", OutputRole::Logits, DType::F32, bytes_expr())
            .module(
                "k",
                ModuleDecl {
                    sha256: cubin_sha,
                    source: "kernels.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: target_sm.clone(),
                },
            )
            .op("op_left", copy_op("copy_scale_f32", 2.0))
            .op("op_right", copy_op("copy_scale_f32", 3.0))
            .op("op_merge", pack_add_op)
            .op("op_post", copy_op("copy_scale_f32", 0.5))
            .op("op_final", copy_op("copy_scale_f32", 1.25))
            .step_program(
                "cupti_probe_main",
                true,
                Some(BatchRole::tokens("n")),
                |p| {
                    p.call("op_left", |c| c.bufs([("src", "in_x"), ("dst", "ws_a")]));
                    p.call("op_right", |c| {
                        c.lane(1).bufs([("src", "in_x"), ("dst", "ws_b")])
                    });
                    p.call("op_merge", |c| {
                        c.after([1])
                            .bufs([("a", "ws_a"), ("b", "ws_b"), ("out", "ws_c")])
                    });
                    p.call("op_post", |c| c.bufs([("src", "ws_c"), ("dst", "ws_d")]));
                    p.call("op_final", |c| c.bufs([("src", "ws_d"), ("dst", "out_y")]));
                },
            )
            .build(),
    )
    .expect("verify multi-lane graph");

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
        },
    )
    .expect("load unshared eager engine");
    let (u_arena, u_unshared) = eng_unshared.workspace_memory_stats();
    assert_eq!(
        u_unshared, u_arena,
        "disabled reuse allocates unshared bytes"
    );
    eng_unshared.write_input("in_x", &input_bytes).unwrap();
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
        },
    )
    .expect("load reused eager engine");
    let (ws_arena, ws_unshared) = eng_eager.workspace_memory_stats();
    assert!(
        ws_arena < ws_unshared,
        "workspace reuse must shrink arena ({ws_arena}) below unshared total ({ws_unshared})"
    );
    let flushed = eng_eager.flush_l2_cache().expect("8x L2 flush");
    assert!(
        flushed >= l2_size * 8,
        "flush_l2_cache ({flushed}) must be >= 8 * l2_cache_size ({})",
        l2_size * 8
    );

    assert!(!eng_eager.is_cupti_tracing());
    eng_eager.write_input("in_x", &input_bytes).unwrap();
    let ph_e = eng_eager.program_handle("cupti_probe_main").unwrap();
    eng_eager
        .begin_cupti_trace()
        .expect("begin CUPTI eager trace");
    assert!(eng_eager.is_cupti_tracing());
    let p_e = eng_eager.enqueue(ph_e, &vars).unwrap();
    eng_eager.synchronize(p_e).unwrap();
    let eager_cap = eng_eager.end_cupti_trace().expect("end CUPTI eager trace");
    assert!(!eng_eager.is_cupti_tracing());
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
        graph,
        &StatePoolCapacity::new(0, 0),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: vec![dir.clone()],
            ranks: RankAssignment::single_gpu(),
            eager_mode: false,
            disable_workspace_reuse: false,
        },
    )
    .expect("load CUDA Graph engine");
    eng_graph.write_input("in_x", &input_bytes).unwrap();
    let ph_g = eng_graph.program_handle("cupti_probe_main").unwrap();
    // Pre-capture while CUPTI is OFF.
    let p_pre = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_pre).unwrap();

    // Now enable CUPTI -> Engine must recapture automatically for exact graphNodeId attribution!
    let _ = eng_graph
        .flush_l2_cache()
        .expect("8x L2 flush before graph");
    eng_graph
        .begin_cupti_trace()
        .expect("begin CUPTI graph trace");
    let p_g = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_g).unwrap();
    let graph_cap = eng_graph.end_cupti_trace().expect("end CUPTI graph trace");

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

    // Verify default-off replay continues cleanly after ending CUPTI trace.
    let p_after = eng_graph.enqueue(ph_g, &vars).unwrap();
    eng_graph.synchronize(p_after).unwrap();

    let _ = fs::remove_dir_all(&dir);
}
