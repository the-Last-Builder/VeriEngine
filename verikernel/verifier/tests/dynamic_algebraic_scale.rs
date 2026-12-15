#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BlockQuantFormat, BufferAccess, ConcreteInputs, DimBound, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, ScatterMode, SpecDType, TensorNode,
    eval_op_spec, eval_op_spec_encoded,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_f32_bytes(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f64::from(f32::from_le_bytes(c)))
        .collect()
}

fn decode_u32_bytes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn verify_ptxas_zero_spills(label: &str, ptx: &str) {
    let pid = std::process::id();
    let ptx_path = std::env::temp_dir().join(format!("verikernel_dyn_{label}_{pid}.ptx"));
    let cubin_path = std::env::temp_dir().join(format!("verikernel_dyn_{label}_{pid}.cubin"));
    std::fs::write(&ptx_path, ptx).expect("write temp ptx");
    let output = Command::new("ptxas")
        .args([
            "-O3",
            "-arch=sm_120a",
            "-v",
            "--warn-on-spills",
            ptx_path.to_str().expect("utf8 ptx path"),
            "-o",
            cubin_path.to_str().expect("utf8 cubin path"),
        ])
        .output()
        .expect("ptxas must be installed in verification container");
    let _ = std::fs::remove_file(&ptx_path);
    let _ = std::fs::remove_file(&cubin_path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "ptxas -O3 -arch=sm_120a failed on `{label}`:\n{stderr}\n--- PTX ---\n{ptx}"
    );
    assert!(
        stderr.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "`{label}` reported spills or stack frame:\n{stderr}"
    );
}

fn assert_dual_pass(label: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let rep = verify_ptx(ptx, spec, launch, &cfg);
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "`{label}` failed Dual (Z3 ∧ CVC5) verification:\nfailures={:#?}",
        rep.failures
    );
}

fn assert_f64_close(label: &str, got: &[f64], exp: &[f64], tol: f64) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= tol * (1.0 + e.abs()),
            "{label}[{i}] mismatch: sim={g}, spec={e}, diff={diff}"
        );
    }
}

fn buf_param(name: &str, dtype: SpecDType, shape: &[&str], access: BufferAccess) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_string(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_string()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: None,
        tolerance: None,
    }
}

fn scalar_dim(name: &str, dim: &str) -> ParamSpec {
    ParamSpec::Scalar {
        name: name.to_string(),
        dtype: SpecDType::U32,
        binds_dim: Some(dim.to_string()),
        positive: true,
        value_range: None,
    }
}

fn dim_unbounded(min: u64, mult: Option<u64>) -> DimBound {
    DimBound {
        min: Some(min),
        max: None,
        eq: None,
        multiple_of: mult,
    }
}

fn dim_eq(v: u64) -> DimBound {
    DimBound {
        min: None,
        max: None,
        eq: Some(v),
        multiple_of: None,
    }
}

fn default_launch(entry: &str, grid: [&str; 3], block: [u32; 3], smem: u32) -> LaunchBinding {
    LaunchBinding {
        entry: entry.to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        grid: [
            grid[0].to_string(),
            grid[1].to_string(),
            grid[2].to_string(),
        ],
        block,
        static_smem_bytes: smem,
        dynamic_smem_bytes: 0,
        max_smem_limit: 49_152,
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: Vec::new(),
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    }
}

fn default_sim_cfg(
    grid: [u32; 3],
    block: [u32; 3],
    smem_bytes: usize,
    buffers: BTreeMap<String, Vec<u8>>,
    scalars: BTreeMap<String, u64>,
    max_steps_per_cta: usize,
) -> SimConfig {
    SimConfig {
        grid,
        block,
        cluster_ctas: 1,
        smem_bytes,
        pdl_enabled: false,
        buffers,
        scalars,
        pdl_dependent_params: BTreeSet::new(),
        max_steps_per_cta,
    }
}

#[test]
fn fused_swiglu_exact_algebraic_dual_ptxas_and_sim() {
    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_unbounded(1, None));
    dims.insert("cols".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "fused_swiglu".to_string(),
        dims,
        params: vec![
            buf_param("gate", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
            buf_param("up", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
            buf_param("out", SpecDType::F32, &["rows", "cols"], BufferAccess::Out),
            scalar_dim("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Pointwise {
                out: "s".to_string(),
                func: PointwiseOp::Silu,
                inputs: vec!["gate".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["s".to_string(), "up".to_string()],
                const_f64: None,
            },
        ],
    };
    let launch = default_launch("fused_swiglu", ["rows", "1", "1"], [32, 1, 1], 0);
    // `-log2(e) = -1.4426950408889634` -> 0xbfb8aa3b.
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry fused_swiglu(
    .param .u64 gate,
    .param .u64 up,
    .param .u64 out,
    .param .u32 n_rows
) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [gate];
    ld.param.u64 %rd1, [up];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r1, 128;
    mad.wide.u32 %rd4, %r2, 4, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    mul.f32 %f2, %f0, 0fbfb8aa3b;
    ex2.approx.ftz.f32 %f3, %f2;
    add.f32 %f4, %f3, 0f3f800000;
    div.rn.f32 %f5, %f0, %f4;
    mul.f32 %f6, %f5, %f1;
    st.global.f32 [%rd7], %f6;
L_DONE:
    ret;
}
"#;
    verify_ptxas_zero_spills("fused_swiglu", ptx);
    assert_dual_pass("fused_swiglu", ptx, &spec, &launch);

    let rows = 3usize;
    let gate_vals: Vec<f32> = (0..rows * 32)
        .map(|i| ((i as f32) * 0.11 - 1.7).sin())
        .collect();
    let up_vals: Vec<f32> = (0..rows * 32)
        .map(|i| ((i as f32) * 0.07 + 0.5).cos())
        .collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("gate".to_string(), f32_bytes(&gate_vals));
    raw_buffers.insert("up".to_string(), f32_bytes(&up_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; rows * 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), rows);
    concrete_dims.insert("cols".to_string(), 32);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_rows".to_string(), rows as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec swiglu");
    let module = parse_ptx(ptx).expect("parse swiglu");
    let sim_cfg = default_sim_cfg(
        [rows as u32, 1, 1],
        [32, 1, 1],
        0,
        raw_buffers,
        scalars_u64,
        4096,
    );
    let sim_out = simulate_grid(&module, "fused_swiglu", &sim_cfg).expect("sim swiglu");
    assert_f64_close(
        "fused_swiglu",
        &decode_f32_bytes(&sim_out.buffers["out"]),
        &expected["out"],
        1e-4,
    );
}

#[test]
fn fused_residual_bias_rmsnorm_shape_dim_expr_dual_ptxas_and_sim() {
    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_unbounded(1, None));
    dims.insert("half_d".to_string(), dim_eq(16));
    let spec = OpSpec {
        op_name: "fused_residual_bias_rmsnorm".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["rows", "2 * half_d"],
                BufferAccess::In,
            ),
            buf_param(
                "res",
                SpecDType::F32,
                &["rows", "2 * half_d"],
                BufferAccess::In,
            ),
            buf_param("bias", SpecDType::F32, &["2 * half_d"], BufferAccess::In),
            buf_param("gamma", SpecDType::F32, &["2 * half_d"], BufferAccess::In),
            buf_param(
                "out",
                SpecDType::F32,
                &["rows", "2 * half_d"],
                BufferAccess::Out,
            ),
            scalar_dim("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Pointwise {
                out: "xr".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["x".to_string(), "res".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "h".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["xr".to_string(), "bias".to_string()],
                const_f64: None,
            },
            TensorNode::Reduce {
                out: "ms_eps".to_string(),
                input: "h".to_string(),
                kind: ReduceKind::MeanSq,
                eps: Some(1e-5),
                axis: Some(1),
                keepdims: true,
            },
            TensorNode::Pointwise {
                out: "inv_rms".to_string(),
                func: PointwiseOp::Rsqrt,
                inputs: vec!["ms_eps".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "normed".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["h".to_string(), "inv_rms".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["normed".to_string(), "gamma".to_string()],
                const_f64: None,
            },
        ],
    };
    let launch = default_launch("fused_res_bias_rms", ["rows", "1", "1"], [32, 1, 1], 0);
    // 1/32 = 0.03125 (0x3d000000); 1e-5 = 0x3727c5ac.
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry fused_res_bias_rms(
    .param .u64 x,
    .param .u64 res,
    .param .u64 bias,
    .param .u64 gamma,
    .param .u64 out,
    .param .u32 n_rows
) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [res];
    ld.param.u64 %rd2, [bias];
    ld.param.u64 %rd3, [gamma];
    ld.param.u64 %rd4, [out];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd5, %r1, 128;
    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd5, %rd6;
    add.u64 %rd8, %rd0, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    add.u64 %rd10, %rd2, %rd6;
    add.u64 %rd11, %rd3, %rd6;
    add.u64 %rd12, %rd4, %rd7;
    ld.global.f32 %f0, [%rd8];
    ld.global.f32 %f1, [%rd9];
    ld.global.f32 %f2, [%rd10];
    ld.global.f32 %f3, [%rd11];
    add.f32 %f4, %f0, %f1;
    add.f32 %f5, %f4, %f2;
    mul.f32 %f6, %f5, %f5;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 8, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 4, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 2, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 1, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    fma.rn.f32 %f8, %f6, 0f3d000000, 0f3727c5ac;
    rsqrt.approx.f32 %f9, %f8;
    mul.f32 %f10, %f5, %f9;
    mul.f32 %f11, %f10, %f3;
    st.global.f32 [%rd12], %f11;
L_DONE:
    ret;
}
"#;
    verify_ptxas_zero_spills("fused_res_bias_rms", ptx);
    assert_dual_pass("fused_res_bias_rms", ptx, &spec, &launch);

    let rows = 3usize;
    let x_vals: Vec<f32> = (0..rows * 32).map(|i| ((i as f32) * 0.17).sin()).collect();
    let res_vals: Vec<f32> = (0..rows * 32)
        .map(|i| ((i as f32) * 0.13).cos() * 0.5)
        .collect();
    let bias_vals: Vec<f32> = (0..32).map(|i| (i as f32) * 0.02 - 0.3).collect();
    let gamma_vals: Vec<f32> = (0..32).map(|i| 0.75 + (i as f32) * 0.015).collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("res".to_string(), f32_bytes(&res_vals));
    raw_buffers.insert("bias".to_string(), f32_bytes(&bias_vals));
    raw_buffers.insert("gamma".to_string(), f32_bytes(&gamma_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; rows * 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), rows);
    concrete_dims.insert("half_d".to_string(), 16);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_rows".to_string(), rows as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec rmsnorm");
    let module = parse_ptx(ptx).expect("parse rmsnorm");
    let sim_cfg = default_sim_cfg(
        [rows as u32, 1, 1],
        [32, 1, 1],
        0,
        raw_buffers,
        scalars_u64,
        4096,
    );
    let sim_out = simulate_grid(&module, "fused_res_bias_rms", &sim_cfg).expect("sim rmsnorm");
    assert_f64_close(
        "fused_res_bias_rms",
        &decode_f32_bytes(&sim_out.buffers["out"]),
        &expected["out"],
        1e-4,
    );
}

#[test]
fn exact_bitwise_accepts_identical_and_rejects_fma_and_reassociation() {
    let make_spec = |math: Vec<TensorNode>| {
        let mut dims = BTreeMap::new();
        dims.insert("rows".to_string(), dim_unbounded(1, None));
        dims.insert("cols".to_string(), dim_eq(32));
        OpSpec {
            op_name: "exact_bitwise_check".to_string(),
            dims,
            params: vec![
                buf_param("a", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
                buf_param("b", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
                buf_param("c", SpecDType::F32, &["rows", "cols"], BufferAccess::In),
                buf_param("out", SpecDType::F32, &["rows", "cols"], BufferAccess::Out),
                scalar_dim("n_rows", "rows"),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactBitwise,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math,
        }
    };
    let launch = default_launch("bw_kernel", ["rows", "1", "1"], [32, 1, 1], 0);
    let wrap_ptx = |body: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry bw_kernel(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u64 out,
    .param .u32 n_rows
) {{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [c];
    ld.param.u64 %rd3, [out];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd4, %r1, 128;
    mad.wide.u32 %rd5, %r2, 4, %rd4;
    add.u64 %rd6, %rd0, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd2, %rd5;
    add.u64 %rd9, %rd3, %rd5;
    ld.global.f32 %f0, [%rd6];
    ld.global.f32 %f1, [%rd7];
    ld.global.f32 %f2, [%rd8];
{body}
    st.global.f32 [%rd9], %f4;
L_DONE:
    ret;
}}
"#
        )
    };

    // Case 1: `(a * b) + c` vs `fma(a, b, c)`.
    let spec_mul_add = make_spec(vec![
        TensorNode::Pointwise {
            out: "ab".to_string(),
            func: PointwiseOp::Mul,
            inputs: vec!["a".to_string(), "b".to_string()],
            const_f64: None,
        },
        TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["ab".to_string(), "c".to_string()],
            const_f64: None,
        },
    ]);
    let ptx_mul_add = wrap_ptx("    mul.rn.f32 %f3, %f0, %f1;\n    add.rn.f32 %f4, %f3, %f2;");
    let ptx_fma = wrap_ptx("    fma.rn.f32 %f4, %f0, %f1, %f2;");
    verify_ptxas_zero_spills("bw_mul_add", &ptx_mul_add);
    assert_dual_pass("bw_mul_add", &ptx_mul_add, &spec_mul_add, &launch);

    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let fma_rep = verify_ptx(&ptx_fma, &spec_mul_add, &launch, &cfg);
    assert_eq!(
        fma_rep.verdict,
        Verdict::Fail,
        "ExactBitwise must reject FMA vs mul+add"
    );
    assert!(
        fma_rep
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch, got {:?}",
        fma_rep.failures
    );

    // Case 2: `(a + b) + c` vs `a + (b + c)`.
    let spec_add3 = make_spec(vec![
        TensorNode::Pointwise {
            out: "ab".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["a".to_string(), "b".to_string()],
            const_f64: None,
        },
        TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["ab".to_string(), "c".to_string()],
            const_f64: None,
        },
    ]);
    let ptx_assoc_l = wrap_ptx("    add.rn.f32 %f3, %f0, %f1;\n    add.rn.f32 %f4, %f3, %f2;");
    let ptx_assoc_r = wrap_ptx("    add.rn.f32 %f3, %f1, %f2;\n    add.rn.f32 %f4, %f0, %f3;");
    assert_dual_pass("bw_assoc_l", &ptx_assoc_l, &spec_add3, &launch);
    let assoc_rep = verify_ptx(&ptx_assoc_r, &spec_add3, &launch, &cfg);
    assert_eq!(
        assoc_rep.verdict,
        Verdict::Fail,
        "ExactBitwise must reject (a+b)+c vs a+(b+c)"
    );
    assert!(
        assoc_rep
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch, got {:?}",
        assoc_rep.failures
    );
}

#[test]
fn rope_slice_trig_concat_dual_ptxas_and_sim() {
    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_unbounded(1, None));
    dims.insert("head_dim".to_string(), dim_eq(64));
    let spec = OpSpec {
        op_name: "rope_half_rotate".to_string(),
        dims,
        params: vec![
            buf_param("x", SpecDType::F32, &["rows", "head_dim"], BufferAccess::In),
            buf_param(
                "theta",
                SpecDType::F32,
                &["rows", "head_dim / 2"],
                BufferAccess::In,
            ),
            buf_param(
                "out",
                SpecDType::F32,
                &["rows", "head_dim"],
                BufferAccess::Out,
            ),
            scalar_dim("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Slice {
                out: "x0".to_string(),
                input: "x".to_string(),
                axis: 1,
                start: "0".to_string(),
                end: "head_dim / 2".to_string(),
            },
            TensorNode::Slice {
                out: "x1".to_string(),
                input: "x".to_string(),
                axis: 1,
                start: "head_dim / 2".to_string(),
                end: "head_dim".to_string(),
            },
            TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::Cos,
                inputs: vec!["theta".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "s".to_string(),
                func: PointwiseOp::Sin,
                inputs: vec!["theta".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "x0c".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["x0".to_string(), "c".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "x1s".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["x1".to_string(), "s".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "y0".to_string(),
                func: PointwiseOp::Sub,
                inputs: vec!["x0c".to_string(), "x1s".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "x0s".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["x0".to_string(), "s".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "x1c".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["x1".to_string(), "c".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "y1".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["x0s".to_string(), "x1c".to_string()],
                const_f64: None,
            },
            TensorNode::Concat {
                out: "out".to_string(),
                inputs: vec!["y0".to_string(), "y1".to_string()],
                axis: 1,
            },
        ],
    };
    let launch = default_launch("rope_half", ["rows", "1", "1"], [32, 1, 1], 0);
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry rope_half(
    .param .u64 x,
    .param .u64 theta,
    .param .u64 out,
    .param .u32 n_rows
) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [theta];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r1, 256;
    mad.wide.u32 %rd4, %r2, 4, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd5, 128;
    mul.wide.u32 %rd7, %r1, 128;
    mad.wide.u32 %rd8, %r2, 4, %rd7;
    add.u64 %rd9, %rd1, %rd8;
    add.u64 %rd10, %rd2, %rd4;
    add.u64 %rd11, %rd10, 128;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd9];
    cos.approx.f32 %f3, %f2;
    sin.approx.f32 %f4, %f2;
    mul.f32 %f5, %f0, %f3;
    mul.f32 %f6, %f1, %f4;
    sub.f32 %f7, %f5, %f6;
    mul.f32 %f8, %f0, %f4;
    fma.rn.f32 %f9, %f1, %f3, %f8;
    st.global.f32 [%rd10], %f7;
    st.global.f32 [%rd11], %f9;
L_DONE:
    ret;
}
"#;
    verify_ptxas_zero_spills("rope_half", ptx);
    assert_dual_pass("rope_half", ptx, &spec, &launch);

    let rows = 3usize;
    let x_vals: Vec<f32> = (0..rows * 64).map(|i| ((i as f32) * 0.13).sin()).collect();
    let th_vals: Vec<f32> = (0..rows * 32).map(|i| (i as f32) * 0.05).collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("theta".to_string(), f32_bytes(&th_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; rows * 64 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), rows);
    concrete_dims.insert("head_dim".to_string(), 64);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_rows".to_string(), rows as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec rope");
    let module = parse_ptx(ptx).expect("parse rope");
    let sim_cfg = default_sim_cfg(
        [rows as u32, 1, 1],
        [32, 1, 1],
        0,
        raw_buffers,
        scalars_u64,
        4096,
    );
    let sim_out = simulate_grid(&module, "rope_half", &sim_cfg).expect("sim rope");
    assert_f64_close(
        "rope_half",
        &decode_f32_bytes(&sim_out.buffers["out"]),
        &expected["out"],
        1e-4,
    );
}

#[test]
fn moe_top1_routing_topk_gather_and_scatter_add_dual_ptxas_and_sim() {
    // Stage 1: Warp butterfly TopK(k=1) producing both winning value and winning expert index.
    {
        let mut dims = BTreeMap::new();
        dims.insert("tokens".to_string(), dim_unbounded(1, None));
        dims.insert("experts".to_string(), dim_eq(32));
        let spec = OpSpec {
            op_name: "moe_top1_select".to_string(),
            dims,
            params: vec![
                buf_param(
                    "logits",
                    SpecDType::F32,
                    &["tokens", "experts"],
                    BufferAccess::In,
                ),
                buf_param(
                    "top_val",
                    SpecDType::F32,
                    &["tokens", "1"],
                    BufferAccess::Out,
                ),
                buf_param(
                    "top_idx",
                    SpecDType::U32,
                    &["tokens", "1"],
                    BufferAccess::Out,
                ),
                scalar_dim("n_tokens", "tokens"),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::TopK {
                out_values: Some("top_val".to_string()),
                out_indices: Some("top_idx".to_string()),
                input: "logits".to_string(),
                k: "1".to_string(),
                axis: 1,
                largest: true,
            }],
        };
        let launch = default_launch("moe_top1_select", ["tokens", "1", "1"], [32, 1, 1], 0);
        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry moe_top1_select(
    .param .u64 logits,
    .param .u64 top_val,
    .param .u64 top_idx,
    .param .u32 n_tokens
) {
    .reg .pred %p<4>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [logits];
    ld.param.u64 %rd1, [top_val];
    ld.param.u64 %rd2, [top_idx];
    ld.param.u32 %r0, [n_tokens];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r1, 128;
    mad.wide.u32 %rd4, %r2, 4, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];
    mov.u32 %r3, %r2;

    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r4, %r3, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    min.u32 %r8, %r4, %r3;
    selp.u32 %r8, %r8, %r3, %p3;
    max.f32 %f0, %f0, %f1;
    selp.u32 %r3, %r4, %r8, %p1;

    shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r4, %r3, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    min.u32 %r8, %r4, %r3;
    selp.u32 %r8, %r8, %r3, %p3;
    max.f32 %f0, %f0, %f1;
    selp.u32 %r3, %r4, %r8, %p1;

    shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r4, %r3, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    min.u32 %r8, %r4, %r3;
    selp.u32 %r8, %r8, %r3, %p3;
    max.f32 %f0, %f0, %f1;
    selp.u32 %r3, %r4, %r8, %p1;

    shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r4, %r3, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    min.u32 %r8, %r4, %r3;
    selp.u32 %r8, %r8, %r3, %p3;
    max.f32 %f0, %f0, %f1;
    selp.u32 %r3, %r4, %r8, %p1;

    shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r4, %r3, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p3, %f1, %f0;
    min.u32 %r8, %r4, %r3;
    selp.u32 %r8, %r8, %r3, %p3;
    max.f32 %f0, %f0, %f1;
    selp.u32 %r3, %r4, %r8, %p1;

    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra L_DONE;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    st.global.f32 [%rd7], %f0;
    st.global.u32 [%rd8], %r3;
L_DONE:
    ret;
}
"#;
        verify_ptxas_zero_spills("moe_top1_select", ptx);
        assert_dual_pass("moe_top1_select", ptx, &spec, &launch);

        let tokens = 4usize;
        let mut logits = vec![0.0f32; tokens * 32];
        for t in 0..tokens {
            for e in 0..32 {
                logits[t * 32 + e] = ((t * 37 + e * 13) as f32 * 0.19).sin();
            }
            logits[t * 32 + (t * 7 + 3) % 32] = 5.0 + t as f32;
        }
        // Strict greater-than alone visits lane 16 before lane 1 in a descending
        // butterfly. It would choose the wrong winner for this tie.
        logits[1] = 9.0;
        logits[16] = 9.0;
        let wrong_tie = ptx.replace("%r4, %r8, %p1;", "%r4, %r3, %p1;");
        let report = verify_ptx(
            &wrong_tie,
            &spec,
            &launch,
            &VerifyConfig::all_domains(SolverMode::Dual),
        );
        assert_ne!(report.verdict, Verdict::Pass, "{report:#?}");
        let shifted_index = ptx.replace(
            "mov.u32 %r3, %r2;",
            "shfl.sync.down.b32 %r3, %r2, 1, 31, 0xffffffff;",
        );
        let report = verify_ptx(
            &shifted_index,
            &spec,
            &launch,
            &VerifyConfig::all_domains(SolverMode::Dual),
        );
        assert_ne!(report.verdict, Verdict::Pass, "{report:#?}");
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("logits".to_string(), f32_bytes(&logits));
        raw_buffers.insert("top_val".to_string(), vec![0u8; tokens * 4]);
        raw_buffers.insert("top_idx".to_string(), vec![0u8; tokens * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("tokens".to_string(), tokens);
        concrete_dims.insert("experts".to_string(), 32);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_tokens".to_string(), tokens as u64);
        let concrete = ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        };
        let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec top1");
        let module = parse_ptx(ptx).expect("parse top1");
        let sim_cfg = default_sim_cfg(
            [tokens as u32, 1, 1],
            [32, 1, 1],
            0,
            raw_buffers,
            scalars_u64,
            4096,
        );
        let sim_out = simulate_grid(&module, "moe_top1_select", &sim_cfg).expect("sim top1");
        assert_f64_close(
            "moe_top1_val",
            &decode_f32_bytes(&sim_out.buffers["top_val"]),
            &expected["top_val"],
            1e-5,
        );
        let got_idx: Vec<f64> = decode_u32_bytes(&sim_out.buffers["top_idx"])
            .into_iter()
            .map(f64::from)
            .collect();
        assert_f64_close("moe_top1_idx", &got_idx, &expected["top_idx"], 0.0);
    }

    // Stage 2: Gather expert bias + atomic Scatter(Add) into shared expert accumulator.
    {
        let mut dims = BTreeMap::new();
        dims.insert("tokens".to_string(), dim_unbounded(1, None));
        dims.insert("experts".to_string(), dim_unbounded(1, None));
        dims.insert("hidden".to_string(), dim_eq(32));
        let spec = OpSpec {
            op_name: "moe_gather_scatter_add".to_string(),
            dims,
            params: vec![
                buf_param(
                    "expert_bias",
                    SpecDType::F32,
                    &["experts", "hidden"],
                    BufferAccess::In,
                ),
                buf_param("expert_ids", SpecDType::U32, &["tokens"], BufferAccess::In),
                buf_param(
                    "token_x",
                    SpecDType::F32,
                    &["tokens", "hidden"],
                    BufferAccess::In,
                ),
                buf_param(
                    "expert_accum",
                    SpecDType::F32,
                    &["experts", "hidden"],
                    BufferAccess::InOut,
                ),
                scalar_dim("n_tokens", "tokens"),
                scalar_dim("n_experts", "experts"),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![
                TensorNode::Gather {
                    out: "g_bias".to_string(),
                    table: "expert_bias".to_string(),
                    indices: "expert_ids".to_string(),
                    axis: Some(0),
                    batch_dims: 0,
                },
                TensorNode::Pointwise {
                    out: "contrib".to_string(),
                    func: PointwiseOp::Add,
                    inputs: vec!["token_x".to_string(), "g_bias".to_string()],
                    const_f64: None,
                },
                TensorNode::Scatter {
                    out: "expert_accum".to_string(),
                    base: "expert_accum".to_string(),
                    indices: "expert_ids".to_string(),
                    values: "contrib".to_string(),
                    axis: 0,
                    batch_dims: 0,
                    mode: ScatterMode::Add,
                    null_index: None,
                },
            ],
        };
        let launch = default_launch(
            "moe_gather_scatter_add",
            ["tokens", "1", "1"],
            [32, 1, 1],
            0,
        );
        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry moe_gather_scatter_add(
    .param .u64 expert_bias,
    .param .u64 expert_ids,
    .param .u64 token_x,
    .param .u64 expert_accum,
    .param .u32 n_tokens,
    .param .u32 n_experts
) {
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [expert_bias];
    ld.param.u64 %rd1, [expert_ids];
    ld.param.u64 %rd2, [token_x];
    ld.param.u64 %rd3, [expert_accum];
    ld.param.u32 %r0, [n_tokens];
    ld.param.u32 %r1, [n_experts];
    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_DONE;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.u32 %r3, [%rd5];
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_DONE;
    mov.u32 %r4, %tid.x;
    mul.wide.u32 %rd6, %r2, 128;
    mad.wide.u32 %rd7, %r4, 4, %rd6;
    add.u64 %rd8, %rd2, %rd7;
    mul.wide.u32 %rd9, %r3, 128;
    mad.wide.u32 %rd10, %r4, 4, %rd9;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    ld.global.f32 %f0, [%rd8];
    ld.global.f32 %f1, [%rd11];
    add.f32 %f2, %f0, %f1;
    atom.global.gpu.add.f32 %f3, [%rd12], %f2;
L_DONE:
    ret;
}
"#;
        verify_ptxas_zero_spills("moe_gather_scatter_add", ptx);
        assert_dual_pass("moe_gather_scatter_add", ptx, &spec, &launch);

        // Different tokens may target one expert, but every token contribution
        // must be added exactly once, across both sites and launch instances.
        let add = "atom.global.gpu.add.f32 %f3, [%rd12], %f2;";
        let repeated = ptx.replace(add, &format!("{add}\n    {add}"));
        let mut duplicate_threads = launch.clone();
        duplicate_threads.block[1] = 2;
        for (kernel, binding) in [(repeated.as_str(), &launch), (ptx, &duplicate_threads)] {
            let report = verify_ptx(
                kernel,
                &spec,
                binding,
                &VerifyConfig::all_domains(SolverMode::Dual),
            );
            assert_eq!(
                report.domain_status(Domain::Functional),
                DomainStatus::Fail,
                "{report:#?}"
            );
            assert!(
                report
                    .failures
                    .iter()
                    .any(|d| d.code == "UnexpectedScatterUpdate"),
                "{report:#?}"
            );
        }

        let tokens = 5usize;
        let experts = 3usize;
        let expert_bias: Vec<f32> = (0..experts * 32).map(|i| (i as f32) * 0.03 - 0.5).collect();
        let expert_ids: Vec<u32> = vec![1, 0, 1, 2, 0];
        let token_x: Vec<f32> = (0..tokens * 32)
            .map(|i| ((i as f32) * 0.11).cos())
            .collect();
        let init_accum: Vec<f32> = (0..experts * 32).map(|i| (i as f32) * 0.01).collect();
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("expert_bias".to_string(), f32_bytes(&expert_bias));
        raw_buffers.insert("expert_ids".to_string(), u32_bytes(&expert_ids));
        raw_buffers.insert("token_x".to_string(), f32_bytes(&token_x));
        raw_buffers.insert("expert_accum".to_string(), f32_bytes(&init_accum));
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("tokens".to_string(), tokens);
        concrete_dims.insert("experts".to_string(), experts);
        concrete_dims.insert("hidden".to_string(), 32);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_tokens".to_string(), tokens as u64);
        scalars_u64.insert("n_experts".to_string(), experts as u64);
        let concrete = ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        };
        let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec scatter_add");
        let module = parse_ptx(ptx).expect("parse scatter_add");
        let sim_cfg = default_sim_cfg(
            [tokens as u32, 1, 1],
            [32, 1, 1],
            0,
            raw_buffers,
            scalars_u64,
            4096,
        );
        let sim_out =
            simulate_grid(&module, "moe_gather_scatter_add", &sim_cfg).expect("sim scatter_add");
        assert_f64_close(
            "moe_gather_scatter_add",
            &decode_f32_bytes(&sim_out.buffers["expert_accum"]),
            &expected["expert_accum"],
            1e-4,
        );
    }
}

#[test]
fn dynamic_bf16_to_mxfp8_quantize_dual_ptxas_and_sim_encoded() {
    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_unbounded(1, None));
    dims.insert("cols".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "bf16_to_mxfp8_quantize".to_string(),
        dims,
        params: vec![
            buf_param("x", SpecDType::Bf16, &["rows", "cols"], BufferAccess::In),
            buf_param(
                "out_codes",
                SpecDType::E4m3,
                &["rows", "cols"],
                BufferAccess::Out,
            ),
            buf_param(
                "out_scales",
                SpecDType::Ue8m0,
                &["rows", "cols / 32"],
                BufferAccess::Out,
            ),
            scalar_dim("n_rows", "rows"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Quantize {
            out_codes: "out_codes".to_string(),
            out_scales: "out_scales".to_string(),
            out_tensor_scale: None,
            input: "x".to_string(),
            format: BlockQuantFormat::Mxfp8Ue8m0B32,
        }],
    };
    let launch = default_launch("bf16_to_mxfp8_quant", ["rows", "1", "1"], [32, 1, 1], 0);
    // 448.0f32 = 0x43e00000.
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry bf16_to_mxfp8_quant(
    .param .u64 x,
    .param .u64 out_codes,
    .param .u64 out_scales,
    .param .u32 n_rows
) {
    .reg .pred %p<3>;
    .reg .b16 %rs<6>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out_codes];
    ld.param.u64 %rd2, [out_scales];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r1, 64;
    mad.wide.u32 %rd4, %r2, 2, %rd3;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.b16 %rs0, [%rd5];
    cvt.f32.bf16 %f0, %rs0;
    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;
    max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;
    max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;
    max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
    max.f32 %f1, %f1, %f2;
    div.rn.f32 %f3, %f1, 0f43e00000;
    cvt.rp.satfinite.ue8m0x2.f32 %rs1, 0f00000000, %f3;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L_SKIP_SCALE;
    cvt.u64.u32 %rd6, %r1;
    add.u64 %rd7, %rd2, %rd6;
    st.global.u8 [%rd7], %rs1;
L_SKIP_SCALE:
    cvt.rn.bf16x2.ue8m0x2 %r3, %rs1;
    mov.b32 {%rs2, %rs3}, %r3;
    cvt.f32.bf16 %f4, %rs2;
    div.rn.f32 %f5, %f0, %f4;
    cvt.rn.satfinite.e4m3x2.f32 %rs4, 0f00000000, %f5;
    mul.wide.u32 %rd8, %r1, 32;
    cvt.u64.u32 %rd9, %r2;
    add.u64 %rd10, %rd8, %rd9;
    add.u64 %rd11, %rd1, %rd10;
    st.global.u8 [%rd11], %rs4;
L_DONE:
    ret;
}
"#;
    verify_ptxas_zero_spills("bf16_to_mxfp8_quant", ptx);
    assert_dual_pass("bf16_to_mxfp8_quant", ptx, &spec, &launch);

    let rows = 3usize;
    let x_raw: Vec<f32> = (0..rows * 32)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.27 - 1.1).sin() * 12.0)))
        .collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), bf16_bytes(&x_raw));
    raw_buffers.insert("out_codes".to_string(), vec![0u8; rows * 32]);
    raw_buffers.insert("out_scales".to_string(), vec![0u8; rows]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), rows);
    concrete_dims.insert("cols".to_string(), 32);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_rows".to_string(), rows as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec_encoded(&spec, &concrete).expect("eval_op_spec_encoded mxfp8");
    let module = parse_ptx(ptx).expect("parse mxfp8");
    let sim_cfg = default_sim_cfg(
        [rows as u32, 1, 1],
        [32, 1, 1],
        0,
        raw_buffers,
        scalars_u64,
        4096,
    );
    let sim_out = simulate_grid(&module, "bf16_to_mxfp8_quant", &sim_cfg).expect("sim mxfp8");
    assert_eq!(
        sim_out.buffers["out_scales"], expected["out_scales"],
        "MXFP8 ue8m0 scale bytes must match bit-for-bit"
    );
    assert_eq!(
        sim_out.buffers["out_codes"], expected["out_codes"],
        "MXFP8 e4m3 code bytes must match bit-for-bit"
    );
}

#[test]
fn paged_gqa_3d_decode_attention_softcap_and_lse_dual_ptxas_and_sim() {
    let mut dims = BTreeMap::new();
    dims.insert("batch".to_string(), dim_unbounded(1, None));
    dims.insert("n_heads".to_string(), dim_eq(4));
    dims.insert("n_kv_heads".to_string(), dim_eq(2));
    dims.insert("n_pages".to_string(), dim_unbounded(1, None));
    dims.insert("page_size".to_string(), dim_eq(8));
    dims.insert("max_pages".to_string(), dim_eq(4));
    dims.insert("head_dim".to_string(), dim_eq(32));
    let scale = 1.0 / (32.0_f64).sqrt();
    let softcap = 30.0_f64;
    let spec = OpSpec {
        op_name: "paged_gqa_decode_attn".to_string(),
        dims,
        params: vec![
            buf_param(
                "q",
                SpecDType::F32,
                &["batch", "n_heads", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "k_cache",
                SpecDType::F32,
                &["n_pages", "page_size", "n_kv_heads", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "v_cache",
                SpecDType::F32,
                &["n_pages", "page_size", "n_kv_heads", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "page_table",
                SpecDType::U32,
                &["batch", "max_pages"],
                BufferAccess::In,
            ),
            buf_param("kv_lens", SpecDType::U32, &["batch"], BufferAccess::In),
            buf_param(
                "out",
                SpecDType::F32,
                &["batch", "n_heads", "head_dim"],
                BufferAccess::Out,
            ),
            buf_param(
                "lse",
                SpecDType::F32,
                &["batch", "n_heads"],
                BufferAccess::Out,
            ),
            scalar_dim("n_batch", "batch"),
            scalar_dim("n_pages_s", "n_pages"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Attention {
            out: "out".to_string(),
            q: "q".to_string(),
            k: "k_cache".to_string(),
            v: "v_cache".to_string(),
            scale,
            causal: false,
            swa_window: None,
            varlen_cu_seqlens: None,
            out_lse: Some("lse".to_string()),
            page_table: Some("page_table".to_string()),
            kv_lens: Some("kv_lens".to_string()),
            score_softcap: Some(softcap),
            score_bias: None,
            sinks: None,
        }],
    };
    let launch = default_launch("paged_gqa_decode", ["n_heads", "batch", "1"], [32, 1, 1], 0);
    // scale / softcap = (1/sqrt(32)) / 30 = 0.0058925566 (0x3bc11659)
    // softcap = 30.0 (0x41f00000)
    // log2(e) = 1.44269504 (0x3fb8aa3b), ln(2) = 0.69314718 (0x3f317218)
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry paged_gqa_decode(
    .param .u64 q,
    .param .u64 k_cache,
    .param .u64 v_cache,
    .param .u64 page_table,
    .param .u64 kv_lens,
    .param .u64 out,
    .param .u64 lse,
    .param .u32 n_batch,
    .param .u32 n_pages_s
) {
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<18>;
    ld.param.u64 %rd0, [q];
    ld.param.u64 %rd1, [k_cache];
    ld.param.u64 %rd2, [v_cache];
    ld.param.u64 %rd3, [page_table];
    ld.param.u64 %rd4, [kv_lens];
    ld.param.u64 %rd5, [out];
    ld.param.u64 %rd6, [lse];
    ld.param.u32 %r0, [n_batch];
    ld.param.u32 %r1, [n_pages_s];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r4, %tid.x;
    // Load kv_len clamped into [1, 32] so the KV loop executes at least 1 step (`l >= 1.0`).
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.u32 %r5, [%rd8];
    max.u32 %r5, %r5, 1;
    min.u32 %r5, %r5, 32;
    sub.u32 %r13, %r1, 1;
    // Load q[b, h, tid]: elem = (b*4 + h)*32 + tid (64-bit byte arithmetic for unbounded `batch`)
    mul.wide.u32 %rd9, %r3, 512;
    mad.wide.u32 %rd9, %r2, 128, %rd9;
    mad.wide.u32 %rd10, %r4, 4, %rd9;
    add.u64 %rd11, %rd0, %rd10;
    ld.global.f32 %f0, [%rd11];
    // kv_head = h / 2
    div.u32 %r7, %r2, 2;
    // Online softmax state: m = -1e30, l = 0, o = 0.
    mov.f32 %f1, 0ff1c9f2c9;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r8, 0;
L_KV_LOOP:
    setp.ge.u32 %p1, %r8, %r5;
    @%p1 bra L_KV_END;
    div.u32 %r9, %r8, 8;
    and.b32 %r10, %r8, 7;
    // page = page_table[b, r9] (64-bit byte arithmetic for unbounded `batch`)
    mul.wide.u32 %rd12, %r3, 16;
    mad.wide.u32 %rd12, %r9, 4, %rd12;
    add.u64 %rd13, %rd3, %rd12;
    ld.global.u32 %r12, [%rd13];
    min.u32 %r12, %r12, %r13;
    // k/v offset = (((page * 8 + off) * 2 + kv_head) * 32 + tid) * 4
    mul.wide.u32 %rd14, %r12, 2048;
    mad.wide.u32 %rd15, %r10, 256, %rd14;
    mad.wide.u32 %rd16, %r7, 128, %rd15;
    mad.wide.u32 %rd17, %r4, 4, %rd16;
    add.u64 %rd18, %rd1, %rd17;
    add.u64 %rd19, %rd2, %rd17;
    ld.global.f32 %f4, [%rd18];
    ld.global.f32 %f5, [%rd19];
    mul.f32 %f6, %f0, %f4;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 8, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 4, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 2, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 1, 31, 0xffffffff;
    add.f32 %f6, %f6, %f7;
    // Softcap: 30.0 * tanh(dot * (scale / 30.0))
    mul.f32 %f8, %f6, 0f3bc11659;
    tanh.approx.f32 %f9, %f8;
    mul.f32 %f10, %f9, 0f41f00000;
    // Online softmax update
    max.f32 %f11, %f1, %f10;
    sub.f32 %f12, %f1, %f11;
    mul.f32 %f12, %f12, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f13, %f12;
    sub.f32 %f14, %f10, %f11;
    mul.f32 %f14, %f14, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f15, %f14;
    fma.rn.f32 %f2, %f2, %f13, %f15;
    mul.f32 %f3, %f3, %f13;
    fma.rn.f32 %f3, %f15, %f5, %f3;
    mov.f32 %f1, %f11;
L_KV_NEXT:
    add.u32 %r8, %r8, 1;
    bra L_KV_LOOP;
L_KV_END:
    div.rn.f32 %f16, %f3, %f2;
    add.u64 %rd20, %rd5, %rd10;
    st.global.f32 [%rd20], %f16;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_DONE;
    lg2.approx.ftz.f32 %f17, %f2;
    fma.rn.f32 %f17, %f17, 0f3f317218, %f1;
    mul.wide.u32 %rd21, %r3, 16;
    mad.wide.u32 %rd21, %r2, 4, %rd21;
    add.u64 %rd21, %rd6, %rd21;
    st.global.f32 [%rd21], %f17;
L_DONE:
    ret;
}
"#;
    verify_ptxas_zero_spills("paged_gqa_decode", ptx);
    assert_dual_pass("paged_gqa_decode", ptx, &spec, &launch);

    let batch = 2usize;
    let n_pages = 5usize;
    let q_vals: Vec<f32> = (0..batch * 4 * 32)
        .map(|i| ((i as f32) * 0.13).sin() * 0.6)
        .collect();
    let k_vals: Vec<f32> = (0..n_pages * 2 * 8 * 32)
        .map(|i| ((i as f32) * 0.09).cos() * 0.6)
        .collect();
    let v_vals: Vec<f32> = (0..n_pages * 2 * 8 * 32)
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let page_table: Vec<u32> = vec![2, 0, 4, 1, 3, 1, 2, 0];
    let kv_lens: Vec<u32> = vec![11, 19];
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("q".to_string(), f32_bytes(&q_vals));
    raw_buffers.insert("k_cache".to_string(), f32_bytes(&k_vals));
    raw_buffers.insert("v_cache".to_string(), f32_bytes(&v_vals));
    raw_buffers.insert("page_table".to_string(), u32_bytes(&page_table));
    raw_buffers.insert("kv_lens".to_string(), u32_bytes(&kv_lens));
    raw_buffers.insert("out".to_string(), vec![0u8; batch * 4 * 32 * 4]);
    raw_buffers.insert("lse".to_string(), vec![0u8; batch * 4 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("batch".to_string(), batch);
    concrete_dims.insert("n_heads".to_string(), 4);
    concrete_dims.insert("n_kv_heads".to_string(), 2);
    concrete_dims.insert("n_pages".to_string(), n_pages);
    concrete_dims.insert("page_size".to_string(), 8);
    concrete_dims.insert("max_pages".to_string(), 4);
    concrete_dims.insert("head_dim".to_string(), 32);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_batch".to_string(), batch as u64);
    scalars_u64.insert("n_pages_s".to_string(), n_pages as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec paged gqa");
    let module = parse_ptx(ptx).expect("parse paged gqa");
    let sim_cfg = default_sim_cfg(
        [4, batch as u32, 1],
        [32, 1, 1],
        0,
        raw_buffers,
        scalars_u64,
        8192,
    );
    let sim_out = simulate_grid(&module, "paged_gqa_decode", &sim_cfg).expect("sim paged gqa");
    assert_f64_close(
        "paged_gqa_out",
        &decode_f32_bytes(&sim_out.buffers["out"]),
        &expected["out"],
        1e-3,
    );
    assert_f64_close(
        "paged_gqa_lse",
        &decode_f32_bytes(&sim_out.buffers["lse"]),
        &expected["lse"],
        1e-3,
    );
}

fn build_multiwarp_3stage_64x64x16_gemm_ptx() -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    s.push_str(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry gemm_4warp_3stage_64x64x16_bf16(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 m_dim,
    .param .u32 n_dim,
    .param .u32 k_dim
) {
    .reg .pred %p<16>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<36>;
    // 3 stages x 64 rows x 48B padded row stride (32B payload + 16B pad, 48 % 32 == 16 bank-conflict-free).
    .shared .align 16 .b8 smem_a[9216];
    .shared .align 16 .b8 smem_b[9216];

    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [c];
    ld.param.u32 %r0, [m_dim];
    ld.param.u32 %r1, [n_dim];
    ld.param.u32 %r2, [k_dim];
    cvt.u64.u32 %rd3, %r0;
    cvt.u64.u32 %rd4, %r1;
    cvt.u64.u32 %rd5, %r2;

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;

    // Cooperative 128-thread tile loader: cp_row = tid >> 1 (0..64), cp_col = (tid & 1) * 8 (0 or 8).
    shr.u32 %r6, %r3, 1;
    and.b32 %r7, %r3, 1;
    shl.b32 %r8, %r7, 3;
    mul.lo.u32 %r9, %r6, 48;
    mad.lo.u32 %r9, %r8, 2, %r9;
    mov.u32 %r10, smem_a;
    mov.u32 %r11, smem_b;
    add.u32 %r12, %r10, %r9;
    add.u32 %r13, %r11, %r9;

    // 64-bit global row coordinates (overflow-free for unbounded M, N, K).
    mul.wide.u32 %rd6, %r5, 64;
    cvt.u64.u32 %rd7, %r6;
    add.u64 %rd8, %rd6, %rd7;
    setp.lt.u64 %p0, %rd8, %rd3;
    selp.u32 %r14, 16, 0, %p0;

    mul.wide.u32 %rd9, %r4, 64;
    add.u64 %rd10, %rd9, %rd7;
    setp.lt.u64 %p1, %rd10, %rd4;
    selp.u32 %r15, 16, 0, %p1;

    // Global base pointers for A[g_row_a, cp_col] and B[g_row_b, cp_col].
    mul.lo.u64 %rd11, %rd8, %rd5;
    mul.lo.u64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd0, %rd11;
    mad.wide.u32 %rd12, %r8, 2, %rd12;

    mul.lo.u64 %rd13, %rd10, %rd5;
    mul.lo.u64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13;
    mad.wide.u32 %rd14, %r8, 2, %rd14;

    // Prologue Stage 0 (k = 0 -> smem offset 0).
    cp.async.ca.shared.global [%r12], [%rd12], 16, %r14;
    cp.async.ca.shared.global [%r13], [%rd14], 16, %r15;
    cp.async.commit_group;

    // Prologue Stage 1 (k = 16 -> smem offset 3072, global + 32B).
    add.u32 %r16, %r12, 3072;
    add.u32 %r17, %r13, 3072;
    add.u64 %rd15, %rd12, 32;
    add.u64 %rd16, %rd14, 32;
    cp.async.ca.shared.global [%r16], [%rd15], 16, %r14;
    cp.async.ca.shared.global [%r17], [%rd16], 16, %r15;
    cp.async.commit_group;

    // Warp-level ldmatrix base offsets: warp = tid >> 5, lane = tid & 31.
    shr.u32 %r18, %r3, 5;
    and.b32 %r19, %r3, 31;
    and.b32 %r20, %r19, 15;
    shr.u32 %r21, %r19, 4;
    mul.lo.u32 %r22, %r20, 48;
    mad.lo.u32 %r22, %r21, 16, %r22;
    // A read base: smem_a + warp * 768 + lane_off.
    mad.lo.u32 %r23, %r18, 768, %r22;
    add.u32 %r23, %r10, %r23;
    // B read base (ni_pair = 0): smem_b + lane_off.
    add.u32 %r24, %r11, %r22;

    // Zero 32 FP32 accumulators (8 m16n8k16 tiles per warp = 16x64 output per warp).
"#,
    );
    for i in 0..32 {
        let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
    }
    s.push_str(
        r#"
    // 3-stage ring counters: rd = 0, wr = 2, k = 0.
    mov.u32 %r25, 0;
    mov.u32 %r26, 2;
    mov.u32 %r27, 0;
L_K_LOOP:
    cp.async.wait_group 1;
    bar.sync 0;

    mul.lo.u32 %r28, %r25, 3072;
    add.u32 %r29, %r23, %r28;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r30, %r31, %r32, %r33}, [%r29];
"#,
    );
    for np in 0..4 {
        let off = np * 768;
        let d0 = np * 8;
        let d1 = d0 + 4;
        let _ = writeln!(
            s,
            "    add.u32 %r34, %r24, %r28;\n    add.u32 %r34, %r34, {off};\n    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r35, %r36, %r37, %r38}}, [%r34];"
        );
        let _ = writeln!(
            s,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r30, %r31, %r32, %r33}}, {{%r35, %r37}}, {{%f{}, %f{}, %f{}, %f{}}};",
            d0,
            d0 + 1,
            d0 + 2,
            d0 + 3,
            d0,
            d0 + 1,
            d0 + 2,
            d0 + 3
        );
        let _ = writeln!(
            s,
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r30, %r31, %r32, %r33}}, {{%r36, %r38}}, {{%f{}, %f{}, %f{}, %f{}}};",
            d1,
            d1 + 1,
            d1 + 2,
            d1 + 3,
            d1,
            d1 + 1,
            d1 + 2,
            d1 + 3
        );
    }
    s.push_str(
        r#"
    bar.sync 0;

    // Prefetch stage `wr` for `k_pf = k + 32` (zero-fill when `k_pf >= K` to keep `cp_fifo` depth constant).
    mul.lo.u32 %r39, %r26, 3072;
    add.u32 %r40, %r12, %r39;
    add.u32 %r41, %r13, %r39;
    add.u32 %r42, %r27, 32;
    setp.lt.u32 %p2, %r42, %r2;
    @!%p2 bra L_ZERO_PF;
    mad.wide.u32 %rd17, %r42, 2, %rd12;
    mad.wide.u32 %rd18, %r42, 2, %rd14;
    cp.async.ca.shared.global [%r40], [%rd17], 16, %r14;
    cp.async.ca.shared.global [%r41], [%rd18], 16, %r15;
    bra L_PF_DONE;
L_ZERO_PF:
    cp.async.ca.shared.global [%r40], [%rd12], 16, 0;
    cp.async.ca.shared.global [%r41], [%rd14], 16, 0;
L_PF_DONE:
    cp.async.commit_group;

    // Advance 3-stage ring counters mod 3 and K induction variable += 16.
    add.u32 %r43, %r25, 1;
    setp.ge.u32 %p3, %r43, 3;
    selp.u32 %r25, 0, %r43, %p3;
    add.u32 %r44, %r26, 1;
    setp.ge.u32 %p4, %r44, 3;
    selp.u32 %r26, 0, %r44, %p4;
    add.u32 %r27, %r27, 16;
    setp.lt.u32 %p5, %r27, %r2;
    @%p5 bra L_K_LOOP;

    cp.async.wait_group 0;
    bar.sync 0;

    // Predicated remainder epilogue stores for C[M, N].
    // gid = lane >> 2 (0..8), tid4 = lane & 3 (0..4).
    shr.u32 %r45, %r19, 2;
    and.b32 %r46, %r19, 3;
    mad.lo.u32 %r47, %r18, 16, %r45;
    cvt.u64.u32 %rd19, %r47;
    add.u64 %rd20, %rd6, %rd19;
    add.u64 %rd21, %rd20, 8;
    setp.lt.u64 %p6, %rd20, %rd3;
    setp.lt.u64 %p7, %rd21, %rd3;

    mul.lo.u64 %rd22, %rd20, %rd4;
    mul.lo.u64 %rd22, %rd22, 4;
    add.u64 %rd23, %rd2, %rd22;

    mul.lo.u64 %rd24, %rd21, %rd4;
    mul.lo.u64 %rd24, %rd24, 4;
    add.u64 %rd25, %rd2, %rd24;

    shl.b32 %r46, %r46, 1;
    cvt.u64.u32 %rd26, %r46;
    add.u64 %rd27, %rd9, %rd26;
"#,
    );
    for ni in 0..8 {
        let col_off = ni * 8;
        let f_base = ni * 4;
        let _ = writeln!(
            s,
            "    add.u64 %rd28, %rd27, {col_off};\n    add.u64 %rd29, %rd28, 1;\n    setp.lt.u64 %p8, %rd28, %rd4;\n    setp.lt.u64 %p9, %rd29, %rd4;"
        );
        // (r0, c0), (r0, c1), (r1, c0), (r1, c1)
        let _ = writeln!(
            s,
            "    mul.lo.u64 %rd30, %rd28, 4;\n    add.u64 %rd31, %rd23, %rd30;\n    add.u64 %rd32, %rd31, 4;\n    add.u64 %rd33, %rd25, %rd30;\n    add.u64 %rd34, %rd33, 4;"
        );
        let _ = writeln!(
            s,
            "    and.pred %p10, %p6, %p8;\n    @!%p10 bra L_S_{ni}_0;\n    st.global.f32 [%rd31], %f{};\nL_S_{ni}_0:",
            f_base
        );
        let _ = writeln!(
            s,
            "    and.pred %p11, %p6, %p9;\n    @!%p11 bra L_S_{ni}_1;\n    st.global.f32 [%rd32], %f{};\nL_S_{ni}_1:",
            f_base + 1
        );
        let _ = writeln!(
            s,
            "    and.pred %p12, %p7, %p8;\n    @!%p12 bra L_S_{ni}_2;\n    st.global.f32 [%rd33], %f{};\nL_S_{ni}_2:",
            f_base + 2
        );
        let _ = writeln!(
            s,
            "    and.pred %p13, %p7, %p9;\n    @!%p13 bra L_S_{ni}_3;\n    st.global.f32 [%rd34], %f{};\nL_S_{ni}_3:",
            f_base + 3
        );
    }
    s.push_str("    ret;\n}\n");
    s
}

#[test]
fn multiwarp_3stage_cpasync_64x64x16_bf16_gemm_unbounded_dynamic() {
    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_unbounded(1, None));
    dims.insert("N".to_string(), dim_unbounded(1, None));
    dims.insert("K".to_string(), dim_unbounded(48, Some(16)));
    let spec = OpSpec {
        op_name: "gemm_4warp_3stage_64x64x16_bf16".to_string(),
        dims,
        params: vec![
            buf_param("a", SpecDType::Bf16, &["M", "K"], BufferAccess::In),
            buf_param("b", SpecDType::Bf16, &["N", "K"], BufferAccess::In),
            buf_param("c", SpecDType::F32, &["M", "N"], BufferAccess::Out),
            scalar_dim("m_dim", "M"),
            scalar_dim("n_dim", "N"),
            scalar_dim("k_dim", "K"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Contract {
            out: "c".to_string(),
            lhs: "a".to_string(),
            rhs: "b".to_string(),
            transpose_rhs: true,
            lhs_index: None,
            rhs_index: None,
        }],
    };
    let launch = default_launch(
        "gemm_4warp_3stage_64x64x16_bf16",
        ["cdiv(N, 64)", "cdiv(M, 64)", "1"],
        [128, 1, 1],
        18_432,
    );
    let ptx = build_multiwarp_3stage_64x64x16_gemm_ptx();
    verify_ptxas_zero_spills("gemm_4warp_3stage_64x64x16_bf16", &ptx);
    assert_dual_pass("gemm_4warp_3stage_64x64x16_bf16", &ptx, &spec, &launch);

    // Execute on unaligned remainder dimensions `(M = 37, N = 53, K = 48)` (exercises 4-op zero-fill + predicated stores).
    let (m, n, k) = (37usize, 53usize, 48usize);
    let a_vals: Vec<f32> = (0..m * k)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.07 - 0.9).sin() * 0.5)))
        .collect();
    let b_vals: Vec<f32> = (0..n * k)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.11 + 0.3).cos() * 0.5)))
        .collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("a".to_string(), bf16_bytes(&a_vals));
    raw_buffers.insert("b".to_string(), bf16_bytes(&b_vals));
    raw_buffers.insert("c".to_string(), vec![0u8; m * n * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("M".to_string(), m);
    concrete_dims.insert("N".to_string(), n);
    concrete_dims.insert("K".to_string(), k);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("m_dim".to_string(), m as u64);
    scalars_u64.insert("n_dim".to_string(), n as u64);
    scalars_u64.insert("k_dim".to_string(), k as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec 4warp gemm");
    let module = parse_ptx(&ptx).expect("parse 4warp gemm");
    let sim_cfg = default_sim_cfg(
        [n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1],
        [128, 1, 1],
        18_432,
        raw_buffers,
        scalars_u64,
        16_384,
    );
    let sim_out = simulate_grid(&module, "gemm_4warp_3stage_64x64x16_bf16", &sim_cfg)
        .expect("sim 4warp gemm");
    assert_f64_close(
        "gemm_4warp_3stage_64x64x16_bf16",
        &decode_f32_bytes(&sim_out.buffers["c"]),
        &expected["c"],
        2e-3,
    );
}

fn build_multiwarp_mma_fa2_ptx() -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    // 2 warps (64 threads), Br = 32 (16 rows/warp), Bc = 16, D = 32, causal = true, out_lse = Some("lse").
    // 80B padded shared-memory row stride: 32 bf16 = 64B payload + 16B pad (80 % 32 == 16, bank-conflict-free).
    // scale = 1/sqrt(32) = 0.176776695 (0f3e3504f3)
    // LOG2_E = 1.44269504 (0f3fb8aa3b), LN_2 = 0.69314718 (0f3f317218)
    // NEG_SENTINEL = -2e30 (0ff1c9f2c9), NEG_INF = -Inf (0fff800000)
    s.push_str(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry fa2_2warp_mma_32x16x32_bf16(
    .param .u64 q,
    .param .u64 k,
    .param .u64 v,
    .param .u64 out,
    .param .u64 lse,
    .param .u32 n_q,
    .param .u32 n_kv
) {
    .reg .pred %p<12>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<56>;
    .shared .align 16 .b8 smem_q[2560];
    .shared .align 16 .b8 smem_k[1280];
    .shared .align 16 .b8 smem_v[1280];

    ld.param.u64 %rd0, [q];
    ld.param.u64 %rd1, [k];
    ld.param.u64 %rd2, [v];
    ld.param.u64 %rd3, [out];
    ld.param.u64 %rd4, [lse];
    ld.param.u32 %r0, [n_q];
    ld.param.u32 %r1, [n_kv];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    shr.u32 %r4, %r2, 5;
    and.b32 %r5, %r2, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;
    shl.b32 %r8, %r7, 1;
    and.b32 %r9, %r5, 15;
    shr.u32 %r10, %r5, 4;

    // Cooperative 64-thread Q staging into smem_q[32, 80B] (two 16B v4.u32 passes per thread).
    shr.u32 %r11, %r2, 1;
    and.b32 %r12, %r2, 1;
    shl.b32 %r13, %r12, 4;
    mul.lo.u32 %r14, %r11, 80;
    add.u32 %r14, %r14, %r13;
    mov.u32 %r15, smem_q;
    add.u32 %r16, %r15, %r14;
    add.u32 %r17, %r16, 32;

    mul.wide.u32 %rd5, %r3, 32;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd5, %rd6;
    mul.lo.u64 %rd8, %rd7, 64;
    mul.wide.u32 %rd9, %r12, 16;
    add.u64 %rd10, %rd8, %rd9;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd11, 32;
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd11];
    st.shared.v4.u32 [%r16], {%r18, %r19, %r20, %r21};
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd12];
    st.shared.v4.u32 [%r17], {%r18, %r19, %r20, %r21};
    bar.sync 0;

    // Preload warp Q fragments (`d=0..16` -> %r22..%r25, `d=16..32` -> %r26..%r29).
    mul.lo.u32 %r30, %r9, 80;
    mad.lo.u32 %r31, %r10, 16, %r30;
    mad.lo.u32 %r32, %r4, 1280, %r31;
    add.u32 %r32, %r15, %r32;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r22, %r23, %r24, %r25}, [%r32];
    add.u32 %r32, %r32, 32;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r26, %r27, %r28, %r29}, [%r32];

    // Precompute K/V cooperative staging addresses (`kv_row = tid >> 2`, `kv_col_b = (tid & 3) * 16`).
    shr.u32 %r33, %r2, 2;
    and.b32 %r34, %r2, 3;
    shl.b32 %r14, %r34, 4;
    mul.lo.u32 %r35, %r33, 80;
    add.u32 %r35, %r35, %r14;
    mov.u32 %r36, smem_k;
    mov.u32 %r37, smem_v;
    add.u32 %r38, %r36, %r35;
    add.u32 %r39, %r37, %r35;
    // ldmatrix read bases for smem_k (`x4`) and smem_v (`x2.trans`, using `lane & 15`).
    add.u32 %r40, %r36, %r31;
    add.u32 %r41, %r37, %r30;

    // 64-bit Q row indices for causal masking and post-loop stores:
    // r0 = cta*32 + warp*16 + gid, r1 = r0 + 8.
    mad.lo.u32 %r42, %r4, 16, %r6;
    cvt.u64.u32 %rd13, %r42;
    add.u64 %rd14, %rd5, %rd13;
    add.u64 %rd15, %rd14, 8;
    mul.wide.u32 %rd16, %r33, 64;
    mul.wide.u32 %rd17, %r34, 16;
    add.u64 %rd17, %rd16, %rd17;
    cvt.u64.u32 %rd18, %r8;

    // Initialize online-softmax state:
    // Row r0: m_old = %f0, l = %f1; Row r1: m_old = %f2, l = %f3.
    // O accumulators: 4 D-tiles x 4 regs = %f4..%f19 (`o_{d}_{0,1}` -> r0, `o_{d}_{2,3}` -> r1).
    mov.f32 %f0, 0ff1c9f2c9;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0ff1c9f2c9;
    mov.f32 %f3, 0f00000000;
"#,
    );
    for i in 4..20 {
        let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
    }
    s.push_str(
        r#"
    mov.u32 %r43, 0;
L_KV_LOOP:
    setp.ge.u32 %p0, %r43, %r1;
    @%p0 bra L_KV_END;

    // Stage K[kv_base..+16, 0..32] and V[kv_base..+16, 0..32] into shared memory (64-bit offsets).
    cvt.u64.u32 %rd19, %r43;
    mul.wide.u32 %rd20, %r43, 64;
    add.u64 %rd21, %rd20, %rd17;
    add.u64 %rd22, %rd1, %rd21;
    add.u64 %rd23, %rd2, %rd21;
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd22];
    st.shared.v4.u32 [%r38], {%r18, %r19, %r20, %r21};
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd23];
    st.shared.v4.u32 [%r39], {%r18, %r19, %r20, %r21};
    bar.sync 0;

    // QK^T via ldmatrix.x4 + 4x mma.m16n8k16 -> scores %f20..%f27.
    // %f20=(r0,2t), %f21=(r0,2t+1), %f22=(r1,2t), %f23=(r1,2t+1)
    // %f24=(r0,8+2t), %f25=(r0,8+2t+1), %f26=(r1,8+2t), %f27=(r1,8+2t+1)
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.f32 %f25, 0f00000000;
    mov.f32 %f26, 0f00000000;
    mov.f32 %f27, 0f00000000;

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r18, %r19, %r20, %r21}, [%r40];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f20, %f21, %f22, %f23}, {%r22, %r23, %r24, %r25}, {%r18, %r20}, {%f20, %f21, %f22, %f23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f24, %f25, %f26, %f27}, {%r22, %r23, %r24, %r25}, {%r19, %r21}, {%f24, %f25, %f26, %f27};

    add.u32 %r14, %r40, 32;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r18, %r19, %r20, %r21}, [%r14];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f20, %f21, %f22, %f23}, {%r26, %r27, %r28, %r29}, {%r18, %r20}, {%f20, %f21, %f22, %f23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f24, %f25, %f26, %f27}, {%r26, %r27, %r28, %r29}, {%r19, %r21}, {%f24, %f25, %f26, %f27};

    // Scale scores by 1/sqrt(32).
    mul.f32 %f20, %f20, 0f3e3504f3;
    mul.f32 %f21, %f21, 0f3e3504f3;
    mul.f32 %f22, %f22, 0f3e3504f3;
    mul.f32 %f23, %f23, 0f3e3504f3;
    mul.f32 %f24, %f24, 0f3e3504f3;
    mul.f32 %f25, %f25, 0f3e3504f3;
    mul.f32 %f26, %f26, 0f3e3504f3;
    mul.f32 %f27, %f27, 0f3e3504f3;

    // Causal -Inf mask (`k_col > q_row`).
    add.u64 %rd24, %rd19, %rd18;
    add.u64 %rd25, %rd24, 1;
    add.u64 %rd26, %rd24, 8;
    add.u64 %rd27, %rd24, 9;
    setp.gt.u64 %p1, %rd24, %rd14;
    selp.f32 %f20, 0fff800000, %f20, %p1;
    setp.gt.u64 %p2, %rd25, %rd14;
    selp.f32 %f21, 0fff800000, %f21, %p2;
    setp.gt.u64 %p3, %rd26, %rd14;
    selp.f32 %f24, 0fff800000, %f24, %p3;
    setp.gt.u64 %p4, %rd27, %rd14;
    selp.f32 %f25, 0fff800000, %f25, %p4;
    setp.gt.u64 %p5, %rd24, %rd15;
    selp.f32 %f22, 0fff800000, %f22, %p5;
    setp.gt.u64 %p6, %rd25, %rd15;
    selp.f32 %f23, 0fff800000, %f23, %p6;
    setp.gt.u64 %p7, %rd26, %rd15;
    selp.f32 %f26, 0fff800000, %f26, %p7;
    setp.gt.u64 %p8, %rd27, %rd15;
    selp.f32 %f27, 0fff800000, %f27, %p8;

    // --- Row r0 online softmax update (`m_old=%f0, l=%f1, m_new=%f30`) ---
    max.f32 %f28, %f20, %f21;
    max.f32 %f29, %f24, %f25;
    max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 2, 31, 0xffffffff;
    max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 1, 31, 0xffffffff;
    max.f32 %f28, %f28, %f29;
    max.f32 %f30, %f0, %f28;
    sub.f32 %f31, %f0, %f30;
    mul.f32 %f31, %f31, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f32, %f31;
    sub.f32 %f33, %f20, %f30;
    mul.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f34, %f33;
    sub.f32 %f33, %f21, %f30;
    mul.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f35, %f33;
    sub.f32 %f33, %f24, %f30;
    mul.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f36, %f33;
    sub.f32 %f33, %f25, %f30;
    mul.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f37, %f33;
    add.f32 %f38, %f34, %f35;
    add.f32 %f39, %f36, %f37;
    add.f32 %f38, %f38, %f39;
    shfl.sync.bfly.b32 %f39, %f38, 2, 31, 0xffffffff;
    add.f32 %f38, %f38, %f39;
    shfl.sync.bfly.b32 %f39, %f38, 1, 31, 0xffffffff;
    add.f32 %f38, %f38, %f39;
    fma.rn.f32 %f1, %f1, %f32, %f38;
"#,
    );
    // Rescale row r0 O accumulators (%f4,%f5, %f8,%f9, %f12,%f13, %f16,%f17) by alpha_0 (%f32).
    for d in 0..4 {
        let base = 4 + d * 4;
        let _ = writeln!(s, "    mul.f32 %f{base}, %f{base}, %f32;");
        let _ = writeln!(s, "    mul.f32 %f{}, %f{}, %f32;", base + 1, base + 1);
    }
    s.push_str(
        r#"
    // --- Row r1 online softmax update (`m_old=%f2, l=%f3, m_new=%f42`) ---
    max.f32 %f40, %f22, %f23;
    max.f32 %f41, %f26, %f27;
    max.f32 %f40, %f40, %f41;
    shfl.sync.bfly.b32 %f41, %f40, 2, 31, 0xffffffff;
    max.f32 %f40, %f40, %f41;
    shfl.sync.bfly.b32 %f41, %f40, 1, 31, 0xffffffff;
    max.f32 %f40, %f40, %f41;
    max.f32 %f42, %f2, %f40;
    sub.f32 %f43, %f2, %f42;
    mul.f32 %f43, %f43, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f44, %f43;
    sub.f32 %f45, %f22, %f42;
    mul.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f46, %f45;
    sub.f32 %f45, %f23, %f42;
    mul.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f47, %f45;
    sub.f32 %f45, %f26, %f42;
    mul.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f48, %f45;
    sub.f32 %f45, %f27, %f42;
    mul.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f49, %f45;
    add.f32 %f50, %f46, %f47;
    add.f32 %f51, %f48, %f49;
    add.f32 %f50, %f50, %f51;
    shfl.sync.bfly.b32 %f51, %f50, 2, 31, 0xffffffff;
    add.f32 %f50, %f50, %f51;
    shfl.sync.bfly.b32 %f51, %f50, 1, 31, 0xffffffff;
    add.f32 %f50, %f50, %f51;
    fma.rn.f32 %f3, %f3, %f44, %f50;
"#,
    );
    // Rescale row r1 O accumulators (%f6,%f7, %f10,%f11, %f14,%f15, %f18,%f19) by alpha_1 (%f44).
    for d in 0..4 {
        let base = 4 + d * 4;
        let _ = writeln!(s, "    mul.f32 %f{}, %f{}, %f44;", base + 2, base + 2);
        let _ = writeln!(s, "    mul.f32 %f{}, %f{}, %f44;", base + 3, base + 3);
    }
    s.push_str(
        r#"
    // Pack P weights into bf16x2 MMA A-fragment (`op[1] = hi, op[2] = lo`).
    cvt.rn.bf16x2.f32 %r18, %f35, %f34;
    cvt.rn.bf16x2.f32 %r19, %f47, %f46;
    cvt.rn.bf16x2.f32 %r20, %f37, %f36;
    cvt.rn.bf16x2.f32 %r21, %f49, %f48;
"#,
    );
    // PV MMA across 4 D-slices (8 columns each) using `ldmatrix.x2.trans`.
    for d in 0..4 {
        let off = d * 16;
        let base = 4 + d * 4;
        let _ = writeln!(
            s,
            "    add.u32 %r14, %r41, {off};\n    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%r30, %r31}}, [%r14];\n    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r18, %r19, %r20, %r21}}, {{%r30, %r31}}, {{%f{}, %f{}, %f{}, %f{}}};",
            base,
            base + 1,
            base + 2,
            base + 3,
            base,
            base + 1,
            base + 2,
            base + 3
        );
    }
    s.push_str(
        r#"
    mov.f32 %f0, %f30;
    mov.f32 %f2, %f42;
    bar.sync 0;
    add.u32 %r43, %r43, 16;
    bra L_KV_LOOP;

L_KV_END:
    // Normalize O / l and store out[seq_q, 32] (64-bit byte addressing).
    mul.lo.u64 %rd28, %rd14, 128;
    add.u64 %rd28, %rd3, %rd28;
    mul.lo.u64 %rd29, %rd15, 128;
    add.u64 %rd29, %rd3, %rd29;
    mul.lo.u64 %rd30, %rd18, 4;
    add.u64 %rd28, %rd28, %rd30;
    add.u64 %rd29, %rd29, %rd30;
"#,
    );
    for d in 0..4 {
        let byte_off = d * 32;
        let base = 4 + d * 4;
        let _ = writeln!(
            s,
            "    div.rn.f32 %f52, %f{}, %f1;\n    add.u64 %rd31, %rd28, {};\n    st.global.f32 [%rd31], %f52;\n    div.rn.f32 %f53, %f{}, %f1;\n    add.u64 %rd31, %rd28, {};\n    st.global.f32 [%rd31], %f53;\n    div.rn.f32 %f52, %f{}, %f3;\n    add.u64 %rd31, %rd29, {};\n    st.global.f32 [%rd31], %f52;\n    div.rn.f32 %f53, %f{}, %f3;\n    add.u64 %rd31, %rd29, {};\n    st.global.f32 [%rd31], %f53;",
            base,
            byte_off,
            base + 1,
            byte_off + 4,
            base + 2,
            byte_off,
            base + 3,
            byte_off + 4
        );
    }
    s.push_str(
        r#"
    // Store row LSE (`m + ln(l) = m + log2(l) * ln(2)`) from tid4 == 0.
    setp.ne.u32 %p9, %r7, 0;
    @%p9 bra L_DONE;
    lg2.approx.ftz.f32 %f54, %f1;
    fma.rn.f32 %f54, %f54, 0f3f317218, %f0;
    mul.lo.u64 %rd32, %rd14, 4;
    add.u64 %rd32, %rd4, %rd32;
    st.global.f32 [%rd32], %f54;
    lg2.approx.ftz.f32 %f55, %f3;
    fma.rn.f32 %f55, %f55, 0f3f317218, %f2;
    mul.lo.u64 %rd33, %rd15, 4;
    add.u64 %rd33, %rd4, %rd33;
    st.global.f32 [%rd33], %f55;
L_DONE:
    ret;
}
"#,
    );
    s
}

#[test]
fn multiwarp_mma_tiled_flash_attention2_unbounded_dynamic() {
    let mut dims = BTreeMap::new();
    dims.insert("seq_q".to_string(), dim_unbounded(32, Some(32)));
    dims.insert("seq_kv".to_string(), dim_unbounded(16, Some(16)));
    dims.insert("head_dim".to_string(), dim_eq(32));
    let scale = 1.0 / (32.0_f64).sqrt();
    let spec = OpSpec {
        op_name: "fa2_2warp_mma_32x16x32_bf16".to_string(),
        dims,
        params: vec![
            buf_param(
                "q",
                SpecDType::Bf16,
                &["seq_q", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "k",
                SpecDType::Bf16,
                &["seq_kv", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "v",
                SpecDType::Bf16,
                &["seq_kv", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "out",
                SpecDType::F32,
                &["seq_q", "head_dim"],
                BufferAccess::Out,
            ),
            buf_param("lse", SpecDType::F32, &["seq_q"], BufferAccess::Out),
            scalar_dim("n_q", "seq_q"),
            scalar_dim("n_kv", "seq_kv"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Attention {
            out: "out".to_string(),
            q: "q".to_string(),
            k: "k".to_string(),
            v: "v".to_string(),
            scale,
            causal: true,
            swa_window: None,
            varlen_cu_seqlens: None,
            out_lse: Some("lse".to_string()),
            page_table: None,
            kv_lens: None,
            score_softcap: None,
            score_bias: None,
            sinks: None,
        }],
    };
    let launch = default_launch(
        "fa2_2warp_mma_32x16x32_bf16",
        ["cdiv(seq_q, 32)", "1", "1"],
        [64, 1, 1],
        5_120,
    );
    let ptx = build_multiwarp_mma_fa2_ptx();
    verify_ptxas_zero_spills("fa2_2warp_mma_32x16x32_bf16", &ptx);
    assert_dual_pass("fa2_2warp_mma_32x16x32_bf16", &ptx, &spec, &launch);

    let (seq_q, seq_kv, head_dim) = (64usize, 48usize, 32usize);
    let q_vals: Vec<f32> = (0..seq_q * head_dim)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.13 - 0.5).sin() * 0.6)))
        .collect();
    let k_vals: Vec<f32> = (0..seq_kv * head_dim)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.09 + 0.2).cos() * 0.6)))
        .collect();
    let v_vals: Vec<f32> = (0..seq_kv * head_dim)
        .map(|i| bf16_to_f32(f32_to_bf16_rn(((i as f32) * 0.17 - 0.1).sin() * 0.5)))
        .collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("q".to_string(), bf16_bytes(&q_vals));
    raw_buffers.insert("k".to_string(), bf16_bytes(&k_vals));
    raw_buffers.insert("v".to_string(), bf16_bytes(&v_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; seq_q * head_dim * 4]);
    raw_buffers.insert("lse".to_string(), vec![0u8; seq_q * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("seq_q".to_string(), seq_q);
    concrete_dims.insert("seq_kv".to_string(), seq_kv);
    concrete_dims.insert("head_dim".to_string(), head_dim);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_q".to_string(), seq_q as u64);
    scalars_u64.insert("n_kv".to_string(), seq_kv as u64);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: scalars_u64.clone(),
    };
    let expected = eval_op_spec(&spec, &concrete).expect("eval_op_spec mma fa2");
    let module = parse_ptx(&ptx).expect("parse mma fa2");
    let sim_cfg = default_sim_cfg(
        [(seq_q / 32) as u32, 1, 1],
        [64, 1, 1],
        5_120,
        raw_buffers,
        scalars_u64,
        16_384,
    );
    let sim_out =
        simulate_grid(&module, "fa2_2warp_mma_32x16x32_bf16", &sim_cfg).expect("sim mma fa2");
    assert_f64_close(
        "fa2_2warp_mma_out",
        &decode_f32_bytes(&sim_out.buffers["out"]),
        &expected["out"],
        1e-2,
    );
    assert_f64_close(
        "fa2_2warp_mma_lse",
        &decode_f32_bytes(&sim_out.buffers["lse"]),
        &expected["lse"],
        1e-2,
    );

    // Negative soundness regressions on multi-score `SoftmaxTag` & MMA online-softmax verifier:
    // 1. Dropping one tile score probability (`%f37`) from `%f38` must fail `UnguardedFloatDivision`.
    let dropped_score_ptx = ptx.replace("add.f32 %f39, %f36, %f37;", "mov.f32 %f39, %f36;");
    assert_ne!(dropped_score_ptx, ptx);
    let rep_drop = verify_ptx(
        &dropped_score_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_drop.verdict,
        Verdict::Fail,
        "dropped tile score must fail"
    );
    assert!(
        rep_drop
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "UnguardedFloatDivision"),
        "expected UnguardedFloatDivision on dropped tile score, got: {:#?}",
        rep_drop.failures
    );

    // 2. Omitting one butterfly `shfl` (`XOR 1`) on `%f38` must fail `UnguardedFloatDivision`.
    let skipped_shfl_ptx = ptx.replace(
        "    shfl.sync.bfly.b32 %f39, %f38, 1, 31, 0xffffffff;\n    add.f32 %f38, %f38, %f39;\n",
        "",
    );
    assert_ne!(skipped_shfl_ptx, ptx);
    let rep_shfl = verify_ptx(
        &skipped_shfl_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_shfl.verdict,
        Verdict::Fail,
        "omitted butterfly shfl must fail"
    );
    assert!(
        rep_shfl
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "UnguardedFloatDivision"),
        "expected UnguardedFloatDivision on omitted butterfly shfl, got: {:#?}",
        rep_shfl.failures
    );

    // 3. Omitting `* LOG2_E` on `alpha_0` (`%f31`) while keeping `* LOG2_E` on `p_i` must fail
    //    `AttentionScaleOrBaseMismatch` (base-2 vs base-e inconsistency!).
    let base_mismatch_ptx = ptx.replace("    mul.f32 %f31, %f31, 0f3fb8aa3b;\n", "");
    assert_ne!(base_mismatch_ptx, ptx);
    let rep_base = verify_ptx(
        &base_mismatch_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_base.verdict,
        Verdict::Fail,
        "mixed base-2/base-e rescale must fail"
    );
    assert!(
        rep_base
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "AttentionScaleOrBaseMismatch"),
        "expected AttentionScaleOrBaseMismatch on mixed base-2/base-e rescale, got: {:#?}",
        rep_base.failures
    );

    // 4. Forgetting to rescale ONE row-1 O accumulator (`%f19`) must be caught by multi-pair MMA verification!
    let missed_o19_ptx = ptx.replace("    mul.f32 %f19, %f19, %f44;\n", "");
    assert_ne!(missed_o19_ptx, ptx);
    let rep_o19 = verify_ptx(
        &missed_o19_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_eq!(
        rep_o19.verdict,
        Verdict::Fail,
        "unrescaled row-1 accumulator must fail"
    );
    assert!(
        rep_o19
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "OnlineSoftmaxRescaleViolation"),
        "expected OnlineSoftmaxRescaleViolation on unrescaled %f19, got: {:#?}",
        rep_o19.failures
    );
}

#[test]
fn tiled_mma_causal_attention_rejects_missing_intra_tile_selp_mask() {
    let mut dims = BTreeMap::new();
    dims.insert("seq_q".to_string(), dim_unbounded(32, Some(32)));
    dims.insert("seq_kv".to_string(), dim_unbounded(16, Some(16)));
    dims.insert("head_dim".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "fa_causal_mask_neg".to_string(),
        dims,
        params: vec![
            buf_param(
                "q",
                SpecDType::Bf16,
                &["seq_q", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "k",
                SpecDType::Bf16,
                &["seq_kv", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "v",
                SpecDType::Bf16,
                &["seq_kv", "head_dim"],
                BufferAccess::In,
            ),
            buf_param(
                "out",
                SpecDType::F32,
                &["seq_q", "head_dim"],
                BufferAccess::Out,
            ),
            buf_param("lse", SpecDType::F32, &["seq_q"], BufferAccess::Out),
            scalar_dim("n_q", "seq_q"),
            scalar_dim("n_kv", "seq_kv"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Attention {
            out: "out".to_string(),
            q: "q".to_string(),
            k: "k".to_string(),
            v: "v".to_string(),
            scale: 1.0 / (32.0_f64).sqrt(),
            causal: true,
            swa_window: None,
            varlen_cu_seqlens: None,
            out_lse: Some("lse".to_string()),
            page_table: None,
            kv_lens: None,
            score_softcap: None,
            score_bias: None,
            sinks: None,
        }],
    };
    let launch = default_launch(
        "fa2_2warp_mma_32x16x32_bf16",
        ["cdiv(seq_q, 32)", "1", "1"],
        [64, 1, 1],
        5_120,
    );
    let ptx = build_multiwarp_mma_fa2_ptx();

    // Mutation 1: strip all intra-tile `-Inf` causal `selp.f32` masks while keeping the tile-level
    // KV loop bound intact; tiled MMA causal attention must fail closed!
    let no_mask_ptx: String = ptx
        .lines()
        .filter(|l| !l.contains("selp.f32") || !l.contains("0fff800000"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_ne!(no_mask_ptx, ptx);
    let rep_no_mask = verify_ptx(
        &no_mask_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_no_mask.verdict,
        Verdict::Pass,
        "tiled MMA causal Attention missing intra-tile selp mask must fail"
    );
    assert_ne!(
        rep_no_mask.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "missing intra-tile causal selp mask must reject Functional: {:#?}",
        rep_no_mask.failures
    );

    // Mutation 2: drop the `ln(2)` multiplier (`0f3f317218`) after `lg2.approx` in LSE epilogue.
    let bad_lse_ptx = ptx.replace("0f3f317218", "0f3f800000");
    assert_ne!(bad_lse_ptx, ptx);
    let rep_lse = verify_ptx(
        &bad_lse_ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Z3),
    );
    assert_ne!(
        rep_lse.verdict,
        Verdict::Pass,
        "LSE using base-2 lg2 without ln(2) factor must fail"
    );
    assert_ne!(
        rep_lse.domains.get(&Domain::Functional),
        Some(&DomainStatus::Pass),
        "LSE missing ln(2) conversion must reject Functional: {:#?}",
        rep_lse.failures
    );
}
