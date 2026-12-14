#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid, simulate_grid_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, DimBound, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
    PointwiseOp, SpecDType, TensorMapBinding, TensorMapInterleave, TensorMapOobFill,
    TensorMapSwizzle, TensorNode, ValueRange,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn load_flagship_artifacts(name: &str) -> (PathBuf, String, OpSpec, LaunchBinding) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/flagship")
        .join(name);
    let ptx = std::fs::read_to_string(dir.join("kernel.ptx")).expect("read flagship kernel.ptx");
    let spec = OpSpec::from_json_str(
        &std::fs::read_to_string(dir.join("spec.json")).expect("read flagship spec.json"),
    )
    .expect("parse flagship spec.json");
    let launch = LaunchBinding::from_json_str(
        &std::fs::read_to_string(dir.join("launch.json")).expect("read flagship launch.json"),
    )
    .expect("parse flagship launch.json");
    (dir, ptx, spec, launch)
}

fn assert_ptxas_sm120a_zero_spills(tag: &str, ptx: &str) {
    let dir = std::env::temp_dir().join(format!("vk_num_interval_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create ptxas temp dir");
    let ptx_path = dir.join("k.ptx");
    let cubin_path = dir.join("k.cubin");
    std::fs::write(&ptx_path, ptx).expect("write temp ptx");
    let out = Command::new("ptxas")
        .args(["-arch=sm_120a", "-v", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("invoke ptxas");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "ptxas failed for `{tag}`:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("0 bytes spill stores, 0 bytes spill loads"),
        "non-zero register spills for `{tag}`:\n{stderr}"
    );
}

fn dim_eq(v: u64) -> DimBound {
    DimBound {
        min: None,
        max: None,
        eq: Some(v),
        multiple_of: None,
    }
}

fn dim_range(min: u64, max: u64) -> DimBound {
    DimBound {
        min: Some(min),
        max: Some(max),
        eq: None,
        multiple_of: None,
    }
}

fn buf_param(
    name: &str,
    dtype: SpecDType,
    shape: &[&str],
    access: BufferAccess,
    vr: Option<(f64, f64)>,
) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_string(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_string()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: vr.map(|(min, max)| ValueRange { min, max }),
        tolerance: None,
    }
}

fn set_param_range(spec: &mut OpSpec, param_name: &str, min: f64, max: f64) {
    let mut found = false;
    for p in &mut spec.params {
        match p {
            ParamSpec::Buffer {
                name, value_range, ..
            }
            | ParamSpec::Scalar {
                name, value_range, ..
            } if name == param_name => {
                *value_range = Some(ValueRange { min, max });
                found = true;
            }
            _ => {}
        }
    }
    assert!(
        found,
        "param `{param_name}` not found in `{}`",
        spec.op_name
    );
}

fn simple_launch(
    entry: &str,
    grid: [&str; 3],
    block: [u32; 3],
    static_smem_bytes: u32,
) -> LaunchBinding {
    LaunchBinding {
        entry: entry.to_string(),
        target_sm: "sm_120a".to_string(),
        cuda_minor_version: 0,
        block,
        grid: [
            grid[0].to_string(),
            grid[1].to_string(),
            grid[2].to_string(),
        ],
        static_smem_bytes,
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

#[test]
fn bounded_rmsnorm_passes_and_f16_scale_overflow_fails() {
    let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("residual_rmsnorm_bf16");
    set_param_range(&mut spec, "x", -100.0, 100.0);
    set_param_range(&mut spec, "r", -100.0, 100.0);
    set_param_range(&mut spec, "w", -10.0, 10.0);
    spec.validate().expect("bounded rmsnorm spec");

    let cfg = VerifyConfig::all_domains(SolverMode::Dual);
    let rep = verify_ptx(&ptx, &spec, &launch, &cfg);
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "bounded bf16 rmsnorm must pass: {:#?}",
        rep.failures
    );

    // Negative: F16 output with scale factor 2000.0 on bounded normalized values (`[-100, 100]` / sqrt(1e-5)
    // * 2000 exceeds `65504.0`) MUST fail `NonFiniteOutputStore`.
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec_ov = OpSpec {
        op_name: "rmsnorm_f16_overflow".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-100.0, 100.0)),
            ),
            buf_param(
                "weight",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((10000.0, 20000.0)),
            ),
            buf_param("y", SpecDType::F16, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::CastF16,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    };
    let ptx_ov = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_rms_ov(.param .u64 x, .param .u64 weight, .param .u64 y)
{
    .reg .b16 %h<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [weight];
    ld.param.u64 %rd2, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    mul.wide.u32 %rd6, %r0, 2;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f0, %f0;
    add.f32 %f3, %f2, 0f38d1b717;
    rsqrt.approx.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4;
    mul.f32 %f6, %f5, %f1;
    // Normalized `x` can reach ~1.0 -> `* 20000.0` fits f16; add `60000.0` to overflow 65504!
    add.f32 %f7, %f6, 0f476a6000;
    cvt.rn.f16.f32 %h0, %f7;
    st.global.b16 [%rd6], %h0;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("rms_f16_ov", ptx_ov);
    let rep_ov = verify_ptx(
        ptx_ov,
        &spec_ov,
        &simple_launch("k_rms_ov", ["1", "1", "1"], [32, 1, 1], 0),
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_ov.verdict, Verdict::Fail);
    assert!(
        rep_ov
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on f16 overflow, got: {:#?}",
        rep_ov.failures
    );
}

#[test]
fn bounded_swiglu_handles_ex2_pos_inf_denominator_and_rejects_unbounded_exp_mul() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "swiglu_wide_bounded".to_string(),
        dims,
        params: vec![
            buf_param(
                "gate",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1000.0, 1000.0)),
            ),
            buf_param(
                "up",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1000.0, 1000.0)),
            ),
            buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None),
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

    // Even at `gate = -1000.0`, `ex2.approx.f32(-gate * log2(e))` hits `+Inf`,
    // `1 + ex2(...) in [1.0, +Inf]`, and `gate / [1.0, +Inf]` is strictly finite `[-1000, 1000]`!
    let ptx_clean = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_swiglu(.param .u64 gate, .param .u64 up, .param .u64 out)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [gate];
    ld.param.u64 %rd1, [up];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    neg.f32 %f2, %f0;
    mul.f32 %f3, %f2, 0f3fb8aa3b;
    ex2.approx.f32 %f4, %f3;
    add.f32 %f5, %f4, 0f3f800000;
    div.rn.f32 %f6, %f0, %f5;
    mul.f32 %f7, %f6, %f1;
    st.global.f32 [%rd6], %f7;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("swiglu_wide", ptx_clean);
    let launch = simple_launch("k_swiglu", ["1", "1", "1"], [32, 1, 1], 0);
    let rep = verify_ptx(
        ptx_clean,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "bounded SwiGLU must certify finite even when ex2(-gate) reaches +Inf: {:#?}",
        rep.failures
    );

    // Simulate extreme boundary `gate = -1000.0` to verify silicon/simulator finiteness.
    let module = parse_ptx(ptx_clean).expect("parse swiglu");
    let mut cfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        ..Default::default()
    };
    let mut g_bytes = Vec::new();
    let mut u_bytes = Vec::new();
    for i in 0..32 {
        let gv = if i == 0 { -1000.0_f32 } else { 10.0_f32 };
        g_bytes.extend_from_slice(&gv.to_le_bytes());
        u_bytes.extend_from_slice(&2.0_f32.to_le_bytes());
    }
    cfg.buffers.insert("gate".to_string(), g_bytes);
    cfg.buffers.insert("up".to_string(), u_bytes);
    cfg.buffers.insert("out".to_string(), vec![0u8; 128]);
    let sim = simulate_grid(&module, "k_swiglu", &cfg).expect("sim swiglu");
    let out0 = f32::from_le_bytes([
        sim.buffers["out"][0],
        sim.buffers["out"][1],
        sim.buffers["out"][2],
        sim.buffers["out"][3],
    ]);
    assert!(out0.is_finite() && out0 == 0.0);

    // Negative: unguarded `gate * ex2(gate)` overflows `+Inf` at `gate = 1000.0` -> `NonFiniteOutputStore`.
    let ptx_bad = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_swiglu(.param .u64 gate, .param .u64 up, .param .u64 out)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [gate];
    ld.param.u64 %rd1, [up];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.f32 %f3, %f0, 0f3fb8aa3b;
    ex2.approx.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4;
    st.global.f32 [%rd6], %f5;
    ret;
}
"#;
    let rep_bad = verify_ptx(
        ptx_bad,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_bad.verdict, Verdict::Fail);
    assert!(
        rep_bad
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on gate * ex2(gate), got: {:#?}",
        rep_bad.failures
    );
}

#[test]
fn bounded_rope_trig_passes_and_overflowing_angle_fails() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "rope_bounded_trig".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-16.0, 16.0)),
            ),
            buf_param(
                "angle",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1000.0, 1000.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::Cos,
                inputs: vec!["angle".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "s".to_string(),
                func: PointwiseOp::Sin,
                inputs: vec!["angle".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "xc".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["x".to_string(), "c".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "y".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["xc".to_string(), "s".to_string()],
                const_f64: None,
            },
        ],
    };

    let ptx_clean = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_rope(.param .u64 x, .param .u64 angle, .param .u64 y)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [angle];
    ld.param.u64 %rd2, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    cos.approx.f32 %f2, %f1;
    sin.approx.f32 %f3, %f1;
    fma.rn.f32 %f4, %f0, %f2, %f3;
    st.global.f32 [%rd6], %f4;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("rope_trig", ptx_clean);
    let launch = simple_launch("k_rope", ["1", "1", "1"], [32, 1, 1], 0);
    let rep = verify_ptx(
        ptx_clean,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "bounded RoPE trig must pass: {:#?}",
        rep.failures
    );

    // Negative: overflowing angle `ex2(angle)` fed into `sin.approx.f32` (`sin(+Inf) = NaN`).
    let ptx_bad = ptx_clean.replace(
        "cos.approx.f32 %f2, %f1;",
        "ex2.approx.f32 %f1, %f1;\n    cos.approx.f32 %f2, %f1;",
    );
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_bad.verdict, Verdict::Fail);
    assert!(
        rep_bad
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "UnguardedTrigOperand"),
        "expected UnguardedTrigOperand on non-finite trig input, got: {:#?}",
        rep_bad.failures
    );
}

#[test]
fn bounded_bf16_mxfp8_and_nvfp4_gemms_certify_finite_and_reject_mxfp8_scale_overflow() {
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. Bounded BF16 tiled MMA GEMM.
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("tiled_gemm_bf16");
        set_param_range(&mut spec, "a", -64.0, 64.0);
        set_param_range(&mut spec, "b", -64.0, 64.0);
        let rep = verify_ptx(&ptx, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Pass,
            "bounded tiled_gemm_bf16 must pass: {:#?}",
            rep.failures
        );
    }

    // 2. Bounded MXFP8 GEMM (`ue8m0` scales bounded to `[2^-16, 2^16]`).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_mxfp8");
        set_param_range(&mut spec, "a_scales", 1.0 / 65536.0, 65536.0);
        set_param_range(&mut spec, "b_scales", 1.0 / 65536.0, 65536.0);
        let rep = verify_ptx(&ptx, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Pass,
            "bounded block_scaled_gemm_mxfp8 must pass: {:#?}",
            rep.failures
        );

        // Negative: extreme `ue8m0` scale range up to `2^120` overflows `F32` accumulator (`2^120 * 2^120 >> 2^128`).
        set_param_range(&mut spec, "a_scales", 1.0, (2.0_f64).powi(120));
        set_param_range(&mut spec, "b_scales", 1.0, (2.0_f64).powi(120));
        let rep_ov = verify_ptx(
            &ptx,
            &spec,
            &launch,
            &VerifyConfig::safety_only(SolverMode::Dual),
        );
        assert_eq!(rep_ov.verdict, Verdict::Fail);
        assert!(
            rep_ov
                .failures
                .iter()
                .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
            "expected NonFiniteOutputStore on extreme MXFP8 scale range, got: {:#?}",
            rep_ov.failures
        );
    }

    // 3. Bounded NVFP4 GEMM (`tensor_scale` bounded to `[-16.0, 16.0]`).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_nvfp4");
        set_param_range(&mut spec, "tensor_scale", -16.0, 16.0);
        let rep = verify_ptx(&ptx, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Pass,
            "bounded block_scaled_gemm_nvfp4 must pass: {:#?}",
            rep.failures
        );
    }
}

#[test]
fn bounded_online_softmax_attention_passes_and_catches_bad_sentinel_and_partial_missing_range() {
    let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("online_softmax_swa_attn_bf16");
    set_param_range(&mut spec, "q", -8.0, 8.0);
    set_param_range(&mut spec, "k", -8.0, 8.0);
    set_param_range(&mut spec, "v", -8.0, 8.0);

    // 1. All 3 inputs bounded -> certifies NaN/Inf-free BF16 epilogue output!
    let rep = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "bounded online_softmax_swa_attn_bf16 must pass: {:#?}",
        rep.failures
    );

    // 2. Bad finite sentinel `m_init = 0.0` (while scores can be negative down to `-8*8*32*scale ~ -520`):
    // MUST fail `Numerics` because `l` can underflow to `0.0` when all scores < 0!
    let bad_sentinel = ptx.replacen("mov.f32 %f1, 0ff0800000;", "mov.f32 %f1, 0f00000000;", 1);
    let rep_sent = verify_ptx(
        &bad_sentinel,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_sent.verdict, Verdict::Fail);
    assert_eq!(rep_sent.domain_status(Domain::Numerics), DomainStatus::Fail);

    // 3. Partial missing `value_range`: remove `value_range` from `v` while keeping `q, k` bounded.
    // Because `spec.has_explicit_numerics_bounds() == true`, MUST fail `NonFiniteOutputStore` naming `v`!
    let mut spec_partial = spec.clone();
    for p in &mut spec_partial.params {
        if let ParamSpec::Buffer {
            name, value_range, ..
        } = p
            && name == "v"
        {
            *value_range = None;
        }
    }
    let rep_partial = verify_ptx(
        &ptx,
        &spec_partial,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_partial.verdict, Verdict::Fail);
    assert!(
        rep_partial.failures.iter().any(|f| {
            f.domain == Domain::Numerics
                && f.code == "NonFiniteOutputStore"
                && f.message.contains("v")
        }),
        "expected NonFiniteOutputStore naming missing `v` value_range, got: {:#?}",
        rep_partial.failures
    );
}

#[test]
fn bounded_causal_conv1d_certifies_finite() {
    let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("causal_conv1d_pdl");
    set_param_range(&mut spec, "state_inout", -16.0, 16.0);
    set_param_range(&mut spec, "x", -16.0, 16.0);
    set_param_range(&mut spec, "w", -4.0, 4.0);
    let rep = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "bounded causal_conv1d_pdl must pass: {:#?}",
        rep.failures
    );
}

#[test]
fn split_k_global_atomic_add_tracks_concurrent_writer_multiplicity() {
    let mut dims = BTreeMap::new();
    dims.insert("split_k".to_string(), dim_range(1, 8));
    dims.insert("n".to_string(), dim_eq(32));

    let make_spec = |x_hi: f64| OpSpec {
        op_name: "split_k_atomic_sum".to_string(),
        dims: dims.clone(),
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["split_k", "n"],
                BufferAccess::In,
                Some((-x_hi, x_hi)),
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["n"],
                BufferAccess::InOut,
                Some((0.0, 0.0)),
            ),
            ParamSpec::Scalar {
                name: "k_parts".to_string(),
                dtype: SpecDType::U32,
                binds_dim: Some("split_k".to_string()),
                positive: true,
                value_range: None,
            },
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["y".to_string()],
            const_f64: Some(0.0),
        }],
    };

    // 8 split-K CTAs concurrently `red.relaxed.gpu.global.add.f32` into `y[tid.x]`.
    let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_split_atom(.param .u64 x, .param .u64 y, .param .u32 k_parts)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [k_parts];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd2, %r1, 128;
    mad.wide.u32 %rd3, %r2, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd1, %rd5;
    red.relaxed.gpu.global.add.f32 [%rd6], %f0;
L_DONE:
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("split_k_atom", ptx);
    let launch = simple_launch("k_split_atom", ["split_k", "1", "1"], [32, 1, 1], 0);

    // 1. Bounded `x in [-1e30, 1e30]` across `<= 8` writers (`<= 1.6e31 << 3.4e38`) -> PASS!
    let rep_ok = verify_ptx(
        ptx,
        &make_spec(1e30),
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "bounded split-K atomic add must pass: {:#?}",
        rep_ok.failures
    );

    // 2. Bounded `x in [-1e38, 1e38]` across `<= 8` concurrent writers (`8e38 > 3.4e38`) -> FAIL!
    let rep_ov = verify_ptx(
        ptx,
        &make_spec(1e38),
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_ov.verdict, Verdict::Fail);
    assert!(
        rep_ov
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore when split-K multiplicity overflows F32, got: {:#?}",
        rep_ov.failures
    );
}

#[test]
fn tma_s2g_store_certifies_bounded_smem_tile_and_rejects_overflowing_tile() {
    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_eq(16));
    dims.insert("cols".to_string(), dim_eq(16));
    let spec = OpSpec {
        op_name: "tma_s2g_scale_f32".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["rows", "cols"],
                BufferAccess::In,
                Some((-100.0, 100.0)),
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["rows", "cols"],
                BufferAccess::Out,
                None,
            ),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Scale,
            inputs: vec!["x".to_string()],
            const_f64: Some(2.0),
        }],
    };

    let mut tensor_maps = BTreeMap::new();
    tensor_maps.insert(
        "tmap_x".to_string(),
        TensorMapBinding {
            buffer: "x".to_string(),
            box_dims: vec![16, 16],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::None,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    tensor_maps.insert(
        "tmap_y".to_string(),
        TensorMapBinding {
            buffer: "y".to_string(),
            box_dims: vec![16, 16],
            elem_strides: Vec::new(),
            swizzle: TensorMapSwizzle::None,
            interleave: TensorMapInterleave::None,
            oob_fill: TensorMapOobFill::Zero,
        },
    );
    let mut launch = simple_launch("k_tma_s2g", ["1", "1", "1"], [256, 1, 1], 1088);
    launch.tensor_maps = tensor_maps;
    launch.arg_map = vec!["tmap_x".to_string(), "tmap_y".to_string()];

    let ptx_clean = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_tma_s2g(
    .param .align 64 .b8 tmap_x[128],
    .param .align 64 .b8 tmap_y[128]
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<2>;
    .reg .f32 %f<3>;
    .shared .align 128 .f32 tile[256];
    .shared .align 16 .b64 mbar[1];

    cvta.param.u64 %rd0, tmap_x;
    cvta.param.u64 %rd1, tmap_y;
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [mbar], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    bar.sync 0;

    @!%p0 bra L_G2S_DONE;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], 1024;
    mov.u32 %r1, tile;
    mov.u32 %r2, mbar;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd0, {0, 0}], [%r2];
L_G2S_DONE:
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [mbar], 0;
    @!%p1 bra L_WAIT;
    bar.sync 0;

    mov.u32 %r3, tile;
    shl.b32 %r4, %r0, 2;
    add.u32 %r5, %r3, %r4;
    ld.shared.f32 %f0, [%r5];
    mul.f32 %f1, %f0, 0f40000000;
    st.shared.f32 [%r5], %f1;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    @!%p0 bra L_S2G_DONE;
    mov.u32 %r6, tile;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {0, 0}], [%r6];
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;
L_S2G_DONE:
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("tma_s2g_clean", ptx_clean);
    let rep_ok = verify_ptx(
        ptx_clean,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "bounded TMA S2G kernel must pass: {:#?}",
        rep_ok.failures
    );

    // Simulate TMA G2S -> scale -> S2G round-trip.
    let module = parse_ptx(ptx_clean).expect("parse tma s2g");
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("rows".to_string(), 16usize);
    concrete_dims.insert("cols".to_string(), 16usize);
    let mut x_bytes = Vec::with_capacity(1024);
    for i in 0..256 {
        x_bytes.extend_from_slice(&((i as f32) * 0.25 - 10.0).to_le_bytes());
    }
    let mut sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: [256, 1, 1],
        smem_bytes: 4096,
        ..Default::default()
    };
    sim_cfg.buffers.insert("x".to_string(), x_bytes);
    sim_cfg.buffers.insert("y".to_string(), vec![0u8; 1024]);
    let sim = simulate_grid_with_spec(&module, &spec, &launch, &concrete_dims, &sim_cfg)
        .expect("sim tma s2g");
    let y0 = f32::from_le_bytes([
        sim.buffers["y"][0],
        sim.buffers["y"][1],
        sim.buffers["y"][2],
        sim.buffers["y"][3],
    ]);
    assert!((y0 - (-20.0)).abs() < 1e-6);

    // Negative: overflowing `ex2.approx.f32(tile * 2.0)` written into shared memory before TMA S2G
    // (`200 > 128` -> `+Inf`!) MUST fail `NonFiniteOutputStore` at TMA S2G!
    let ptx_bad = ptx_clean.replace(
        "mul.f32 %f1, %f0, 0f40000000;\n    st.shared.f32 [%r5], %f1;",
        "mul.f32 %f1, %f0, 0f40000000;\n    ex2.approx.f32 %f1, %f1;\n    st.shared.f32 [%r5], %f1;",
    );
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_bad.verdict, Verdict::Fail);
    assert!(
        rep_bad
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on overflowing TMA S2G tile, got: {:#?}",
        rep_bad.failures
    );
}

#[test]
fn shared_memory_loop_overflow_fails_and_bounded_staging_loop_passes() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "smem_loop_finiteness".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let launch = simple_launch("k_smem_loop", ["1", "1", "1"], [32, 1, 1], 128);

    // 1. Negative: 64-trip shared-memory accumulation adding 1e38 per trip overflows F32 (+Inf).
    let ptx_overflow = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_smem_loop(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;
    .shared .align 16 .f32 buf[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, buf;
    shl.b32 %r2, %r0, 2;
    add.u32 %r3, %r1, %r2;
    mov.f32 %f0, 0f00000000;
    st.shared.f32 [%r3], %f0;
    bar.sync 0;
    mov.u32 %r4, 0;
L_LOOP:
    ld.shared.f32 %f1, [%r3];
    add.f32 %f2, %f1, 0f7e967699;
    st.shared.f32 [%r3], %f2;
    bar.sync 0;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p0, %r4, 64;
    @%p0 bra L_LOOP;
    ld.shared.f32 %f3, [%r3];
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f3;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("smem_loop_ov", ptx_overflow);
    let rep_ov = verify_ptx(
        ptx_overflow,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_ov.verdict, Verdict::Fail);
    assert!(
        rep_ov
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on overflowing smem loop, got: {:#?}",
        rep_ov.failures
    );

    // 2. Positive: 64-trip bounded shared-memory staging loop (`[-1, 1]` staged & summed 64 times).
    let ptx_clean = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_smem_loop(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<4>;
    .shared .align 16 .f32 buf[32];
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    mov.u32 %r1, buf;
    shl.b32 %r2, %r0, 2;
    add.u32 %r3, %r1, %r2;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r4, 0;
L_LOOP:
    ld.global.f32 %f1, [%rd3];
    st.shared.f32 [%r3], %f1;
    bar.sync 0;
    ld.shared.f32 %f2, [%r3];
    add.f32 %f0, %f0, %f2;
    bar.sync 0;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p0, %r4, 64;
    @%p0 bra L_LOOP;
    st.global.f32 [%rd4], %f0;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("smem_loop_clean", ptx_clean);
    let rep_ok = verify_ptx(
        ptx_clean,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_ok.verdict,
        Verdict::Pass,
        "bounded 64-trip smem staging loop must pass: {:#?}",
        rep_ok.failures
    );
}

#[test]
fn mid_iteration_cancellation_and_branched_loop_overflow_fail() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "loop_recurrence_guards".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let launch = simple_launch("k_loop_guard", ["1", "1", "1"], [32, 1, 1], 0);

    // 1. Mid-iteration overflow followed by cancellation (`+2^127` + `+2^127` -> `+Inf`, then `-2^127` stays `+Inf`).
    let ptx_cancel = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_loop_guard(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [y];
    mov.u32 %r0, %tid.x;
    mov.f32 %f0, 0f7f000000;
    mov.u32 %r1, 0;
L_LOOP:
    add.f32 %f0, %f0, 0f7f000000;
    add.f32 %f0, %f0, 0fff000000;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 64;
    @%p0 bra L_LOOP;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f0;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("loop_mid_cancel", ptx_cancel);
    let rep_cancel = verify_ptx(
        ptx_cancel,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_cancel.verdict, Verdict::Fail);
    assert!(
        rep_cancel
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on mid-iteration canceling overflow, got: {:#?}",
        rep_cancel.failures
    );

    // 2. Branched recurrence inside a 64-trip loop where one branch overflows `F32`.
    let ptx_branched = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_loop_guard(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<3>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [y];
    mov.u32 %r0, %tid.x;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r1, 0;
L_LOOP:
    setp.eq.u32 %p1, %r0, 0;
    @!%p1 bra L_SMALL;
    add.f32 %f0, %f0, 0f7e967699;
    bra L_MERGE;
L_SMALL:
    add.f32 %f0, %f0, 0f3f800000;
L_MERGE:
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 64;
    @%p0 bra L_LOOP;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f0;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("loop_branched_ov", ptx_branched);
    let rep_br = verify_ptx(
        ptx_branched,
        &spec,
        &launch,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_br.verdict, Verdict::Fail);
    assert!(
        rep_br
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on branched loop overflow, got: {:#?}",
        rep_br.failures
    );
}

#[test]
fn long_loop_softmax_sentinel_and_directed_rounding_growth() {
    // 1. 64-trip (`> 32`) online-softmax loop with bounded negative scores `[-200, -1]`:
    //    bad finite sentinel `m_init = 0.0` allows `ex2(-200 - 0) == 0.0` so `l` underflows to 0
    //    and MUST fail `UnguardedFloatDivision`, while `-Inf` sentinel keeps `l >= 1.0` and passes.
    let mut dims = BTreeMap::new();
    dims.insert("t".to_string(), dim_eq(64));
    dims.insert("n".to_string(), dim_eq(32));
    let spec_sm = OpSpec {
        op_name: "long_loop_online_softmax".to_string(),
        dims,
        params: vec![
            buf_param(
                "s",
                SpecDType::F32,
                &["t", "n"],
                BufferAccess::In,
                Some((-200.0, -1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Reduce {
            out: "y".to_string(),
            kind: verikernel::spec::ReduceKind::Sum,
            input: "s".to_string(),
            eps: None,
            axis: Some(0),
            keepdims: false,
        }],
    };
    let make_softmax_ptx = |m_init_hex: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_long_sm(.param .u64 s, .param .u64 y)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [s];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mov.f32 %f0, {m_init_hex};
    mov.f32 %f1, 0f00000000;
    mov.u32 %r1, 0;
L_LOOP:
    mul.wide.u32 %rd2, %r1, 128;
    mad.wide.u32 %rd3, %r0, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    max.f32 %f3, %f0, %f2;
    sub.f32 %f4, %f0, %f3;
    ex2.approx.f32 %f5, %f4;
    sub.f32 %f6, %f2, %f3;
    ex2.approx.f32 %f7, %f6;
    fma.rn.f32 %f1, %f1, %f5, %f7;
    mov.f32 %f0, %f3;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 64;
    @%p0 bra L_LOOP;
    div.rn.f32 %f8, 0f3f800000, %f1;
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f8;
    ret;
}}
"#
        )
    };
    let launch_sm = simple_launch("k_long_sm", ["1", "1", "1"], [32, 1, 1], 0);
    let ptx_good = make_softmax_ptx("0fff800000");
    let ptx_bad = make_softmax_ptx("0f00000000");
    // Correct `-Inf` literal in PTX is `0xff800000` (`0f` prefix + 8 hex digits = `0fff800000`).
    assert_ptxas_sm120a_zero_spills("long_sm_good", &ptx_good);
    assert_ptxas_sm120a_zero_spills("long_sm_bad", &ptx_bad);
    let rep_good = verify_ptx(
        &ptx_good,
        &spec_sm,
        &launch_sm,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_good.verdict,
        Verdict::Pass,
        "64-trip online softmax with -Inf sentinel must pass: {:#?}",
        rep_good.failures
    );
    let rep_bad = verify_ptx(
        &ptx_bad,
        &spec_sm,
        &launch_sm,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_bad.verdict, Verdict::Fail);
    assert!(
        rep_bad
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "UnguardedFloatDivision"),
        "expected UnguardedFloatDivision on 64-trip softmax with m_init=0.0, got: {:#?}",
        rep_bad.failures
    );

    // 2. Directed `.rp` rounding loop vs `.rn` rounding over 1_000_000_000 trips adding `1.0`:
    //    `add.rn.f32` stagnates at `2^24` (finite bound `2e9 << 3.4e38`) while `add.rp.f32`
    //    rounds upward on every step and overflows `F32` past `2^128`.
    let mut dims_r = BTreeMap::new();
    dims_r.insert("n".to_string(), dim_eq(32));
    let spec_r = OpSpec {
        op_name: "directed_rounding_loop".to_string(),
        dims: dims_r,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let make_round_ptx = |add_op: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_round_loop(.param .u64 x, .param .u64 y)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    mov.f32 %f0, 0f00000000;
    mov.u32 %r1, 0;
L_LOOP:
    {add_op} %f0, %f0, %f1;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 1000000000;
    @%p0 bra L_LOOP;
    st.global.f32 [%rd4], %f0;
    ret;
}}
"#
        )
    };
    let launch_r = simple_launch("k_round_loop", ["1", "1", "1"], [32, 1, 1], 0);
    let ptx_rn = make_round_ptx("add.rn.f32");
    let ptx_rp = make_round_ptx("add.rp.f32");
    assert_ptxas_sm120a_zero_spills("round_loop_rn", &ptx_rn);
    assert_ptxas_sm120a_zero_spills("round_loop_rp", &ptx_rp);

    let rep_rn = verify_ptx(
        &ptx_rn,
        &spec_r,
        &launch_r,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_rn.verdict,
        Verdict::Pass,
        "add.rn.f32 stagnation bound must stay finite: {:#?}",
        rep_rn.failures
    );

    let rep_rp = verify_ptx(
        &ptx_rp,
        &spec_r,
        &launch_r,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_rp.verdict, Verdict::Fail);
    assert!(
        rep_rp
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on add.rp.f32 geometric growth, got: {:#?}",
        rep_rp.failures
    );
}

#[test]
fn raw_packed_bf16_into_f32_alu_and_uint_wraparound_into_f16_fail() {
    // 1. Raw packed `ld.global.b32` from a `Bf16` buffer fed directly into `add.f32` without `cvt`.
    let mut dims_b = BTreeMap::new();
    dims_b.insert("n".to_string(), dim_eq(64));
    dims_b.insert("m".to_string(), dim_eq(32));
    let spec_packed = OpSpec {
        op_name: "raw_packed_type_mismatch".to_string(),
        dims: dims_b,
        params: vec![
            buf_param(
                "x",
                SpecDType::Bf16,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F32, &["m"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Slice {
            out: "y".to_string(),
            input: "x".to_string(),
            axis: 0,
            start: "0".to_string(),
            end: "m".to_string(),
        }],
    };
    let ptx_packed = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_packed_bad(.param .u64 x, .param .u64 y)
{
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.b32 %r1, [%rd3];
    mov.b32 %f0, %r1;
    add.f32 %f1, %f0, 0f3f800000;
    st.global.f32 [%rd4], %f1;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("packed_into_f32", ptx_packed);
    let rep_packed = verify_ptx(
        ptx_packed,
        &spec_packed,
        &simple_launch("k_packed_bad", ["1", "1", "1"], [32, 1, 1], 0),
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_packed.verdict, Verdict::Fail);
    assert!(
        rep_packed
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore when raw packed bf16x2 enters f32 ALU, got: {:#?}",
        rep_packed.failures
    );

    // 2. Unsigned integer wraparound `sub.u32 %r1, %r0, 1` (`0 - 1 = u32::MAX`) into `cvt.rn.f16.u32`.
    let mut dims_w = BTreeMap::new();
    dims_w.insert("n".to_string(), dim_eq(32));
    let spec_wrap = OpSpec {
        op_name: "uint_wrap_f16_cvt".to_string(),
        dims: dims_w,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F16, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::CastF16,
            inputs: vec!["x".to_string()],
            const_f64: None,
        }],
    };
    let ptx_wrap = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_u32_wrap(.param .u64 x, .param .u64 y)
{
    .reg .b16 %h<2>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd0, [y];
    mov.u32 %r0, %tid.x;
    sub.u32 %r1, %r0, 1;
    cvt.rn.f16.u32 %h0, %r1;
    mul.wide.u32 %rd1, %r0, 2;
    add.u64 %rd2, %rd0, %rd1;
    st.global.b16 [%rd2], %h0;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("u32_wrap_f16", ptx_wrap);
    let rep_wrap = verify_ptx(
        ptx_wrap,
        &spec_wrap,
        &simple_launch("k_u32_wrap", ["1", "1", "1"], [32, 1, 1], 0),
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_wrap.verdict, Verdict::Fail);
    assert!(
        rep_wrap
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on sub.u32 underflow wraparound into f16, got: {:#?}",
        rep_wrap.failures
    );
}

#[test]
fn explicit_inf_indeterminate_nan_and_div_approx_limit_fail_without_value_ranges() {
    // Unannotated OpSpec (no `value_range` on any input parameter).
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "unannotated_intrinsic_hazards".to_string(),
        dims,
        params: vec![
            buf_param("x", SpecDType::F32, &["n"], BufferAccess::In, None),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let launch = simple_launch("k_intr", ["1", "1", "1"], [32, 1, 1], 0);

    let cases = [
        ("explicit_pos_inf", "add.f32 %f1, %f0, 0f7f800000;"),
        (
            "explicit_inf_cancel_nan",
            "add.f32 %f2, %f0, 0f7f800000;\n    add.f32 %f1, %f2, 0fff800000;",
        ),
        (
            "div_approx_const_gt_2p126",
            "div.approx.f32 %f1, %f0, 0f7f000000;",
        ),
    ];

    for (tag, body) in cases {
        let ptx = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_intr(.param .u64 x, .param .u64 y)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    {body}
    st.global.f32 [%rd4], %f1;
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills(tag, &ptx);
        let rep = verify_ptx(
            &ptx,
            &spec,
            &launch,
            &VerifyConfig::safety_only(SolverMode::Dual),
        );
        assert_eq!(rep.verdict, Verdict::Fail, "case `{tag}` must fail");
        assert!(
            rep.failures
                .iter()
                .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
            "case `{tag}` expected NonFiniteOutputStore, got: {:#?}",
            rep.failures
        );
    }
}

#[test]
fn ue8m0_satfinite_inf_and_looped_or_uninitialized_atomics_fail() {
    // 1. `cvt.rp.satfinite.ue8m0x2.f32` on `+Inf` produces `2^127` (not `[2^-127, 2^127]`):
    //    multiplying by `4.0` overflows `F32` -> FAIL, while multiplying by `0.25` stays finite -> PASS.
    let mut dims_u = BTreeMap::new();
    dims_u.insert("n".to_string(), dim_eq(32));
    let spec_u = OpSpec {
        op_name: "ue8m0_satfinite_inf".to_string(),
        dims: dims_u,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let make_ue8m0_ptx = |scale_hex: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_ue8m0_sat(.param .u64 x, .param .u64 y)
{{
    .reg .b16 %rs<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [y];
    mov.u32 %r0, %tid.x;
    cvt.rp.satfinite.ue8m0x2.f32 %rs0, 0f7f800000, 0f7f800000;
    cvt.rn.bf16x2.ue8m0x2 %r1, %rs0;
    shl.b32 %r2, %r1, 16;
    mov.b32 %f0, %r2;
    mul.f32 %f1, %f0, {scale_hex};
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f1;
    ret;
}}
"#
        )
    };
    let launch_u = simple_launch("k_ue8m0_sat", ["1", "1", "1"], [32, 1, 1], 0);
    let ptx_u_ov = make_ue8m0_ptx("0f40800000"); // 4.0 * 2^127 = 2^129 -> +Inf
    let ptx_u_ok = make_ue8m0_ptx("0f3e800000"); // 0.25 * 2^127 = 2^125 -> finite
    assert_ptxas_sm120a_zero_spills("ue8m0_sat_ov", &ptx_u_ov);
    assert_ptxas_sm120a_zero_spills("ue8m0_sat_ok", &ptx_u_ok);
    let rep_u_ov = verify_ptx(
        &ptx_u_ov,
        &spec_u,
        &launch_u,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_u_ov.verdict, Verdict::Fail);
    assert!(
        rep_u_ov
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on satfinite ue8m0(+Inf) * 4.0, got: {:#?}",
        rep_u_ov.failures
    );
    let rep_u_ok = verify_ptx(
        &ptx_u_ok,
        &spec_u,
        &launch_u,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(
        rep_u_ok.verdict,
        Verdict::Pass,
        "satfinite ue8m0(+Inf) * 0.25 must stay finite: {:#?}",
        rep_u_ok.failures
    );

    // 2. Looped `red.relaxed.gpu.global.add.f32` (64 trips * 1e37 = 6.4e38 > F32::MAX) MUST fail,
    //    and atomic RMW into an uninitialized `BufferAccess::Out` buffer MUST fail.
    let mut dims_a = BTreeMap::new();
    dims_a.insert("n".to_string(), dim_eq(32));
    let make_atom_spec = |access: BufferAccess, x_hi: f64| OpSpec {
        op_name: "looped_atomic_add".to_string(),
        dims: dims_a.clone(),
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((0.0, x_hi)),
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["n"],
                access,
                if access == BufferAccess::InOut {
                    Some((0.0, 0.0))
                } else {
                    None
                },
            ),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let ptx_loop_atom = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_loop_atom(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.u32 %r1, 0;
L_LOOP:
    red.relaxed.gpu.global.add.f32 [%rd4], %f0;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 64;
    @%p0 bra L_LOOP;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("looped_atomic_add", ptx_loop_atom);
    let launch_a = simple_launch("k_loop_atom", ["1", "1", "1"], [32, 1, 1], 0);

    let rep_loop_ov = verify_ptx(
        ptx_loop_atom,
        &make_atom_spec(BufferAccess::InOut, 1e37),
        &launch_a,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_loop_ov.verdict, Verdict::Fail);
    assert!(
        rep_loop_ov
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore when 64-trip looped atomic overflows F32, got: {:#?}",
        rep_loop_ov.failures
    );

    let rep_out_init = verify_ptx(
        ptx_loop_atom,
        &make_atom_spec(BufferAccess::Out, 1.0),
        &launch_a,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_out_init.verdict, Verdict::Fail);
    assert!(
        rep_out_init
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "NonFiniteOutputStore"),
        "expected NonFiniteOutputStore on atomic RMW targeting uninitialized Out buffer, got: {:#?}",
        rep_out_init.failures
    );
}

#[test]
fn tiny_softmax_denom_init_and_float_round_to_int_zero_div_fail() {
    // 1. Online softmax with tiny positive `l_0 = 2^-120` and bad sentinel `m_0 = 0.0` on
    //    scores in `[-200, -1]`: `l_new` stays `2^-120` (`<< 1.0`), so `1e10 / l_new = +Inf`.
    let mut dims = BTreeMap::new();
    dims.insert("t".to_string(), dim_eq(64));
    dims.insert("n".to_string(), dim_eq(32));
    let spec_sm = OpSpec {
        op_name: "tiny_denom_online_softmax".to_string(),
        dims,
        params: vec![
            buf_param(
                "s",
                SpecDType::F32,
                &["t", "n"],
                BufferAccess::In,
                Some((-200.0, -1.0)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Reduce {
            out: "y".to_string(),
            kind: verikernel::spec::ReduceKind::Sum,
            input: "s".to_string(),
            eps: None,
            axis: Some(0),
            keepdims: false,
        }],
    };
    // `2^-120` in IEEE-754 f32 is exponent `127 - 120 = 7` -> `0x03800000`; `1e10` is `0x501502f9`.
    let ptx_tiny_l = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_tiny_l(.param .u64 s, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [s];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f03800000;
    mov.u32 %r1, 0;
L_LOOP:
    mul.wide.u32 %rd2, %r1, 128;
    mad.wide.u32 %rd3, %r0, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    max.f32 %f3, %f0, %f2;
    sub.f32 %f4, %f0, %f3;
    ex2.approx.f32 %f5, %f4;
    sub.f32 %f6, %f2, %f3;
    ex2.approx.f32 %f7, %f6;
    fma.rn.f32 %f1, %f1, %f5, %f7;
    mov.f32 %f0, %f3;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p0, %r1, 64;
    @%p0 bra L_LOOP;
    div.rn.f32 %f8, 0f501502f9, %f1;
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f8;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("tiny_softmax_l", ptx_tiny_l);
    let rep_tiny = verify_ptx(
        ptx_tiny_l,
        &spec_sm,
        &simple_launch("k_tiny_l", ["1", "1", "1"], [32, 1, 1], 0),
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_tiny.verdict, Verdict::Fail);
    assert_eq!(rep_tiny.domain_status(Domain::Numerics), DomainStatus::Fail);

    // 2. `cvt.rzi.f32.f32` rounds `[0.4, 0.4]` down to `0.0`, so dividing by it MUST fail.
    let mut dims_c = BTreeMap::new();
    dims_c.insert("n".to_string(), dim_eq(32));
    let spec_c = OpSpec {
        op_name: "cvt_rzi_zero_div".to_string(),
        dims: dims_c,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((0.4, 0.4)),
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let ptx_rzi = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_cvt_rzi(.param .u64 x, .param .u64 y)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    cvt.rzi.f32.f32 %f1, %f0;
    div.rn.f32 %f2, 0f3f800000, %f1;
    st.global.f32 [%rd4], %f2;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("cvt_rzi_zero_div", ptx_rzi);
    let rep_rzi = verify_ptx(
        ptx_rzi,
        &spec_c,
        &simple_launch("k_cvt_rzi", ["1", "1", "1"], [32, 1, 1], 0),
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_rzi.verdict, Verdict::Fail);
    assert!(
        rep_rzi
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "UnguardedFloatDivision"),
        "expected UnguardedFloatDivision on cvt.rzi.f32.f32(0.4) -> div, got: {:#?}",
        rep_rzi.failures
    );
}
