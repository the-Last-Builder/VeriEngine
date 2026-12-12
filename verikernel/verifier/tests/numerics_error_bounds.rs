#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use verikernel::hw_numerics::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite, f32_to_e4m3_rn_satfinite,
    f32_to_f16_rn, f32_to_ue8m0_rp_satfinite,
};
use verikernel::ptx::{lower_entry_to_core, parse_ptx};
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, DimBound, ErrorTolerance, EvalOutputWithMagnitude, LaunchBinding,
    NumericsMode, NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, SpecDType,
    TensorNode, ToleranceScale, ValueRange, eval_op_spec_with_magnitude,
};
use verikernel::verify::functional::VerifiedOutputEquiv;
use verikernel::verify::numerics::check_numerics;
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
    let dir = std::env::temp_dir().join(format!("vk_num_err_{tag}_{}", std::process::id()));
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
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ptxas -arch=sm_120a failed for `{tag}`:\n{stderr}\n--- PTX ---\n{ptx}"
    );
    assert!(
        stderr.contains("0 bytes spill stores, 0 bytes spill loads"),
        "non-zero register spills for `{tag}`:\n{stderr}"
    );
}

fn ptx_f32_hex(val: f32) -> String {
    format!("0f{:08x}", val.to_bits())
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

fn dim_range_mult(min: u64, max: u64, mult: u64) -> DimBound {
    DimBound {
        min: Some(min),
        max: Some(max),
        eq: None,
        multiple_of: Some(mult),
    }
}

fn buf_param(
    name: &str,
    dtype: SpecDType,
    shape: &[&str],
    access: BufferAccess,
    vr: Option<(f64, f64)>,
    tol: Option<ErrorTolerance>,
) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_string(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_string()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: vr.map(|(min, max)| ValueRange { min, max }),
        tolerance: tol,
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

fn set_param_tolerance(spec: &mut OpSpec, param_name: &str, tol: Option<ErrorTolerance>) {
    let mut found = false;
    for p in &mut spec.params {
        if let ParamSpec::Buffer {
            name, tolerance, ..
        } = p
            && name == param_name
        {
            *tolerance = tol;
            found = true;
        }
    }
    assert!(
        found,
        "buffer param `{param_name}` not found in `{}`",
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
    }
}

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

fn f16_raw_bytes(bits: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() * 2);
    for &b in bits {
        out.extend_from_slice(&b.to_le_bytes());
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

fn f32_to_ue4m3_rn(v: f32) -> u8 {
    if v <= 0.0 {
        0x00
    } else {
        f32_to_e4m3_rn_satfinite(v) & 0x7f
    }
}

fn decode_float_bytes(bytes: &[u8], dtype: SpecDType) -> Vec<f64> {
    match dtype {
        SpecDType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect(),
        SpecDType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
            .collect(),
        SpecDType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
            .collect(),
        other => panic!("unexpected float output dtype `{other:?}`"),
    }
}

fn assert_dual_pass(label: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let rep = verify_ptx(
        ptx,
        spec,
        launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "`{label}` expected Dual (Z3 ∧ CVC5) Pass, got {:?}:\ndomains={:?}\nfailures={:#?}",
        rep.verdict,
        rep.domains,
        rep.failures
    );
}

fn assert_dual_tolerance_exceeded(label: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let rep = verify_ptx(
        ptx,
        spec,
        launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Fail,
        "`{label}` expected Fail (ErrorToleranceExceeded), got {:?}:\ndomains={:?}\nfailures={:#?}",
        rep.verdict,
        rep.domains,
        rep.failures
    );
    assert_eq!(
        rep.domain_status(Domain::Numerics),
        DomainStatus::Fail,
        "`{label}` expected Domain::Numerics Fail: {:#?}",
        rep.failures
    );
    assert!(
        rep.failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "ErrorToleranceExceeded"),
        "`{label}` expected ErrorToleranceExceeded diagnostic, got: {:#?}",
        rep.failures
    );
}

/// Runs `simulate_grid` and `eval_op_spec_with_magnitude`, returning the evaluated reference
/// outputs after strictly asserting `|sim - exact| <= abs_tol + rel_tol * ref_scale` for every
/// element of every writable float buffer declaring an effective `ErrorTolerance`.
fn assert_sim_within_certified_tolerance(
    label: &str,
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    concrete: &ConcreteInputs,
    sim_cfg: &SimConfig,
) -> BTreeMap<String, EvalOutputWithMagnitude> {
    let expected = eval_op_spec_with_magnitude(spec, concrete)
        .unwrap_or_else(|e| panic!("`{label}` eval_op_spec_with_magnitude failed: {e}"));
    let module = parse_ptx(ptx).unwrap_or_else(|e| panic!("`{label}` parse_ptx failed: {e:?}"));
    let sim_out = simulate_grid(&module, &launch.entry, sim_cfg)
        .unwrap_or_else(|e| panic!("`{label}` simulate_grid failed: {e:?}"));

    let mut checked_any = false;
    for p in &spec.params {
        if let ParamSpec::Buffer {
            name,
            dtype,
            access,
            ..
        } = p
            && matches!(access, BufferAccess::Out | BufferAccess::InOut)
            && dtype.is_float_or_quant()
            && let Some(tol) = spec.effective_tolerance(name)
        {
            checked_any = true;
            let got = decode_float_bytes(
                sim_out
                    .buffers
                    .get(name)
                    .unwrap_or_else(|| panic!("`{label}` missing sim buffer `{name}`")),
                *dtype,
            );
            let exp = expected
                .get(name)
                .unwrap_or_else(|| panic!("`{label}` missing spec eval output `{name}`"));
            assert_eq!(
                got.len(),
                exp.exact.len(),
                "`{label}` buffer `{name}` length mismatch"
            );
            assert_eq!(
                exp.exact.len(),
                exp.magnitude.len(),
                "`{label}` buffer `{name}` exact/magnitude length mismatch"
            );
            for (idx, (&g, (&ex, &mag))) in got
                .iter()
                .zip(exp.exact.iter().zip(exp.magnitude.iter()))
                .enumerate()
            {
                assert!(
                    g.is_finite() && ex.is_finite() && mag.is_finite(),
                    "`{label}` `{name}`[{idx}] non-finite: sim={g}, exact={ex}, mag={mag}"
                );
                let ref_scale = match tol.scale {
                    ToleranceScale::Exact => ex.abs(),
                    ToleranceScale::Magnitude => mag,
                };
                let allowed = tol.abs_tol + tol.rel_tol * ref_scale;
                let err = (g - ex).abs();
                assert!(
                    err <= allowed,
                    "SOUNDNESS VIOLATION in `{label}` `{name}`[{idx}]: sim={g:.10e}, exact={ex:.10e}, \
                     mag={mag:.10e}, |sim-exact|={err:.10e} > allowed={allowed:.10e} (tol={tol:?})"
                );
            }
        }
    }
    assert!(
        checked_any,
        "`{label}` had no writable float outputs with ErrorTolerance to verify"
    );
    expected
}

// ============================================================================
// Pointwise ToleranceScale::Exact Crossing Zero + 3-Point Concave Kink
// ============================================================================

#[test]
fn pointwise_exact_crossing_zero_and_three_point_concave_kink_boundary() {
    let make_spec = |tol: ErrorTolerance| {
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        OpSpec {
            op_name: "pointwise_affine_exact".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param(
                    "w",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param(
                    "b",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(tol),
            },
            math: vec![
                TensorNode::Pointwise {
                    out: "xw".to_string(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x".to_string(), "w".to_string()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "y".to_string(),
                    func: PointwiseOp::Add,
                    inputs: vec!["xw".to_string(), "b".to_string()],
                    const_f64: None,
                },
            ],
        }
    };

    let wrap_ptx = |entry: &str, body: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry {entry}(.param .u64 x, .param .u64 w, .param .u64 b, .param .u64 y)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [w];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
{body}
    st.global.f32 [%rd8], %f4;
    ret;
}}
"#
        )
    };

    let ptx_fma = wrap_ptx("k_fma_exact", "    fma.rn.f32 %f4, %f0, %f1, %f2;");
    let ptx_mul_add = wrap_ptx(
        "k_mul_add_kink",
        "    mul.rn.f32 %f3, %f0, %f1;\n    add.rn.f32 %f4, %f3, %f2;",
    );
    assert_ptxas_sm120a_zero_spills("ptw_fma", &ptx_fma);
    assert_ptxas_sm120a_zero_spills("ptw_mul_add", &ptx_mul_add);

    let launch_fma = simple_launch("k_fma_exact", ["1", "1", "1"], [32, 1, 1], 0);
    let launch_mul_add = simple_launch("k_mul_add_kink", ["1", "1", "1"], [32, 1, 1], 0);
    let u = 2.0_f64.powi(-24);
    let eta_pass = 2.0_f64.powi(-149);

    // (a) Single-rounding FMA crossing zero: exact_rel = 2^-24, exact_abs = 2^-150.
    //     Outward 96-bit dyadic rounding of `20 * 2^-24 + 2^-150` adds <= 2^-115; `abs_tol = 1e-12`
    //     with exact `rel_tol = 2^-24` certifies while `0.99 * 2^-24` fails.
    let fma_tol_pass = ErrorTolerance {
        abs_tol: 1e-12,
        rel_tol: u,
        scale: ToleranceScale::Exact,
    };
    let fma_spec_pass = make_spec(fma_tol_pass);
    assert_dual_pass(
        "pointwise_fma_exact_pass",
        &ptx_fma,
        &fma_spec_pass,
        &launch_fma,
    );

    let fma_spec_fail = make_spec(ErrorTolerance {
        abs_tol: eta_pass,
        rel_tol: 0.99 * u,
        scale: ToleranceScale::Exact,
    });
    assert_dual_tolerance_exceeded(
        "pointwise_fma_exact_fail",
        &ptx_fma,
        &fma_spec_fail,
        &launch_fma,
    );

    // (b) Separate mul + add has concave error curve `min(36u, 2u * s + 4u)` over `s in [0, 20]`,
    //     with interior kink at `s_kink ~ 16.0` strictly inside `(0, 20)`.
    //     With `abs_tol = 5u`:
    //     - At `s = 0`: `4u <= 5u` passes.
    //     - At `s = 20`: `36u <= 5u + 20 * 1.90u = 43u` passes.
    //     - At interior kink `s = 16`: `36u > 5u + 16 * 1.90u = 35.4u` -> MUST FAIL!
    //     - Raising `rel_tol` slightly above `31/16 * u = 1.9375u` (`1.96u`) passes all 3 points!
    let kink_tol_pass = ErrorTolerance {
        abs_tol: 5.0 * u,
        rel_tol: 1.96 * u,
        scale: ToleranceScale::Exact,
    };
    let kink_spec_pass = make_spec(kink_tol_pass);
    assert_dual_pass(
        "pointwise_concave_kink_pass",
        &ptx_mul_add,
        &kink_spec_pass,
        &launch_mul_add,
    );

    let kink_spec_fail = make_spec(ErrorTolerance {
        abs_tol: 5.0 * u,
        rel_tol: 1.90 * u,
        scale: ToleranceScale::Exact,
    });
    assert_dual_tolerance_exceeded(
        "pointwise_concave_kink_fail",
        &ptx_mul_add,
        &kink_spec_fail,
        &launch_mul_add,
    );

    // Concrete differential verification across boundary, exact zero-cancellation, near-kink,
    // and inexact fractional values.
    let mut x_vals = vec![0.0_f32; 32];
    let mut w_vals = vec![0.0_f32; 32];
    let mut b_vals = vec![0.0_f32; 32];
    let special: [(f32, f32, f32); 8] = [
        (4.0, 1.0, -4.0),                 // exact cancellation -> y* = 0
        (3.999_999_8, 1.0, -3.999_999_8), // near-max exact cancellation -> y* = 0
        (4.0, 4.0, 4.0),                  // right endpoint -> y* = 20
        (-4.0, 4.0, -4.0),                // negative endpoint -> y* = -20
        (4.0, 4.0, 0.0),                  // kink coordinate -> y* = 16
        (3.999_999_8, 3.999_999_8, -3.999_999_8),
        (3.333_333_3, -1.777_777_8, 3.925_926),
        (1.0e-4, 1.0e-4, -1.0e-8),
    ];
    for (i, &(xv, wv, bv)) in special.iter().enumerate() {
        x_vals[i] = xv;
        w_vals[i] = wv;
        b_vals[i] = bv;
    }
    for i in special.len()..32 {
        x_vals[i] = ((i as f32) * 0.37).sin() * 4.0;
        w_vals[i] = ((i as f32) * 0.53 + 0.4).cos() * 4.0;
        b_vals[i] = ((i as f32) * 0.29 - 1.1).sin() * 4.0;
    }

    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
    raw_buffers.insert("b".to_string(), f32_bytes(&b_vals));
    raw_buffers.insert("y".to_string(), vec![0u8; 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("n".to_string(), 32);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: BTreeMap::new(),
    };
    let sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        buffers: raw_buffers,
        ..Default::default()
    };

    let fma_eval = assert_sim_within_certified_tolerance(
        "pointwise_fma_exact_sim",
        &ptx_fma,
        &fma_spec_pass,
        &launch_fma,
        &concrete,
        &sim_cfg,
    );
    assert_eq!(fma_eval["y"].exact[0], 0.0);
    assert_sim_within_certified_tolerance(
        "pointwise_mul_add_kink_sim",
        &ptx_mul_add,
        &kink_spec_pass,
        &launch_mul_add,
        &concrete,
        &sim_cfg,
    );
}

// ============================================================================
// Magnitude Inflation Rejection: `(x + 1e9) - 1e9`
// ============================================================================

#[test]
fn magnitude_inflation_rejected_even_when_functional_passes() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let tol = ErrorTolerance {
        abs_tol: 0.0,
        rel_tol: 1e-4,
        scale: ToleranceScale::Magnitude,
    };
    let spec = OpSpec {
        op_name: "identity_magnitude_inflation".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
                None,
            ),
            buf_param("y", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(tol),
        },
        math: vec![TensorNode::Pointwise {
            out: "y".to_string(),
            func: PointwiseOp::Add,
            inputs: vec!["x".to_string()],
            const_f64: Some(0.0),
        }],
    };
    let big_hex = ptx_f32_hex(1.0e9_f32);
    let ptx = format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_mag_inflate(.param .u64 x, .param .u64 y)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    add.rn.f32 %f1, %f0, {big_hex};
    sub.rn.f32 %f2, %f1, {big_hex};
    st.global.f32 [%rd4], %f2;
    ret;
}}
"#
    );
    assert_ptxas_sm120a_zero_spills("mag_inflate", &ptx);
    let launch = simple_launch("k_mag_inflate", ["1", "1", "1"], [32, 1, 1], 0);
    let rep = verify_ptx(
        &ptx,
        &spec,
        &launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(rep.verdict, Verdict::Fail);
    assert_eq!(
        rep.domain_status(Domain::Functional),
        DomainStatus::Pass,
        "`(x + 1e9) - 1e9` must pass Domain::Functional under ExactAlgebraic: {:#?}",
        rep.failures
    );
    assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
    assert!(
        rep.failures.iter().any(|f| {
            f.domain == Domain::Numerics
                && f.code == "ErrorToleranceExceeded"
                && f.message.contains("inflates cancellation magnitude")
        }),
        "expected ErrorToleranceExceeded mentioning magnitude inflation, got: {:#?}",
        rep.failures
    );

    // Confirm via simulator that concrete error on `x = 0.25` loses all precision and exceeds tol.
    let mut x_vals = vec![0.25_f32; 32];
    x_vals[1] = -0.75;
    let mut buffers = BTreeMap::new();
    buffers.insert("x".to_string(), f32_bytes(&x_vals));
    buffers.insert("y".to_string(), vec![0u8; 32 * 4]);
    let module = parse_ptx(&ptx).expect("parse mag_inflate");
    let sim = simulate_grid(
        &module,
        "k_mag_inflate",
        &SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            buffers,
            ..Default::default()
        },
    )
    .expect("sim mag_inflate");
    let got = decode_float_bytes(&sim.buffers["y"], SpecDType::F32);
    assert!(
        (got[0] - 0.25).abs() > 0.2,
        "expected catastrophic cancellation on (0.25 + 1e9) - 1e9, got {}",
        got[0]
    );
}

// ============================================================================
// Fail-Closed Functional Gating for Quantitative Tolerances
// ============================================================================

#[test]
fn fail_closed_functional_gating_for_quantitative_tolerances() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let tol = ErrorTolerance {
        abs_tol: 1e-5,
        rel_tol: 1e-5,
        scale: ToleranceScale::Exact,
    };

    let spec_mul = OpSpec {
        op_name: "mul_gating".to_string(),
        dims: dims.clone(),
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-2.0, 2.0)),
                None,
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-2.0, 2.0)),
                None,
            ),
            buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(tol),
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Mul,
            inputs: vec!["x".to_string(), "y".to_string()],
            const_f64: None,
        }],
    };

    let make_bin_ptx = |entry: &str, op: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry {entry}(.param .u64 x, .param .u64 y, .param .u64 out)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    {op} %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
    ret;
}}
"#
        )
    };

    let ptx_mul = make_bin_ptx("k_gate_mul", "mul.rn.f32");
    let ptx_add = make_bin_ptx("k_gate_add", "add.rn.f32");
    assert_ptxas_sm120a_zero_spills("gate_mul", &ptx_mul);
    assert_ptxas_sm120a_zero_spills("gate_add", &ptx_add);
    let launch_mul = simple_launch("k_gate_mul", ["1", "1", "1"], [32, 1, 1], 0);
    let launch_add = simple_launch("k_gate_add", ["1", "1", "1"], [32, 1, 1], 0);

    // (a) `VerifyConfig::safety_only` on a kernel with `ErrorTolerance` MUST fail closed as
    //     `Verdict::Inconclusive` with `ToleranceRequiresFunctionalDomain` and ZERO hard failures.
    let rep_safety = verify_ptx(
        &ptx_mul,
        &spec_mul,
        &launch_mul,
        &VerifyConfig::safety_only(SolverMode::Dual),
    );
    assert_eq!(rep_safety.verdict, Verdict::Inconclusive);
    assert_eq!(
        rep_safety.domain_status(Domain::Functional),
        DomainStatus::Skipped
    );
    assert_eq!(
        rep_safety.domain_status(Domain::Numerics),
        DomainStatus::Inconclusive
    );
    assert!(
        !rep_safety
            .domains
            .values()
            .any(|&s| s == DomainStatus::Fail),
        "safety_only with ErrorTolerance must not mark any domain as Fail: {:?}",
        rep_safety.domains
    );
    assert!(
        rep_safety
            .failures
            .iter()
            .any(|d| d.domain == Domain::Numerics && d.code == "ToleranceRequiresFunctionalDomain"),
        "expected ToleranceRequiresFunctionalDomain diagnostic, got: {:#?}",
        rep_safety.failures
    );
    assert!(
        rep_safety
            .failures
            .iter()
            .all(|d| d.domain == Domain::Numerics && d.code == "ToleranceRequiresFunctionalDomain"),
        "expected zero non-inconclusive failure diagnostics, got: {:#?}",
        rep_safety.failures
    );

    // Direct `check_numerics` outcome inspection confirms `failures.is_empty()` and
    // `inconclusives` holds `ToleranceRequiresFunctionalDomain`.
    let parsed_mul = parse_ptx(&ptx_mul).expect("parse gate_mul");
    let lowered_mul = lower_entry_to_core(&parsed_mul, &spec_mul, &launch_mul).expect("lower");
    let num_outcome = check_numerics(
        &lowered_mul,
        &spec_mul,
        &launch_mul,
        &BTreeSet::new(),
        false,
        &BTreeMap::new(),
    );
    assert!(
        num_outcome.failures.is_empty(),
        "expected zero hard failures in NumericsOutcome when functional_ran=false, got: {:#?}",
        num_outcome.failures
    );
    assert!(
        num_outcome
            .inconclusives
            .iter()
            .any(|d| d.domain == Domain::Numerics && d.code == "ToleranceRequiresFunctionalDomain"),
        "expected ToleranceRequiresFunctionalDomain in inconclusives, got: {:#?}",
        num_outcome.inconclusives
    );

    // Enabling all domains certifies the exact same valid kernel, cross-checked via `simulate_grid`.
    assert_dual_pass("gate_mul_all_domains", &ptx_mul, &spec_mul, &launch_mul);
    let x_vals: Vec<f32> = (0..32)
        .map(|i| ((i as f32) * 0.23 - 1.5).sin() * 2.0)
        .collect();
    let y_vals: Vec<f32> = (0..32)
        .map(|i| ((i as f32) * 0.19 + 0.7).cos() * 2.0)
        .collect();
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("y".to_string(), f32_bytes(&y_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("n".to_string(), 32);
    assert_sim_within_certified_tolerance(
        "gate_mul_sim",
        &ptx_mul,
        &spec_mul,
        &launch_mul,
        &ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            ..Default::default()
        },
        &SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            ..Default::default()
        },
    );

    // (b) Wrong-expression PTX (`x + y` when OpSpec says `x * y`): MUST return `Verdict::Fail`
    //     with BOTH `Domain::Functional` `StoredExprMismatch` AND `Domain::Numerics`
    //     `ToleranceUnverifiedDueToFunctional`.
    let rep_wrong = verify_ptx(
        &ptx_add,
        &spec_mul,
        &launch_add,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(rep_wrong.verdict, Verdict::Fail);
    assert_eq!(
        rep_wrong.domain_status(Domain::Functional),
        DomainStatus::Fail
    );
    assert_eq!(
        rep_wrong.domain_status(Domain::Numerics),
        DomainStatus::Inconclusive
    );
    assert!(
        rep_wrong
            .failures
            .iter()
            .any(|f| f.domain == Domain::Functional && f.code == "StoredExprMismatch"),
        "expected StoredExprMismatch on wrong PTX, got: {:#?}",
        rep_wrong.failures
    );
    assert!(
        rep_wrong
            .failures
            .iter()
            .any(|f| f.domain == Domain::Numerics && f.code == "ToleranceUnverifiedDueToFunctional"),
        "expected ToleranceUnverifiedDueToFunctional on wrong PTX, got: {:#?}",
        rep_wrong.failures
    );

    // (c) Mid-DAG discontinuous OpSpec (`CastBf16` followed by `Mul`) under `ExactAlgebraic`:
    //     MUST return `Verdict::Inconclusive` with `ToleranceUnsupportedDiscontinuousSpec`.
    let spec_disc = OpSpec {
        op_name: "mid_dag_cast_bf16_mul".to_string(),
        dims,
        params: vec![
            buf_param(
                "x",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-2.0, 2.0)),
                None,
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-2.0, 2.0)),
                None,
            ),
            buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 0.1,
                rel_tol: 0.1,
                scale: ToleranceScale::Exact,
            }),
        },
        math: vec![
            TensorNode::Pointwise {
                out: "xb".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["x".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["xb".to_string(), "y".to_string()],
                const_f64: None,
            },
        ],
    };
    let ptx_disc = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_mid_cast(.param .u64 x, .param .u64 y, .param .u64 out)
{
    .reg .b16 %h<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f2, %h0;
    mul.rn.f32 %f3, %f2, %f1;
    st.global.f32 [%rd6], %f3;
    ret;
}
"#;
    assert_ptxas_sm120a_zero_spills("mid_dag_cast", ptx_disc);
    let launch_disc = simple_launch("k_mid_cast", ["1", "1", "1"], [32, 1, 1], 0);
    let rep_disc = verify_ptx(
        ptx_disc,
        &spec_disc,
        &launch_disc,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(rep_disc.verdict, Verdict::Inconclusive);
    assert_eq!(
        rep_disc.domain_status(Domain::Functional),
        DomainStatus::Pass
    );
    assert_eq!(
        rep_disc.domain_status(Domain::Numerics),
        DomainStatus::Inconclusive
    );
    assert!(
        rep_disc.failures.iter().any(|d| {
            d.domain == Domain::Numerics && d.code == "ToleranceUnsupportedDiscontinuousSpec"
        }),
        "expected ToleranceUnsupportedDiscontinuousSpec, got: {:#?}",
        rep_disc.failures
    );
}

// ============================================================================
// OpSpec Root CastBf16 Two-Sided Tie-Midpoint Straddling
// ============================================================================

#[test]
fn root_cast_bf16_two_sided_tie_midpoint_straddling() {
    // Non-dyadic exact constant `c_exact = 2 + 2/3`: its f32 representation `c_f32` rounds UP by
    // `+7.95e-8`, pushing `x + c_f32` across the `bf16` tie midpoint `1.0 + 2^-8 = 1.00390625`
    // while exact `x + c_exact` stays at/below the tie midpoint, causing `|sim - eval_op_spec|`
    // to jump by a full `1 bf16 ULP = 2^-7 = 2.0 * 2^-8`.
    let c_exact = 2.0_f64 + 2.0_f64 / 3.0_f64;
    let c_f32 = c_exact as f32;
    let c_hex = ptx_f32_hex(c_f32);

    let make_spec = |tol: ErrorTolerance| {
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        OpSpec {
            op_name: "root_cast_bf16_tie_straddle".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param("y", SpecDType::Bf16, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(tol),
            },
            math: vec![
                TensorNode::Pointwise {
                    out: "s".to_string(),
                    func: PointwiseOp::Add,
                    inputs: vec!["x".to_string()],
                    const_f64: Some(c_exact),
                },
                TensorNode::Pointwise {
                    out: "y".to_string(),
                    func: PointwiseOp::CastBf16,
                    inputs: vec!["s".to_string()],
                    const_f64: None,
                },
            ],
        }
    };

    let ptx = format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_root_bf16(.param .u64 x, .param .u64 y)
{{
    .reg .b16 %h<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    mul.wide.u32 %rd4, %r0, 2;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f0, [%rd3];
    add.rn.f32 %f1, %f0, {c_hex};
    cvt.rn.bf16.f32 %h0, %f1;
    st.global.b16 [%rd5], %h0;
    ret;
}}
"#
    );
    assert_ptxas_sm120a_zero_spills("root_cast_bf16", &ptx);
    let launch = simple_launch("k_root_bf16", ["1", "1", "1"], [32, 1, 1], 0);

    let half_bf16_ulp = 2.0_f64.powi(-8);
    let one_bf16_ulp = 2.0_f64.powi(-7);

    // 1. Unsound one-sided tolerance (`0.6 * 2^-8`) MUST be rejected (`ErrorToleranceExceeded`).
    let spec_unsound = make_spec(ErrorTolerance {
        abs_tol: 0.0,
        rel_tol: 0.6 * half_bf16_ulp,
        scale: ToleranceScale::Exact,
    });
    assert_dual_tolerance_exceeded("root_cast_bf16_unsound", &ptx, &spec_unsound, &launch);

    // 2. Sound two-sided tolerance (`2.1 * 2^-8`, `abs_tol = 1e-6`) MUST be certified.
    let sound_tol = ErrorTolerance {
        abs_tol: 1e-6,
        rel_tol: 2.1 * half_bf16_ulp,
        scale: ToleranceScale::Exact,
    };
    let spec_sound = make_spec(sound_tol);
    assert_dual_pass("root_cast_bf16_sound", &ptx, &spec_sound, &launch);

    // 3. Construct concrete inputs straddling bf16 tie midpoints (`1.0 + 2^-8 +/- eps` and
    //    `1.0 + 2^-9 +/- 1e-7` / `0.5 + 2^-9 +/- 1e-7`) and verify `|sim - eval_op_spec|` reaches
    //    a full `1 bf16 ULP = 2^-7` (`> 0.6 * 2^-8`) while remaining inside `sound_tol`.
    let mid_1 = 1.0_f64 + 2.0_f64.powi(-8);
    let mid_half = 0.5_f64 + 2.0_f64.powi(-9);
    let x_tie_1 = (mid_1 - c_exact) as f32;
    let x_tie_half = (mid_half - c_exact) as f32;

    let mut x_vals = Vec::with_capacity(32);
    // Straddle `1.0 + 2^-8` tie midpoint (adjacent f32 ULPs around `x_tie_1`).
    for delta in -4i32..=4 {
        let bits = (x_tie_1.to_bits() as i64 + i64::from(delta)) as u32;
        x_vals.push(f32::from_bits(bits));
    }
    // Straddle `1.0 + 2^-9 +/- 1e-7` neighborhood and `0.5 + 2^-9 +/- 1e-7` tie midpoint.
    let probe_targets = [
        1.0_f64 + 2.0_f64.powi(-9) - 1e-7,
        1.0_f64 + 2.0_f64.powi(-9),
        1.0_f64 + 2.0_f64.powi(-9) + 1e-7,
        mid_half - 1e-7,
        mid_half,
        mid_half + 1e-7,
    ];
    for &t in &probe_targets {
        x_vals.push((t - c_exact) as f32);
    }
    for delta in -2i32..=2 {
        let bits = (x_tie_half.to_bits() as i64 + i64::from(delta)) as u32;
        x_vals.push(f32::from_bits(bits));
    }
    while x_vals.len() < 32 {
        let i = x_vals.len();
        x_vals.push(((i as f32) * 0.41 - 1.2).sin() * 3.5);
    }

    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("y".to_string(), vec![0u8; 32 * 2]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("n".to_string(), 32);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        ..Default::default()
    };
    let sim_cfg = SimConfig {
        grid: [1, 1, 1],
        block: [32, 1, 1],
        buffers: raw_buffers,
        ..Default::default()
    };

    let expected = assert_sim_within_certified_tolerance(
        "root_cast_bf16_sim",
        &ptx,
        &spec_sound,
        &launch,
        &concrete,
        &sim_cfg,
    );
    let module = parse_ptx(&ptx).expect("parse root_cast_bf16");
    let sim = simulate_grid(&module, "k_root_bf16", &sim_cfg).expect("sim root_cast_bf16");
    let got = decode_float_bytes(&sim.buffers["y"], SpecDType::Bf16);

    let max_diff = got
        .iter()
        .zip(expected["y"].exact.iter())
        .map(|(&g, &e)| (g - e).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        (max_diff - one_bf16_ulp).abs() < 1e-12,
        "expected concrete tie-midpoint straddle error of 1 bf16 ULP ({one_bf16_ulp}), got {max_diff}"
    );
    let violates_unsound = got
        .iter()
        .zip(expected["y"].exact.iter())
        .any(|(&g, &e)| (g - e).abs() > 0.6 * half_bf16_ulp * e.abs());
    assert!(
        violates_unsound,
        "expected concrete input to empirically violate unsound 0.6 * 2^-8 tolerance"
    );
}

// ============================================================================
// All 4 Blackwell sm_120a mma.sync Kinds (BF16, MXFP8, F16, NVFP4)
// ============================================================================

#[test]
fn blackwell_sm120a_mma_all_four_kinds_magnitude_and_subnormal_anchor() {
    let exact_pure_rel = ErrorTolerance {
        abs_tol: 0.0,
        rel_tol: 1e-2,
        scale: ToleranceScale::Exact,
    };

    // Flagship `tiled_gemm_bf16` (`m16n8k16` bf16).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("tiled_gemm_bf16");
        set_param_range(&mut spec, "a", -4.0, 4.0);
        set_param_range(&mut spec, "b", -4.0, 4.0);

        spec.numerics.tolerance = Some(exact_pure_rel);
        assert_dual_tolerance_exceeded("bf16_mma_exact_cancel", &ptx, &spec, &launch);

        let mag_tol = ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        };
        spec.numerics.tolerance = Some(mag_tol);
        assert_dual_pass("bf16_mma_mag_pass", &ptx, &spec, &launch);

        let (m, n, k) = (32usize, 16usize, 32usize);
        let mut a_vals = vec![0.0_f32; m * k];
        let mut b_vals = vec![0.0_f32; n * k];
        for r in 0..m {
            for c in 0..k {
                a_vals[r * k + c] = if r == 0 {
                    if c % 2 == 0 { 2.015_625 } else { -2.015_625 }
                } else {
                    (((r * 17 + c * 11) as f32) * 0.13).sin() * 3.5
                };
            }
        }
        for r in 0..n {
            for c in 0..k {
                b_vals[r * k + c] = if r == 0 {
                    1.992_187_5
                } else {
                    (((r * 23 + c * 7) as f32) * 0.17).cos() * 3.5
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".to_string(), bf16_bytes(&a_vals));
        raw_buffers.insert("b".to_string(), bf16_bytes(&b_vals));
        raw_buffers.insert("c".to_string(), vec![0u8; m * n * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("M".to_string(), m);
        concrete_dims.insert("N".to_string(), n);
        concrete_dims.insert("K".to_string(), k);
        let eval = assert_sim_within_certified_tolerance(
            "bf16_mma_sim",
            &ptx,
            &spec,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [2, 2, 1],
                block: [32, 1, 1],
                smem_bytes: 8192,
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert!(
            eval["c"].exact[0] == 0.0 && eval["c"].magnitude[0] > 100.0,
            "expected orthogonal cancellation on bf16 MMA c[0,0]: exact={}, mag={}",
            eval["c"].exact[0],
            eval["c"].magnitude[0]
        );
    }

    // Flagship `block_scaled_gemm_mxfp8` (`m16n8k32` `e4m3` + `ue8m0`).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_mxfp8");
        set_param_range(&mut spec, "a_codes", -8.0, 8.0);
        set_param_range(&mut spec, "b_codes", -8.0, 8.0);
        set_param_range(&mut spec, "a_scales", 0.25, 4.0);
        set_param_range(&mut spec, "b_scales", 0.25, 4.0);

        spec.numerics.tolerance = Some(exact_pure_rel);
        assert_dual_tolerance_exceeded("mxfp8_mma_exact_cancel", &ptx, &spec, &launch);

        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-5,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        assert_dual_pass("mxfp8_mma_mag_pass", &ptx, &spec, &launch);

        let (m, n, k) = (32usize, 16usize, 32usize);
        let mut a_codes = vec![0u8; m * k];
        let mut b_codes = vec![0u8; n * k];
        let mut a_scales = vec![f32_to_ue8m0_rp_satfinite(1.0); m];
        let mut b_scales = vec![f32_to_ue8m0_rp_satfinite(1.0); n];
        for r in 0..m {
            a_scales[r] = f32_to_ue8m0_rp_satfinite(if r % 3 == 0 {
                2.0
            } else if r % 3 == 1 {
                0.5
            } else {
                1.0
            });
            for c in 0..k {
                let v = if r == 0 {
                    if c % 2 == 0 { 6.0 } else { -6.0 }
                } else {
                    (((r * 13 + c * 19) as f32) * 0.21).sin() * 6.0
                };
                a_codes[r * k + c] = f32_to_e4m3_rn_satfinite(v);
            }
        }
        for r in 0..n {
            b_scales[r] = f32_to_ue8m0_rp_satfinite(if r % 2 == 0 { 2.0 } else { 0.5 });
            for c in 0..k {
                let v = if r == 0 {
                    4.0
                } else {
                    (((r * 11 + c * 29) as f32) * 0.17).cos() * 6.0
                };
                b_codes[r * k + c] = f32_to_e4m3_rn_satfinite(v);
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a_codes".to_string(), a_codes);
        raw_buffers.insert("a_scales".to_string(), a_scales);
        raw_buffers.insert("b_codes".to_string(), b_codes);
        raw_buffers.insert("b_scales".to_string(), b_scales);
        raw_buffers.insert("c".to_string(), vec![0u8; m * n * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("M".to_string(), m);
        concrete_dims.insert("N".to_string(), n);
        concrete_dims.insert("K".to_string(), k);
        let eval = assert_sim_within_certified_tolerance(
            "mxfp8_mma_sim",
            &ptx,
            &spec,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [2, 2, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert!(
            eval["c"].exact[0] == 0.0 && eval["c"].magnitude[0] > 100.0,
            "expected orthogonal cancellation on MXFP8 MMA c[0,0]: exact={}, mag={}",
            eval["c"].exact[0],
            eval["c"].magnitude[0]
        );
    }

    // Synthetic F16 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` kernel + subnormal
    //     `f16` (`2^-24`) * large normal `f16` (`2^14`) BFMA alignment truncation test.
    {
        let (_dir, bf16_ptx, _, mut launch) = load_flagship_artifacts("tiled_gemm_bf16");
        let f16_ptx = bf16_ptx
            .replace("tiled_gemm_bf16", "tiled_gemm_f16")
            .replace(".f32.bf16.bf16.f32", ".f32.f16.f16.f32");
        launch.entry = "tiled_gemm_f16".to_string();
        assert_ptxas_sm120a_zero_spills("tiled_gemm_f16", &f16_ptx);

        let mut dims = BTreeMap::new();
        dims.insert("M".to_string(), dim_eq(32));
        dims.insert("N".to_string(), dim_eq(16));
        dims.insert("K".to_string(), dim_eq(32));
        let make_f16_spec = |tol: ErrorTolerance| OpSpec {
            op_name: "tiled_gemm_f16".to_string(),
            dims: dims.clone(),
            params: vec![
                buf_param(
                    "a",
                    SpecDType::F16,
                    &["M", "K"],
                    BufferAccess::In,
                    Some((-16_384.0, 16_384.0)),
                    None,
                ),
                buf_param(
                    "b",
                    SpecDType::F16,
                    &["N", "K"],
                    BufferAccess::In,
                    Some((-16_384.0, 16_384.0)),
                    None,
                ),
                buf_param(
                    "c",
                    SpecDType::F32,
                    &["M", "N"],
                    BufferAccess::Out,
                    None,
                    None,
                ),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(tol),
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

        // Pure relative `Exact` rejects cancellation.
        assert_dual_tolerance_exceeded(
            "f16_mma_exact_cancel",
            &f16_ptx,
            &make_f16_spec(exact_pure_rel),
            &launch,
        );

        // Pure relative `Magnitude` (`abs_tol = 0.0`) MUST ALSO be rejected because subnormal
        // `f16` inputs anchor BFMA alignment at `in_emin = -14`, adding `~5.07e-7` per step!
        assert_dual_tolerance_exceeded(
            "f16_mma_subnormal_anchor_required",
            &f16_ptx,
            &make_f16_spec(ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 1e-5,
                scale: ToleranceScale::Magnitude,
            }),
            &launch,
        );

        // Sound `Magnitude` tolerance accounting for `2 * sub_abs ~ 1.02e-6` certifies!
        let f16_mag_tol = ErrorTolerance {
            abs_tol: 2e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        };
        let f16_spec_pass = make_f16_spec(f16_mag_tol);
        assert_dual_pass("f16_mma_mag_pass", &f16_ptx, &f16_spec_pass, &launch);

        let (m, n, k) = (32usize, 16usize, 32usize);
        let mut a_bits = vec![0u16; m * k];
        let mut b_bits = vec![0u16; n * k];

        // Row 0 x Col 0: exact orthogonal cancellation (`y* == 0`, `M* > 0`).
        let f16_pos2 = f32_to_f16_rn(2.0);
        let f16_neg2 = f32_to_f16_rn(-2.0);
        let f16_pos3 = f32_to_f16_rn(3.0);
        for c in 0..k {
            a_bits[c] = if c % 2 == 0 { f16_pos2 } else { f16_neg2 };
            b_bits[c] = f16_pos3;
        }

        // Row 1 x Col 1: subnormal `f16` (`2^-24` = 0x0001) * large normal `f16` (`2^14` = 0x7400)
        // paired with small normal terms (`2^-14` = 0x0400 * `2^-12` = 0x0c00 = `2^-26`).
        // The unnormalized subnormal product anchors `e_max = -14 + 14 = 0`, truncating `2^-26`
        // (relative error `2^-16 ~ 1.53e-5 > 1e-5`!) while staying strictly inside `2e-6 + 1e-5*M*`.
        let sub_2m24: u16 = 0x0001; // 2^-24
        let norm_2p14: u16 = 0x7400; // 2^14 = 16384.0
        let norm_2m14: u16 = 0x0400; // 2^-14
        let norm_2m12: u16 = 0x0c00; // 2^-12
        a_bits[k] = sub_2m24;
        b_bits[k] = norm_2p14;
        for c in 1..16 {
            a_bits[k + c] = norm_2m14;
            b_bits[k + c] = norm_2m12;
        }

        // Populate remaining rows/cols with mixed-scale bounded f16 values.
        for r in 2..m {
            for c in 0..k {
                let v = (((r * 19 + c * 7) as f32) * 0.13).sin() * 8.0;
                a_bits[r * k + c] = f32_to_f16_rn(v);
            }
        }
        for r in 2..n {
            for c in 0..k {
                let v = (((r * 11 + c * 23) as f32) * 0.17).cos() * 8.0;
                b_bits[r * k + c] = f32_to_f16_rn(v);
            }
        }

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".to_string(), f16_raw_bytes(&a_bits));
        raw_buffers.insert("b".to_string(), f16_raw_bytes(&b_bits));
        raw_buffers.insert("c".to_string(), vec![0u8; m * n * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("M".to_string(), m);
        concrete_dims.insert("N".to_string(), n);
        concrete_dims.insert("K".to_string(), k);
        let sim_cfg = SimConfig {
            grid: [2, 2, 1],
            block: [32, 1, 1],
            smem_bytes: 8192,
            buffers: raw_buffers.clone(),
            ..Default::default()
        };
        let eval = assert_sim_within_certified_tolerance(
            "f16_mma_sim",
            &f16_ptx,
            &f16_spec_pass,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers,
                ..Default::default()
            },
            &sim_cfg,
        );
        assert!(
            eval["c"].exact[0] == 0.0 && eval["c"].magnitude[0] > 100.0,
            "expected orthogonal cancellation on f16 MMA c[0,0]"
        );

        // Verify the subnormal alignment anchor genuinely causes truncation at `c[1, 1]`.
        let module = parse_ptx(&f16_ptx).expect("parse f16 mma");
        let sim = simulate_grid(&module, "tiled_gemm_f16", &sim_cfg).expect("sim f16 mma");
        let got_c = decode_float_bytes(&sim.buffers["c"], SpecDType::F32);
        let idx_sub = n + 1; // row 1, col 1
        let sub_err = (got_c[idx_sub] - eval["c"].exact[idx_sub]).abs();
        let sub_mag = eval["c"].magnitude[idx_sub];
        assert!(
            sub_err > 1e-5 * sub_mag,
            "expected f16 subnormal BFMA anchor error ({sub_err:.3e}) to exceed pure 1e-5*M* ({:.3e})",
            1e-5 * sub_mag
        );
        assert!(
            sub_err <= f16_mag_tol.abs_tol + f16_mag_tol.rel_tol * sub_mag,
            "f16 subnormal BFMA error exceeded statically certified bound"
        );
    }

    // Flagship `block_scaled_gemm_nvfp4` (`m16n8k64` `e2m1x2` + `ue4m3` + `tensor_scale`).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_nvfp4");
        set_param_range(&mut spec, "a_scales", 0.0, 4.0);
        set_param_range(&mut spec, "b_scales", 0.0, 4.0);
        set_param_range(&mut spec, "tensor_scale", -4.0, 4.0);

        spec.numerics.tolerance = Some(exact_pure_rel);
        assert_dual_tolerance_exceeded("nvfp4_mma_exact_cancel", &ptx, &spec, &launch);

        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        assert_dual_pass("nvfp4_mma_mag_pass", &ptx, &spec, &launch);

        let (m, n, k_bytes) = (32usize, 16usize, 32usize);
        let mut a_codes = vec![0u8; m * k_bytes];
        let mut b_codes = vec![0u8; n * k_bytes];
        let a_scales = vec![f32_to_ue4m3_rn(1.5); m * 4];
        let b_scales = vec![f32_to_ue4m3_rn(1.25); n * 4];
        let pos3 = f32_to_e2m1_rn_satfinite(3.0) & 0x0f;
        let neg3 = f32_to_e2m1_rn_satfinite(-3.0) & 0x0f;
        let pos2 = f32_to_e2m1_rn_satfinite(2.0) & 0x0f;
        for r in 0..m {
            for cb in 0..k_bytes {
                a_codes[r * k_bytes + cb] = if r == 0 {
                    // Alternating +3.0 (lo nibble) and -3.0 (hi nibble) -> cancels against constant b[0,*].
                    pos3 | (neg3 << 4)
                } else {
                    let lo = ((r * 7 + cb * 3) % 16) as u8;
                    let hi = ((r * 5 + cb * 11) % 16) as u8;
                    lo | (hi << 4)
                };
            }
        }
        for r in 0..n {
            for cb in 0..k_bytes {
                b_codes[r * k_bytes + cb] = if r == 0 {
                    pos2 | (pos2 << 4)
                } else {
                    let lo = ((r * 13 + cb * 5) % 16) as u8;
                    let hi = ((r * 9 + cb * 7) % 16) as u8;
                    lo | (hi << 4)
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a_codes".to_string(), a_codes);
        raw_buffers.insert("a_scales".to_string(), a_scales);
        raw_buffers.insert("b_codes".to_string(), b_codes);
        raw_buffers.insert("b_scales".to_string(), b_scales);
        raw_buffers.insert("tensor_scale".to_string(), f32_bytes(&[-1.75_f32]));
        raw_buffers.insert("c".to_string(), vec![0u8; m * n * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("M".to_string(), m);
        concrete_dims.insert("N".to_string(), n);
        concrete_dims.insert("K_bytes".to_string(), k_bytes);
        let eval = assert_sim_within_certified_tolerance(
            "nvfp4_mma_sim",
            &ptx,
            &spec,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [2, 2, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert!(
            eval["c"].exact[0] == 0.0 && eval["c"].magnitude[0] > 100.0,
            "expected orthogonal cancellation on NVFP4 MMA c[0,0]: exact={}, mag={}",
            eval["c"].exact[0],
            eval["c"].magnitude[0]
        );
    }
}

// ============================================================================
// RMSNorm (D = 32 Warp-Reduced AND D = 256 Looped)
// ============================================================================

#[test]
fn rmsnorm_warp_reduced_d32_and_looped_d256_exact_and_square_dominance() {
    let eps = 1.0e-6_f64;
    let eps_hex = ptx_f32_hex(eps as f32);

    // `D = 32` warp-reduced RMSNorm with `eps = 1e-6`, `x in [-10, 10]`.
    {
        let make_spec_d32 = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_range(1, 16));
            dims.insert("cols".to_string(), dim_eq(32));
            OpSpec {
                op_name: "rmsnorm_d32".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::In,
                        Some((-10.0, 10.0)),
                        None,
                    ),
                    buf_param(
                        "y",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_rows", "rows"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Reduce {
                        out: "ms".to_string(),
                        input: "x".to_string(),
                        kind: ReduceKind::MeanSq,
                        eps: Some(eps),
                        axis: Some(1),
                        keepdims: true,
                    },
                    TensorNode::Pointwise {
                        out: "inv_rms".to_string(),
                        func: PointwiseOp::Rsqrt,
                        inputs: vec!["ms".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "y".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "inv_rms".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        // Separate `mul` + `add` propagates square-dominance `x_i^2 <= S` into `|x_i * rsqrt| <= sqrt(32)`.
        let inv_32_hex = ptx_f32_hex(1.0_f32 / 32.0_f32);
        let ptx_d32 = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry rmsnorm_d32(.param .u64 x, .param .u64 y, .param .u32 n_rows)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd2, %r1, 128;
    mad.wide.u32 %rd3, %r2, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    mul.rn.f32 %f3, %f1, {inv_32_hex};
    add.rn.f32 %f4, %f3, {eps_hex};
    rsqrt.approx.f32 %f5, %f4;
    mul.rn.f32 %f6, %f0, %f5;
    st.global.f32 [%rd5], %f6;
L_DONE:
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills("rmsnorm_d32", &ptx_d32);
        let launch_d32 = simple_launch("rmsnorm_d32", ["rows", "1", "1"], [32, 1, 1], 0);

        // (a) Relative tolerance (`rel_tol > 0`).
        let spec_rel = make_spec_d32(ErrorTolerance {
            abs_tol: 1e-7,
            rel_tol: 1e-5,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass("rmsnorm_d32_rel", &ptx_d32, &spec_rel, &launch_d32);

        // (b) Tight pure `abs_tol` (`rel_tol = 0.0`): ONLY certifiable because square-dominance
        //     proves `|x_i * rsqrt(S/32 + 1e-6)| <= sqrt(32) ~ 5.66` rather than `10 / 1e-3 = 1e4`!
        let spec_abs = make_spec_d32(ErrorTolerance {
            abs_tol: 2e-5,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass("rmsnorm_d32_pure_abs", &ptx_d32, &spec_abs, &launch_d32);

        // Differential simulation checks at `x = 0`, tiny `x = 1e-4`, `x = 10`, and sparse spike.
        let rows = 4usize;
        let mut x_vals = vec![0.0_f32; rows * 32];
        // Row 0: all zeros (`x = 0.0`).
        // Row 1: tiny `x = +/- 1e-4`.
        for c in 0..32 {
            x_vals[32 + c] = if c % 2 == 0 { 1.0e-4 } else { -1.0e-4 };
        }
        // Row 2: large `x = +/- 10.0`.
        for c in 0..32 {
            x_vals[2 * 32 + c] = if c % 3 == 0 { -10.0 } else { 10.0 };
        }
        // Row 3: single-element spike (`x[0] = 10.0`, rest `0.0`, saturating `|y_0| ~ sqrt(32)`).
        x_vals[3 * 32] = 10.0;

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("y".to_string(), vec![0u8; rows * 32 * 4]);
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
        let sim_cfg = SimConfig {
            grid: [rows as u32, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            scalars: scalars_u64,
            ..Default::default()
        };
        assert_sim_within_certified_tolerance(
            "rmsnorm_d32_rel_sim",
            &ptx_d32,
            &spec_rel,
            &launch_d32,
            &concrete,
            &sim_cfg,
        );
        assert_sim_within_certified_tolerance(
            "rmsnorm_d32_abs_sim",
            &ptx_d32,
            &spec_abs,
            &launch_d32,
            &concrete,
            &sim_cfg,
        );
    }

    // `D = 256` looped RMSNorm (32 threads x 8 iterations) with `eps = 1e-6`, `x in [-10, 10]`.
    {
        let make_spec_d256 = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_range(1, 16));
            dims.insert("cols".to_string(), dim_eq(256));
            OpSpec {
                op_name: "rmsnorm_d256_looped".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::In,
                        Some((-10.0, 10.0)),
                        None,
                    ),
                    buf_param(
                        "y",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_rows", "rows"),
                    scalar_dim("n_cols", "cols"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Reduce {
                        out: "ms".to_string(),
                        input: "x".to_string(),
                        kind: ReduceKind::MeanSq,
                        eps: Some(eps),
                        axis: Some(1),
                        keepdims: true,
                    },
                    TensorNode::Pointwise {
                        out: "inv_rms".to_string(),
                        func: PointwiseOp::Rsqrt,
                        inputs: vec!["ms".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "y".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "inv_rms".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        let inv_256_hex = ptx_f32_hex(1.0_f32 / 256.0_f32);
        let mut ptx_d256 = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry rmsnorm_d256_looped(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n_rows,
    .param .u32 n_cols
)
{{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n_rows];
    ld.param.u32 %r7, [n_cols];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd2, %r1, 1024;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r3, 0;
L_SUM:
    setp.ge.u32 %p1, %r3, %r7;
    @%p1 bra L_SUM_END;
    add.u32 %r4, %r3, %r2;
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];
    mul.rn.f32 %f2, %f1, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff;
    add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 8, 31, 0xffffffff;
    add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 4, 31, 0xffffffff;
    add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff;
    add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f0, %f0, %f2;
    add.u32 %r3, %r3, 32;
    bra L_SUM;
L_SUM_END:
    mul.rn.f32 %f4, %f0, {inv_256_hex};
    add.rn.f32 %f5, %f4, {eps_hex};
    rsqrt.approx.f32 %f6, %f5;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd3, %rd7;
    add.u64 %rd9, %rd4, %rd7;
"#
        );
        for k in 0..8 {
            let byte_off = k * 128;
            let _ = writeln!(
                ptx_d256,
                "    ld.global.f32 %f7, [%rd8 + {byte_off}];\n    mul.rn.f32 %f8, %f7, %f6;\n    st.global.f32 [%rd9 + {byte_off}], %f8;"
            );
        }
        ptx_d256.push_str("L_DONE:\n    ret;\n}\n");
        assert_ptxas_sm120a_zero_spills("rmsnorm_d256_looped", &ptx_d256);
        let launch_d256 = simple_launch("rmsnorm_d256_looped", ["rows", "1", "1"], [32, 1, 1], 0);

        let spec_rel = make_spec_d256(ErrorTolerance {
            abs_tol: 1e-7,
            rel_tol: 1e-5,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass("rmsnorm_d256_rel", &ptx_d256, &spec_rel, &launch_d256);

        let spec_abs = make_spec_d256(ErrorTolerance {
            abs_tol: 2e-2,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass("rmsnorm_d256_pure_abs", &ptx_d256, &spec_abs, &launch_d256);

        let rows = 4usize;
        let mut x_vals = vec![0.0_f32; rows * 256];
        // Row 0: all zeros (`x = 0.0`).
        // Row 1: tiny `x = +/- 1e-4`.
        for c in 0..256 {
            x_vals[256 + c] = if c % 2 == 0 { 1.0e-4 } else { -1.0e-4 };
        }
        // Row 2: large `x = +/- 10.0`.
        for c in 0..256 {
            x_vals[2 * 256 + c] = if c % 5 == 0 { -10.0 } else { 10.0 };
        }
        // Row 3: single-element spike (`x[0] = 10.0`, rest `0.0`).
        x_vals[3 * 256] = 10.0;

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("y".to_string(), vec![0u8; rows * 256 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("rows".to_string(), rows);
        concrete_dims.insert("cols".to_string(), 256);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_rows".to_string(), rows as u64);
        scalars_u64.insert("n_cols".to_string(), 256);
        let concrete = ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        };
        let sim_cfg = SimConfig {
            grid: [rows as u32, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            scalars: scalars_u64,
            ..Default::default()
        };
        assert_sim_within_certified_tolerance(
            "rmsnorm_d256_rel_sim",
            &ptx_d256,
            &spec_rel,
            &launch_d256,
            &concrete,
            &sim_cfg,
        );
        assert_sim_within_certified_tolerance(
            "rmsnorm_d256_abs_sim",
            &ptx_d256,
            &spec_abs,
            &launch_d256,
            &concrete,
            &sim_cfg,
        );
    }
}

// ============================================================================
// Nonlinear Activations: SiLU / SwiGLU ([-80, 80] and [-1000, 1000]) & GeLU-tanh
// ============================================================================

#[test]
fn nonlinear_activations_swiglu_wide_ex2_inf_and_gelu_tanh() {
    // SwiGLU on `[-80, 80]` AND wide `[-1000, 1000]` (exercising `+Inf` `1/(1 + ex2)` branch).
    {
        let make_swiglu_spec = |bound: f64, tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "swiglu_error_bound".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "gate",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((-bound, bound)),
                        None,
                    ),
                    buf_param(
                        "up",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((-bound, bound)),
                        None,
                    ),
                    buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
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
            }
        };

        let log2e_hex = ptx_f32_hex(std::f64::consts::LOG2_E as f32);
        let ptx_swiglu = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_swiglu_err(.param .u64 gate, .param .u64 up, .param .u64 out)
{{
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
    mul.rn.f32 %f3, %f2, {log2e_hex};
    ex2.approx.f32 %f4, %f3;
    add.rn.f32 %f5, %f4, 0f3f800000;
    div.rn.f32 %f6, %f0, %f5;
    mul.rn.f32 %f7, %f6, %f1;
    st.global.f32 [%rd6], %f7;
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills("swiglu_err", &ptx_swiglu);
        let launch = simple_launch("k_swiglu_err", ["1", "1", "1"], [32, 1, 1], 0);

        let spec_80 = make_swiglu_spec(
            80.0,
            ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 2e-5,
                scale: ToleranceScale::Exact,
            },
        );
        assert_dual_pass("swiglu_80", &ptx_swiglu, &spec_80, &launch);

        let spec_1000 = make_swiglu_spec(
            1000.0,
            ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 2e-4,
                scale: ToleranceScale::Exact,
            },
        );
        assert_dual_pass("swiglu_1000_ex2_inf", &ptx_swiglu, &spec_1000, &launch);

        // Differential checks for `[-80, 80]`.
        let mut gate_80 = vec![0.0_f32; 32];
        let mut up_80 = vec![0.0_f32; 32];
        let probes_80 = [-80.0_f32, -40.0, -10.0, -1.0, 0.0, 1.0, 10.0, 80.0];
        for (i, &g) in probes_80.iter().enumerate() {
            gate_80[i] = g;
            up_80[i] = if i % 2 == 0 { 80.0 } else { -79.5 };
        }
        for i in probes_80.len()..32 {
            gate_80[i] = ((i as f32) * 0.43 - 1.0).sin() * 80.0;
            up_80[i] = ((i as f32) * 0.29 + 0.5).cos() * 80.0;
        }
        let mut bufs_80 = BTreeMap::new();
        bufs_80.insert("gate".to_string(), f32_bytes(&gate_80));
        bufs_80.insert("up".to_string(), f32_bytes(&up_80));
        bufs_80.insert("out".to_string(), vec![0u8; 32 * 4]);
        let mut dims_32 = BTreeMap::new();
        dims_32.insert("n".to_string(), 32);
        assert_sim_within_certified_tolerance(
            "swiglu_80_sim",
            &ptx_swiglu,
            &spec_80,
            &launch,
            &ConcreteInputs {
                dims: dims_32.clone(),
                raw_buffers: bufs_80.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: bufs_80,
                ..Default::default()
            },
        );

        // Differential checks for wide `[-1000, 1000]` including `+Inf` `ex2` overflow inputs.
        let mut gate_1000 = vec![0.0_f32; 32];
        let mut up_1000 = vec![0.0_f32; 32];
        let probes_1000 = [
            -1000.0_f32,
            -250.0,
            -89.0,
            -88.7,
            -50.0,
            -1.0,
            0.0,
            1.0,
            88.7,
            500.0,
            1000.0,
        ];
        for (i, &g) in probes_1000.iter().enumerate() {
            gate_1000[i] = g;
            up_1000[i] = if i % 2 == 0 { 1000.0 } else { -999.0 };
        }
        for i in probes_1000.len()..32 {
            gate_1000[i] = ((i as f32) * 0.31 - 0.8).sin() * 1000.0;
            up_1000[i] = ((i as f32) * 0.47 + 0.2).cos() * 1000.0;
        }
        let mut bufs_1000 = BTreeMap::new();
        bufs_1000.insert("gate".to_string(), f32_bytes(&gate_1000));
        bufs_1000.insert("up".to_string(), f32_bytes(&up_1000));
        bufs_1000.insert("out".to_string(), vec![0u8; 32 * 4]);
        assert_sim_within_certified_tolerance(
            "swiglu_1000_sim",
            &ptx_swiglu,
            &spec_1000,
            &launch,
            &ConcreteInputs {
                dims: dims_32,
                raw_buffers: bufs_1000.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: bufs_1000,
                ..Default::default()
            },
        );
    }

    // `GeLU`-tanh (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`) on `[-10, 10]`.
    {
        let k_sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt();
        let k_cubic = 0.044_715_f64;
        let k0_hex = ptx_f32_hex(k_sqrt_2_over_pi as f32);
        let k1_hex = ptx_f32_hex(k_cubic as f32);

        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        let spec_gelu = OpSpec {
            op_name: "gelu_tanh_approx".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-10.0, 10.0)),
                    None,
                ),
                buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 4e-3,
                    rel_tol: 1e-3,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![
                TensorNode::Pointwise {
                    out: "x2".to_string(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x".to_string(), "x".to_string()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "x3".to_string(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["x2".to_string(), "x".to_string()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "cx3".to_string(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["x3".to_string()],
                    const_f64: Some(k_cubic),
                },
                TensorNode::Pointwise {
                    out: "poly".to_string(),
                    func: PointwiseOp::Add,
                    inputs: vec!["x".to_string(), "cx3".to_string()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "arg".to_string(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["poly".to_string()],
                    const_f64: Some(k_sqrt_2_over_pi),
                },
                TensorNode::Pointwise {
                    out: "th".to_string(),
                    func: PointwiseOp::Tanh,
                    inputs: vec!["arg".to_string()],
                    const_f64: None,
                },
                TensorNode::Pointwise {
                    out: "one_p".to_string(),
                    func: PointwiseOp::Add,
                    inputs: vec!["th".to_string()],
                    const_f64: Some(1.0),
                },
                TensorNode::Pointwise {
                    out: "hx".to_string(),
                    func: PointwiseOp::Scale,
                    inputs: vec!["x".to_string()],
                    const_f64: Some(0.5),
                },
                TensorNode::Pointwise {
                    out: "out".to_string(),
                    func: PointwiseOp::Mul,
                    inputs: vec!["hx".to_string(), "one_p".to_string()],
                    const_f64: None,
                },
            ],
        };

        // Horner form `x * (1 + 0.044715 * x^2)` avoids inner cancellation, then feeds `tanh`
        // bounded-derivative transfer `0.5 * r + alpha` without `x^3` blowup.
        let ptx_gelu = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_gelu_tanh(.param .u64 x, .param .u64 out)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.rn.f32 %f1, %f0, %f0;
    fma.rn.f32 %f2, %f1, {k1_hex}, 0f3f800000;
    mul.rn.f32 %f3, %f0, %f2;
    mul.rn.f32 %f4, %f3, {k0_hex};
    tanh.approx.f32 %f5, %f4;
    add.rn.f32 %f6, %f5, 0f3f800000;
    mul.rn.f32 %f7, %f0, 0f3f000000;
    mul.rn.f32 %f8, %f7, %f6;
    st.global.f32 [%rd4], %f8;
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills("gelu_tanh", &ptx_gelu);
        let launch_gelu = simple_launch("k_gelu_tanh", ["1", "1", "1"], [32, 1, 1], 0);
        assert_dual_pass("gelu_tanh_pass", &ptx_gelu, &spec_gelu, &launch_gelu);

        let mut x_vals = vec![0.0_f32; 32];
        let probes = [
            -10.0_f32, -5.0, -3.0, -1.5, -0.75, -0.1, 0.0, 0.1, 0.75, 1.5, 3.0, 5.0, 10.0,
        ];
        for (i, &v) in probes.iter().enumerate() {
            x_vals[i] = v;
        }
        for (i, slot) in x_vals.iter_mut().enumerate().skip(probes.len()) {
            *slot = ((i as f32) * 0.39 - 0.5).sin() * 10.0;
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("n".to_string(), 32);
        assert_sim_within_certified_tolerance(
            "gelu_tanh_sim",
            &ptx_gelu,
            &spec_gelu,
            &launch_gelu,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
    }
}

// ============================================================================
// RoPE Trig Domain, Flagship causal_conv1d_pdl, and Split-K red.global.add
// ============================================================================

#[test]
fn rope_trig_domain_flagship_causal_conv1d_and_split_k_atomic_add() {
    // RoPE (`sin.approx.f32` / `cos.approx.f32`): passes on `[-6.0, 6.0]` and fails
    //     `ErrorToleranceExceeded` on wide `[-50.0, 50.0]`.
    {
        let make_rope_spec = |angle_max: f64| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_range(1, 16));
            dims.insert("head_dim".to_string(), dim_eq(64));
            OpSpec {
                op_name: "rope_error_bound".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["rows", "head_dim"],
                        BufferAccess::In,
                        Some((-4.0, 4.0)),
                        None,
                    ),
                    buf_param(
                        "theta",
                        SpecDType::F32,
                        &["rows", "head_dim / 2"],
                        BufferAccess::In,
                        Some((-angle_max, angle_max)),
                        None,
                    ),
                    buf_param(
                        "out",
                        SpecDType::F32,
                        &["rows", "head_dim"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_rows", "rows"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(ErrorTolerance {
                        abs_tol: 2e-5,
                        rel_tol: 1e-5,
                        scale: ToleranceScale::Exact,
                    }),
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
            }
        };

        let ptx_rope = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry rope_err(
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
    mul.rn.f32 %f5, %f0, %f3;
    mul.rn.f32 %f6, %f1, %f4;
    sub.rn.f32 %f7, %f5, %f6;
    mul.rn.f32 %f8, %f0, %f4;
    fma.rn.f32 %f9, %f1, %f3, %f8;
    st.global.f32 [%rd10], %f7;
    st.global.f32 [%rd11], %f9;
L_DONE:
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("rope_err", ptx_rope);
        let launch_rope = simple_launch("rope_err", ["rows", "1", "1"], [32, 1, 1], 0);

        let spec_narrow = make_rope_spec(6.0);
        assert_dual_pass("rope_narrow_pass", ptx_rope, &spec_narrow, &launch_rope);

        let spec_wide = make_rope_spec(50.0);
        assert_dual_tolerance_exceeded("rope_wide_fail", ptx_rope, &spec_wide, &launch_rope);

        let rows = 3usize;
        let mut x_vals = vec![0.0_f32; rows * 64];
        let mut th_vals = vec![0.0_f32; rows * 32];
        for r in 0..rows {
            for c in 0..32 {
                x_vals[r * 64 + c] = if r == 0 && c == 0 {
                    4.0
                } else {
                    (((r * 31 + c * 13) as f32) * 0.19).sin() * 4.0
                };
                x_vals[r * 64 + 32 + c] = if r == 0 && c == 0 {
                    4.0
                } else {
                    (((r * 29 + c * 17) as f32) * 0.23).cos() * 4.0
                };
                th_vals[r * 32 + c] = match (r, c) {
                    (0, 0) => std::f32::consts::FRAC_PI_4, // x0*cos - x1*sin cancels near 0
                    (0, 1) => -6.0,
                    (0, 2) => 6.0,
                    (0, 3) => 0.0,
                    _ => (((r * 19 + c * 7) as f32) * 0.27).sin() * 6.0,
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("theta".to_string(), f32_bytes(&th_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; rows * 64 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("rows".to_string(), rows);
        concrete_dims.insert("head_dim".to_string(), 64);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_rows".to_string(), rows as u64);
        assert_sim_within_certified_tolerance(
            "rope_narrow_sim",
            ptx_rope,
            &spec_narrow,
            &launch_rope,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [rows as u32, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
    }

    // Flagship `causal_conv1d_pdl` with `ErrorTolerance` (`ToleranceScale::Magnitude` on `y`).
    {
        let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("causal_conv1d_pdl");
        set_param_range(&mut spec, "state_inout", -16.0, 16.0);
        set_param_range(&mut spec, "x", -16.0, 16.0);
        set_param_range(&mut spec, "w", -4.0, 4.0);
        set_param_tolerance(
            &mut spec,
            "y",
            Some(ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Magnitude,
            }),
        );
        assert_dual_pass("causal_conv1d_pdl_mag", &ptx, &spec, &launch);

        let tokens = 5usize;
        let slots = 6usize;
        let mut state_vals = vec![0.0_f32; slots * 32];
        let mut x_vals = vec![0.0_f32; tokens * 32];
        let mut w_vals = vec![0.0_f32; 32 * 2];
        for ch in 0..32 {
            w_vals[ch * 2] = if ch == 0 {
                2.5
            } else {
                ((ch as f32) * 0.23).sin() * 3.5
            };
            w_vals[ch * 2 + 1] = if ch == 0 {
                2.5
            } else {
                ((ch as f32) * 0.31 + 0.4).cos() * 3.5
            };
        }
        for s in 0..slots {
            for ch in 0..32 {
                state_vals[s * 32 + ch] = if s == 3 && ch == 0 {
                    12.0
                } else {
                    (((s * 17 + ch) as f32) * 0.19).sin() * 14.0
                };
            }
        }
        for t in 0..tokens {
            for ch in 0..32 {
                x_vals[t * 32 + ch] = if t == 3 && ch == 0 {
                    -12.0 // cancels w0*state[3,0] + w1*x[3,0] = 2.5*12 + 2.5*(-12) = 0, M* = 60
                } else {
                    (((t * 13 + ch) as f32) * 0.29).cos() * 14.0
                };
            }
        }
        let slot_ids: Vec<u32> = vec![0, slots as u32, 2, 3, 4];
        let positions: Vec<u32> = vec![1, 2, 0, 1, 2];

        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("state_inout".to_string(), f32_bytes(&state_vals));
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
        raw_buffers.insert("slot_ids".to_string(), u32_bytes(&slot_ids));
        raw_buffers.insert("positions".to_string(), u32_bytes(&positions));
        raw_buffers.insert("y".to_string(), vec![0u8; tokens * 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("tokens".to_string(), tokens);
        concrete_dims.insert("slots".to_string(), slots);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_tok".to_string(), tokens as u64);
        scalars_u64.insert("n_slots".to_string(), slots as u64);
        let eval = assert_sim_within_certified_tolerance(
            "causal_conv1d_pdl_sim",
            &ptx,
            &spec,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [tokens as u32, 1, 1],
                block: [32, 1, 1],
                pdl_enabled: true,
                pdl_dependent_params: BTreeSet::from(["x".to_string()]),
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
        assert!(
            eval["y"].exact[3 * 32] == 0.0 && eval["y"].magnitude[3 * 32] == 60.0,
            "expected exact tap cancellation at token 3 ch 0: exact={}, mag={}",
            eval["y"].exact[3 * 32],
            eval["y"].magnitude[3 * 32]
        );
    }

    // Split-K / parallel `red.relaxed.gpu.global.add.f32` (`InOut`, `ToleranceScale::Magnitude`).
    {
        let make_splitk_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("split_k".to_string(), dim_eq(8));
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "split_k_red_global_add".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["split_k", "n"],
                        BufferAccess::In,
                        Some((-4.0, 4.0)),
                        None,
                    ),
                    buf_param(
                        "y",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::InOut,
                        Some((0.0, 0.0)),
                        None,
                    ),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![TensorNode::Reduce {
                    out: "y".to_string(),
                    input: "x".to_string(),
                    kind: ReduceKind::Sum,
                    eps: None,
                    axis: Some(0),
                    keepdims: false,
                }],
            }
        };

        let ptx_splitk = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_split_k_red(.param .u64 x, .param .u64 y)
{
    .reg .b32 %r<3>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd2, %r0, 128;
    mad.wide.u32 %rd3, %r1, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd1, %rd5;
    red.relaxed.gpu.global.add.f32 [%rd6], %f0;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("split_k_red", ptx_splitk);
        let launch_splitk = simple_launch("k_split_k_red", ["split_k", "1", "1"], [32, 1, 1], 0);

        // Pure relative `Exact` rejects cancellation across split-K partitions.
        assert_dual_tolerance_exceeded(
            "split_k_red_exact_cancel",
            ptx_splitk,
            &make_splitk_spec(ErrorTolerance {
                abs_tol: 0.0,
                rel_tol: 1e-2,
                scale: ToleranceScale::Exact,
            }),
            &launch_splitk,
        );

        let spec_mag = make_splitk_spec(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        assert_dual_pass(
            "split_k_red_mag_pass",
            ptx_splitk,
            &spec_mag,
            &launch_splitk,
        );

        let mut x_vals = vec![0.0_f32; 8 * 32];
        for p in 0..8 {
            for c in 0..32 {
                x_vals[p * 32 + c] = if c == 0 {
                    if p % 2 == 0 { 3.75 } else { -3.75 }
                } else if c == 1 {
                    if p % 2 == 0 {
                        3.333_333_3
                    } else {
                        -3.333_333_3
                    }
                } else {
                    (((p * 23 + c * 11) as f32) * 0.21).sin() * 4.0
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("y".to_string(), vec![0u8; 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("split_k".to_string(), 8);
        concrete_dims.insert("n".to_string(), 32);
        let eval = assert_sim_within_certified_tolerance(
            "split_k_red_sim",
            ptx_splitk,
            &spec_mag,
            &launch_splitk,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [8, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert!(
            eval["y"].exact[0] == 0.0 && eval["y"].magnitude[0] == 30.0,
            "expected cancelling split-K sum at col 0: exact={}, mag={}",
            eval["y"].exact[0],
            eval["y"].magnitude[0]
        );
    }
}

// ============================================================================
// Coupled Online Softmax: Flagship online_softmax_swa_attn_bf16
// ============================================================================

#[test]
fn coupled_online_softmax_flagship_swa_attention_bf16() {
    let (_dir, ptx, mut spec, launch) = load_flagship_artifacts("online_softmax_swa_attn_bf16");
    set_param_range(&mut spec, "q", -4.0, 4.0);
    set_param_range(&mut spec, "k", -4.0, 4.0);
    set_param_range(&mut spec, "v", -4.0, 4.0);

    // Unsoundly tight tolerance below bf16 epilogue rounding (`2^-8 ~ 3.91e-3`) MUST fail.
    spec.numerics.tolerance = Some(ErrorTolerance {
        abs_tol: 1e-4,
        rel_tol: 1e-3,
        scale: ToleranceScale::Exact,
    });
    assert_dual_tolerance_exceeded("flagship_swa_attn_too_tight", &ptx, &spec, &launch);

    // Sound tolerance accounting for coupled online-softmax error + bf16 epilogue cast certifies!
    spec.numerics.tolerance = Some(ErrorTolerance {
        abs_tol: 2e-3,
        rel_tol: 5e-3,
        scale: ToleranceScale::Exact,
    });
    assert_dual_pass("flagship_swa_attn_pass", &ptx, &spec, &launch);

    // Differential simulation with `T = 10` (exceeding `swa_window = 8`), including cancelling `V`
    // rows, uniform scores, and peaked scores.
    let seq_len = 10usize;
    let d = 32usize;
    let mut q_vals = vec![0.0_f32; seq_len * d];
    let mut k_vals = vec![0.0_f32; seq_len * d];
    let mut v_vals = vec![0.0_f32; seq_len * d];
    for t in 0..seq_len {
        for c in 0..d {
            q_vals[t * d + c] = if t == 1 {
                0.0 // uniform attention weights across k = 0, 1
            } else {
                (((t * 17 + c * 11) as f32) * 0.13).sin() * 2.5
            };
            k_vals[t * d + c] = if t <= 1 {
                0.0
            } else {
                (((t * 13 + c * 7) as f32) * 0.17).cos() * 2.5
            };
            v_vals[t * d + c] = match t {
                0 => 3.5,
                1 => -3.5, // cancels against v[0] under uniform scores for query t = 1
                _ => (((t * 23 + c * 5) as f32) * 0.19).sin() * 3.5,
            };
        }
    }
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("q".to_string(), bf16_bytes(&q_vals));
    raw_buffers.insert("k".to_string(), bf16_bytes(&k_vals));
    raw_buffers.insert("v".to_string(), bf16_bytes(&v_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; seq_len * d * 2]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("T".to_string(), seq_len);
    let mut scalars_u64 = BTreeMap::new();
    scalars_u64.insert("n_tok".to_string(), seq_len as u64);
    let eval = assert_sim_within_certified_tolerance(
        "flagship_swa_attn_sim",
        &ptx,
        &spec,
        &launch,
        &ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        },
        &SimConfig {
            grid: [seq_len as u32, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            scalars: scalars_u64,
            ..Default::default()
        },
    );
    assert!(
        eval["out"].exact[d].abs() < 1e-12 && eval["out"].magnitude[d] > 3.0,
        "expected cancelling attention output at token 1: exact={}, mag={}",
        eval["out"].exact[d],
        eval["out"].magnitude[d]
    );
}

// ============================================================================
// Multi-Warp Tensor-Core MMA FlashAttention-2 (out + out_lse, max_trips=64)
// ============================================================================

fn build_multiwarp_mma_fa2_noncausal_ptx() -> String {
    let mut s = String::new();
    // 2 warps (64 threads), Br = 32 (16 rows/warp), Bc = 16, D = 32, non-causal, out + lse.
    // 80B padded shared-memory row stride (64B payload + 16B pad, bank-conflict-free for ldmatrix).
    // scale = 1/sqrt(32) = 0.176776695 (0f3e3504f3)
    // LOG2_E = 1.44269504 (0f3fb8aa3b), LN_2 = 0.69314718 (0f3f317218), NEG_INF = 0fff800000.
    s.push_str(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry fa2_2warp_mma_32x16x32_bf16_err(
    .param .u64 q,
    .param .u64 k,
    .param .u64 v,
    .param .u64 out,
    .param .u64 lse,
    .param .u32 n_q,
    .param .u32 n_kv
) {
    .reg .pred %p<4>;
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

    // Cooperative 64-thread Q staging into smem_q[32, 80B].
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

    // Precompute K/V cooperative staging addresses.
    shr.u32 %r33, %r2, 2;
    and.b32 %r34, %r2, 3;
    shl.b32 %r14, %r34, 4;
    mul.lo.u32 %r35, %r33, 80;
    add.u32 %r35, %r35, %r14;
    mov.u32 %r36, smem_k;
    mov.u32 %r37, smem_v;
    add.u32 %r38, %r36, %r35;
    add.u32 %r39, %r37, %r35;
    add.u32 %r40, %r36, %r31;
    add.u32 %r41, %r37, %r30;

    // 64-bit Q row indices for post-loop stores: r0 = cta*32 + warp*16 + gid, r1 = r0 + 8.
    mad.lo.u32 %r42, %r4, 16, %r6;
    cvt.u64.u32 %rd13, %r42;
    add.u64 %rd14, %rd5, %rd13;
    add.u64 %rd15, %rd14, 8;
    mul.wide.u32 %rd16, %r33, 64;
    mul.wide.u32 %rd17, %r34, 16;
    add.u64 %rd17, %rd16, %rd17;
    cvt.u64.u32 %rd18, %r8;

    // Initialize online-softmax state with exact `-Inf` sentinel for m and 0.0 for l / O.
    mov.f32 %f0, 0fff800000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0fff800000;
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

    // Stage K[kv_base..+16, 0..32] and V[kv_base..+16, 0..32] into shared memory.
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
    mul.rn.f32 %f20, %f20, 0f3e3504f3;
    mul.rn.f32 %f21, %f21, 0f3e3504f3;
    mul.rn.f32 %f22, %f22, 0f3e3504f3;
    mul.rn.f32 %f23, %f23, 0f3e3504f3;
    mul.rn.f32 %f24, %f24, 0f3e3504f3;
    mul.rn.f32 %f25, %f25, 0f3e3504f3;
    mul.rn.f32 %f26, %f26, 0f3e3504f3;
    mul.rn.f32 %f27, %f27, 0f3e3504f3;

    // Row r0 online softmax update (`m_old=%f0, l=%f1, m_new=%f30`).
    max.f32 %f28, %f20, %f21;
    max.f32 %f29, %f24, %f25;
    max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 2, 31, 0xffffffff;
    max.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28, 1, 31, 0xffffffff;
    max.f32 %f28, %f28, %f29;
    max.f32 %f30, %f0, %f28;
    sub.rn.f32 %f31, %f0, %f30;
    mul.rn.f32 %f31, %f31, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f32, %f31;
    sub.rn.f32 %f33, %f20, %f30;
    mul.rn.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f34, %f33;
    sub.rn.f32 %f33, %f21, %f30;
    mul.rn.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f35, %f33;
    sub.rn.f32 %f33, %f24, %f30;
    mul.rn.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f36, %f33;
    sub.rn.f32 %f33, %f25, %f30;
    mul.rn.f32 %f33, %f33, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f37, %f33;
    add.rn.f32 %f38, %f34, %f35;
    add.rn.f32 %f39, %f36, %f37;
    add.rn.f32 %f38, %f38, %f39;
    shfl.sync.bfly.b32 %f39, %f38, 2, 31, 0xffffffff;
    add.rn.f32 %f38, %f38, %f39;
    shfl.sync.bfly.b32 %f39, %f38, 1, 31, 0xffffffff;
    add.rn.f32 %f38, %f38, %f39;
    fma.rn.f32 %f1, %f1, %f32, %f38;
"#,
    );
    for d in 0..4 {
        let base = 4 + d * 4;
        let _ = writeln!(s, "    mul.rn.f32 %f{base}, %f{base}, %f32;");
        let _ = writeln!(s, "    mul.rn.f32 %f{}, %f{}, %f32;", base + 1, base + 1);
    }
    s.push_str(
        r#"
    // Row r1 online softmax update (`m_old=%f2, l=%f3, m_new=%f42`).
    max.f32 %f40, %f22, %f23;
    max.f32 %f41, %f26, %f27;
    max.f32 %f40, %f40, %f41;
    shfl.sync.bfly.b32 %f41, %f40, 2, 31, 0xffffffff;
    max.f32 %f40, %f40, %f41;
    shfl.sync.bfly.b32 %f41, %f40, 1, 31, 0xffffffff;
    max.f32 %f40, %f40, %f41;
    max.f32 %f42, %f2, %f40;
    sub.rn.f32 %f43, %f2, %f42;
    mul.rn.f32 %f43, %f43, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f44, %f43;
    sub.rn.f32 %f45, %f22, %f42;
    mul.rn.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f46, %f45;
    sub.rn.f32 %f45, %f23, %f42;
    mul.rn.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f47, %f45;
    sub.rn.f32 %f45, %f26, %f42;
    mul.rn.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f48, %f45;
    sub.rn.f32 %f45, %f27, %f42;
    mul.rn.f32 %f45, %f45, 0f3fb8aa3b;
    ex2.approx.ftz.f32 %f49, %f45;
    add.rn.f32 %f50, %f46, %f47;
    add.rn.f32 %f51, %f48, %f49;
    add.rn.f32 %f50, %f50, %f51;
    shfl.sync.bfly.b32 %f51, %f50, 2, 31, 0xffffffff;
    add.rn.f32 %f50, %f50, %f51;
    shfl.sync.bfly.b32 %f51, %f50, 1, 31, 0xffffffff;
    add.rn.f32 %f50, %f50, %f51;
    fma.rn.f32 %f3, %f3, %f44, %f50;
"#,
    );
    for d in 0..4 {
        let base = 4 + d * 4;
        let _ = writeln!(s, "    mul.rn.f32 %f{}, %f{}, %f44;", base + 2, base + 2);
        let _ = writeln!(s, "    mul.rn.f32 %f{}, %f{}, %f44;", base + 3, base + 3);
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
    // Normalize O / l and store out[seq_q, 32].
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
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra L_DONE;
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
fn multiwarp_mma_flash_attention2_out_and_lse_large_t_recurrence() {
    let ptx = build_multiwarp_mma_fa2_noncausal_ptx();
    assert_ptxas_sm120a_zero_spills("fa2_2warp_mma_err", &ptx);

    let scale = 1.0 / (32.0_f64).sqrt();
    let launch = simple_launch(
        "fa2_2warp_mma_32x16x32_bf16_err",
        ["cdiv(seq_q, 32)", "1", "1"],
        [64, 1, 1],
        5_120,
    );

    let make_fa2_spec = |max_seq_kv: u64, out_tol: ErrorTolerance, lse_tol: ErrorTolerance| {
        let mut dims = BTreeMap::new();
        dims.insert("seq_q".to_string(), dim_range_mult(32, 1024, 32));
        dims.insert("seq_kv".to_string(), dim_range_mult(16, max_seq_kv, 16));
        dims.insert("head_dim".to_string(), dim_eq(32));
        OpSpec {
            op_name: "fa2_2warp_mma_32x16x32_bf16_err".to_string(),
            dims,
            params: vec![
                buf_param(
                    "q",
                    SpecDType::Bf16,
                    &["seq_q", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "k",
                    SpecDType::Bf16,
                    &["seq_kv", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "v",
                    SpecDType::Bf16,
                    &["seq_kv", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "out",
                    SpecDType::F32,
                    &["seq_q", "head_dim"],
                    BufferAccess::Out,
                    None,
                    Some(out_tol),
                ),
                buf_param(
                    "lse",
                    SpecDType::F32,
                    &["seq_q"],
                    BufferAccess::Out,
                    None,
                    Some(lse_tol),
                ),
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
                causal: false,
                swa_window: None,
                varlen_cu_seqlens: None,
                out_lse: Some("lse".to_string()),
                page_table: None,
                kv_lens: None,
                score_softcap: None,
                score_bias: None,
                sinks: None,
            }],
        }
    };

    let out_tol_ok = ErrorTolerance {
        abs_tol: 1e-2,
        rel_tol: 0.0,
        scale: ToleranceScale::Exact,
    };
    let lse_tol_ok = ErrorTolerance {
        abs_tol: 5e-4,
        rel_tol: 0.0,
        scale: ToleranceScale::Exact,
    };

    // 1. Small-trip exact-unroll path (`seq_kv <= 64`, `max_trips = 4 <= 32`).
    let spec_small = make_fa2_spec(64, out_tol_ok, lse_tol_ok);
    assert_dual_pass("fa2_mma_small_t_out_lse", &ptx, &spec_small, &launch);

    // 2. Large-T counted-loop closed-form recurrence path (`seq_kv <= 1024`, `Bc = 16` =>
    //    `max_trips = 64 > 32`), certifying BOTH `out` AND `out_lse`!
    let spec_large_t = make_fa2_spec(1024, out_tol_ok, lse_tol_ok);
    assert_dual_pass("fa2_mma_large_t64_out_lse", &ptx, &spec_large_t, &launch);

    // 3. Negative check: tightening `out` below the bf16 P-cast quantization floor (`2^-8 ~ 3.9e-3`)
    //    MUST fail with `ErrorToleranceExceeded`.
    let mut spec_too_tight = spec_large_t.clone();
    set_param_tolerance(
        &mut spec_too_tight,
        "out",
        Some(ErrorTolerance {
            abs_tol: 1e-3,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        }),
    );
    assert_dual_tolerance_exceeded("fa2_mma_out_too_tight", &ptx, &spec_too_tight, &launch);

    // 4. Differential simulation check across cancelling V rows + multi-tile KV sequence
    //    confirming BOTH `out` AND `lse` satisfy their statically certified bounds.
    let (seq_q, seq_kv, head_dim) = (32usize, 128usize, 32usize);
    let mut q_vals = vec![0.0_f32; seq_q * head_dim];
    let mut k_vals = vec![0.0_f32; seq_kv * head_dim];
    let mut v_vals = vec![0.0_f32; seq_kv * head_dim];
    for r in 0..seq_q {
        for c in 0..head_dim {
            q_vals[r * head_dim + c] = if r == 0 {
                0.0 // uniform softmax weights across all 128 keys
            } else {
                (((r * 13 + c * 7) as f32) * 0.11).sin() * 0.8
            };
        }
    }
    for r in 0..seq_kv {
        for c in 0..head_dim {
            k_vals[r * head_dim + c] = (((r * 17 + c * 5) as f32) * 0.09).cos() * 0.8;
            v_vals[r * head_dim + c] = if c == 0 {
                if r % 2 == 0 { 0.75 } else { -0.75 } // cancels to exact 0 for row 0
            } else {
                (((r * 19 + c * 11) as f32) * 0.13).sin() * 0.8
            };
        }
    }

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

    let eval = assert_sim_within_certified_tolerance(
        "fa2_mma_large_t64_sim",
        &ptx,
        &spec_large_t,
        &launch,
        &ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            scalars_f64: BTreeMap::new(),
            scalars_u64: scalars_u64.clone(),
        },
        &SimConfig {
            grid: [(seq_q / 32) as u32, 1, 1],
            block: [64, 1, 1],
            smem_bytes: 5_120,
            buffers: raw_buffers,
            scalars: scalars_u64,
            max_steps_per_cta: 65_536,
            ..Default::default()
        },
    );
    assert!(
        eval["out"].exact[0].abs() < 1e-12 && eval["out"].magnitude[0] > 0.7,
        "expected cancelling FA2 output at (0,0): exact={}, mag={}",
        eval["out"].exact[0],
        eval["out"].magnitude[0]
    );
}

// ============================================================================
// Input `.ftz` Subnormal Flush Amplification vs IEEE Subnormal Preservation
// ============================================================================

#[test]
fn ftz_subnormal_input_flush_amplification_rejected() {
    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "mul_ftz_subnormal_amp".to_string(),
        dims,
        params: vec![
            buf_param(
                "a",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1.0, 1.0)),
                None,
            ),
            buf_param(
                "b",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-2.0_f64.powi(120), 2.0_f64.powi(120))),
                None,
            ),
            buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 1e-6,
                scale: ToleranceScale::Exact,
            }),
        },
        math: vec![TensorNode::Pointwise {
            out: "out".to_string(),
            func: PointwiseOp::Mul,
            inputs: vec!["a".to_string(), "b".to_string()],
            const_f64: None,
        }],
    };

    let make_ptx = |entry: &str, mul_inst: &str| {
        format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry {entry}(.param .u64 a, .param .u64 b, .param .u64 out)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [a];
    ld.param.u64 %rd1, [b];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    {mul_inst}
    st.global.f32 [%rd6], %f2;
    ret;
}}
"#
        )
    };

    let ptx_ftz = make_ptx("k_mul_ftz_subnorm", "mul.rn.ftz.f32 %f2, %f0, %f1;");
    let ptx_ieee = make_ptx("k_mul_ieee_subnorm", "mul.rn.f32 %f2, %f0, %f1;");
    assert_ptxas_sm120a_zero_spills("mul_ftz_subnorm", &ptx_ftz);
    assert_ptxas_sm120a_zero_spills("mul_ieee_subnorm", &ptx_ieee);

    let launch_ftz = simple_launch("k_mul_ftz_subnorm", ["1", "1", "1"], [32, 1, 1], 0);
    let launch_ieee = simple_launch("k_mul_ieee_subnorm", ["1", "1", "1"], [32, 1, 1], 0);

    // Input `.ftz` flushes subnormal `a = 2^-127` to `0.0`, producing amplified error
    // `2^-127 * 2^120 = 2^-7 = 7.8125e-3 >> 1e-6`, so Dual verification MUST reject it.
    assert_dual_tolerance_exceeded("mul_ftz_subnorm_fail", &ptx_ftz, &spec, &launch_ftz);

    // Identical IEEE non-`.ftz` `mul.rn.f32` preserves subnormal inputs and certifies cleanly.
    assert_dual_pass("mul_ieee_subnorm_pass", &ptx_ieee, &spec, &launch_ieee);

    // Concrete inputs featuring subnormal `a = 2^-127` multiplied by `b = 2^120`.
    let subnorm_2m127 = f32::from_bits(0x0040_0000);
    let scale_2p120 = f32::from_bits(0x7b80_0000);
    let mut a_vals = vec![0.0_f32; 32];
    let mut b_vals = vec![0.0_f32; 32];
    a_vals[0] = subnorm_2m127;
    b_vals[0] = scale_2p120;
    a_vals[1] = -subnorm_2m127;
    b_vals[1] = scale_2p120;
    a_vals[2] = f32::from_bits(0x0000_0001); // 2^-149 (min subnormal)
    b_vals[2] = scale_2p120;
    a_vals[3] = 0.0;
    b_vals[3] = scale_2p120;
    for i in 4..32 {
        a_vals[i] = ((i as f32) * 0.37 - 0.5).sin();
        b_vals[i] = ((i as f32) * 0.23 + 0.1).cos() * 1e10;
    }

    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("a".to_string(), f32_bytes(&a_vals));
    raw_buffers.insert("b".to_string(), f32_bytes(&b_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("n".to_string(), 32);
    let concrete = ConcreteInputs {
        dims: concrete_dims,
        raw_buffers: raw_buffers.clone(),
        ..Default::default()
    };

    // Empirical check on `.ftz`: confirms concrete error `2^-7 = 7.8125e-3 >> 1e-6`.
    let expected = eval_op_spec_with_magnitude(&spec, &concrete).expect("eval mul spec");
    let mod_ftz = parse_ptx(&ptx_ftz).expect("parse ftz ptx");
    let sim_ftz = simulate_grid(
        &mod_ftz,
        &launch_ftz.entry,
        &SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers.clone(),
            ..Default::default()
        },
    )
    .expect("simulate ftz");
    let got_ftz = decode_float_bytes(&sim_ftz.buffers["out"], SpecDType::F32);
    let empirical_ftz_err = (got_ftz[0] - expected["out"].exact[0]).abs();
    assert!(
        (empirical_ftz_err - 2.0_f64.powi(-7)).abs() < 1e-12,
        "expected `.ftz` subnormal flush error 2^-7 = 7.8125e-3, got {empirical_ftz_err:.10e} (sim={}, exact={})",
        got_ftz[0],
        expected["out"].exact[0]
    );

    // Differential check on certified non-`.ftz` kernel across the exact same subnormal inputs.
    assert_sim_within_certified_tolerance(
        "mul_ieee_subnorm_sim",
        &ptx_ieee,
        &spec,
        &launch_ieee,
        &concrete,
        &SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            ..Default::default()
        },
    );
}

// ============================================================================
// Contract -> CastBf16 Magnitude Preservation & Attention LSE Non-Inflation
// ============================================================================

#[test]
fn contract_cast_bf16_magnitude_and_attention_lse_non_inflation() {
    // Part A: `BF16`-output GEMM (`Contract` + root `CastBf16`) under `ToleranceScale::Magnitude`.
    {
        let (_, base_ptx, mut spec, launch) = load_flagship_artifacts("tiled_gemm_bf16");
        let ptx_bf16_out = base_ptx
            .replace("\r\n", "\n")
            .replace(".reg .f32 %f<4>;", ".reg .b16 %h<4>;\n    .reg .f32 %f<4>;")
            .replace(
                r#"    mul.wide.u32 %rd21, %r35, 64;
    mad.wide.u32 %rd22, %r3, 4, %rd21;
    mad.wide.u32 %rd23, %r6, 8, %rd22;
    add.u64 %rd24, %rd2, %rd23;
    st.global.f32 [%rd24], %f0;
    add.u64 %rd25, %rd24, 4;
    st.global.f32 [%rd25], %f1;
    add.u64 %rd26, %rd24, 512;
    st.global.f32 [%rd26], %f2;
    add.u64 %rd27, %rd24, 516;
    st.global.f32 [%rd27], %f3;"#,
                r#"    mul.wide.u32 %rd21, %r35, 32;
    mad.wide.u32 %rd22, %r3, 2, %rd21;
    mad.wide.u32 %rd23, %r6, 4, %rd22;
    add.u64 %rd24, %rd2, %rd23;
    cvt.rn.bf16.f32 %h0, %f0;
    st.global.b16 [%rd24], %h0;
    add.u64 %rd25, %rd24, 2;
    cvt.rn.bf16.f32 %h1, %f1;
    st.global.b16 [%rd25], %h1;
    add.u64 %rd26, %rd24, 256;
    cvt.rn.bf16.f32 %h2, %f2;
    st.global.b16 [%rd26], %h2;
    add.u64 %rd27, %rd24, 258;
    cvt.rn.bf16.f32 %h3, %f3;
    st.global.b16 [%rd27], %h3;"#,
            );
        assert!(
            ptx_bf16_out.contains("st.global.b16") && !ptx_bf16_out.contains("st.global.f32"),
            "failed to rewrite epilogue to bf16:\n{ptx_bf16_out}"
        );
        assert_ptxas_sm120a_zero_spills("tiled_gemm_bf16_out", &ptx_bf16_out);

        for p in &mut spec.params {
            if let ParamSpec::Buffer { name, dtype, .. } = p
                && name == "c"
            {
                *dtype = SpecDType::Bf16;
            }
        }
        set_param_range(&mut spec, "a", -4.0, 4.0);
        set_param_range(&mut spec, "b", -4.0, 4.0);
        spec.math = vec![
            TensorNode::Contract {
                out: "acc".to_string(),
                lhs: "a".to_string(),
                rhs: "b".to_string(),
                transpose_rhs: true,
                lhs_index: None,
                rhs_index: None,
            },
            TensorNode::Pointwise {
                out: "c".to_string(),
                func: PointwiseOp::CastBf16,
                inputs: vec!["acc".to_string()],
                const_f64: None,
            },
        ];

        // Sound `ToleranceScale::Magnitude` accounts for two-sided `CastBf16` rounding plus MMA
        // accumulation relative to `M*(a, b)`.
        let mut spec_mag = spec.clone();
        spec_mag.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 2.1 * 2.0_f64.powi(-8),
            scale: ToleranceScale::Magnitude,
        });
        assert_dual_pass("gemm_cast_bf16_mag_pass", &ptx_bf16_out, &spec_mag, &launch);

        // Pure relative `ToleranceScale::Exact` rejects cancellation.
        let mut spec_exact_fail = spec.clone();
        spec_exact_fail.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 2.1 * 2.0_f64.powi(-8),
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "gemm_cast_bf16_exact_cancel_fail",
            &ptx_bf16_out,
            &spec_exact_fail,
            &launch,
        );

        // Differential check with orthogonal cancelling inputs at `(0, 0)`: `exact == 0`, `mag > 100`.
        let (m, n, k) = (32usize, 16usize, 32usize);
        let mut a_vals = vec![0.0_f32; m * k];
        let mut b_vals = vec![0.0_f32; n * k];
        for r in 0..m {
            for col in 0..k {
                a_vals[r * k + col] = if r == 0 {
                    if col % 2 == 0 { 3.0 } else { -3.0 }
                } else {
                    (((r * 13 + col * 5) as f32) * 0.17).sin() * 3.5
                };
            }
        }
        for r in 0..n {
            for col in 0..k {
                b_vals[r * k + col] = if r == 0 {
                    3.0
                } else {
                    (((r * 11 + col * 7) as f32) * 0.19).cos() * 3.5
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("a".to_string(), bf16_bytes(&a_vals));
        raw_buffers.insert("b".to_string(), bf16_bytes(&b_vals));
        raw_buffers.insert("c".to_string(), vec![0u8; m * n * 2]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("M".to_string(), m);
        concrete_dims.insert("N".to_string(), n);
        concrete_dims.insert("K".to_string(), k);

        let eval = assert_sim_within_certified_tolerance(
            "gemm_cast_bf16_mag_sim",
            &ptx_bf16_out,
            &spec_mag,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [2, 2, 1],
                block: [32, 1, 1],
                smem_bytes: 8_192,
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert!(
            eval["c"].exact[0].abs() < 1e-12 && eval["c"].magnitude[0] > 100.0,
            "expected orthogonal cancelling Contract->CastBf16 at (0,0): exact={}, mag={}",
            eval["c"].exact[0],
            eval["c"].magnitude[0]
        );
    }

    // Part B: `Attention.out_lse` must NOT unlock `ToleranceScale::Magnitude` inflation bypass
    // when `lse = m + ln(l)` can cancel near zero (`m < 0`, `ln(l) > 0`).
    {
        let ptx = build_multiwarp_mma_fa2_noncausal_ptx();
        let launch = simple_launch(
            "fa2_2warp_mma_32x16x32_bf16_err",
            ["cdiv(seq_q, 32)", "1", "1"],
            [64, 1, 1],
            5_120,
        );
        let mut dims = BTreeMap::new();
        dims.insert("seq_q".to_string(), dim_range_mult(32, 1024, 32));
        dims.insert("seq_kv".to_string(), dim_range_mult(16, 64, 16));
        dims.insert("head_dim".to_string(), dim_eq(32));
        let spec_lse_mag = OpSpec {
            op_name: "fa2_lse_magnitude_rejected".to_string(),
            dims,
            params: vec![
                buf_param(
                    "q",
                    SpecDType::Bf16,
                    &["seq_q", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "k",
                    SpecDType::Bf16,
                    &["seq_kv", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "v",
                    SpecDType::Bf16,
                    &["seq_kv", "head_dim"],
                    BufferAccess::In,
                    Some((-1.0, 1.0)),
                    None,
                ),
                buf_param(
                    "out",
                    SpecDType::F32,
                    &["seq_q", "head_dim"],
                    BufferAccess::Out,
                    None,
                    Some(ErrorTolerance {
                        abs_tol: 1e-2,
                        rel_tol: 0.0,
                        scale: ToleranceScale::Exact,
                    }),
                ),
                buf_param(
                    "lse",
                    SpecDType::F32,
                    &["seq_q"],
                    BufferAccess::Out,
                    None,
                    Some(ErrorTolerance {
                        abs_tol: 0.0,
                        rel_tol: 1e-3,
                        scale: ToleranceScale::Magnitude,
                    }),
                ),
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
                causal: false,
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

        let rep = verify_ptx(
            &ptx,
            &spec_lse_mag,
            &launch,
            &VerifyConfig::all_domains(SolverMode::Dual),
        );
        assert_eq!(
            rep.domain_status(Domain::Functional),
            DomainStatus::Pass,
            "FA2 functional verification should pass: {:#?}",
            rep.failures
        );
        assert_eq!(rep.verdict, Verdict::Fail);
        assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
        assert!(
            rep.failures.iter().any(|f| {
                f.domain == Domain::Numerics
                    && f.code == "ErrorToleranceExceeded"
                    && f.message.contains("`lse`")
                    && f.message.contains("inflates cancellation magnitude")
            }),
            "expected `lse` Magnitude rejection citing cancellation magnitude inflation, got: {:#?}",
            rep.failures
        );
    }
}

// ============================================================================
// `ex2` `+Inf` Overflow Branch Upstream Error Threshold
// ============================================================================

#[test]
fn ex2_pos_inf_overflow_upstream_error_threshold() {
    let make_sigmoid_spec = |x_bound: f64, tol: ErrorTolerance| {
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        OpSpec {
            op_name: "sigmoid_bf16_exp_arg".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-x_bound, x_bound)),
                    None,
                ),
                buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(tol),
            },
            math: vec![TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Sigmoid,
                inputs: vec!["x".to_string()],
                const_f64: None,
            }],
        }
    };

    // Quantizes the `ex2` exponent `z = -x * log2(e)` through `bf16` (transparent under
    // `ExactAlgebraic`, introducing upstream exponent error `E_z ~ |z| * 2^-8`).
    let log2e_hex = ptx_f32_hex(std::f64::consts::LOG2_E as f32);
    let ptx = format!(
        r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_sigmoid_bf16_z(.param .u64 x, .param .u64 out)
{{
    .reg .b16 %h<1>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<7>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    neg.f32 %f1, %f0;
    mul.rn.f32 %f2, %f1, {log2e_hex};
    cvt.rn.bf16.f32 %h0, %f2;
    cvt.f32.bf16 %f3, %h0;
    ex2.approx.f32 %f4, %f3;
    add.rn.f32 %f5, %f4, 0f3f800000;
    div.rn.f32 %f6, 0f3f800000, %f5;
    st.global.f32 [%rd4], %f6;
    ret;
}}
"#
    );
    assert_ptxas_sm120a_zero_spills("sigmoid_bf16_z", &ptx);
    let launch = simple_launch("k_sigmoid_bf16_z", ["1", "1", "1"], [32, 1, 1], 0);

    // Moderate upstream error on `x in [-95, 95]`: `z = -x * log2(e)` reaches `+137.1 > 128`
    // (triggering `ex2 -> +Inf`), while `E_z ~ 0.54 < 127` keeps `z_min = 127 - E_z > 0`, so
    // `1 / (1 + ex2(z))` certifies soundly under a `bf16`-scale envelope.
    let spec_moderate = make_sigmoid_spec(
        95.0,
        ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 0.9,
            scale: ToleranceScale::Exact,
        },
    );
    assert_dual_pass(
        "sigmoid_ex2_inf_moderate_pass",
        &ptx,
        &spec_moderate,
        &launch,
    );

    let mut x_vals = vec![0.0_f32; 32];
    let probes = [
        -95.0_f32, -90.0, -88.72, -50.0, -10.0, -1.0, -0.25, 0.0, 0.25, 1.0, 10.0, 88.72, 95.0,
    ];
    for (i, &v) in probes.iter().enumerate() {
        x_vals[i] = v;
    }
    for (i, slot) in x_vals.iter_mut().enumerate().skip(probes.len()) {
        *slot = ((i as f32) * 0.41 - 0.5).sin() * 95.0;
    }
    let mut raw_buffers = BTreeMap::new();
    raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
    raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
    let mut concrete_dims = BTreeMap::new();
    concrete_dims.insert("n".to_string(), 32);
    assert_sim_within_certified_tolerance(
        "sigmoid_ex2_inf_moderate_sim",
        &ptx,
        &spec_moderate,
        &launch,
        &ConcreteInputs {
            dims: concrete_dims,
            raw_buffers: raw_buffers.clone(),
            ..Default::default()
        },
        &SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            buffers: raw_buffers,
            ..Default::default()
        },
    );

    // Wide range `x in [-40000, 40000]`: `bf16` rounding error on `z` exceeds `127`
    // (`57707 * 2^-8 ~ 225.4 >= 127`), so `z_min <= 0` and the `+Inf` branch MUST fail closed
    // with `ErrorToleranceExceeded` even under a huge tolerance.
    let spec_huge_err = make_sigmoid_spec(
        40_000.0,
        ErrorTolerance {
            abs_tol: 1e6,
            rel_tol: 1e6,
            scale: ToleranceScale::Exact,
        },
    );
    assert_dual_tolerance_exceeded(
        "sigmoid_ex2_inf_huge_err_fail",
        &ptx,
        &spec_huge_err,
        &launch,
    );
}

// ============================================================================
// Inexact Float Predicates: Control Flow, Guarded Store, and 4-Corner `selp`
// ============================================================================

#[test]
fn inexact_predicate_and_pred_branch_control_flow() {
    // Inexact `setp.gt.f32` -> `and.pred` -> `@%p bra` storing exact literals (`1.0` vs
    // `0.0`) MUST fail `ErrorToleranceExceeded` citing `"inexact floating-point predicate"`.
    {
        let ptx_branch = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_inexact_and_pred_bra(.param .u64 x, .param .u64 y, .param .u64 out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1;
    setp.gt.f32 %p0, %f2, 0f00000000;
    setp.lt.f32 %p1, %f0, 0f41200000;
    and.pred %p2, %p0, %p1;
    @%p2 bra L_ONE;
    mov.f32 %f3, 0f00000000;
    st.global.f32 [%rd6], %f3;
    bra L_EXIT;
L_ONE:
    mov.f32 %f3, 0f3f800000;
    st.global.f32 [%rd6], %f3;
L_EXIT:
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("inexact_and_pred_bra", ptx_branch);
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        let spec_branch = OpSpec {
            op_name: "inexact_and_pred_bra".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param(
                    "y",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 1e-2,
                    rel_tol: 1e-2,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["x".to_string(), "y".to_string()],
                const_f64: None,
            }],
        };
        let launch_branch = simple_launch("k_inexact_and_pred_bra", ["1", "1", "1"], [32, 1, 1], 0);
        let parsed = parse_ptx(ptx_branch).expect("parse inexact_and_pred_bra");
        let lowered = lower_entry_to_core(&parsed, &spec_branch, &launch_branch)
            .expect("lower inexact_and_pred_bra");
        let mut verified = BTreeMap::new();
        verified.insert(
            "out".to_string(),
            VerifiedOutputEquiv {
                value_proved: true,
                magnitude_non_inflated: true,
                root_cast_dtype: None,
                discontinuous_spec: false,
            },
        );
        let num_out = check_numerics(
            &lowered,
            &spec_branch,
            &launch_branch,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            num_out.failures.iter().any(|f| {
                f.domain == Domain::Numerics
                    && f.code == "ErrorToleranceExceeded"
                    && f.message.contains("inexact floating-point predicate")
            }),
            "expected inexact branch ErrorToleranceExceeded citing inexact floating-point predicate, got: {:#?}",
            num_out.failures
        );

        // End-to-end Dual check: same `setp.gt.f32` -> `and.pred` -> `@%p bra` diamond writing
        // exact `1.0` on both paths and merging before an unconditional store (matches continuous
        // constant `1.0` in `Functional` with unconditional coverage) STILL fails
        // `ErrorToleranceExceeded` citing `"inexact floating-point predicate"`.
        let ptx_branch_e2e = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_inexact_and_pred_bra(.param .u64 x, .param .u64 y, .param .u64 out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1;
    setp.gt.f32 %p0, %f2, 0f00000000;
    setp.lt.f32 %p1, %f0, 0f41200000;
    and.pred %p2, %p0, %p1;
    @%p2 bra L_ONE;
    mov.f32 %f3, 0f3f800000;
    bra L_MERGE;
L_ONE:
    mov.f32 %f3, 0f3f800000;
L_MERGE:
    st.global.f32 [%rd6], %f3;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("inexact_and_pred_bra_e2e", ptx_branch_e2e);
        let mut spec_const1 = spec_branch.clone();
        spec_const1.math = vec![
            TensorNode::Pointwise {
                out: "z".to_string(),
                func: PointwiseOp::Scale,
                inputs: vec!["x".to_string()],
                const_f64: Some(0.0),
            },
            TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["z".to_string()],
                const_f64: Some(1.0),
            },
        ];
        let rep = verify_ptx(
            ptx_branch_e2e,
            &spec_const1,
            &launch_branch,
            &VerifyConfig::all_domains(SolverMode::Dual),
        );
        assert_eq!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
        assert_eq!(rep.verdict, Verdict::Fail);
        assert!(
            rep.failures.iter().any(|f| {
                f.domain == Domain::Numerics
                    && f.code == "ErrorToleranceExceeded"
                    && f.message.contains("inexact floating-point predicate")
            }),
            "expected Dual inexact branch failure citing inexact floating-point predicate, got: {:#?}",
            rep.failures
        );
    }
}

#[test]
fn inexact_predicate_guarded_store_and_selp_branch_flip() {
    // Part A: Guarded `@%p st.global` with an inexact float predicate MUST fail
    // `ErrorToleranceExceeded` citing `"inexact floating-point predicate"`.
    {
        let ptx_guarded = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_inexact_guarded_store(.param .u64 x, .param .u64 y, .param .u64 out)
{
    .reg .pred %p<1>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1;
    setp.gt.f32 %p0, %f2, 0f00000000;
    st.global.f32 [%rd6], %f2;
    @%p0 st.global.f32 [%rd6], %f2;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("inexact_guarded_store", ptx_guarded);
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(32));
        let spec_guarded = OpSpec {
            op_name: "inexact_guarded_store".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param(
                    "y",
                    SpecDType::F32,
                    &["n"],
                    BufferAccess::In,
                    Some((-4.0, 4.0)),
                    None,
                ),
                buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 1e-2,
                    rel_tol: 1e-2,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["x".to_string(), "y".to_string()],
                const_f64: None,
            }],
        };
        let launch_guarded =
            simple_launch("k_inexact_guarded_store", ["1", "1", "1"], [32, 1, 1], 0);
        let parsed_guarded = parse_ptx(ptx_guarded).expect("parse inexact_guarded_store");
        let lowered_guarded = lower_entry_to_core(&parsed_guarded, &spec_guarded, &launch_guarded)
            .expect("lower inexact_guarded_store");
        let mut verified = BTreeMap::new();
        verified.insert(
            "out".to_string(),
            VerifiedOutputEquiv {
                value_proved: true,
                magnitude_non_inflated: true,
                root_cast_dtype: None,
                discontinuous_spec: false,
            },
        );
        let num_guarded = check_numerics(
            &lowered_guarded,
            &spec_guarded,
            &launch_guarded,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            num_guarded.failures.iter().any(|f| {
                f.domain == Domain::Numerics
                    && f.code == "ErrorToleranceExceeded"
                    && f.message.contains("inexact floating-point predicate")
            }),
            "expected guarded store failure citing inexact floating-point predicate, got: {:#?}",
            num_guarded.failures
        );
    }

    // Part C: 4-corner `selp.f32` branch flip includes `|hw_a - a*|` rounding error on branch `a`.
    // Here `a` is rounded through `bf16` on `[-100, 100]` (`|hw_a| <= 100.390625`), `b = 0.0`,
    // and `setp.gt.f32` + `selp.f32` lifts to `Max(x, 0.0)`. Worst-case branch flip `|hw_a - 0|`
    // exceeds `100.0`, so `abs_tol = 100.0, rel_tol = 0.05` MUST FAIL while `abs_tol = 101.0` PASSES.
    {
        let ptx_selp = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_selp_bf16_flip(.param .u64 x, .param .u64 out)
{
    .reg .pred %p<1>;
    .reg .b16 %h<1>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f1, %h0;
    setp.gt.f32 %p0, %f1, 0f00000000;
    selp.f32 %f2, %f1, 0f00000000, %p0;
    st.global.f32 [%rd4], %f2;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("selp_bf16_flip", ptx_selp);
        let launch_selp = simple_launch("k_selp_bf16_flip", ["1", "1", "1"], [32, 1, 1], 0);
        let make_selp_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "selp_bf16_flip".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((-100.0, 100.0)),
                        None,
                    ),
                    buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![TensorNode::Pointwise {
                    out: "out".to_string(),
                    func: PointwiseOp::Max,
                    inputs: vec!["x".to_string()],
                    const_f64: Some(0.0),
                }],
            }
        };

        let spec_ignore_hw_err = make_selp_spec(ErrorTolerance {
            abs_tol: 100.0,
            rel_tol: 0.05,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "selp_bf16_flip_rejects_100",
            ptx_selp,
            &spec_ignore_hw_err,
            &launch_selp,
        );

        let spec_sound = make_selp_spec(ErrorTolerance {
            abs_tol: 101.0,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "selp_bf16_flip_sound_pass",
            ptx_selp,
            &spec_sound,
            &launch_selp,
        );

        let mut x_vals = vec![0.0_f32; 32];
        let probes = [-100.0_f32, -0.5, -1e-6, 0.0, 1e-6, 0.5, 99.75, 100.0];
        for (i, &v) in probes.iter().enumerate() {
            x_vals[i] = v;
        }
        for (i, slot) in x_vals.iter_mut().enumerate().skip(probes.len()) {
            *slot = ((i as f32) * 0.31 - 0.4).sin() * 100.0;
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("n".to_string(), 32);
        assert_sim_within_certified_tolerance(
            "selp_bf16_flip_sim",
            ptx_selp,
            &spec_sound,
            &launch_selp,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
    }
}

// ============================================================================
// Fused `fma.rn.f32` Square-Dominance Lower Bound & Tiny-Scale `rsqrt` Clamp
// ============================================================================

#[test]
fn rmsnorm_fma_sq_lower_bound_and_tiny_scale_rsqrt_clamp() {
    // Part A: `D = 32` warp-reduced RMSNorm using fused `fma.rn.f32 %f_ms, %f_sum, 1/32, eps`
    // certifies both tight relative and pure-abs `ToleranceScale::Exact`.
    {
        let eps = 1e-6_f64;
        let eps_hex = ptx_f32_hex(eps as f32);
        let inv_32_hex = ptx_f32_hex(1.0_f32 / 32.0_f32);
        let ptx_rmsnorm_fma = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry rmsnorm_d32_fma(.param .u64 x, .param .u64 out, .param .u32 n_rows)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<11>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd2, %r1, 128;
    mad.wide.u32 %rd3, %r2, 4, %rd2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;
    add.rn.f32 %f1, %f1, %f2;
    fma.rn.f32 %f3, %f1, {inv_32_hex}, {eps_hex};
    rsqrt.approx.f32 %f4, %f3;
    mul.rn.f32 %f5, %f0, %f4;
    st.global.f32 [%rd5], %f5;
L_DONE:
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills("rmsnorm_d32_fma", &ptx_rmsnorm_fma);
        let launch = simple_launch("rmsnorm_d32_fma", ["rows", "1", "1"], [32, 1, 1], 0);
        let make_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_range(1, 16));
            dims.insert("cols".to_string(), dim_eq(32));
            OpSpec {
                op_name: "rmsnorm_d32_fma".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::In,
                        Some((-10.0, 10.0)),
                        None,
                    ),
                    buf_param(
                        "out",
                        SpecDType::F32,
                        &["rows", "cols"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_rows", "rows"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "sq".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "x".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Reduce {
                        out: "sum_sq".to_string(),
                        kind: ReduceKind::Sum,
                        input: "sq".to_string(),
                        axis: Some(1),
                        keepdims: true,
                        eps: None,
                    },
                    TensorNode::Pointwise {
                        out: "mean_sq".to_string(),
                        func: PointwiseOp::Scale,
                        inputs: vec!["sum_sq".to_string()],
                        const_f64: Some(1.0 / 32.0),
                    },
                    TensorNode::Pointwise {
                        out: "var_eps".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["mean_sq".to_string()],
                        const_f64: Some(eps),
                    },
                    TensorNode::Pointwise {
                        out: "inv_rms".to_string(),
                        func: PointwiseOp::Rsqrt,
                        inputs: vec!["var_eps".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "out".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "inv_rms".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        let spec_rel = make_spec(ErrorTolerance {
            abs_tol: 1e-7,
            rel_tol: 1e-5,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass("rmsnorm_d32_fma_rel", &ptx_rmsnorm_fma, &spec_rel, &launch);

        let spec_pure_abs = make_spec(ErrorTolerance {
            abs_tol: 2e-5,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "rmsnorm_d32_fma_pure_abs",
            &ptx_rmsnorm_fma,
            &spec_pure_abs,
            &launch,
        );

        let rows = 3usize;
        let mut x_vals = vec![0.0_f32; rows * 32];
        // Row 0: all zeros; Row 1: tiny `1e-4`; Row 2: boundary `10.0` mixed signs.
        for c in 0..32 {
            x_vals[32 + c] = if c % 2 == 0 { 1e-4 } else { -1e-4 };
            x_vals[64 + c] = if c == 0 { 10.0 } else { -0.25 * (c as f32) };
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; rows * 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("rows".to_string(), rows);
        concrete_dims.insert("cols".to_string(), 32);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_rows".to_string(), rows as u64);
        assert_sim_within_certified_tolerance(
            "rmsnorm_d32_fma_sim",
            &ptx_rmsnorm_fma,
            &spec_rel,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [rows as u32, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
    }

    // Part B: Tiny-scale `x * rsqrt(2^-20 * x^2 + 2^-120)` where mathematical output reaches
    // `1 / sqrt(2^-20) = 1024`: verifies `RsqrtSqBound` does NOT under-clamp when `c = 2^-20`
    // and `lo` is near the smallest positive normal (`2^-120`).
    {
        let c_val = 2.0_f64.powi(-20);
        let eps_val = 2.0_f64.powi(-120);
        let c_hex = ptx_f32_hex(c_val as f32);
        let eps_hex = ptx_f32_hex(eps_val as f32);
        let ptx_tiny_scale = format!(
            r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_tiny_scale_rsqrt(.param .u64 x, .param .u64 out)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.rn.f32 %f1, %f0, %f0;
    fma.rn.f32 %f2, %f1, {c_hex}, {eps_hex};
    rsqrt.approx.f32 %f3, %f2;
    mul.rn.f32 %f4, %f0, %f3;
    st.global.f32 [%rd4], %f4;
    ret;
}}
"#
        );
        assert_ptxas_sm120a_zero_spills("tiny_scale_rsqrt", &ptx_tiny_scale);
        let launch = simple_launch("k_tiny_scale_rsqrt", ["1", "1", "1"], [32, 1, 1], 0);
        let make_tiny_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "tiny_scale_rsqrt".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((-10.0, 10.0)),
                        None,
                    ),
                    buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "sq".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "x".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "scaled".to_string(),
                        func: PointwiseOp::Scale,
                        inputs: vec!["sq".to_string()],
                        const_f64: Some(c_val),
                    },
                    TensorNode::Pointwise {
                        out: "denom".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["scaled".to_string()],
                        const_f64: Some(eps_val),
                    },
                    TensorNode::Pointwise {
                        out: "inv".to_string(),
                        func: PointwiseOp::Rsqrt,
                        inputs: vec!["denom".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "out".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "inv".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        // At `|y| = 1024`, `rsqrt.approx.f32` error exceeds `1e-5`, so pure `abs_tol = 1e-5` MUST
        // be rejected (confirming `RsqrtSqBound` does not under-clamp).
        let spec_too_tight = make_tiny_spec(ErrorTolerance {
            abs_tol: 1e-5,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "tiny_scale_rsqrt_too_tight",
            &ptx_tiny_scale,
            &spec_too_tight,
            &launch,
        );

        let spec_sound = make_tiny_spec(ErrorTolerance {
            abs_tol: 2e-3,
            rel_tol: 0.0,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "tiny_scale_rsqrt_pass",
            &ptx_tiny_scale,
            &spec_sound,
            &launch,
        );

        let mut x_vals = vec![0.0_f32; 32];
        let probes = [
            0.0_f32,
            2.0_f32.powi(-75),
            2.0_f32.powi(-63),
            2.0_f32.powi(-53),
            -2.0_f32.powi(-53),
            1e-4,
            1.0,
            -1.0,
            10.0,
            -10.0,
        ];
        for (i, &v) in probes.iter().enumerate() {
            x_vals[i] = v;
        }
        for (i, slot) in x_vals.iter_mut().enumerate().skip(probes.len()) {
            *slot = ((i as f32) * 0.43 - 0.5).sin() * 10.0;
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("n".to_string(), 32);
        assert_sim_within_certified_tolerance(
            "tiny_scale_rsqrt_sim",
            &ptx_tiny_scale,
            &spec_sound,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
    }
}

// ============================================================================
// Pre-Cancelled Non-Negative Operand in Atomic Add and Counted Loop
// ============================================================================

#[test]
fn precancelled_nonnegative_operand_preserves_cancellation_error() {
    // Part A: `red.relaxed.gpu.global.add.f32` adding pre-cancelled non-negative `c = x * w - y`
    // (`x in [10, 11], w in [1, 1.01], y in [9, 10]` => `c* in [0, 2.11]`, `M(c) ~ 21.11`) onto
    // `InOut` `z in [0, 1]`. Pure relative `Exact` (`abs_tol = 0, rel_tol = 1e-6`) MUST FAIL
    // because `c` is NOT cancellation-free despite being non-negative!
    {
        let ptx_atomic = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_red_precancelled(
    .param .u64 x,
    .param .u64 w,
    .param .u64 y,
    .param .u64 z
) {
    .reg .b32 %r<2>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [w];
    ld.param.u64 %rd2, [y];
    ld.param.u64 %rd3, [z];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    mul.rn.f32 %f3, %f0, %f1;
    sub.rn.f32 %f4, %f3, %f2;
    red.relaxed.gpu.global.add.f32 [%rd8], %f4;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("red_precancelled", ptx_atomic);
        let launch_atomic = simple_launch("k_red_precancelled", ["1", "1", "1"], [32, 1, 1], 0);
        let make_atomic_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "red_precancelled_nonneg".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((10.0, 11.0)),
                        None,
                    ),
                    buf_param(
                        "w",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((1.0, 1.01)),
                        None,
                    ),
                    buf_param(
                        "y",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((9.0, 10.0)),
                        None,
                    ),
                    buf_param(
                        "z",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::InOut,
                        Some((0.0, 1.0)),
                        None,
                    ),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "xw".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "w".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "c".to_string(),
                        func: PointwiseOp::Sub,
                        inputs: vec!["xw".to_string(), "y".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "z".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["z".to_string(), "c".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        let spec_pure_rel = make_atomic_spec(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "red_precancelled_pure_rel_fail",
            ptx_atomic,
            &spec_pure_rel,
            &launch_atomic,
        );

        let spec_sound = make_atomic_spec(ErrorTolerance {
            abs_tol: 5e-6,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "red_precancelled_sound_pass",
            ptx_atomic,
            &spec_sound,
            &launch_atomic,
        );

        let mut x_vals = vec![10.0_f32; 32];
        let mut w_vals = vec![1.0_f32; 32];
        let mut y_vals = vec![10.0_f32; 32];
        let mut z_vals = vec![0.0_f32; 32];
        // Lane 0: exact cancellation `10 * 1 - 10 + 0 = 0`; Lane 1: near-zero cancellation with
        // rounding error in `x * w`.
        x_vals[1] = 10.0 + 2.0_f32.powi(-19);
        w_vals[1] = 1.0 + 2.0_f32.powi(-20);
        y_vals[1] = 10.0;
        for i in 2..32 {
            x_vals[i] = 10.0 + (i as f32) * 0.03;
            w_vals[i] = 1.0 + (i as f32) * 0.0003;
            y_vals[i] = 9.0 + (i as f32) * 0.03;
            z_vals[i] = (i as f32) * 0.02;
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
        raw_buffers.insert("y".to_string(), f32_bytes(&y_vals));
        raw_buffers.insert("z".to_string(), f32_bytes(&z_vals));
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("n".to_string(), 32);
        assert_sim_within_certified_tolerance(
            "red_precancelled_sim",
            ptx_atomic,
            &spec_sound,
            &launch_atomic,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
    }

    // Part B: 64-trip counted loop summing pre-cancelled non-negative `(x[k] * w[k] - y[k])`
    // (closed-form recurrence path `max_trips = 64 > 32`) plus `z in [0, 1]` MUST ALSO preserve
    // per-trip cancellation error and reject `abs_tol = 0.0, rel_tol = 1e-6`.
    {
        let ptx_loop = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_loop_precancelled(
    .param .u64 x,
    .param .u64 w,
    .param .u64 y,
    .param .u64 z,
    .param .u64 out,
    .param .u32 n_k
) {
    .reg .pred %p<1>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [w];
    ld.param.u64 %rd2, [y];
    ld.param.u64 %rd3, [z];
    ld.param.u64 %rd4, [out];
    ld.param.u32 %r0, [n_k];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd5, %r1, 4;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.f32 %f0, [%rd6];
    mul.wide.u32 %rd8, %r1, 256;
    mov.u32 %r2, 0;
L_LOOP:
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_EXIT;
    mad.wide.u32 %rd9, %r2, 4, %rd8;
    add.u64 %rd10, %rd0, %rd9;
    add.u64 %rd11, %rd1, %rd9;
    add.u64 %rd12, %rd2, %rd9;
    ld.global.f32 %f1, [%rd10];
    ld.global.f32 %f2, [%rd11];
    ld.global.f32 %f3, [%rd12];
    mul.rn.f32 %f4, %f1, %f2;
    sub.rn.f32 %f5, %f4, %f3;
    add.rn.f32 %f0, %f0, %f5;
    add.u32 %r2, %r2, 1;
    bra L_LOOP;
L_EXIT:
    st.global.f32 [%rd7], %f0;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("loop_precancelled", ptx_loop);
        let launch_loop = simple_launch("k_loop_precancelled", ["1", "1", "1"], [32, 1, 1], 0);
        let make_loop_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_eq(32));
            dims.insert("k".to_string(), dim_eq(64));
            OpSpec {
                op_name: "loop_precancelled_nonneg".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["rows", "k"],
                        BufferAccess::In,
                        Some((10.0, 11.0)),
                        None,
                    ),
                    buf_param(
                        "w",
                        SpecDType::F32,
                        &["rows", "k"],
                        BufferAccess::In,
                        Some((1.0, 1.01)),
                        None,
                    ),
                    buf_param(
                        "y",
                        SpecDType::F32,
                        &["rows", "k"],
                        BufferAccess::In,
                        Some((9.0, 10.0)),
                        None,
                    ),
                    buf_param(
                        "z",
                        SpecDType::F32,
                        &["rows"],
                        BufferAccess::In,
                        Some((0.0, 1.0)),
                        None,
                    ),
                    buf_param(
                        "out",
                        SpecDType::F32,
                        &["rows"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_k", "k"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "xw".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["x".to_string(), "w".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "c".to_string(),
                        func: PointwiseOp::Sub,
                        inputs: vec!["xw".to_string(), "y".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Reduce {
                        out: "sum_c".to_string(),
                        kind: ReduceKind::Sum,
                        input: "c".to_string(),
                        axis: Some(1),
                        keepdims: false,
                        eps: None,
                    },
                    TensorNode::Pointwise {
                        out: "out".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["z".to_string(), "sum_c".to_string()],
                        const_f64: None,
                    },
                ],
            }
        };

        let spec_loop_fail = make_loop_spec(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "loop_precancelled_pure_rel_fail",
            ptx_loop,
            &spec_loop_fail,
            &launch_loop,
        );

        let spec_loop_pass = make_loop_spec(ErrorTolerance {
            abs_tol: 1e-2,
            rel_tol: 1e-4,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "loop_precancelled_sound_pass",
            ptx_loop,
            &spec_loop_pass,
            &launch_loop,
        );

        let (rows, k) = (32usize, 64usize);
        let mut x_vals = vec![10.0_f32; rows * k];
        let mut w_vals = vec![1.0_f32; rows * k];
        let mut y_vals = vec![10.0_f32; rows * k];
        let mut z_vals = vec![0.0_f32; rows];
        for r in 1..rows {
            z_vals[r] = (r as f32) * 0.02;
            for j in 0..k {
                x_vals[r * k + j] = 10.0 + ((r + j) % 10) as f32 * 0.1;
                w_vals[r * k + j] = 1.0 + ((r * 3 + j) % 7) as f32 * 0.001;
                y_vals[r * k + j] = 9.0 + ((r + j) % 10) as f32 * 0.1;
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
        raw_buffers.insert("y".to_string(), f32_bytes(&y_vals));
        raw_buffers.insert("z".to_string(), f32_bytes(&z_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; rows * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("rows".to_string(), rows);
        concrete_dims.insert("k".to_string(), k);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_k".to_string(), k as u64);
        assert_sim_within_certified_tolerance(
            "loop_precancelled_sim",
            ptx_loop,
            &spec_loop_pass,
            &launch_loop,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
    }
}

// ============================================================================
// Online Softmax Exact-Zero Init Gate & `O * rcp(l)` Epilogue Envelope
// ============================================================================

#[test]
fn online_softmax_zero_init_gate_and_rcp_mul_epilogue() {
    let (_, base_ptx, mut spec, launch) = load_flagship_artifacts("online_softmax_swa_attn_bf16");
    set_param_range(&mut spec, "q", -1.0, 1.0);
    set_param_range(&mut spec, "k", -1.0, 1.0);
    set_param_range(&mut spec, "v", -1.0, 1.0);
    spec.numerics.tolerance = Some(ErrorTolerance {
        abs_tol: 4e-3,
        rel_tol: 5e-3,
        scale: ToleranceScale::Exact,
    });

    // Part A: Mutating the online-softmax accumulator initial value from exact `0.0` to `100.0`
    // on a large-T recurrence loop (`max_trips = 128 > 32`) MUST prevent attaching the coupled
    // online-softmax theorem (`CoupledAccum` not attached), causing `check_numerics` to reject
    // with `ErrorToleranceExceeded` while `o_0 = 0.0` certifies cleanly.
    {
        let ptx_full_causal_zero = base_ptx.replace("\r\n", "\n").replace(
            "    sub.s32 %r3, %r1, 7;\n    max.s32 %r4, %r3, 0;",
            "    mov.u32 %r4, 0;",
        );
        assert!(
            ptx_full_causal_zero.contains("mov.u32 %r4, 0;"),
            "failed to widen online softmax loop to full causal T <= 128"
        );
        let ptx_full_causal_nonzero =
            ptx_full_causal_zero.replace("mov.f32 %f3, 0f00000000;", "mov.f32 %f3, 0f42c80000;");
        assert_ne!(
            ptx_full_causal_nonzero, ptx_full_causal_zero,
            "expected accumulator init `mov.f32 %f3, 0f00000000;` in online softmax PTX"
        );
        assert_ptxas_sm120a_zero_spills("online_softmax_full_zero_o0", &ptx_full_causal_zero);
        assert_ptxas_sm120a_zero_spills("online_softmax_full_nonzero_o0", &ptx_full_causal_nonzero);

        let mut verified = BTreeMap::new();
        verified.insert(
            "out".to_string(),
            VerifiedOutputEquiv {
                value_proved: true,
                magnitude_non_inflated: true,
                root_cast_dtype: None,
                discontinuous_spec: false,
            },
        );

        let parsed_ok = parse_ptx(&ptx_full_causal_zero).expect("parse full causal zero o_0 ptx");
        let lowered_ok =
            lower_entry_to_core(&parsed_ok, &spec, &launch).expect("lower base softmax");
        let out_ok = check_numerics(
            &lowered_ok,
            &spec,
            &launch,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            out_ok.failures.is_empty() && out_ok.inconclusives.is_empty(),
            "baseline exact-zero o_0 should certify cleanly on large-T recurrence: failures={:#?}, inconclusives={:#?}",
            out_ok.failures,
            out_ok.inconclusives
        );

        let parsed_bad =
            parse_ptx(&ptx_full_causal_nonzero).expect("parse full causal nonzero o_0 ptx");
        let lowered_bad =
            lower_entry_to_core(&parsed_bad, &spec, &launch).expect("lower nonzero o_0 softmax");
        let out_bad = check_numerics(
            &lowered_bad,
            &spec,
            &launch,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            out_bad
                .failures
                .iter()
                .any(|f| { f.domain == Domain::Numerics && f.code == "ErrorToleranceExceeded" }),
            "non-zero o_0 = 100.0 MUST NOT unlock coupled softmax theorem, got: {:#?}",
            out_bad.failures
        );
    }

    // Part B: Online softmax using `rcp.approx.ftz.f32` + `mul.rn.f32` epilogue (`O * rcp(l)`)
    // certifies under Dual verification with sound tolerance and passes differential `simulate_grid`.
    {
        let ptx_rcp_mul = base_ptx.replace(
            "div.rn.f32 %f20, %f3, %f2;",
            "rcp.approx.ftz.f32 %f19, %f2;\n    mul.rn.f32 %f20, %f3, %f19;",
        );
        assert_ne!(
            ptx_rcp_mul, base_ptx,
            "expected `div.rn.f32 %f20, %f3, %f2;` in flagship softmax PTX"
        );
        assert_ptxas_sm120a_zero_spills("online_softmax_rcp_mul", &ptx_rcp_mul);

        assert_dual_pass("online_softmax_rcp_mul_pass", &ptx_rcp_mul, &spec, &launch);

        // Tightening below `bf16` + `rcp.approx` error floor MUST fail `ErrorToleranceExceeded`.
        let mut spec_tight = spec.clone();
        spec_tight.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-4,
            rel_tol: 1e-3,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "online_softmax_rcp_mul_tight_fail",
            &ptx_rcp_mul,
            &spec_tight,
            &launch,
        );

        let t = 16usize;
        let d = 32usize;
        let mut q_vals = vec![0.0_f32; t * d];
        let mut k_vals = vec![0.0_f32; t * d];
        let mut v_vals = vec![0.0_f32; t * d];
        for r in 0..t {
            for c in 0..d {
                q_vals[r * d + c] = (((r * 13 + c * 5) as f32) * 0.21).sin() * 0.9;
                k_vals[r * d + c] = (((r * 7 + c * 11) as f32) * 0.19).cos() * 0.9;
                v_vals[r * d + c] = if c == 0 {
                    if r % 2 == 0 { 0.75 } else { -0.75 }
                } else {
                    (((r * 17 + c * 3) as f32) * 0.13).sin() * 0.9
                };
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("q".to_string(), bf16_bytes(&q_vals));
        raw_buffers.insert("k".to_string(), bf16_bytes(&k_vals));
        raw_buffers.insert("v".to_string(), bf16_bytes(&v_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; t * d * 2]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("T".to_string(), t);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_tok".to_string(), t as u64);

        assert_sim_within_certified_tolerance(
            "online_softmax_rcp_mul_sim",
            &ptx_rcp_mul,
            &spec,
            &launch,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [t as u32, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
    }
}

// ============================================================================
// Mixed `{-Inf} U [1, 2]` `max` Preserving `ideal_lo = 0` & `atom.global.max`
// ============================================================================

#[test]
fn mixed_neg_inf_max_preserves_zero_lower_bound_and_atomic_max() {
    // Part A: Causal-masked `selp.f32` producing `{-Inf} U [1, 2]` followed by `max.f32` against
    // `y = (ya * w) - 4.0` in `[0, 0.4625]` (nonzero `exact_abs ~ 2.7e-7`).
    // On the `-Inf` branch, `max(-Inf, y) = y` reaches `0`, so `ideal_lo = 0` MUST be preserved:
    // `abs_tol = 0.0, rel_tol = 1e-6` MUST FAIL `ErrorToleranceExceeded`, while
    // `abs_tol = 1e-6, rel_tol = 1e-6` PASSES and matches `simulate_grid` at `y = 0`.
    {
        let ptx_mask_max = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_causal_mask_max(
    .param .u64 x,
    .param .u64 ya,
    .param .u64 w,
    .param .u64 out
) {
    .reg .pred %p<1>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<7>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [ya];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    setp.ge.u32 %p0, %r0, 16;
    selp.f32 %f3, 0fff800000, %f0, %p0;
    mul.rn.f32 %f4, %f1, %f2;
    sub.rn.f32 %f5, %f4, 0f40800000;
    max.f32 %f6, %f3, %f5;
    st.global.f32 [%rd8], %f6;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("causal_mask_max", ptx_mask_max);
        let launch_mask = simple_launch("k_causal_mask_max", ["1", "1", "1"], [32, 1, 1], 0);
        let make_mask_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("n".to_string(), dim_eq(32));
            OpSpec {
                op_name: "causal_mask_neg_inf_max".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "x",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((1.0, 2.0)),
                        None,
                    ),
                    buf_param(
                        "ya",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((4.0, 4.25)),
                        None,
                    ),
                    buf_param(
                        "w",
                        SpecDType::F32,
                        &["n"],
                        BufferAccess::In,
                        Some((1.0, 1.05)),
                        None,
                    ),
                    buf_param("out", SpecDType::F32, &["n"], BufferAccess::Out, None, None),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "prod".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["ya".to_string(), "w".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "y".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["prod".to_string()],
                        const_f64: Some(-4.0),
                    },
                    TensorNode::Pointwise {
                        out: "max_xy".to_string(),
                        func: PointwiseOp::Max,
                        inputs: vec!["x".to_string(), "y".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Slice {
                        out: "lo_half".to_string(),
                        input: "max_xy".to_string(),
                        axis: 0,
                        start: "0".to_string(),
                        end: "16".to_string(),
                    },
                    TensorNode::Slice {
                        out: "hi_half".to_string(),
                        input: "y".to_string(),
                        axis: 0,
                        start: "16".to_string(),
                        end: "32".to_string(),
                    },
                    TensorNode::Concat {
                        out: "out".to_string(),
                        inputs: vec!["lo_half".to_string(), "hi_half".to_string()],
                        axis: 0,
                    },
                ],
            }
        };

        let mut verified = BTreeMap::new();
        verified.insert(
            "out".to_string(),
            VerifiedOutputEquiv {
                value_proved: true,
                magnitude_non_inflated: true,
                root_cast_dtype: None,
                discontinuous_spec: false,
            },
        );
        let parsed = parse_ptx(ptx_mask_max).expect("parse causal_mask_max");

        // Zero `abs_tol` MUST be rejected because `max(-Inf, y)` reaches `ideal_lo = 0` while `y`
        // carries nonzero additive cancellation error `exact_abs ~ 2.7e-7`.
        let spec_zero_abs = make_mask_spec(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        let lowered_fail = lower_entry_to_core(&parsed, &spec_zero_abs, &launch_mask)
            .expect("lower causal_mask_max fail");
        let out_fail = check_numerics(
            &lowered_fail,
            &spec_zero_abs,
            &launch_mask,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            out_fail
                .failures
                .iter()
                .any(|f| f.domain == Domain::Numerics && f.code == "ErrorToleranceExceeded"),
            "expected abs_tol=0 to be rejected when `-Inf` branch exposes ideal_lo=0, got: {:#?}",
            out_fail.failures
        );

        // Sound `abs_tol >= exact_abs` certifies cleanly.
        let spec_ok = make_mask_spec(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        let lowered_ok =
            lower_entry_to_core(&parsed, &spec_ok, &launch_mask).expect("lower causal_mask_max ok");
        let out_ok = check_numerics(
            &lowered_ok,
            &spec_ok,
            &launch_mask,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            out_ok.failures.is_empty() && out_ok.inconclusives.is_empty(),
            "expected sound abs_tol=1e-6 to pass, got failures={:#?}, inconclusives={:#?}",
            out_ok.failures,
            out_ok.inconclusives
        );

        // Differential `simulate_grid` check including `y = 0.0` and near-zero rounding error on
        // the `-Inf` branch (`tid >= 16`).
        let mut x_vals = vec![1.5_f32; 32];
        let mut ya_vals = vec![4.0_f32; 32];
        let mut w_vals = vec![1.0_f32; 32];
        // Lane 16 (`-Inf` branch): exact `y = 0.0`.
        // Lane 17 (`-Inf` branch): near-zero `y` with f32 rounding error in `ya * w`.
        ya_vals[17] = 4.0 + 2.0_f32.powi(-20);
        w_vals[17] = 1.0 + 2.0_f32.powi(-21);
        for i in 0..32 {
            x_vals[i] = 1.0 + (i as f32) * 0.03;
            if i != 16 && i != 17 {
                ya_vals[i] = 4.0 + (i as f32) * 0.007;
                w_vals[i] = 1.0 + (i as f32) * 0.001;
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("x".to_string(), f32_bytes(&x_vals));
        raw_buffers.insert("ya".to_string(), f32_bytes(&ya_vals));
        raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; 32 * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("n".to_string(), 32);
        let eval = assert_sim_within_certified_tolerance(
            "causal_mask_max_sim",
            ptx_mask_max,
            &spec_ok,
            &launch_mask,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                ..Default::default()
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                ..Default::default()
            },
        );
        assert_eq!(
            eval["out"].exact[16], 0.0,
            "lane 16 (`-Inf` branch) should evaluate exact 0.0"
        );
    }

    // Part B: Vector `atom.global.max.noftz.v2.bf16` fails closed on `ErrorTolerance` (no unsound
    // certification via loose interval join).
    {
        let ptx_atom_max = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_atom_max_bf16(.param .u64 x, .param .u64 out)
{
    .reg .b16 %h<4>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [out];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.v2.b16 {%h0, %h1}, [%rd3];
    atom.global.max.noftz.v2.bf16 {%h2, %h3}, [%rd4], {%h0, %h1};
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("atom_max_v2_bf16", ptx_atom_max);
        let mut dims = BTreeMap::new();
        dims.insert("n".to_string(), dim_eq(64));
        let spec_atom = OpSpec {
            op_name: "atom_max_v2_bf16".to_string(),
            dims,
            params: vec![
                buf_param(
                    "x",
                    SpecDType::Bf16,
                    &["n"],
                    BufferAccess::In,
                    Some((1.0, 2.0)),
                    None,
                ),
                buf_param(
                    "out",
                    SpecDType::Bf16,
                    &["n"],
                    BufferAccess::InOut,
                    Some((0.0, 0.5)),
                    None,
                ),
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: Some(ErrorTolerance {
                    abs_tol: 0.0,
                    rel_tol: 1e-3,
                    scale: ToleranceScale::Exact,
                }),
            },
            math: vec![TensorNode::Pointwise {
                out: "out".to_string(),
                func: PointwiseOp::Max,
                inputs: vec!["out".to_string(), "x".to_string()],
                const_f64: None,
            }],
        };
        let launch_atom = simple_launch("k_atom_max_bf16", ["1", "1", "1"], [32, 1, 1], 0);
        let parsed = parse_ptx(ptx_atom_max).expect("parse atom_max_v2_bf16");
        let lowered =
            lower_entry_to_core(&parsed, &spec_atom, &launch_atom).expect("lower atom_max_v2_bf16");
        let mut verified = BTreeMap::new();
        verified.insert(
            "out".to_string(),
            VerifiedOutputEquiv {
                value_proved: true,
                magnitude_non_inflated: true,
                root_cast_dtype: None,
                discontinuous_spec: false,
            },
        );
        let num_out = check_numerics(
            &lowered,
            &spec_atom,
            &launch_atom,
            &BTreeSet::new(),
            true,
            &verified,
        );
        assert!(
            num_out
                .failures
                .iter()
                .any(|f| f.domain == Domain::Numerics && f.code == "ErrorToleranceExceeded"),
            "expected vector atom.global.max to fail closed on ErrorTolerance, got: {:#?}",
            num_out.failures
        );
    }

    // Part C: Full Dual verification on a `-Inf`-initialized counted `Reduce(Max)` loop over
    // pre-cancelled `y = ya * w - 4.0` in `[0, 0.4625]`: rejects `abs_tol = 0, rel_tol = 1e-6`
    // and certifies `abs_tol = 1e-6, rel_tol = 1e-6` with differential `simulate_grid` check.
    {
        let ptx_loop_max = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_loop_neg_inf_max(
    .param .u64 ya,
    .param .u64 w,
    .param .u64 out,
    .param .u32 n_k
) {
    .reg .pred %p<1>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [ya];
    ld.param.u64 %rd1, [w];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r0, [n_k];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd5, %r3, 4;
    mov.f32 %f0, 0fff800000;
    mov.u32 %r2, 0;
L_LOOP:
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_EXIT;
    mad.wide.u32 %rd6, %r2, 4, %rd5;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    ld.global.f32 %f2, [%rd8];
    mul.rn.f32 %f3, %f1, %f2;
    sub.rn.f32 %f4, %f3, 0f40800000;
    max.f32 %f0, %f0, %f4;
    add.u32 %r2, %r2, 1;
    bra L_LOOP;
L_EXIT:
    st.global.f32 [%rd4], %f0;
    ret;
}
"#;
        assert_ptxas_sm120a_zero_spills("loop_neg_inf_max", ptx_loop_max);
        let launch_lmax = simple_launch("k_loop_neg_inf_max", ["1", "1", "1"], [32, 1, 1], 0);
        let make_lmax_spec = |tol: ErrorTolerance| {
            let mut dims = BTreeMap::new();
            dims.insert("rows".to_string(), dim_eq(32));
            dims.insert("k".to_string(), dim_range(1, 4));
            OpSpec {
                op_name: "loop_neg_inf_max".to_string(),
                dims,
                params: vec![
                    buf_param(
                        "ya",
                        SpecDType::F32,
                        &["rows", "k"],
                        BufferAccess::In,
                        Some((4.0, 4.25)),
                        None,
                    ),
                    buf_param(
                        "w",
                        SpecDType::F32,
                        &["rows", "k"],
                        BufferAccess::In,
                        Some((1.0, 1.05)),
                        None,
                    ),
                    buf_param(
                        "out",
                        SpecDType::F32,
                        &["rows"],
                        BufferAccess::Out,
                        None,
                        None,
                    ),
                    scalar_dim("n_k", "k"),
                ],
                numerics: NumericsPolicy {
                    mode: NumericsMode::ExactAlgebraic,
                    min_acc_dtype: SpecDType::F32,
                    require_finite: true,
                    tolerance: Some(tol),
                },
                math: vec![
                    TensorNode::Pointwise {
                        out: "prod".to_string(),
                        func: PointwiseOp::Mul,
                        inputs: vec!["ya".to_string(), "w".to_string()],
                        const_f64: None,
                    },
                    TensorNode::Pointwise {
                        out: "y".to_string(),
                        func: PointwiseOp::Add,
                        inputs: vec!["prod".to_string()],
                        const_f64: Some(-4.0),
                    },
                    TensorNode::Reduce {
                        out: "out".to_string(),
                        kind: ReduceKind::Max,
                        input: "y".to_string(),
                        axis: Some(1),
                        keepdims: false,
                        eps: None,
                    },
                ],
            }
        };

        let spec_fail = make_lmax_spec(ErrorTolerance {
            abs_tol: 0.0,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        assert_dual_tolerance_exceeded(
            "loop_neg_inf_max_zero_abs_fail",
            ptx_loop_max,
            &spec_fail,
            &launch_lmax,
        );

        let spec_pass = make_lmax_spec(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-6,
            scale: ToleranceScale::Exact,
        });
        assert_dual_pass(
            "loop_neg_inf_max_pass",
            ptx_loop_max,
            &spec_pass,
            &launch_lmax,
        );

        let (rows, k) = (32usize, 4usize);
        let mut ya_vals = vec![4.0_f32; rows * k];
        let mut w_vals = vec![1.0_f32; rows * k];
        for r in 1..rows {
            for j in 0..k {
                ya_vals[r * k + j] = 4.0 + ((r + j) % 5) as f32 * 0.05;
                w_vals[r * k + j] = 1.0 + ((r * 3 + j) % 4) as f32 * 0.01;
            }
        }
        let mut raw_buffers = BTreeMap::new();
        raw_buffers.insert("ya".to_string(), f32_bytes(&ya_vals));
        raw_buffers.insert("w".to_string(), f32_bytes(&w_vals));
        raw_buffers.insert("out".to_string(), vec![0u8; rows * 4]);
        let mut concrete_dims = BTreeMap::new();
        concrete_dims.insert("rows".to_string(), rows);
        concrete_dims.insert("k".to_string(), k);
        let mut scalars_u64 = BTreeMap::new();
        scalars_u64.insert("n_k".to_string(), k as u64);
        assert_sim_within_certified_tolerance(
            "loop_neg_inf_max_sim",
            ptx_loop_max,
            &spec_pass,
            &launch_lmax,
            &ConcreteInputs {
                dims: concrete_dims,
                raw_buffers: raw_buffers.clone(),
                scalars_f64: BTreeMap::new(),
                scalars_u64: scalars_u64.clone(),
            },
            &SimConfig {
                grid: [1, 1, 1],
                block: [32, 1, 1],
                buffers: raw_buffers,
                scalars: scalars_u64,
                ..Default::default()
            },
        );
    }
}
