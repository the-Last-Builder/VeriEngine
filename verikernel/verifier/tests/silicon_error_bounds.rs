#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;

use common::{
    SplitMix64, bf16_to_le_bytes as bf16_bytes, decode_hex, encode_hex,
    f32_to_le_bytes as f32_bytes, sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::PathBuf;
use verikernel::hw_numerics::{
    bf16_to_f32, e2m1_to_f32, e4m3_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite,
    f32_to_e4m3_rn_satfinite, f32_to_f16_rn, f32_to_ue4m3_rn_sat, f32_to_ue8m0_rp_satfinite,
    ue4m3_to_f32, ue8m0_to_f32,
};
use verikernel::ptx::{ResolvedParamTarget, parse_ptx, resolve_entry_params};
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, DimBound, ErrorTolerance, EvalOutputWithMagnitude, LaunchBinding,
    NumericsMode, NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, ShapeDimExpr,
    SpecDType, TensorNode, ToleranceScale, ValueRange, eval_op_spec_encoded,
    eval_op_spec_with_magnitude,
};
use verikernel::verify::{DomainStatus, Verdict, VerifyConfig, verify_ptx};

const SCHEMA_VERSION: u32 = 1;
const TRIALS_PER_KERNEL: u32 = 256;
const ADVERSARIAL_TRIAL_COUNT: u32 = 6;
const MAX_PINNED_WITNESS_TRIALS: usize = 8;
const EXPECTED_KERNEL_COUNT: usize = 19;
const EXPECTED_CERTIFIED_OUTPUT_COUNT: usize = 20;

// ============================================================================
// Core Types & Calibration Schemas
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SimParityClass {
    BitExactZeroUlp,
    AtomicArrivalBounded,
    SfuEnvelopeBounded,
}

struct KernelCase {
    case_id: &'static str,
    ptx: String,
    spec: OpSpec,
    launch: LaunchBinding,
    sim_parity_class: SimParityClass,
    output_parity_overrides: BTreeMap<String, SimParityClass>,
    val_dims: BTreeMap<String, usize>,
    val_grid: [u32; 3],
}

impl KernelCase {
    fn output_parity_class(&self, buf_name: &str) -> SimParityClass {
        self.output_parity_overrides
            .get(buf_name)
            .copied()
            .unwrap_or(self.sim_parity_class)
    }
}

struct TrialFixture {
    trial_index: u32,
    tag: String,
    concrete: ConcreteInputs,
    sim_cfg: SimConfig,
    initial_null_slot_bytes: BTreeMap<String, Vec<u8>>,
}

#[derive(Debug, Serialize)]
struct ExportSuiteBundle {
    schema_version: u32,
    suite_sha256: String,
    kernels: Vec<ExportKernelBundle>,
}

#[derive(Debug, Serialize)]
struct ExportKernelBundle {
    case_id: String,
    entry: String,
    ptx: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    trials_input_sha256: String,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    dynamic_smem_bytes: u32,
    pdl: bool,
    params: Vec<BundleParam>,
    trials: Vec<BundleTrial>,
}

#[derive(Debug, Clone, Serialize)]
struct BundleParam {
    kind: String,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    access: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
struct BundleTrial {
    trial_index: u32,
    tag: String,
    buffers_hex: BTreeMap<String, String>,
    scalars: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct KernelDigestFingerprint<'a> {
    case_id: &'a str,
    entry: &'a str,
    ptx_sha256: &'a str,
    spec_sha256: &'a str,
    launch_sha256: &'a str,
    trials_input_sha256: &'a str,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    dynamic_smem_bytes: u32,
    pdl: bool,
    params: &'a [BundleParam],
}

#[derive(Debug, Deserialize)]
struct RawHwReport {
    schema_version: u32,
    gpu_name: String,
    compute_capability: String,
    driver_version: u32,
    ptxas_version: String,
    suite_sha256: String,
    kernels: Vec<RawHwKernel>,
}

#[derive(Debug, Deserialize)]
struct RawHwKernel {
    case_id: String,
    entry: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    trials_input_sha256: String,
    registers: u32,
    smem_bytes: u32,
    spill_bytes: u32,
    sass_opcodes: Vec<String>,
    trials: Vec<RawHwTrial>,
}

#[derive(Debug, Deserialize)]
struct RawHwTrial {
    trial_index: u32,
    tag: String,
    outputs_hex: BTreeMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct DistilledCalibrationReport {
    schema_version: u32,
    gpu_name: String,
    compute_capability: String,
    driver_version: u32,
    ptxas_version: String,
    suite_sha256: String,
    trials_per_kernel: u32,
    total_kernels: usize,
    total_certified_outputs: usize,
    total_trials_executed: usize,
    total_certified_violations: usize,
    kernels: Vec<DistilledKernelReport>,
}

#[derive(Debug, Serialize, Deserialize)]
struct DistilledKernelReport {
    case_id: String,
    entry: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    trials_input_sha256: String,
    registers: u32,
    smem_bytes: u32,
    spill_bytes: u32,
    sass_opcodes: Vec<String>,
    sim_parity_class: SimParityClass,
    trials_evaluated: usize,
    null_slot_preserved_all_trials: bool,
    outputs: BTreeMap<String, OutputAggregateStats>,
    pinned_witness_trials: Vec<PinnedWitnessTrial>,
}

#[derive(Debug, Serialize, Deserialize)]
struct CertifiedToleranceSummary {
    abs_tol: f64,
    rel_tol: f64,
    scale: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct OutputAggregateStats {
    dtype: String,
    certified_tolerance: Option<CertifiedToleranceSummary>,
    parity_class: SimParityClass,
    total_elements_checked: usize,
    violation_count: usize,
    max_abs_err: f64,
    max_abs_err_trial: u32,
    max_budget_utilization: f64,
    max_budget_utilization_trial: u32,
    max_sim_vs_silicon_abs: f64,
    max_sim_vs_silicon_ulp: u32,
    max_sim_vs_silicon_trial: u32,
    sim_trials_checked: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct PinnedWitnessTrial {
    trial_index: u32,
    tag: String,
    selection_reasons: Vec<String>,
    outputs_hex: BTreeMap<String, String>,
}

// ============================================================================
// Floating-Point & Binary Packing Helpers (shared PRNG/SHA/hex live in `common`)
// ============================================================================

fn ptx_f32_hex(val: f32) -> String {
    format!("0f{:08x}", val.to_bits())
}

fn bf16_raw_bytes(bits: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() * 2);
    for &b in bits {
        out.extend_from_slice(&b.to_le_bytes());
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

fn decode_float_bytes(bytes: &[u8], dtype: SpecDType) -> Vec<f64> {
    match dtype {
        SpecDType::F32 => {
            assert_eq!(bytes.len() % 4, 0, "unaligned f32 buffer");
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect()
        }
        SpecDType::Bf16 => {
            assert_eq!(bytes.len() % 2, 0, "unaligned bf16 buffer");
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
                .collect()
        }
        SpecDType::F16 => {
            assert_eq!(bytes.len() % 2, 0, "unaligned f16 buffer");
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
                .collect()
        }
        other => panic!("unexpected float output dtype `{other:?}`"),
    }
}

fn f32_ulp_dist(a: u32, b: u32) -> u32 {
    let norm = |u: u32| -> i64 {
        if (u & 0x7fff_ffff) == 0 {
            0
        } else if (u & 0x8000_0000) != 0 {
            -i64::from(u & 0x7fff_ffff)
        } else {
            i64::from(u)
        }
    };
    let d = norm(a).abs_diff(norm(b));
    u32::try_from(d).unwrap_or(u32::MAX)
}

fn bf16_ulp_dist(a: u16, b: u16) -> u32 {
    let norm = |u: u16| -> i32 {
        if (u & 0x7fff) == 0 {
            0
        } else if (u & 0x8000) != 0 {
            -i32::from(u & 0x7fff)
        } else {
            i32::from(u)
        }
    };
    norm(a).abs_diff(norm(b))
}

fn f16_ulp_dist(a: u16, b: u16) -> u32 {
    bf16_ulp_dist(a, b)
}

fn clamp_f32_to_range(v: f64, lo: f64, hi: f64) -> f32 {
    let mut f = v.clamp(lo, hi) as f32;
    if !f.is_finite() {
        f = lo as f32;
    }
    if f64::from(f) < lo {
        f = f.next_up();
    }
    if f64::from(f) > hi {
        f = f.next_down();
    }
    assert!(
        f.is_finite() && f64::from(f) >= lo && f64::from(f) <= hi,
        "clamped f32 {f} outside [{lo}, {hi}]"
    );
    f
}

fn quantize_bf16_in_range(v: f64, lo: f64, hi: f64) -> u16 {
    let mut b = f32_to_bf16_rn(clamp_f32_to_range(v, lo, hi));
    let mut val = f64::from(bf16_to_f32(b));
    if val < lo {
        b = next_ieee16_toward(b, true);
        val = f64::from(bf16_to_f32(b));
    }
    if val > hi {
        b = next_ieee16_toward(b, false);
        val = f64::from(bf16_to_f32(b));
    }
    assert!(
        val.is_finite() && val >= lo && val <= hi,
        "bf16 0x{b:04x} ({val}) outside [{lo}, {hi}]"
    );
    b
}

fn next_ieee16_toward(bits: u16, up: bool) -> u16 {
    if (bits & 0x7fff) == 0 {
        return if up { 0x0001 } else { 0x8001 };
    }
    let neg = (bits & 0x8000) != 0;
    if up {
        if neg { bits - 1 } else { bits + 1 }
    } else if neg {
        bits + 1
    } else {
        bits - 1
    }
}

fn quantize_f16_in_range(v: f64, lo: f64, hi: f64) -> u16 {
    let mut h = f32_to_f16_rn(clamp_f32_to_range(v, lo, hi));
    let mut val = f64::from(f16_to_f32(h));
    if val < lo {
        h = next_ieee16_toward(h, true);
        val = f64::from(f16_to_f32(h));
    }
    if val > hi {
        h = next_ieee16_toward(h, false);
        val = f64::from(f16_to_f32(h));
    }
    assert!(
        val.is_finite() && val >= lo && val <= hi,
        "f16 0x{h:04x} ({val}) outside [{lo}, {hi}]"
    );
    h
}

fn valid_e4m3_codes_in_range(lo: f64, hi: f64) -> Vec<u8> {
    let mut out = Vec::new();
    for b in 0u8..=255u8 {
        if (b & 0x7f) == 0x7f {
            continue;
        }
        let v = f64::from(e4m3_to_f32(b));
        if v.is_finite() && v >= lo && v <= hi {
            out.push(b);
        }
    }
    assert!(!out.is_empty(), "no valid e4m3 codes in range [{lo}, {hi}]");
    out
}

fn valid_ue4m3_codes_in_range(lo: f64, hi: f64) -> Vec<u8> {
    let mut out = Vec::new();
    for b in 0u8..=0x7eu8 {
        let v = f64::from(ue4m3_to_f32(b));
        if v.is_finite() && v >= lo && v <= hi {
            out.push(b);
        }
    }
    assert!(
        !out.is_empty(),
        "no valid ue4m3 codes in range [{lo}, {hi}]"
    );
    out
}

fn valid_ue8m0_codes_in_range(lo: f64, hi: f64) -> Vec<u8> {
    let mut out = Vec::new();
    for b in 0u8..=254u8 {
        let v = f64::from(ue8m0_to_f32(b));
        if v.is_finite() && v >= lo && v <= hi {
            out.push(b);
        }
    }
    assert!(
        !out.is_empty(),
        "no valid ue8m0 codes in range [{lo}, {hi}]"
    );
    out
}

fn valid_e2m1_nibbles_in_range(lo: f64, hi: f64) -> Vec<u8> {
    let mut out = Vec::new();
    for n in 0u8..16u8 {
        let v = f64::from(e2m1_to_f32(n));
        if v.is_finite() && v >= lo && v <= hi {
            out.push(n);
        }
    }
    assert!(
        !out.is_empty(),
        "no valid e2m1 nibbles in range [{lo}, {hi}]"
    );
    out
}

// ============================================================================
// Spec & Corpus Loading Helpers
// ============================================================================

fn load_flagship_artifacts(name: &str) -> (String, OpSpec, LaunchBinding) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/flagship")
        .join(name);
    let ptx = std::fs::read_to_string(dir.join("kernel.ptx"))
        .unwrap_or_else(|e| panic!("read flagship `{name}` kernel.ptx: {e}"));
    let spec = OpSpec::from_json_str(
        &std::fs::read_to_string(dir.join("spec.json"))
            .unwrap_or_else(|e| panic!("read flagship `{name}` spec.json: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse flagship `{name}` spec.json: {e}"));
    let launch = LaunchBinding::from_json_str(
        &std::fs::read_to_string(dir.join("launch.json"))
            .unwrap_or_else(|e| panic!("read flagship `{name}` launch.json: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse flagship `{name}` launch.json: {e}"));
    (ptx, spec, launch)
}

fn load_adversarial_blue_artifacts(name: &str) -> (String, OpSpec, LaunchBinding) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/adversarial")
        .join(name);
    let ptx = std::fs::read_to_string(dir.join("clean.ptx"))
        .unwrap_or_else(|e| panic!("read adversarial `{name}` clean.ptx: {e}"));
    let spec = OpSpec::from_json_str(
        &std::fs::read_to_string(dir.join("spec.json"))
            .unwrap_or_else(|e| panic!("read adversarial `{name}` spec.json: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse adversarial `{name}` spec.json: {e}"));
    let launch = LaunchBinding::from_json_str(
        &std::fs::read_to_string(dir.join("launch_clean.json"))
            .unwrap_or_else(|e| panic!("read adversarial `{name}` launch_clean.json: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse adversarial `{name}` launch_clean.json: {e}"));
    (ptx, spec, launch)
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
        multi_gpu: None,
    }
}

fn dims_map(pairs: &[(&str, usize)]) -> BTreeMap<String, usize> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

fn eval_shape_elems(shape: &[String], dims: &BTreeMap<String, usize>) -> usize {
    let mut total = 1usize;
    for tok in shape {
        let parsed =
            ShapeDimExpr::parse(tok).unwrap_or_else(|e| panic!("parse shape expr `{tok}`: {e}"));
        let d = parsed
            .eval(dims)
            .unwrap_or_else(|e| panic!("eval shape expr `{tok}` with dims {dims:?}: {e}"));
        total = total
            .checked_mul(d)
            .unwrap_or_else(|| panic!("overflow computing element count for shape {shape:?}"));
    }
    total
}

fn resolve_grid(launch: &LaunchBinding, dims: &BTreeMap<String, usize>) -> [u32; 3] {
    let mut out = [1u32; 3];
    for (axis, tok) in launch.grid.iter().enumerate() {
        let parsed =
            ShapeDimExpr::parse(tok).unwrap_or_else(|e| panic!("parse grid expr `{tok}`: {e}"));
        let v = parsed
            .eval(dims)
            .unwrap_or_else(|e| panic!("eval grid expr `{tok}` with dims {dims:?}: {e}"));
        out[axis] = u32::try_from(v).expect("grid dim fits u32");
    }
    out
}

// ============================================================================
// PTX Builders for Non-Corpus Kernels
// ============================================================================

fn build_tiled_gemm_f16_ptx() -> (String, LaunchBinding) {
    let (bf16_ptx, _, mut launch) = load_flagship_artifacts("tiled_gemm_bf16");
    let f16_ptx = bf16_ptx
        .replace("tiled_gemm_bf16", "tiled_gemm_f16")
        .replace(".f32.bf16.bf16.f32", ".f32.f16.f16.f32");
    launch.entry = "tiled_gemm_f16".to_string();
    (f16_ptx, launch)
}

fn build_tiled_gemm_f16_spec(op_name: &str, lo: f64, hi: f64, tol: ErrorTolerance) -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert("M".to_string(), dim_eq(32));
    dims.insert("N".to_string(), dim_eq(16));
    dims.insert("K".to_string(), dim_eq(32));
    OpSpec {
        op_name: op_name.to_string(),
        dims,
        params: vec![
            buf_param(
                "a",
                SpecDType::F16,
                &["M", "K"],
                BufferAccess::In,
                Some((lo, hi)),
                None,
            ),
            buf_param(
                "b",
                SpecDType::F16,
                &["N", "K"],
                BufferAccess::In,
                Some((lo, hi)),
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
    }
}

fn build_rmsnorm_d32_ftz_case() -> KernelCase {
    let eps = 1.0e-6_f64;
    let eps_hex = ptx_f32_hex(eps as f32);
    let inv_32_hex = ptx_f32_hex(1.0_f32 / 32.0_f32);
    let ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry rmsnorm_d32_ftz(.param .u64 x, .param .u64 y, .param .u32 n_rows)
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
    rsqrt.approx.ftz.f32 %f5, %f4;
    mul.rn.f32 %f6, %f0, %f5;
    st.global.f32 [%rd5], %f6;
L_DONE:
    ret;
}}
"#
    );

    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_range(1, 16));
    dims.insert("cols".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "rmsnorm_d32_ftz".to_string(),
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
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-7,
                rel_tol: 1e-5,
                scale: ToleranceScale::Exact,
            }),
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
    };
    let launch = simple_launch("rmsnorm_d32_ftz", ["rows", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("rows", 8), ("cols", 32)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "rmsnorm_d32_ftz",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_rmsnorm_d256_loop_ftz_case() -> KernelCase {
    let eps = 1.0e-6_f64;
    let eps_hex = ptx_f32_hex(eps as f32);
    let inv_256_hex = ptx_f32_hex(1.0_f32 / 256.0_f32);
    let mut ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry rmsnorm_d256_loop_ftz(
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
    rsqrt.approx.ftz.f32 %f6, %f5;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd3, %rd7;
    add.u64 %rd9, %rd4, %rd7;
"#
    );
    for k in 0..8 {
        let byte_off = k * 128;
        let _ = writeln!(
            ptx,
            "    ld.global.f32 %f7, [%rd8 + {byte_off}];\n    mul.rn.f32 %f8, %f7, %f6;\n    st.global.f32 [%rd9 + {byte_off}], %f8;"
        );
    }
    ptx.push_str("L_DONE:\n    ret;\n}\n");

    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_range(1, 16));
    dims.insert("cols".to_string(), dim_eq(256));
    let spec = OpSpec {
        op_name: "rmsnorm_d256_loop_ftz".to_string(),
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
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-7,
                rel_tol: 1e-5,
                scale: ToleranceScale::Exact,
            }),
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
    };
    let launch = simple_launch("rmsnorm_d256_loop_ftz", ["rows", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("rows", 4), ("cols", 256)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "rmsnorm_d256_loop_ftz",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_swiglu_wide_1000_ftz_rcp_case() -> KernelCase {
    let log2e_hex = ptx_f32_hex(std::f64::consts::LOG2_E as f32);
    let ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry swiglu_wide_1000_ftz_rcp(.param .u64 gate, .param .u64 up, .param .u64 out)
{{
    .reg .b32 %r<2>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<9>;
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
    ex2.approx.ftz.f32 %f4, %f3;
    add.rn.f32 %f5, %f4, 0f3f800000;
    rcp.approx.ftz.f32 %f6, %f5;
    mul.rn.f32 %f7, %f0, %f6;
    mul.rn.f32 %f8, %f7, %f1;
    st.global.f32 [%rd6], %f8;
    ret;
}}
"#
    );

    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "swiglu_wide_1000_ftz_rcp".to_string(),
        dims,
        params: vec![
            buf_param(
                "gate",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1000.0, 1000.0)),
                None,
            ),
            buf_param(
                "up",
                SpecDType::F32,
                &["n"],
                BufferAccess::In,
                Some((-1000.0, 1000.0)),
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
                rel_tol: 2e-4,
                scale: ToleranceScale::Exact,
            }),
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
    let launch = simple_launch("swiglu_wide_1000_ftz_rcp", ["1", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("n", 32)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "swiglu_wide_1000_ftz_rcp",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_gelu_tanh_cubic_case() -> KernelCase {
    let k_sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt();
    let k_cubic = 0.044_715_f64;
    let k0_hex = ptx_f32_hex(k_sqrt_2_over_pi as f32);
    let k1_hex = ptx_f32_hex(k_cubic as f32);
    let ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry gelu_tanh_cubic(.param .u64 x, .param .u64 out)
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

    let mut dims = BTreeMap::new();
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "gelu_tanh_cubic".to_string(),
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
    let launch = simple_launch("gelu_tanh_cubic", ["1", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("n", 32)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "gelu_tanh_cubic",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_rope_f32_ftz_case() -> KernelCase {
    let ptx = r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry rope_f32_ftz(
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
    cos.approx.ftz.f32 %f3, %f2;
    sin.approx.ftz.f32 %f4, %f2;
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
"#
    .to_string();

    let mut dims = BTreeMap::new();
    dims.insert("rows".to_string(), dim_range(1, 16));
    dims.insert("head_dim".to_string(), dim_eq(64));
    let spec = OpSpec {
        op_name: "rope_f32_ftz".to_string(),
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
                Some((-6.0, 6.0)),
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
    };
    let launch = simple_launch("rope_f32_ftz", ["rows", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("rows", 4), ("head_dim", 64)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "rope_f32_ftz",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_causal_conv1d_w4_silu_case() -> KernelCase {
    let log2e_hex = ptx_f32_hex(std::f64::consts::LOG2_E as f32);
    let ptx = format!(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry causal_conv1d_w4_silu(
    .param .u64 state_inout,
    .param .u64 x,
    .param .u64 w,
    .param .u64 slot_ids,
    .param .u64 positions,
    .param .u64 y,
    .param .u32 n_tok,
    .param .u32 n_slots
)
{{
    .reg .pred %p<6>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<23>;
    .reg .f32 %f<18>;
    ld.param.u64 %rd0, [state_inout];
    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [slot_ids];
    ld.param.u64 %rd4, [positions];
    ld.param.u64 %rd5, [y];
    ld.param.u32 %r0, [n_tok];
    ld.param.u32 %r1, [n_slots];
    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r3, %tid.x;
    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd3, %rd6;
    add.u64 %rd8, %rd4, %rd6;
    ld.global.u32 %r4, [%rd7];
    ld.global.u32 %r5, [%rd8];
    mul.wide.u32 %rd9, %r3, 16;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f0, [%rd10];
    add.u64 %rd11, %rd10, 4;
    ld.global.f32 %f1, [%rd11];
    add.u64 %rd12, %rd10, 8;
    ld.global.f32 %f2, [%rd12];
    add.u64 %rd13, %rd10, 12;
    ld.global.f32 %f3, [%rd13];
    mul.wide.u32 %rd14, %r2, 128;
    mad.wide.u32 %rd15, %r3, 4, %rd14;
    add.u64 %rd16, %rd1, %rd15;
    add.u64 %rd17, %rd5, %rd15;
    ld.global.f32 %f4, [%rd16];
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    setp.ne.u32 %p1, %r4, 0;
    @!%p1 bra L_ENDIF_0;
    setp.lt.u32 %p2, %r4, %r1;
    @!%p2 bra L_ENDIF_1;
    mul.wide.u32 %rd18, %r4, 384;
    mad.wide.u32 %rd19, %r3, 4, %rd18;
    add.u64 %rd20, %rd0, %rd19;
    add.u64 %rd21, %rd20, 128;
    add.u64 %rd22, %rd20, 256;
    ld.global.f32 %f8, [%rd21];
    ld.global.f32 %f9, [%rd22];
    setp.ge.u32 %p3, %r5, 3;
    @!%p3 bra L_SKIP_T0;
    ld.global.f32 %f10, [%rd20];
    mov.f32 %f5, %f10;
L_SKIP_T0:
    setp.ge.u32 %p4, %r5, 2;
    @!%p4 bra L_SKIP_T1;
    mov.f32 %f6, %f8;
L_SKIP_T1:
    setp.ge.u32 %p5, %r5, 1;
    @!%p5 bra L_SKIP_T2;
    mov.f32 %f7, %f9;
L_SKIP_T2:
    st.global.f32 [%rd20], %f8;
    st.global.f32 [%rd21], %f9;
    st.global.f32 [%rd22], %f4;
L_ENDIF_1:
L_ENDIF_0:
    mul.rn.f32 %f11, %f3, %f4;
    fma.rn.f32 %f11, %f2, %f7, %f11;
    fma.rn.f32 %f11, %f1, %f6, %f11;
    fma.rn.f32 %f11, %f0, %f5, %f11;
    neg.f32 %f12, %f11;
    mul.rn.f32 %f13, %f12, {log2e_hex};
    ex2.approx.ftz.f32 %f14, %f13;
    add.rn.f32 %f15, %f14, 0f3f800000;
    div.rn.f32 %f16, %f11, %f15;
    st.global.f32 [%rd17], %f16;
L_DONE:
    ret;
}}
"#
    );

    let mut dims = BTreeMap::new();
    dims.insert("slots".to_string(), dim_range(2, 256));
    dims.insert("tokens".to_string(), dim_range(1, 1024));
    let spec = OpSpec {
        op_name: "causal_conv1d_w4_silu".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "state_inout".to_string(),
                dtype: SpecDType::F32,
                shape: vec!["slots".to_string(), "3".to_string(), "32".to_string()],
                access: BufferAccess::InOut,
                null_slot_protected: true,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -4.0,
                    max: 4.0,
                }),
                tolerance: None,
            },
            buf_param(
                "x",
                SpecDType::F32,
                &["tokens", "32"],
                BufferAccess::In,
                Some((-4.0, 4.0)),
                None,
            ),
            buf_param(
                "w",
                SpecDType::F32,
                &["32", "4"],
                BufferAccess::In,
                Some((-2.0, 2.0)),
                None,
            ),
            buf_param(
                "slot_ids",
                SpecDType::U32,
                &["tokens"],
                BufferAccess::In,
                None,
                None,
            ),
            buf_param(
                "positions",
                SpecDType::U32,
                &["tokens"],
                BufferAccess::In,
                None,
                None,
            ),
            buf_param(
                "y",
                SpecDType::F32,
                &["tokens", "32"],
                BufferAccess::Out,
                None,
                Some(ErrorTolerance {
                    abs_tol: 5e-5,
                    rel_tol: 2e-4,
                    scale: ToleranceScale::Exact,
                }),
            ),
            scalar_dim("n_tok", "tokens"),
            scalar_dim("n_slots", "slots"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::CausalConv1d {
                out: "conv".to_string(),
                state_inout: "state_inout".to_string(),
                input: "x".to_string(),
                weight: "w".to_string(),
                slot_ids: "slot_ids".to_string(),
                positions: "positions".to_string(),
                window: 4,
                scale: 1.0,
                null_slot_id: 0,
            },
            TensorNode::Pointwise {
                out: "y".to_string(),
                func: PointwiseOp::Silu,
                inputs: vec!["conv".to_string()],
                const_f64: None,
            },
        ],
    };
    let launch = simple_launch("causal_conv1d_w4_silu", ["tokens", "1", "1"], [32, 1, 1], 0);
    let val_dims = dims_map(&[("tokens", 6), ("slots", 8)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    let mut output_parity_overrides = BTreeMap::new();
    output_parity_overrides.insert("state_inout".to_string(), SimParityClass::BitExactZeroUlp);
    output_parity_overrides.insert("y".to_string(), SimParityClass::SfuEnvelopeBounded);
    KernelCase {
        case_id: "causal_conv1d_w4_silu",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides,
        val_dims,
        val_grid,
    }
}

fn build_split_k_red_global_add_f32_case() -> KernelCase {
    let ptx = r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry split_k_red_global_add_f32(.param .u64 x, .param .u64 y)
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
"#
    .to_string();

    let mut dims = BTreeMap::new();
    dims.insert("split_k".to_string(), dim_eq(8));
    dims.insert("n".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "split_k_red_global_add_f32".to_string(),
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
            tolerance: Some(ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Magnitude,
            }),
        },
        math: vec![TensorNode::Reduce {
            out: "y".to_string(),
            input: "x".to_string(),
            kind: ReduceKind::Sum,
            eps: None,
            axis: Some(0),
            keepdims: false,
        }],
    };
    let launch = simple_launch(
        "split_k_red_global_add_f32",
        ["split_k", "1", "1"],
        [32, 1, 1],
        0,
    );
    let val_dims = dims_map(&[("split_k", 8), ("n", 32)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "split_k_red_global_add_f32",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::AtomicArrivalBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

fn build_multiwarp_mma_fa2_noncausal_ptx() -> String {
    let mut s = String::new();
    s.push_str(
        r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry fa2_2warp_mma_bf16_out_lse(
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

    mul.lo.u32 %r30, %r9, 80;
    mad.lo.u32 %r31, %r10, 16, %r30;
    mad.lo.u32 %r32, %r4, 1280, %r31;
    add.u32 %r32, %r15, %r32;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r22, %r23, %r24, %r25}, [%r32];
    add.u32 %r32, %r32, 32;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r26, %r27, %r28, %r29}, [%r32];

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

    mad.lo.u32 %r42, %r4, 16, %r6;
    cvt.u64.u32 %rd13, %r42;
    add.u64 %rd14, %rd5, %rd13;
    add.u64 %rd15, %rd14, 8;
    mul.wide.u32 %rd16, %r33, 64;
    mul.wide.u32 %rd17, %r34, 16;
    add.u64 %rd17, %rd16, %rd17;
    cvt.u64.u32 %rd18, %r8;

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

    mul.wide.u32 %rd20, %r43, 64;
    add.u64 %rd21, %rd20, %rd17;
    add.u64 %rd22, %rd1, %rd21;
    add.u64 %rd23, %rd2, %rd21;
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd22];
    st.shared.v4.u32 [%r38], {%r18, %r19, %r20, %r21};
    ld.global.v4.u32 {%r18, %r19, %r20, %r21}, [%rd23];
    st.shared.v4.u32 [%r39], {%r18, %r19, %r20, %r21};
    bar.sync 0;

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

    mul.rn.f32 %f20, %f20, 0f3e3504f3;
    mul.rn.f32 %f21, %f21, 0f3e3504f3;
    mul.rn.f32 %f22, %f22, 0f3e3504f3;
    mul.rn.f32 %f23, %f23, 0f3e3504f3;
    mul.rn.f32 %f24, %f24, 0f3e3504f3;
    mul.rn.f32 %f25, %f25, 0f3e3504f3;
    mul.rn.f32 %f26, %f26, 0f3e3504f3;
    mul.rn.f32 %f27, %f27, 0f3e3504f3;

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

fn build_fa2_2warp_mma_bf16_out_lse_case() -> KernelCase {
    let ptx = build_multiwarp_mma_fa2_noncausal_ptx();
    let scale = 1.0 / (32.0_f64).sqrt();
    let mut dims = BTreeMap::new();
    dims.insert("seq_q".to_string(), dim_range_mult(32, 1024, 32));
    dims.insert("seq_kv".to_string(), dim_range_mult(16, 1024, 16));
    dims.insert("head_dim".to_string(), dim_eq(32));
    let spec = OpSpec {
        op_name: "fa2_2warp_mma_bf16_out_lse".to_string(),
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
                    abs_tol: 5e-4,
                    rel_tol: 0.0,
                    scale: ToleranceScale::Exact,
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
    };
    let launch = simple_launch(
        "fa2_2warp_mma_bf16_out_lse",
        ["cdiv(seq_q, 32)", "1", "1"],
        [64, 1, 1],
        5_120,
    );
    let val_dims = dims_map(&[("seq_q", 32), ("seq_kv", 64), ("head_dim", 32)]);
    let val_grid = resolve_grid(&launch, &val_dims);
    KernelCase {
        case_id: "fa2_2warp_mma_bf16_out_lse",
        ptx,
        spec,
        launch,
        sim_parity_class: SimParityClass::SfuEnvelopeBounded,
        output_parity_overrides: BTreeMap::new(),
        val_dims,
        val_grid,
    }
}

// ============================================================================
// Canonical 19-Kernel Certified Error-Bounds Suite
// ============================================================================

fn build_canonical_suite() -> Vec<KernelCase> {
    let mut cases = Vec::with_capacity(EXPECTED_KERNEL_COUNT);

    // 1. mma_bf16_cancel_mag
    {
        let (ptx, mut spec, launch) = load_flagship_artifacts("tiled_gemm_bf16");
        set_param_range(&mut spec, "a", -4.0, 4.0);
        set_param_range(&mut spec, "b", -4.0, 4.0);
        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "mma_bf16_cancel_mag",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 2. mma_f16_subnormal_exact
    {
        let (ptx, launch) = build_tiled_gemm_f16_ptx();
        let spec = build_tiled_gemm_f16_spec(
            "tiled_gemm_f16_exact",
            0.0,
            16_384.0,
            ErrorTolerance {
                abs_tol: 2e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Exact,
            },
        );
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "mma_f16_subnormal_exact",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 3. mma_f16_subnormal_mag
    {
        let (ptx, launch) = build_tiled_gemm_f16_ptx();
        let spec = build_tiled_gemm_f16_spec(
            "tiled_gemm_f16_mag",
            -16_384.0,
            16_384.0,
            ErrorTolerance {
                abs_tol: 2e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Magnitude,
            },
        );
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "mma_f16_subnormal_mag",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 4. mma_mxfp8_block_scale_mag
    {
        let (ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_mxfp8");
        set_param_range(&mut spec, "a_codes", -8.0, 8.0);
        set_param_range(&mut spec, "b_codes", -8.0, 8.0);
        set_param_range(&mut spec, "a_scales", 0.25, 4.0);
        set_param_range(&mut spec, "b_scales", 0.25, 4.0);
        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-5,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "mma_mxfp8_block_scale_mag",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 5. mma_nvfp4_block_tensor_scale_mag
    {
        let (ptx, mut spec, launch) = load_flagship_artifacts("block_scaled_gemm_nvfp4");
        set_param_range(&mut spec, "a_scales", 0.0, 4.0);
        set_param_range(&mut spec, "b_scales", 0.0, 4.0);
        set_param_range(&mut spec, "tensor_scale", -4.0, 4.0);
        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 1e-6,
            rel_tol: 1e-5,
            scale: ToleranceScale::Magnitude,
        });
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K_bytes", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "mma_nvfp4_block_tensor_scale_mag",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 6. rmsnorm_d32_ftz
    cases.push(build_rmsnorm_d32_ftz_case());

    // 7. rmsnorm_d256_loop_ftz
    cases.push(build_rmsnorm_d256_loop_ftz_case());

    // 8. swiglu_wide_1000_ftz_rcp
    cases.push(build_swiglu_wide_1000_ftz_rcp_case());

    // 9. gelu_tanh_cubic
    cases.push(build_gelu_tanh_cubic_case());

    // 10. rope_f32_ftz
    cases.push(build_rope_f32_ftz_case());

    // 11. causal_conv1d_w4_silu
    cases.push(build_causal_conv1d_w4_silu_case());

    // 12. causal_conv1d_pdl_mag
    {
        let (ptx, mut spec, launch) = load_flagship_artifacts("causal_conv1d_pdl");
        set_param_range(&mut spec, "state_inout", -16.0, 16.0);
        set_param_range(&mut spec, "x", -16.0, 16.0);
        set_param_range(&mut spec, "w", -4.0, 4.0);
        spec.numerics.tolerance = None;
        set_param_tolerance(
            &mut spec,
            "y",
            Some(ErrorTolerance {
                abs_tol: 1e-6,
                rel_tol: 1e-5,
                scale: ToleranceScale::Magnitude,
            }),
        );
        let val_dims = dims_map(&[("tokens", 5), ("slots", 6)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "causal_conv1d_pdl_mag",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 13. split_k_red_global_add_f32
    cases.push(build_split_k_red_global_add_f32_case());

    // 14. online_softmax_swa_attn_bf16
    {
        let (ptx, mut spec, launch) = load_flagship_artifacts("online_softmax_swa_attn_bf16");
        // The silicon run used the former JSON decoder's binary64 value
        // for 1/sqrt(32). Keep the calibrated reference reproducible and
        // check the current decimal interpretation independently below.
        let [TensorNode::Attention { scale, .. }] = spec.math.as_mut_slice() else {
            panic!("expected a single attention node in the calibrated specification");
        };
        let calibrated_scale = std::f64::consts::FRAC_1_SQRT_2 / 4.0;
        assert_eq!(*scale, 0.176_776_695_296_636_87_f64);
        assert_eq!(scale.next_up(), calibrated_scale);
        assert_eq!(
            (*scale as f32).to_bits(),
            (calibrated_scale as f32).to_bits()
        );
        *scale = calibrated_scale;
        set_param_range(&mut spec, "q", -4.0, 4.0);
        set_param_range(&mut spec, "k", -4.0, 4.0);
        set_param_range(&mut spec, "v", -4.0, 4.0);
        spec.numerics.tolerance = Some(ErrorTolerance {
            abs_tol: 2e-3,
            rel_tol: 5e-3,
            scale: ToleranceScale::Exact,
        });
        let val_dims = dims_map(&[("T", 10)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "online_softmax_swa_attn_bf16",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::SfuEnvelopeBounded,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 15. fa2_2warp_mma_bf16_out_lse
    cases.push(build_fa2_2warp_mma_bf16_out_lse_case());

    // 16. gemm_bf16_cancellation_tolerance_blue
    {
        let (ptx, spec, launch) =
            load_adversarial_blue_artifacts("gemm_bf16_cancellation_tolerance");
        let val_dims = dims_map(&[("M", 32), ("N", 16), ("K", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "gemm_bf16_cancellation_tolerance_blue",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::BitExactZeroUlp,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 17. rmsnorm_f32_rsqrt_tolerance_blue
    {
        let (ptx, spec, launch) = load_adversarial_blue_artifacts("rmsnorm_f32_rsqrt_tolerance");
        let val_dims = dims_map(&[("rows", 4), ("cols", 32)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "rmsnorm_f32_rsqrt_tolerance_blue",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::SfuEnvelopeBounded,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 18. rope_trig_domain_tolerance_blue
    {
        let (ptx, spec, launch) = load_adversarial_blue_artifacts("rope_trig_domain_tolerance");
        let val_dims = dims_map(&[("rows", 4), ("head_dim", 64)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "rope_trig_domain_tolerance_blue",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::SfuEnvelopeBounded,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    // 19. online_softmax_attn_tolerance_blue
    {
        let (ptx, spec, launch) = load_adversarial_blue_artifacts("online_softmax_attn_tolerance");
        let val_dims = dims_map(&[("T", 8)]);
        let val_grid = resolve_grid(&launch, &val_dims);
        cases.push(KernelCase {
            case_id: "online_softmax_attn_tolerance_blue",
            ptx,
            spec,
            launch,
            sim_parity_class: SimParityClass::SfuEnvelopeBounded,
            output_parity_overrides: BTreeMap::new(),
            val_dims,
            val_grid,
        });
    }

    assert_eq!(cases.len(), EXPECTED_KERNEL_COUNT);
    let cert_count: usize = cases
        .iter()
        .map(|c| {
            c.spec
                .params
                .iter()
                .filter(|p| {
                    matches!(
                        p,
                        ParamSpec::Buffer {
                            name,
                            dtype,
                            access: BufferAccess::Out | BufferAccess::InOut,
                            ..
                        } if dtype.is_float_or_quant() && c.spec.effective_tolerance(name).is_some()
                    )
                })
                .count()
        })
        .sum();
    assert_eq!(
        cert_count, EXPECTED_CERTIFIED_OUTPUT_COUNT,
        "expected {EXPECTED_CERTIFIED_OUTPUT_COUNT} certified outputs across {EXPECTED_KERNEL_COUNT} kernels"
    );
    cases
}

// ============================================================================
// Stratified & Adversarial 256-Trial Synthesis
// ============================================================================

fn param_value_range(spec: &OpSpec, buf_name: &str) -> (f64, f64) {
    for p in &spec.params {
        if let ParamSpec::Buffer {
            name, value_range, ..
        } = p
            && name == buf_name
        {
            return value_range
                .map(|vr| (vr.min, vr.max))
                .unwrap_or((-1.0, 1.0));
        }
    }
    panic!("buffer `{buf_name}` not found in `{}`", spec.op_name);
}

fn sample_stratified_f64(rng: &mut SplitMix64, stratum: u32, idx: usize, lo: f64, hi: f64) -> f64 {
    if (hi - lo).abs() == 0.0 {
        return lo;
    }
    let abs_max = lo.abs().max(hi.abs()).max(1e-6);
    let zero_inside = lo <= 0.0 && hi >= 0.0;
    match stratum {
        0 => {
            // Full uniform range.
            rng.next_f64_range(lo, hi)
        }
        1 => {
            // Near-zero / small magnitudes plus subnormals when zero is inside range.
            if zero_inside {
                match rng.next_u64() % 10 {
                    0 => 0.0,
                    1 => {
                        let s = if lo < 0.0 && rng.next_bool() {
                            -1.0
                        } else {
                            1.0
                        };
                        s * 2.0_f64.powi(-130)
                    }
                    2 => {
                        let s = if lo < 0.0 && rng.next_bool() {
                            -1.0
                        } else {
                            1.0
                        };
                        s * 2.0_f64.powi(-24)
                    }
                    _ => {
                        let log_exp = rng.next_f64_range(-6.0, -1.0);
                        let mag = abs_max * 10.0_f64.powf(log_exp);
                        let v = if lo < 0.0 && rng.next_bool() {
                            -mag
                        } else {
                            mag
                        };
                        v.clamp(lo, hi)
                    }
                }
            } else {
                let span = (hi - lo) * 0.05;
                rng.next_f64_range(lo, lo + span)
            }
        }
        2 => {
            // Range boundaries & near-boundary extremes.
            match rng.next_u64() % 6 {
                0 => lo,
                1 => hi,
                2 | 3 => lo + (hi - lo) * rng.next_f64_range(0.0, 0.02),
                _ => hi - (hi - lo) * rng.next_f64_range(0.0, 0.02),
            }
        }
        3 => {
            // Signed cancellation pairs or bimodal extreme dynamic range.
            if lo < 0.0 && hi > 0.0 {
                let sym = lo.abs().min(hi.abs());
                let base = sym * rng.next_f64_range(0.5, 0.999);
                let jitter = if idx.is_multiple_of(2) {
                    0.0
                } else {
                    rng.next_f64_range(-1e-4, 1e-4) * sym
                };
                let signed = if idx.is_multiple_of(2) {
                    base
                } else {
                    -base + jitter
                };
                signed.clamp(lo, hi)
            } else if idx.is_multiple_of(4) {
                hi * rng.next_f64_range(0.85, 1.0)
            } else {
                let tiny = (hi - lo) * 10.0_f64.powf(rng.next_f64_range(-7.0, -4.0));
                (lo + tiny).clamp(lo, hi)
            }
        }
        _ => {
            // Log-scale mixed dynamic range across 6 orders of magnitude.
            if zero_inside {
                let mag = abs_max * 10.0_f64.powf(rng.next_f64_range(-6.0, 0.0));
                let v = if lo < 0.0 && rng.next_bool() {
                    -mag
                } else {
                    mag
                };
                v.clamp(lo, hi)
            } else {
                let mag = (hi - lo) * 10.0_f64.powf(rng.next_f64_range(-6.0, 0.0));
                (lo + mag).clamp(lo, hi)
            }
        }
    }
}

fn fill_stratified_buffer(
    rng: &mut SplitMix64,
    stratum: u32,
    dtype: SpecDType,
    total_elems: usize,
    lo: f64,
    hi: f64,
) -> Vec<u8> {
    match dtype {
        SpecDType::F32 => {
            let mut vals = Vec::with_capacity(total_elems);
            for i in 0..total_elems {
                let raw = sample_stratified_f64(rng, stratum, i, lo, hi);
                vals.push(clamp_f32_to_range(raw, lo, hi));
            }
            f32_bytes(&vals)
        }
        SpecDType::Bf16 => {
            let mut bits = Vec::with_capacity(total_elems);
            for i in 0..total_elems {
                let raw = sample_stratified_f64(rng, stratum, i, lo, hi);
                bits.push(quantize_bf16_in_range(raw, lo, hi));
            }
            bf16_raw_bytes(&bits)
        }
        SpecDType::F16 => {
            let mut bits = Vec::with_capacity(total_elems);
            for i in 0..total_elems {
                let raw = sample_stratified_f64(rng, stratum, i, lo, hi);
                let h =
                    if stratum == 1 && lo <= 0.0 && hi >= 0.0 && rng.next_u64().is_multiple_of(5) {
                        let sub_mag = 1u16 + (rng.next_u64() % 0x03ff) as u16;
                        let sign = if lo < 0.0 && rng.next_bool() {
                            0x8000u16
                        } else {
                            0u16
                        };
                        let cand = sign | sub_mag;
                        let dv = f64::from(f16_to_f32(cand));
                        if dv >= lo && dv <= hi {
                            cand
                        } else {
                            quantize_f16_in_range(raw, lo, hi)
                        }
                    } else {
                        quantize_f16_in_range(raw, lo, hi)
                    };
                bits.push(h);
            }
            f16_raw_bytes(&bits)
        }
        SpecDType::E4m3 => {
            let pool = valid_e4m3_codes_in_range(lo, hi);
            let mut out = Vec::with_capacity(total_elems);
            for i in 0..total_elems {
                let code = match stratum {
                    1 => {
                        // Prefer small & subnormal codes.
                        let small: Vec<u8> = pool
                            .iter()
                            .copied()
                            .filter(|&c| f64::from(e4m3_to_f32(c)).abs() <= 0.25)
                            .collect();
                        if !small.is_empty() {
                            small[(rng.next_u64() as usize) % small.len()]
                        } else {
                            pool[(rng.next_u64() as usize) % pool.len()]
                        }
                    }
                    2 => {
                        let extreme: Vec<u8> = pool
                            .iter()
                            .copied()
                            .filter(|&c| f64::from(e4m3_to_f32(c)).abs() >= 4.0)
                            .collect();
                        if !extreme.is_empty() {
                            extreme[(rng.next_u64() as usize) % extreme.len()]
                        } else {
                            pool[(rng.next_u64() as usize) % pool.len()]
                        }
                    }
                    3 => {
                        let raw = sample_stratified_f64(rng, 3, i, lo, hi);
                        let c = f32_to_e4m3_rn_satfinite(raw as f32);
                        let dv = f64::from(e4m3_to_f32(c));
                        if dv.is_finite() && dv >= lo && dv <= hi {
                            c
                        } else {
                            pool[(rng.next_u64() as usize) % pool.len()]
                        }
                    }
                    _ => pool[(rng.next_u64() as usize) % pool.len()],
                };
                out.push(code);
            }
            out
        }
        SpecDType::Ue4m3 => {
            let pool = valid_ue4m3_codes_in_range(lo, hi);
            let mut out = Vec::with_capacity(total_elems);
            for _ in 0..total_elems {
                let code = match stratum {
                    1 => {
                        let small: Vec<u8> = pool
                            .iter()
                            .copied()
                            .filter(|&c| f64::from(ue4m3_to_f32(c)) <= 0.125)
                            .collect();
                        if !small.is_empty() {
                            small[(rng.next_u64() as usize) % small.len()]
                        } else {
                            pool[(rng.next_u64() as usize) % pool.len()]
                        }
                    }
                    2 => {
                        let big: Vec<u8> = pool
                            .iter()
                            .copied()
                            .filter(|&c| f64::from(ue4m3_to_f32(c)) >= 2.0)
                            .collect();
                        if !big.is_empty() {
                            big[(rng.next_u64() as usize) % big.len()]
                        } else {
                            pool[(rng.next_u64() as usize) % pool.len()]
                        }
                    }
                    _ => pool[(rng.next_u64() as usize) % pool.len()],
                };
                out.push(code);
            }
            out
        }
        SpecDType::Ue8m0 => {
            let pool = valid_ue8m0_codes_in_range(lo, hi);
            let mut out = Vec::with_capacity(total_elems);
            for _ in 0..total_elems {
                let code = match stratum {
                    2 => {
                        if rng.next_bool() {
                            pool[0]
                        } else {
                            pool[pool.len() - 1]
                        }
                    }
                    _ => pool[(rng.next_u64() as usize) % pool.len()],
                };
                out.push(code);
            }
            out
        }
        SpecDType::E2m1x2 => {
            let pool = valid_e2m1_nibbles_in_range(-6.0, 6.0);
            let mut out = Vec::with_capacity(total_elems);
            for _ in 0..total_elems {
                let lo_nib = pool[(rng.next_u64() as usize) % pool.len()];
                let hi_nib = pool[(rng.next_u64() as usize) % pool.len()];
                out.push((lo_nib & 0x0f) | ((hi_nib & 0x0f) << 4));
            }
            out
        }
        other => panic!("unsupported stratified float/quant dtype `{other:?}`"),
    }
}

fn fill_conv_slot_and_pos(
    rng: &mut SplitMix64,
    tokens: usize,
    slots: usize,
    window: usize,
    trial_index: u32,
) -> (Vec<u32>, Vec<u32>) {
    assert!(slots >= tokens, "need slots >= tokens for race-free slots");
    let mut slot_ids = vec![0u32; tokens];
    let mut positions = vec![0u32; tokens];

    // Token 0 always targets null slot 0, token 1 targets out-of-bounds slot `n_slots`.
    slot_ids[0] = 0;
    positions[0] = window as u32;
    if tokens > 1 {
        slot_ids[1] = slots as u32;
        positions[1] = window as u32;
    }

    // Remaining tokens receive distinct active slots in `1..slots`.
    let mut active_pool: Vec<u32> = (1..(slots as u32)).collect();
    if trial_index >= 4 {
        for i in (1..active_pool.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            active_pool.swap(i, j);
        }
    }
    for (idx, t) in (2..tokens).enumerate() {
        slot_ids[t] = active_pool[idx];
        positions[t] = if trial_index == 0 {
            // Cover pos = 0, 1, 2, 3+ deterministically on adversarial trial 0.
            idx as u32
        } else if trial_index == 4 {
            // Exercise max-position saturation and boundary pos = window - 1.
            if idx % 2 == 0 {
                0
            } else {
                (window + 10) as u32
            }
        } else {
            (rng.next_u64() % ((window + 2) as u64)) as u32
        };
    }
    (slot_ids, positions)
}

fn synthesize_adversarial_buffers(
    case: &KernelCase,
    trial_index: u32,
    rng: &mut SplitMix64,
) -> (String, BTreeMap<String, Vec<u8>>) {
    let mut bufs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    match case.case_id {
        "mma_bf16_cancel_mag" | "gemm_bf16_cancellation_tolerance_blue" => {
            let (m, n, k) = (case.val_dims["M"], case.val_dims["N"], case.val_dims["K"]);
            let (lo, hi) = param_value_range(&case.spec, "a");
            let max_v = hi.min(lo.abs());
            let mut a_bits = vec![0u16; m * k];
            let mut b_bits = vec![0u16; n * k];
            let tag = match trial_index {
                0 => {
                    // Row 0 x Col 0 exact orthogonal cancellation + Row 1 x Col 1 wide-exponent truncation.
                    let pos_v = quantize_bf16_in_range(max_v * 0.503_906_25, lo, hi);
                    let neg_v = quantize_bf16_in_range(-max_v * 0.503_906_25, lo, hi);
                    let b_const = quantize_bf16_in_range(max_v * 0.498_046_875, lo, hi);
                    for c in 0..k {
                        a_bits[c] = if c % 2 == 0 { pos_v } else { neg_v };
                        b_bits[c] = b_const;
                    }
                    // Row 1 x Col 1: big leading product + tiny fractional terms triggering BFMA truncation.
                    let big = quantize_bf16_in_range(max_v, lo, hi);
                    let tiny = quantize_bf16_in_range(2.0_f64.powi(-11) * max_v, lo, hi);
                    a_bits[k] = big;
                    b_bits[k] = big;
                    for c in 1..k {
                        a_bits[k + c] = tiny;
                        b_bits[k + c] = tiny;
                    }
                    for r in 2..m {
                        for c in 0..k {
                            let v = (((r * 17 + c * 11) as f64) * 0.13).sin() * max_v * 0.9;
                            a_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    for r in 2..n {
                        for c in 0..k {
                            let v = (((r * 23 + c * 7) as f64) * 0.17).cos() * max_v * 0.9;
                            b_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    "adv_0_orthogonal_cancel_and_bfma_trunc"
                }
                1 => {
                    // 1-ULP near-cancellation + split K-tile drift.
                    let hi_b = quantize_bf16_in_range(max_v, lo, hi);
                    let hi_minus_1ulp = next_ieee16_toward(hi_b, false);
                    let neg_hi_minus_1ulp = hi_minus_1ulp | 0x8000;
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if c < 16 {
                                hi_b
                            } else if r % 2 == 0 {
                                neg_hi_minus_1ulp
                            } else {
                                quantize_bf16_in_range(-max_v, lo, hi)
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if c == 31 {
                                quantize_bf16_in_range(max_v * 0.007_812_5, lo, hi)
                            } else {
                                hi_b
                            };
                        }
                    }
                    "adv_1_one_ulp_near_cancel_k_split"
                }
                2 => {
                    // BF16 subnormals and smallest normals paired with range boundaries.
                    let pool: [u16; 8] = [
                        0x0001,
                        0x8001,
                        0x007f,
                        0x0080,
                        quantize_bf16_in_range(max_v, lo, hi),
                        quantize_bf16_in_range(-max_v, lo, hi),
                        quantize_bf16_in_range(0.333_333_34 * max_v, lo, hi),
                        0x0000,
                    ];
                    for (i, slot) in a_bits.iter_mut().enumerate() {
                        *slot = pool[(i * 5 + 1) % pool.len()];
                    }
                    for (i, slot) in b_bits.iter_mut().enumerate() {
                        *slot = pool[(i * 3 + 4) % pool.len()];
                    }
                    "adv_2_bf16_subnormal_and_boundary"
                }
                3 => {
                    // Two-step K-tile cancellation with opposing signs between K[0..16] and K[16..32].
                    for r in 0..m {
                        for c in 0..k {
                            let mag = max_v * (0.5 + 0.49 * rng.next_f64_unit());
                            let v = if c < 16 { mag } else { -mag };
                            a_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            let v = max_v * (0.75 + 0.24 * rng.next_f64_unit());
                            b_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    "adv_3_k_tile_two_step_cancel"
                }
                4 => {
                    // Dense all-ones mantissa non-dyadic alternating checkerboard.
                    for r in 0..m {
                        for c in 0..k {
                            let s = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                            let v = s * max_v * (0.25 + 0.74 * rng.next_f64_unit());
                            a_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            let s = if (r * 3 + c) % 2 == 0 { 1.0 } else { -1.0 };
                            let v = s * max_v * (0.25 + 0.74 * rng.next_f64_unit());
                            b_bits[r * k + c] = quantize_bf16_in_range(v, lo, hi);
                        }
                    }
                    "adv_4_checkerboard_high_entropy"
                }
                _ => {
                    // Sparse spikes and zero rows/columns.
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if r == 0 || c == 0 {
                                0
                            } else if (r + c) % 7 == 0 {
                                quantize_bf16_in_range(
                                    if r % 2 == 0 { max_v } else { -max_v },
                                    lo,
                                    hi,
                                )
                            } else {
                                quantize_bf16_in_range(rng.next_f64_range(lo, hi) * 1e-3, lo, hi)
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if r == 0 {
                                0
                            } else {
                                quantize_bf16_in_range(rng.next_f64_range(lo, hi), lo, hi)
                            };
                        }
                    }
                    "adv_5_sparse_spike_and_zero"
                }
            };
            bufs.insert("a".to_string(), bf16_raw_bytes(&a_bits));
            bufs.insert("b".to_string(), bf16_raw_bytes(&b_bits));
            (tag.to_string(), bufs)
        }
        "mma_f16_subnormal_exact" | "mma_f16_subnormal_mag" => {
            let (m, n, k) = (case.val_dims["M"], case.val_dims["N"], case.val_dims["K"]);
            let (lo, hi) = param_value_range(&case.spec, "a");
            let signed = lo < 0.0;
            let mut a_bits = vec![0u16; m * k];
            let mut b_bits = vec![0u16; n * k];
            let sub_2m24: u16 = 0x0001; // 2^-24
            let norm_2p14: u16 = 0x7400; // 2^14 = 16384.0
            let norm_2m14: u16 = 0x0400; // 2^-14
            let norm_2m12: u16 = 0x0c00; // 2^-12
            let tag = match trial_index {
                0 => {
                    // Row 0 x Col 0: orthogonal cancellation (signed) or max boundary (exact).
                    for c in 0..k {
                        a_bits[c] = if signed && c % 2 == 1 {
                            f32_to_f16_rn(-2.0)
                        } else {
                            f32_to_f16_rn(2.0)
                        };
                        b_bits[c] = f32_to_f16_rn(3.0);
                    }
                    // Row 1 x Col 1: deep F16 subnormal `0x0001 * 0x7400` BFMA alignment anchor!
                    a_bits[k] = sub_2m24;
                    b_bits[k] = norm_2p14;
                    for c in 1..16 {
                        a_bits[k + c] = norm_2m14;
                        b_bits[k + c] = norm_2m12;
                    }
                    for r in 2..m {
                        for c in 0..k {
                            let raw = (((r * 19 + c * 7) as f64) * 0.13).sin() * 8.0;
                            let v = if signed { raw } else { raw.abs() };
                            a_bits[r * k + c] = quantize_f16_in_range(v, lo, hi);
                        }
                    }
                    for r in 2..n {
                        for c in 0..k {
                            let raw = (((r * 11 + c * 23) as f64) * 0.17).cos() * 8.0;
                            let v = if signed { raw } else { raw.abs() };
                            b_bits[r * k + c] = quantize_f16_in_range(v, lo, hi);
                        }
                    }
                    "adv_0_f16_subnormal_bfma_anchor"
                }
                1 => {
                    // Sweep all subnormal anchor shapes across every tile and lane.
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if c % 16 == 0 {
                                let sub = 1u16 + ((r * 31 + c) % 0x03ff) as u16;
                                if signed && r % 2 == 1 {
                                    sub | 0x8000
                                } else {
                                    sub
                                }
                            } else {
                                let base = norm_2m14 + ((r + c) % 8) as u16;
                                if signed && c % 2 == 1 {
                                    base | 0x8000
                                } else {
                                    base
                                }
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if c % 16 == 0 {
                                if signed && r % 2 == 1 {
                                    norm_2p14 | 0x8000
                                } else {
                                    norm_2p14
                                }
                            } else {
                                norm_2m12
                            };
                        }
                    }
                    "adv_1_f16_subnormal_sweep"
                }
                2 => {
                    // Extreme 16384 range boundaries paired with tiny normals.
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if c == 0 {
                                if signed && r % 2 == 1 {
                                    norm_2p14 | 0x8000
                                } else {
                                    norm_2p14
                                }
                            } else {
                                norm_2m14
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if c == 0 { norm_2p14 } else { norm_2m14 };
                        }
                    }
                    "adv_2_f16_max_range_dynamic_spread"
                }
                3 => {
                    // K-tile 0 large vs K-tile 1 opposing / tiny.
                    let big = f32_to_f16_rn(1023.5);
                    let neg_big = f32_to_f16_rn(-1023.5);
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if c < 16 {
                                big
                            } else if signed {
                                neg_big
                            } else {
                                norm_2m12
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if c < 16 {
                                f32_to_f16_rn(511.75)
                            } else {
                                f32_to_f16_rn(511.25)
                            };
                        }
                    }
                    "adv_3_f16_k_tile_drift"
                }
                4 => {
                    // Dense all-1s mantissas maximizing carry propagation.
                    let mant_pool: [u16; 6] = [0x3fff, 0x43ff, 0x5bff, 0x6fff, 0x73ff, 0x07ff];
                    for r in 0..m {
                        for c in 0..k {
                            let h = mant_pool[(r * 7 + c * 3) % mant_pool.len()];
                            a_bits[r * k + c] = if signed && (r + c) % 2 == 1 {
                                h | 0x8000
                            } else {
                                h
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            let h = mant_pool[(r * 5 + c * 11) % mant_pool.len()];
                            b_bits[r * k + c] = if signed && (r + c) % 3 == 0 {
                                h | 0x8000
                            } else {
                                h
                            };
                        }
                    }
                    "adv_4_f16_dense_mantissa_stress"
                }
                _ => {
                    // Pure subnormal x subnormal, zeros, and single-element spikes.
                    for r in 0..m {
                        for c in 0..k {
                            a_bits[r * k + c] = if r == 0 {
                                0
                            } else if c == 0 {
                                sub_2m24
                            } else if c == 1 {
                                norm_2p14
                            } else {
                                quantize_f16_in_range(rng.next_f64_range(lo, hi) * 0.01, lo, hi)
                            };
                        }
                    }
                    for r in 0..n {
                        for c in 0..k {
                            b_bits[r * k + c] = if c <= 1 {
                                sub_2m24
                            } else {
                                quantize_f16_in_range(rng.next_f64_range(lo, hi) * 0.01, lo, hi)
                            };
                        }
                    }
                    "adv_5_f16_zero_and_subnormal_mix"
                }
            };
            bufs.insert("a".to_string(), f16_raw_bytes(&a_bits));
            bufs.insert("b".to_string(), f16_raw_bytes(&b_bits));
            (tag.to_string(), bufs)
        }
        "mma_mxfp8_block_scale_mag" => {
            let (m, n, k) = (case.val_dims["M"], case.val_dims["N"], case.val_dims["K"]);
            let mut a_codes = vec![0u8; m * k];
            let mut b_codes = vec![0u8; n * k];
            let mut a_scales = vec![f32_to_ue8m0_rp_satfinite(1.0); m];
            let mut b_scales = vec![f32_to_ue8m0_rp_satfinite(1.0); n];
            let s_pool = [
                f32_to_ue8m0_rp_satfinite(0.25),
                f32_to_ue8m0_rp_satfinite(0.5),
                f32_to_ue8m0_rp_satfinite(1.0),
                f32_to_ue8m0_rp_satfinite(2.0),
                f32_to_ue8m0_rp_satfinite(4.0),
            ];
            let tag = match trial_index {
                0 => {
                    // Row 0 x Col 0 orthogonal cancellation; Row 1 x Col 1 wide exponent spread (`8*8` + `2^-9 * 2^-9`).
                    for r in 0..m {
                        a_scales[r] = s_pool[r % s_pool.len()];
                        for c in 0..k {
                            a_codes[r * k + c] = if r == 0 {
                                f32_to_e4m3_rn_satfinite(if c % 2 == 0 { 6.0 } else { -6.0 })
                            } else if r == 1 {
                                if c == 0 {
                                    f32_to_e4m3_rn_satfinite(8.0)
                                } else {
                                    0x01 // e4m3 min subnormal 2^-9
                                }
                            } else {
                                f32_to_e4m3_rn_satfinite(
                                    (((r * 13 + c * 19) as f32) * 0.21).sin() * 6.0,
                                )
                            };
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = s_pool[(r + 2) % s_pool.len()];
                        for c in 0..k {
                            b_codes[r * k + c] = if r == 0 {
                                f32_to_e4m3_rn_satfinite(4.0)
                            } else if r == 1 {
                                if c == 0 {
                                    f32_to_e4m3_rn_satfinite(8.0)
                                } else {
                                    0x01
                                }
                            } else {
                                f32_to_e4m3_rn_satfinite(
                                    (((r * 11 + c * 29) as f32) * 0.17).cos() * 6.0,
                                )
                            };
                        }
                    }
                    "adv_0_mxfp8_orthogonal_cancel_and_trunc"
                }
                1 => {
                    // E4M3 subnormal anchor with extreme ue8m0 scales (0.25 vs 4.0).
                    for r in 0..m {
                        a_scales[r] = if r % 2 == 0 { s_pool[4] } else { s_pool[0] };
                        for c in 0..k {
                            a_codes[r * k + c] = if c == 0 {
                                f32_to_e4m3_rn_satfinite(if r % 2 == 0 { 8.0 } else { -8.0 })
                            } else {
                                let sub = 1u8 + ((r + c) % 7) as u8;
                                if c % 2 == 1 { sub | 0x80 } else { sub }
                            };
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = if r % 2 == 0 { s_pool[4] } else { s_pool[0] };
                        for c in 0..k {
                            b_codes[r * k + c] = if c == 0 {
                                f32_to_e4m3_rn_satfinite(8.0)
                            } else {
                                1u8 + ((r * 3 + c) % 7) as u8
                            };
                        }
                    }
                    "adv_1_mxfp8_e4m3_subnormal_anchor"
                }
                2 => {
                    // Maximum & minimum block scales with near-cancelling codes (+8.0, -7.5).
                    let pos8 = f32_to_e4m3_rn_satfinite(8.0);
                    let neg75 = f32_to_e4m3_rn_satfinite(-7.5);
                    for r in 0..m {
                        a_scales[r] = s_pool[4];
                        for c in 0..k {
                            a_codes[r * k + c] = if c % 2 == 0 { pos8 } else { neg75 };
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = if r < n / 2 { s_pool[4] } else { s_pool[0] };
                        for c in 0..k {
                            b_codes[r * k + c] = pos8;
                        }
                    }
                    "adv_2_mxfp8_scale_extremes_near_cancel"
                }
                3 => {
                    // Systematic sweep of all valid e4m3 codes in [-8, 8].
                    let pool = valid_e4m3_codes_in_range(-8.0, 8.0);
                    for r in 0..m {
                        a_scales[r] = s_pool[r % s_pool.len()];
                        for c in 0..k {
                            a_codes[r * k + c] = pool[(r * k + c) % pool.len()];
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = s_pool[(r * 2) % s_pool.len()];
                        for c in 0..k {
                            b_codes[r * k + c] = pool[(r * 17 + c * 5) % pool.len()];
                        }
                    }
                    "adv_3_mxfp8_all_codes_sweep"
                }
                4 => {
                    // Heavy cancellation + tiny subnormal residue.
                    let pos8 = f32_to_e4m3_rn_satfinite(8.0);
                    let neg8 = f32_to_e4m3_rn_satfinite(-8.0);
                    for r in 0..m {
                        a_scales[r] = s_pool[4];
                        for c in 0..k {
                            a_codes[r * k + c] = if c < 30 {
                                if c % 2 == 0 { pos8 } else { neg8 }
                            } else {
                                0x01
                            };
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = s_pool[4];
                        for c in 0..k {
                            b_codes[r * k + c] = if c < 30 { pos8 } else { 0x03 };
                        }
                    }
                    "adv_4_mxfp8_cancel_with_subnormal_residue"
                }
                _ => {
                    // Sparse zero rows/cols and single big term + 31 subnormal terms.
                    let pool = valid_e4m3_codes_in_range(-8.0, 8.0);
                    for r in 0..m {
                        a_scales[r] = s_pool[(rng.next_u64() as usize) % s_pool.len()];
                        for c in 0..k {
                            a_codes[r * k + c] = if r == 0 {
                                0
                            } else if c == 0 {
                                f32_to_e4m3_rn_satfinite(8.0)
                            } else {
                                pool[(rng.next_u64() as usize) % pool.len()]
                            };
                        }
                    }
                    for r in 0..n {
                        b_scales[r] = s_pool[(rng.next_u64() as usize) % s_pool.len()];
                        for c in 0..k {
                            b_codes[r * k + c] = if r == 0 {
                                0
                            } else {
                                pool[(rng.next_u64() as usize) % pool.len()]
                            };
                        }
                    }
                    "adv_5_mxfp8_sparse_and_zero"
                }
            };
            bufs.insert("a_codes".to_string(), a_codes);
            bufs.insert("a_scales".to_string(), a_scales);
            bufs.insert("b_codes".to_string(), b_codes);
            bufs.insert("b_scales".to_string(), b_scales);
            (tag.to_string(), bufs)
        }
        "mma_nvfp4_block_tensor_scale_mag" => {
            let (m, n, k_bytes) = (
                case.val_dims["M"],
                case.val_dims["N"],
                case.val_dims["K_bytes"],
            );
            let mut a_codes = vec![0u8; m * k_bytes];
            let mut b_codes = vec![0u8; n * k_bytes];
            let mut a_scales = vec![f32_to_ue4m3_rn_sat(1.5); m * 4];
            let mut b_scales = vec![f32_to_ue4m3_rn_sat(1.25); n * 4];
            let pos6 = f32_to_e2m1_rn_satfinite(6.0) & 0x0f;
            let neg6 = f32_to_e2m1_rn_satfinite(-6.0) & 0x0f;
            let pos3 = f32_to_e2m1_rn_satfinite(3.0) & 0x0f;
            let neg3 = f32_to_e2m1_rn_satfinite(-3.0) & 0x0f;
            let pos2 = f32_to_e2m1_rn_satfinite(2.0) & 0x0f;
            let pos05 = f32_to_e2m1_rn_satfinite(0.5) & 0x0f;
            let tensor_scale: f32;
            let tag = match trial_index {
                0 => {
                    // Row 0 x Col 0 orthogonal cancellation; Row 1 x Col 1 extreme block-scale contrast + non-dyadic tensor_scale.
                    tensor_scale = 3.333_333_3_f32;
                    for r in 0..m {
                        for blk in 0..4 {
                            a_scales[r * 4 + blk] = if r == 1 {
                                if blk == 0 {
                                    f32_to_ue4m3_rn_sat(4.0)
                                } else {
                                    0x01
                                }
                            } else {
                                f32_to_ue4m3_rn_sat(1.5)
                            };
                        }
                        for cb in 0..k_bytes {
                            a_codes[r * k_bytes + cb] = if r == 0 {
                                pos3 | (neg3 << 4)
                            } else if r == 1 {
                                if cb < 8 {
                                    pos6 | (pos6 << 4)
                                } else {
                                    pos05 | (pos05 << 4)
                                }
                            } else {
                                let lo_n = ((r * 7 + cb * 3) % 16) as u8;
                                let hi_n = ((r * 5 + cb * 11) % 16) as u8;
                                lo_n | (hi_n << 4)
                            };
                        }
                    }
                    for r in 0..n {
                        for blk in 0..4 {
                            b_scales[r * 4 + blk] = if r == 1 {
                                if blk == 0 {
                                    f32_to_ue4m3_rn_sat(4.0)
                                } else {
                                    0x01
                                }
                            } else {
                                f32_to_ue4m3_rn_sat(1.25)
                            };
                        }
                        for cb in 0..k_bytes {
                            b_codes[r * k_bytes + cb] = if r == 0 {
                                pos2 | (pos2 << 4)
                            } else if r == 1 {
                                if cb < 8 {
                                    pos6 | (pos6 << 4)
                                } else {
                                    pos05 | (pos05 << 4)
                                }
                            } else {
                                let lo_n = ((r * 13 + cb * 5) % 16) as u8;
                                let hi_n = ((r * 9 + cb * 7) % 16) as u8;
                                lo_n | (hi_n << 4)
                            };
                        }
                    }
                    "adv_0_nvfp4_orthogonal_cancel_and_scale_trunc"
                }
                1 => {
                    // Subnormal ue4m3 scales mixed with 4.0 across all 4 K-blocks + extreme negative tensor_scale.
                    tensor_scale = -3.999_999_8_f32;
                    for r in 0..m {
                        for blk in 0..4 {
                            a_scales[r * 4 + blk] = if (r + blk) % 2 == 0 {
                                f32_to_ue4m3_rn_sat(4.0)
                            } else {
                                1u8 + ((r + blk) % 7) as u8
                            };
                        }
                        for cb in 0..k_bytes {
                            a_codes[r * k_bytes + cb] = pos6 | (neg6 << 4);
                        }
                    }
                    for r in 0..n {
                        for blk in 0..4 {
                            b_scales[r * 4 + blk] = if blk % 2 == 0 {
                                f32_to_ue4m3_rn_sat(4.0)
                            } else {
                                1u8 + ((r + blk) % 7) as u8
                            };
                        }
                        for cb in 0..k_bytes {
                            b_codes[r * k_bytes + cb] = pos6 | (pos3 << 4);
                        }
                    }
                    "adv_1_nvfp4_ue4m3_subnormal_blocks"
                }
                2 => {
                    // Tiny negative non-dyadic tensor_scale + extreme +/-6.0 nibbles.
                    tensor_scale = -1.111_111_1e-4_f32;
                    let s_pool = valid_ue4m3_codes_in_range(0.0, 4.0);
                    for (i, s) in a_scales.iter_mut().enumerate() {
                        *s = s_pool[(i * 7 + 3) % s_pool.len()];
                    }
                    for (i, s) in b_scales.iter_mut().enumerate() {
                        *s = s_pool[(i * 11 + 5) % s_pool.len()];
                    }
                    for (i, c) in a_codes.iter_mut().enumerate() {
                        *c = if i % 2 == 0 {
                            pos6 | (pos6 << 4)
                        } else {
                            neg6 | (neg6 << 4)
                        };
                    }
                    b_codes.fill(pos6 | (pos6 << 4));
                    "adv_2_nvfp4_tiny_neg_tensor_scale"
                }
                3 => {
                    // Block-level cancellation (blocks 0,1 positive vs blocks 2,3 negative) + tiny perturbation.
                    tensor_scale = std::f32::consts::SQRT_2;
                    a_scales.fill(f32_to_ue4m3_rn_sat(4.0));
                    b_scales.fill(f32_to_ue4m3_rn_sat(4.0));
                    for r in 0..m {
                        for cb in 0..k_bytes {
                            a_codes[r * k_bytes + cb] = if cb < 16 {
                                pos6 | (pos6 << 4)
                            } else if cb == 31 {
                                neg6 | (pos05 << 4)
                            } else {
                                neg6 | (neg6 << 4)
                            };
                        }
                    }
                    b_codes.fill(pos6 | (pos6 << 4));
                    "adv_3_nvfp4_block_cancel_perturbation"
                }
                4 => {
                    // Systematic sweep of all 16x16 E2M1 nibble pairs + Euler tensor_scale.
                    tensor_scale = std::f32::consts::E;
                    let s_pool = valid_ue4m3_codes_in_range(0.0, 4.0);
                    for (i, s) in a_scales.iter_mut().enumerate() {
                        *s = s_pool[(i * 5 + 1) % s_pool.len()];
                    }
                    for (i, s) in b_scales.iter_mut().enumerate() {
                        *s = s_pool[(i * 3 + 9) % s_pool.len()];
                    }
                    for (i, c) in a_codes.iter_mut().enumerate() {
                        let lo_n = (i % 16) as u8;
                        let hi_n = ((i / 16) % 16) as u8;
                        *c = lo_n | (hi_n << 4);
                    }
                    for (i, c) in b_codes.iter_mut().enumerate() {
                        let lo_n = ((i * 7) % 16) as u8;
                        let hi_n = ((i * 11 + 3) % 16) as u8;
                        *c = lo_n | (hi_n << 4);
                    }
                    "adv_4_nvfp4_all_nibble_pairs"
                }
                _ => {
                    // Zero scales on alternating blocks and sparse spikes.
                    tensor_scale = -0.333_333_34_f32;
                    for r in 0..m {
                        for blk in 0..4 {
                            a_scales[r * 4 + blk] = if r % 2 == 0 && blk % 2 == 0 {
                                0x00
                            } else {
                                f32_to_ue4m3_rn_sat(3.5)
                            };
                        }
                        for cb in 0..k_bytes {
                            let lo_n = (rng.next_u64() & 0x0f) as u8;
                            let hi_n = ((rng.next_u64() >> 4) & 0x0f) as u8;
                            a_codes[r * k_bytes + cb] = lo_n | (hi_n << 4);
                        }
                    }
                    for r in 0..n {
                        for blk in 0..4 {
                            b_scales[r * 4 + blk] = if blk == 0 {
                                0x00
                            } else {
                                f32_to_ue4m3_rn_sat(2.5)
                            };
                        }
                        for cb in 0..k_bytes {
                            let lo_n = (rng.next_u64() & 0x0f) as u8;
                            let hi_n = ((rng.next_u64() >> 4) & 0x0f) as u8;
                            b_codes[r * k_bytes + cb] = lo_n | (hi_n << 4);
                        }
                    }
                    "adv_5_nvfp4_zero_scales_and_spikes"
                }
            };
            bufs.insert("a_codes".to_string(), a_codes);
            bufs.insert("a_scales".to_string(), a_scales);
            bufs.insert("b_codes".to_string(), b_codes);
            bufs.insert("b_scales".to_string(), b_scales);
            bufs.insert("tensor_scale".to_string(), f32_bytes(&[tensor_scale]));
            (tag.to_string(), bufs)
        }
        "rmsnorm_d32_ftz" | "rmsnorm_d256_loop_ftz" | "rmsnorm_f32_rsqrt_tolerance_blue" => {
            let rows = case.val_dims["rows"];
            let cols = case.val_dims["cols"];
            let mut x_vals = vec![0.0_f32; rows * cols];
            let has_gamma = case.spec.params.iter().any(|p| p.name() == "gamma");
            let mut gamma_vals = vec![1.0_f32; cols];
            let tag = match trial_index {
                0 => {
                    // Row 0: all zeros; Row 1: tiny +/-1e-4; Row 2: +/-10.0; Row 3: single-element spike.
                    for c in 0..cols {
                        if rows > 1 {
                            x_vals[cols + c] = if c % 2 == 0 { 1e-4 } else { -1e-4 };
                        }
                        if rows > 2 {
                            x_vals[2 * cols + c] = if c % 3 == 0 { -10.0 } else { 10.0 };
                        }
                    }
                    if rows > 3 {
                        x_vals[3 * cols] = 10.0;
                    }
                    for r in 4..rows {
                        for c in 0..cols {
                            x_vals[r * cols + c] = match r {
                                4 => f32::from_bits(0x0040_0000), // subnormal 2^-127
                                5 => {
                                    if c % 2 == 0 {
                                        1e-3
                                    } else {
                                        -1e-3
                                    }
                                }
                                6 => {
                                    if c == cols - 1 {
                                        -10.0
                                    } else {
                                        0.0
                                    }
                                }
                                _ => (((r * 13 + c * 7) as f32) * 0.19).sin() * 9.9,
                            };
                        }
                    }
                    for (c, g) in gamma_vals.iter_mut().enumerate() {
                        *g = match c % 4 {
                            0 => 2.0,
                            1 => -2.0,
                            2 => 1.732_050_8,
                            _ => 1e-5,
                        };
                    }
                    "adv_0_zero_tiny_spike_boundary"
                }
                1 => {
                    // Mean-sq + eps hitting power-of-two bin boundaries where rsqrt SFU error peaks.
                    let targets = [1.0_f32, 2.0, 4.0, 16.0, 64.0, 0.25, 0.0625, 1e-3];
                    for r in 0..rows {
                        let amp = targets[r % targets.len()].sqrt().min(10.0);
                        for c in 0..cols {
                            x_vals[r * cols + c] = if (r + c) % 2 == 0 { amp } else { -amp };
                        }
                    }
                    for (c, g) in gamma_vals.iter_mut().enumerate() {
                        *g = (((c as f32) * 0.37).cos() * 2.0).clamp(-2.0, 2.0);
                    }
                    "adv_1_rsqrt_octave_boundaries"
                }
                2 => {
                    // FTZ subnormal inputs mixed with tiny and max values.
                    let subs = [
                        f32::from_bits(0x0000_0001),
                        f32::from_bits(0x0040_0000),
                        f32::from_bits(0x007f_ffff),
                        -f32::from_bits(0x007f_ffff),
                    ];
                    for r in 0..rows {
                        for c in 0..cols {
                            x_vals[r * cols + c] = if r == 0 {
                                subs[c % subs.len()]
                            } else if r == 1 && c == 0 {
                                10.0
                            } else if r == 1 {
                                subs[c % subs.len()]
                            } else {
                                clamp_f32_to_range(rng.next_f64_range(-1e-3, 1e-3), -10.0, 10.0)
                            };
                        }
                    }
                    for (c, g) in gamma_vals.iter_mut().enumerate() {
                        *g = if c % 2 == 0 { 1.999_999 } else { -1.999_999 };
                    }
                    "adv_2_ftz_subnormal_inputs"
                }
                3 => {
                    // Logarithmic sweep right across `ms == eps = 1e-6` crossover.
                    for r in 0..rows {
                        let exp = -5.0 + 4.0 * (r as f64 / (rows.max(2) - 1) as f64);
                        let amp = 10.0_f64.powf(exp);
                        for c in 0..cols {
                            let s = if c % 2 == 0 { 1.0 } else { -1.0 };
                            x_vals[r * cols + c] = clamp_f32_to_range(
                                s * amp * (0.8 + 0.4 * rng.next_f64_unit()),
                                -10.0,
                                10.0,
                            );
                        }
                    }
                    for g in &mut gamma_vals {
                        *g = clamp_f32_to_range(rng.next_f64_range(-2.0, 2.0), -2.0, 2.0);
                    }
                    "adv_3_eps_crossover_sweep"
                }
                4 => {
                    // Loop-tile & shuffle reduction order imbalance (leading vs trailing huge spike).
                    for r in 0..rows {
                        for c in 0..cols {
                            x_vals[r * cols + c] =
                                if (r % 2 == 0 && c == 0) || (r % 2 == 1 && c == cols - 1) {
                                    if r % 4 < 2 { 10.0 } else { -10.0 }
                                } else {
                                    clamp_f32_to_range(rng.next_f64_range(-1e-3, 1e-3), -10.0, 10.0)
                                };
                        }
                    }
                    gamma_vals.fill(2.0);
                    "adv_4_loop_tile_imbalance"
                }
                _ => {
                    // Full-amplitude non-dyadic inputs maximizing square-sum + rsqrt SFU drift.
                    for v in &mut x_vals {
                        let mag = 9.0 + rng.next_f64_unit();
                        let s = if rng.next_bool() { 1.0 } else { -1.0 };
                        *v = clamp_f32_to_range(s * mag, -10.0, 10.0);
                    }
                    for g in &mut gamma_vals {
                        *g = clamp_f32_to_range(rng.next_f64_range(-2.0, 2.0), -2.0, 2.0);
                    }
                    "adv_5_max_amplitude_high_entropy"
                }
            };
            bufs.insert("x".to_string(), f32_bytes(&x_vals));
            if has_gamma {
                bufs.insert("gamma".to_string(), f32_bytes(&gamma_vals));
            }
            (tag.to_string(), bufs)
        }
        "swiglu_wide_1000_ftz_rcp" => {
            let n = case.val_dims["n"];
            let mut gate = vec![0.0_f32; n];
            let mut up = vec![0.0_f32; n];
            let tag = match trial_index {
                0 => {
                    let probes = [
                        -1000.0_f32,
                        -500.0,
                        -100.0,
                        -89.0,
                        -88.722_84,
                        -88.0,
                        -87.336_55,
                        -80.0,
                        -20.0,
                        -5.0,
                        -1.0,
                        -1e-4,
                        -1e-20,
                        -f32::from_bits(0x0040_0000),
                        0.0,
                        f32::from_bits(0x0040_0000),
                        1e-20,
                        1e-4,
                        0.5,
                        1.0,
                        5.0,
                        20.0,
                        80.0,
                        87.336_55,
                        88.722_84,
                        89.0,
                        100.0,
                        250.0,
                        500.0,
                        999.5,
                        1000.0,
                        -999.5,
                    ];
                    for i in 0..n {
                        gate[i] = probes[i % probes.len()];
                        up[i] = if i % 2 == 0 { 1000.0 } else { -999.333_3 };
                    }
                    "adv_0_ex2_inf_overflow_and_transition"
                }
                1 => {
                    // 1-ULP sweep around ex2 -> +Inf cliff (-88.72284) and FTZ underflow cliff (+87.33655).
                    let cliff_neg = (-88.722_84_f32).to_bits() as i64;
                    let cliff_pos = (87.336_55_f32).to_bits() as i64;
                    for i in 0..n {
                        let bits = if i < n / 2 {
                            (cliff_neg + (i as i64 - 8)) as u32
                        } else {
                            (cliff_pos + ((i - n / 2) as i64 - 8)) as u32
                        };
                        gate[i] =
                            clamp_f32_to_range(f64::from(f32::from_bits(bits)), -1000.0, 1000.0);
                        up[i] = if i % 2 == 0 { 1000.0 } else { -1000.0 };
                    }
                    "adv_1_ex2_overflow_cliff_fine"
                }
                2 => {
                    // Negative tail `[-85, -10]` where ex2 is huge finite and rcp.approx.ftz approaches subnormals.
                    for i in 0..n {
                        gate[i] = -85.0 + 75.0 * (i as f32 / (n - 1) as f32);
                        up[i] = clamp_f32_to_range(
                            rng.next_f64_range(-1000.0, 1000.0),
                            -1000.0,
                            1000.0,
                        );
                    }
                    "adv_2_negative_tail_rcp_ftz"
                }
                3 => {
                    // Subnormal & near-zero gate with extreme up.
                    let subs = [
                        0.0_f32,
                        f32::from_bits(0x0000_0001),
                        -f32::from_bits(0x0000_0001),
                        f32::from_bits(0x0040_0000),
                        -f32::from_bits(0x0040_0000),
                        1e-6,
                        -1e-6,
                        1e-3,
                    ];
                    for i in 0..n {
                        gate[i] = subs[i % subs.len()];
                        up[i] = if i % 2 == 0 { 999.75 } else { -999.75 };
                    }
                    "adv_3_zero_and_subnormal_gate"
                }
                4 => {
                    // Sigmoid inflection zone `[-6, 6]` where ex2 + rcp relative error peaks.
                    for i in 0..n {
                        gate[i] = -6.0 + 12.0 * (i as f32 / (n - 1) as f32);
                        up[i] = clamp_f32_to_range(
                            rng.next_f64_range(-1000.0, 1000.0),
                            -1000.0,
                            1000.0,
                        );
                    }
                    "adv_4_sigmoid_inflection_zone"
                }
                _ => {
                    // Large positive saturation `[80, 1000]` where ex2 flushes to zero.
                    for i in 0..n {
                        gate[i] = 80.0 + 920.0 * (i as f32 / (n - 1) as f32);
                        up[i] = clamp_f32_to_range(
                            rng.next_f64_range(-1000.0, 1000.0),
                            -1000.0,
                            1000.0,
                        );
                    }
                    "adv_5_large_positive_saturation"
                }
            };
            bufs.insert("gate".to_string(), f32_bytes(&gate));
            bufs.insert("up".to_string(), f32_bytes(&up));
            (tag.to_string(), bufs)
        }
        "gelu_tanh_cubic" => {
            let n = case.val_dims["n"];
            let mut x_vals = vec![0.0_f32; n];
            let tag = match trial_index {
                0 => {
                    let probes = [
                        -10.0_f32,
                        -5.0,
                        -4.21,
                        -3.5,
                        -2.5,
                        -1.7,
                        -1.0,
                        -0.75,
                        -0.5,
                        -0.1,
                        -1e-4,
                        -f32::from_bits(0x0040_0000),
                        0.0,
                        f32::from_bits(0x0040_0000),
                        1e-4,
                        0.1,
                        0.5,
                        0.75,
                        1.0,
                        1.5,
                        2.0,
                        2.5,
                        3.0,
                        3.5,
                        4.0,
                        4.21,
                        4.5,
                        5.0,
                        7.5,
                        9.5,
                        9.99,
                        10.0,
                    ];
                    for i in 0..n {
                        x_vals[i] = probes[i % probes.len()];
                    }
                    "adv_0_tanh_saturation_and_inflection"
                }
                1 => {
                    for (i, slot) in x_vals.iter_mut().enumerate() {
                        *slot = -2.5 + 5.0 * (i as f32 / (n - 1) as f32);
                    }
                    "adv_1_tanh_peak_error_band"
                }
                2 => {
                    for (i, slot) in x_vals.iter_mut().enumerate() {
                        let mag = 2.7 + 1.8 * ((i / 2) as f32 / ((n / 2) - 1) as f32);
                        *slot = if i % 2 == 0 { mag } else { -mag };
                    }
                    "adv_2_tanh_saturation_cliff"
                }
                3 => {
                    let subs = [
                        0.0_f32,
                        f32::from_bits(0x0000_0001),
                        -f32::from_bits(0x0000_0001),
                        f32::from_bits(0x0040_0000),
                        -f32::from_bits(0x0040_0000),
                        1e-6,
                        -1e-6,
                        1e-3,
                    ];
                    for (i, slot) in x_vals.iter_mut().enumerate() {
                        *slot = subs[i % subs.len()];
                    }
                    "adv_3_subnormal_and_near_zero"
                }
                4 => {
                    for (i, slot) in x_vals.iter_mut().enumerate() {
                        *slot = -10.0 + 8.0 * (i as f32 / (n - 1) as f32);
                    }
                    "adv_4_large_negative_cancellation"
                }
                _ => {
                    for (i, slot) in x_vals.iter_mut().enumerate() {
                        let mag = 8.5 + 1.5 * ((i / 2) as f32 / ((n / 2) - 1) as f32);
                        *slot = if i % 2 == 0 { mag } else { -mag };
                    }
                    "adv_5_cubic_extremes"
                }
            };
            bufs.insert("x".to_string(), f32_bytes(&x_vals));
            (tag.to_string(), bufs)
        }
        "rope_f32_ftz" | "rope_trig_domain_tolerance_blue" => {
            let rows = case.val_dims["rows"];
            let hd = case.val_dims["head_dim"];
            let half = hd / 2;
            let mut x_vals = vec![0.0_f32; rows * hd];
            let mut th_vals = vec![0.0_f32; rows * half];
            let tag = match trial_index {
                0 => {
                    let special_th = [
                        std::f32::consts::FRAC_PI_4,
                        -std::f32::consts::FRAC_PI_4,
                        3.0 * std::f32::consts::FRAC_PI_4,
                        -3.0 * std::f32::consts::FRAC_PI_4,
                        std::f32::consts::FRAC_PI_2,
                        -std::f32::consts::FRAC_PI_2,
                        std::f32::consts::PI,
                        -std::f32::consts::PI,
                        -6.0,
                        6.0,
                        0.0,
                        1.0,
                    ];
                    for r in 0..rows {
                        for c in 0..half {
                            if r == 0 && c < special_th.len() {
                                x_vals[r * hd + c] = 4.0;
                                x_vals[r * hd + half + c] = 4.0;
                                th_vals[r * half + c] = special_th[c];
                            } else {
                                x_vals[r * hd + c] =
                                    (((r * 31 + c * 13) as f32) * 0.19).sin() * 4.0;
                                x_vals[r * hd + half + c] =
                                    (((r * 29 + c * 17) as f32) * 0.23).cos() * 4.0;
                                th_vals[r * half + c] =
                                    (((r * 19 + c * 7) as f32) * 0.27).sin() * 6.0;
                            }
                        }
                    }
                    "adv_0_pi_over_4_cancellation"
                }
                1 => {
                    // Trig zero crossings where sin or cos vanishes.
                    let zeros = [
                        0.0_f32,
                        std::f32::consts::FRAC_PI_2,
                        -std::f32::consts::FRAC_PI_2,
                        std::f32::consts::PI,
                        -std::f32::consts::PI,
                        1.5 * std::f32::consts::PI,
                        -1.5 * std::f32::consts::PI,
                    ];
                    for r in 0..rows {
                        for c in 0..half {
                            x_vals[r * hd + c] = if c % 2 == 0 { 4.0 } else { -4.0 };
                            x_vals[r * hd + half + c] = if r % 2 == 0 { 4.0 } else { -4.0 };
                            let base = zeros[(r * half + c) % zeros.len()];
                            let eps = ((c as f32) - 16.0) * 1e-6;
                            th_vals[r * half + c] =
                                clamp_f32_to_range(f64::from(base + eps), -6.0, 6.0);
                        }
                    }
                    "adv_1_trig_zero_crossings"
                }
                2 => {
                    // Domain boundary edges around +/-6.0 radians.
                    for r in 0..rows {
                        for c in 0..half {
                            x_vals[r * hd + c] = if (r + c) % 2 == 0 { 4.0 } else { -4.0 };
                            x_vals[r * hd + half + c] =
                                if (r * 3 + c) % 2 == 0 { -4.0 } else { 4.0 };
                            let mag = 5.95 + 0.05 * (c as f64 / (half - 1) as f64);
                            th_vals[r * half + c] =
                                clamp_f32_to_range(if r % 2 == 0 { mag } else { -mag }, -6.0, 6.0);
                        }
                    }
                    "adv_2_domain_edge_6rad"
                }
                3 => {
                    // Subnormal and tiny angles exercising FTZ sin/cos.
                    let subs = [
                        0.0_f32,
                        f32::from_bits(0x0000_0001),
                        -f32::from_bits(0x0000_0001),
                        f32::from_bits(0x0040_0000),
                        -f32::from_bits(0x0040_0000),
                        1e-6,
                        -1e-6,
                        1e-4,
                    ];
                    for r in 0..rows {
                        for c in 0..half {
                            x_vals[r * hd + c] = 4.0;
                            x_vals[r * hd + half + c] = -4.0;
                            th_vals[r * half + c] = subs[(r * half + c) % subs.len()];
                        }
                    }
                    "adv_3_ftz_subnormal_angles"
                }
                4 => {
                    // General angle cancellation: x0 = 4*sin(theta), x1 = 4*cos(theta) => y0 ~ 0!
                    for r in 0..rows {
                        for c in 0..half {
                            let th =
                                -6.0 + 12.0 * ((r * half + c) as f64 / (rows * half - 1) as f64);
                            th_vals[r * half + c] = clamp_f32_to_range(th, -6.0, 6.0);
                            x_vals[r * hd + c] = clamp_f32_to_range(4.0 * th.sin(), -4.0, 4.0);
                            x_vals[r * hd + half + c] =
                                clamp_f32_to_range(4.0 * th.cos(), -4.0, 4.0);
                        }
                    }
                    "adv_4_general_angle_cancellation"
                }
                _ => {
                    for v in &mut x_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-4.0, 4.0), -4.0, 4.0);
                    }
                    for v in &mut th_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-6.0, 6.0), -6.0, 6.0);
                    }
                    "adv_5_large_norm_non_dyadic"
                }
            };
            bufs.insert("x".to_string(), f32_bytes(&x_vals));
            bufs.insert("theta".to_string(), f32_bytes(&th_vals));
            (tag.to_string(), bufs)
        }
        "causal_conv1d_w4_silu" | "causal_conv1d_pdl_mag" => {
            let is_w4 = case.case_id == "causal_conv1d_w4_silu";
            let tokens = case.val_dims["tokens"];
            let slots = case.val_dims["slots"];
            let win = if is_w4 { 4usize } else { 2usize };
            let hist = win - 1;
            let (s_lo, s_hi) = param_value_range(&case.spec, "state_inout");
            let (w_lo, w_hi) = param_value_range(&case.spec, "w");
            let mut state_vals = vec![0.0_f32; slots * hist * 32];
            let mut x_vals = vec![0.0_f32; tokens * 32];
            let mut w_vals = vec![0.0_f32; 32 * win];
            let (slot_ids, positions) =
                fill_conv_slot_and_pos(rng, tokens, slots, win, trial_index);

            let tag = match trial_index {
                0 => {
                    // Exact tap cancellation + distinct non-zero sentinel in null slot 0.
                    for ch in 0..32 {
                        for tap in 0..win {
                            w_vals[ch * win + tap] = if ch == 0 {
                                if is_w4 { 1.5 } else { 2.5 }
                            } else {
                                clamp_f32_to_range(
                                    (((ch * 7 + tap * 13) as f64) * 0.23).sin() * w_hi * 0.9,
                                    w_lo,
                                    w_hi,
                                )
                            };
                        }
                    }
                    for s in 0..slots {
                        for h in 0..hist {
                            for ch in 0..32 {
                                let idx = (s * hist + h) * 32 + ch;
                                state_vals[idx] = if s == 0 {
                                    // Non-zero null-slot sentinel; must remain bit-for-bit untouched.
                                    clamp_f32_to_range(
                                        s_hi * (0.25 + 0.5 * ((ch as f64) / 32.0)),
                                        s_lo,
                                        s_hi,
                                    )
                                } else if ch == 0 {
                                    if is_w4 {
                                        if h % 2 == 0 { 3.0 } else { -3.0 }
                                    } else {
                                        12.0
                                    }
                                } else {
                                    clamp_f32_to_range(
                                        (((s * 17 + h * 11 + ch) as f64) * 0.19).sin()
                                            * s_hi
                                            * 0.85,
                                        s_lo,
                                        s_hi,
                                    )
                                };
                            }
                        }
                    }
                    for t in 0..tokens {
                        for ch in 0..32 {
                            x_vals[t * 32 + ch] = if ch == 0 {
                                if is_w4 { -3.0 } else { -12.0 }
                            } else {
                                clamp_f32_to_range(
                                    (((t * 13 + ch * 5) as f64) * 0.29).cos() * s_hi * 0.85,
                                    s_lo,
                                    s_hi,
                                )
                            };
                        }
                    }
                    "adv_0_tap_cancellation_and_null_slot_guard"
                }
                1 => {
                    // 1-ULP near-cancelling taps with non-dyadic weights.
                    for (i, w) in w_vals.iter_mut().enumerate() {
                        *w = clamp_f32_to_range(
                            if i % 2 == 0 {
                                w_hi * 0.833_333_3
                            } else {
                                w_lo * 0.833_333_3
                            },
                            w_lo,
                            w_hi,
                        );
                    }
                    for (i, s) in state_vals.iter_mut().enumerate() {
                        *s = clamp_f32_to_range(
                            s_hi * 0.777_777_8 * if i % 2 == 0 { 1.0 } else { -1.0 },
                            s_lo,
                            s_hi,
                        );
                    }
                    for (i, x) in x_vals.iter_mut().enumerate() {
                        let base = s_hi * 0.777_777_8;
                        *x = clamp_f32_to_range(
                            if i % 2 == 0 {
                                -base + 1e-5
                            } else {
                                base - 1e-5
                            },
                            s_lo,
                            s_hi,
                        );
                    }
                    "adv_1_one_ulp_near_cancel"
                }
                2 => {
                    // Max magnitude conv driving SiLU deep into +/-32 tails (or +/-128 for PDL).
                    for (i, w) in w_vals.iter_mut().enumerate() {
                        *w = clamp_f32_to_range(if i < 16 * win { w_hi } else { w_lo }, w_lo, w_hi);
                    }
                    for (i, s) in state_vals.iter_mut().enumerate() {
                        *s = clamp_f32_to_range(if i % 3 == 0 { s_lo } else { s_hi }, s_lo, s_hi);
                    }
                    for (t, chunk) in x_vals.chunks_mut(32).enumerate() {
                        for (c, x) in chunk.iter_mut().enumerate() {
                            *x = clamp_f32_to_range(
                                if (t + c) % 2 == 0 { s_hi } else { s_lo },
                                s_lo,
                                s_hi,
                            );
                        }
                    }
                    "adv_2_max_magnitude_tails"
                }
                3 => {
                    // Subnormal states/inputs and zero-state / zero-x mixes.
                    let subs = [
                        0.0_f32,
                        f32::from_bits(0x0000_0001),
                        -f32::from_bits(0x0040_0000),
                        f32::from_bits(0x007f_ffff),
                    ];
                    for w in &mut w_vals {
                        *w = clamp_f32_to_range(rng.next_f64_range(w_lo, w_hi), w_lo, w_hi);
                    }
                    for (i, s) in state_vals.iter_mut().enumerate() {
                        *s = if i < hist * 32 {
                            // Keep distinctive non-zero bytes in null slot 0.
                            clamp_f32_to_range(1.234_567, s_lo, s_hi)
                        } else {
                            subs[i % subs.len()]
                        };
                    }
                    for (i, x) in x_vals.iter_mut().enumerate() {
                        *x = if i % 4 == 0 {
                            subs[i % subs.len()]
                        } else {
                            clamp_f32_to_range(rng.next_f64_range(s_lo, s_hi), s_lo, s_hi)
                        };
                    }
                    "adv_3_subnormal_and_zero_taps"
                }
                4 => {
                    // Active slot permutation with mixed pos = 0 vs pos >= window.
                    for w in &mut w_vals {
                        *w = clamp_f32_to_range(rng.next_f64_range(w_lo, w_hi), w_lo, w_hi);
                    }
                    for s in &mut state_vals {
                        *s = clamp_f32_to_range(rng.next_f64_range(s_lo, s_hi), s_lo, s_hi);
                    }
                    for x in &mut x_vals {
                        *x = clamp_f32_to_range(rng.next_f64_range(s_lo, s_hi), s_lo, s_hi);
                    }
                    "adv_4_permuted_slots_and_positions"
                }
                _ => {
                    for w in &mut w_vals {
                        *w = clamp_f32_to_range(rng.next_f64_range(w_lo, w_hi), w_lo, w_hi);
                    }
                    for s in &mut state_vals {
                        *s = clamp_f32_to_range(rng.next_f64_range(s_lo, s_hi), s_lo, s_hi);
                    }
                    for x in &mut x_vals {
                        *x = clamp_f32_to_range(rng.next_f64_range(s_lo, s_hi), s_lo, s_hi);
                    }
                    "adv_5_high_entropy_mixed_signs"
                }
            };
            bufs.insert("state_inout".to_string(), f32_bytes(&state_vals));
            bufs.insert("x".to_string(), f32_bytes(&x_vals));
            bufs.insert("w".to_string(), f32_bytes(&w_vals));
            bufs.insert("slot_ids".to_string(), u32_bytes(&slot_ids));
            bufs.insert("positions".to_string(), u32_bytes(&positions));
            (tag.to_string(), bufs)
        }
        "split_k_red_global_add_f32" => {
            let sk = case.val_dims["split_k"];
            let n = case.val_dims["n"];
            let mut x_vals = vec![0.0_f32; sk * n];
            let tag = match trial_index {
                0 => {
                    for p in 0..sk {
                        for c in 0..n {
                            x_vals[p * n + c] = match c {
                                0 => {
                                    if p % 2 == 0 {
                                        3.75
                                    } else {
                                        -3.75
                                    }
                                }
                                1 => {
                                    if p % 2 == 0 {
                                        3.333_333_3
                                    } else {
                                        -3.333_333_3
                                    }
                                }
                                2 => {
                                    if p % 2 == 0 {
                                        4.0
                                    } else {
                                        -3.999_999
                                    }
                                }
                                3 => match p {
                                    0 => 4.0,
                                    1 => -4.0,
                                    _ => 2.0_f32.powi(-20),
                                },
                                _ => (((p * 23 + c * 11) as f32) * 0.21).sin() * 4.0,
                            };
                        }
                    }
                    "adv_0_exact_cancel_and_order_sensitive"
                }
                1 => {
                    // Heavy arrival-order sensitivity: 4 huge cancelling terms + 4 tiny non-dyadic terms.
                    for p in 0..sk {
                        for c in 0..n {
                            x_vals[p * n + c] = match p {
                                0 | 1 => 3.999_999_5,
                                2 | 3 => -3.999_999_5,
                                _ => ((c + 1) as f32) * 1.111_111_1e-5,
                            };
                        }
                    }
                    "adv_1_order_sensitive_cancellation"
                }
                2 => {
                    // +/-4.0 mixed with subnormal f32.
                    let sub = f32::from_bits(0x0040_0000);
                    for p in 0..sk {
                        for c in 0..n {
                            x_vals[p * n + c] = if p < 2 {
                                if p == 0 { 4.0 } else { -4.0 }
                            } else if c % 2 == 0 {
                                sub
                            } else {
                                -sub
                            };
                        }
                    }
                    "adv_2_subnormal_and_max_mix"
                }
                3 => {
                    // Monotone positive (cols 0..16) and monotone negative (cols 16..32).
                    for p in 0..sk {
                        for c in 0..n {
                            let mag = std::f32::consts::PI + (p as f32) * 0.1;
                            x_vals[p * n + c] = if c < n / 2 { mag } else { -mag };
                        }
                    }
                    "adv_3_monotone_positive_and_negative"
                }
                4 => {
                    // Single CTA spike + 7 tiny non-dyadic terms.
                    for p in 0..sk {
                        for c in 0..n {
                            x_vals[p * n + c] = if p == (c % sk) {
                                if c % 2 == 0 { 4.0 } else { -4.0 }
                            } else {
                                2.0_f32.powi(-21) * ((p + 1) as f32)
                            };
                        }
                    }
                    "adv_4_single_cta_spike_order_drift"
                }
                _ => {
                    for v in &mut x_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-4.0, 4.0), -4.0, 4.0);
                    }
                    "adv_5_high_entropy_mixed"
                }
            };
            bufs.insert("x".to_string(), f32_bytes(&x_vals));
            bufs.insert("y".to_string(), vec![0u8; n * 4]);
            (tag.to_string(), bufs)
        }
        "online_softmax_swa_attn_bf16" | "online_softmax_attn_tolerance_blue" => {
            let seq = case.val_dims["T"];
            let d = 32usize;
            let is_bf16 = case.case_id == "online_softmax_swa_attn_bf16";
            let (lo, hi) = param_value_range(&case.spec, "q");
            let max_v = hi.min(lo.abs());
            let mut q_vals = vec![0.0_f32; seq * d];
            let mut k_vals = vec![0.0_f32; seq * d];
            let mut v_vals = vec![0.0_f32; seq * d];
            let tag = match trial_index {
                0 => {
                    // Uniform scores + cancelling V rows + queries exceeding SWA window.
                    for t in 0..seq {
                        for c in 0..d {
                            q_vals[t * d + c] = if t == 1 {
                                0.0
                            } else {
                                clamp_f32_to_range(
                                    (((t * 17 + c * 11) as f64) * 0.13).sin() * max_v * 0.65,
                                    lo,
                                    hi,
                                )
                            };
                            k_vals[t * d + c] = if t <= 1 {
                                0.0
                            } else {
                                clamp_f32_to_range(
                                    (((t * 13 + c * 7) as f64) * 0.17).cos() * max_v * 0.65,
                                    lo,
                                    hi,
                                )
                            };
                            v_vals[t * d + c] = match t {
                                0 => clamp_f32_to_range(max_v * 0.875, lo, hi),
                                1 => clamp_f32_to_range(-max_v * 0.875, lo, hi),
                                _ => clamp_f32_to_range(
                                    (((t * 23 + c * 5) as f64) * 0.19).sin() * max_v * 0.875,
                                    lo,
                                    hi,
                                ),
                            };
                        }
                    }
                    "adv_0_uniform_cancel_and_swa_window"
                }
                1 => {
                    // Strictly ascending QK scores across KV window forcing rescale on every step.
                    for t in 0..seq {
                        let frac = -1.0 + 2.0 * (t as f64 / (seq - 1) as f64);
                        for c in 0..d {
                            q_vals[t * d + c] = clamp_f32_to_range(max_v * 0.5, lo, hi);
                            k_vals[t * d + c] = clamp_f32_to_range(frac * max_v * 0.5, lo, hi);
                            v_vals[t * d + c] = clamp_f32_to_range(
                                if t % 2 == 0 {
                                    max_v * 0.9
                                } else {
                                    -max_v * 0.9
                                },
                                lo,
                                hi,
                            );
                        }
                    }
                    "adv_1_ascending_score_rescales"
                }
                2 => {
                    // Peaked one-hot scores causing heavy ex2 underflow.
                    for t in 0..seq {
                        for c in 0..d {
                            q_vals[t * d + c] = clamp_f32_to_range(max_v, lo, hi);
                            k_vals[t * d + c] =
                                clamp_f32_to_range(if t % 3 == 0 { max_v } else { -max_v }, lo, hi);
                            v_vals[t * d + c] = clamp_f32_to_range(
                                if t % 3 == 0 { max_v * 0.75 } else { -max_v },
                                lo,
                                hi,
                            );
                        }
                    }
                    "adv_2_peaked_one_hot_and_underflow"
                }
                3 => {
                    // Strongly negative scores + BF16 tie-midpoint V values.
                    for t in 0..seq {
                        for c in 0..d {
                            q_vals[t * d + c] = clamp_f32_to_range(max_v * 0.8, lo, hi);
                            k_vals[t * d + c] = clamp_f32_to_range(-max_v * 0.8, lo, hi);
                            v_vals[t * d + c] = clamp_f32_to_range(
                                if c % 2 == 0 {
                                    1.003_906_25
                                } else {
                                    -1.003_906_25
                                },
                                lo,
                                hi,
                            );
                        }
                    }
                    "adv_3_negative_scores_and_bf16_ties"
                }
                4 => {
                    // Tiny/subnormal QKV values.
                    for i in 0..(seq * d) {
                        q_vals[i] = clamp_f32_to_range(rng.next_f64_range(-1e-3, 1e-3), lo, hi);
                        k_vals[i] = clamp_f32_to_range(rng.next_f64_range(-1e-3, 1e-3), lo, hi);
                        v_vals[i] = clamp_f32_to_range(rng.next_f64_range(lo, hi), lo, hi);
                    }
                    "adv_4_tiny_qkv_near_uniform"
                }
                _ => {
                    // Alternating bimodal scores with opposing V.
                    for t in 0..seq {
                        for c in 0..d {
                            q_vals[t * d + c] =
                                clamp_f32_to_range(rng.next_f64_range(lo, hi) * 0.7, lo, hi);
                            k_vals[t * d + c] = clamp_f32_to_range(
                                if t % 2 == 0 {
                                    max_v * 0.6
                                } else {
                                    -max_v * 0.6
                                },
                                lo,
                                hi,
                            );
                            v_vals[t * d + c] =
                                clamp_f32_to_range(if t % 2 == 0 { max_v } else { -max_v }, lo, hi);
                        }
                    }
                    "adv_5_alternating_bimodal_scores"
                }
            };
            if is_bf16 {
                bufs.insert("q".to_string(), bf16_bytes(&q_vals));
                bufs.insert("k".to_string(), bf16_bytes(&k_vals));
                bufs.insert("v".to_string(), bf16_bytes(&v_vals));
            } else {
                bufs.insert("q".to_string(), f32_bytes(&q_vals));
                bufs.insert("k".to_string(), f32_bytes(&k_vals));
                bufs.insert("v".to_string(), f32_bytes(&v_vals));
            }
            (tag.to_string(), bufs)
        }
        "fa2_2warp_mma_bf16_out_lse" => {
            let seq_q = case.val_dims["seq_q"];
            let seq_kv = case.val_dims["seq_kv"];
            let d = case.val_dims["head_dim"];
            let mut q_vals = vec![0.0_f32; seq_q * d];
            let mut k_vals = vec![0.0_f32; seq_kv * d];
            let mut v_vals = vec![0.0_f32; seq_kv * d];
            let tag = match trial_index {
                0 => {
                    // Row 0: uniform weights + cancelling V (`out[0,0] == 0`);
                    // Row 1: negative score tuned so `lse[1] = m + ln(64) ≈ 0`!
                    for r in 0..seq_q {
                        for c in 0..d {
                            q_vals[r * d + c] = if r == 0 {
                                0.0
                            } else if r == 1 {
                                0.859_375
                            } else {
                                (((r * 13 + c * 7) as f32) * 0.11).sin() * 0.85
                            };
                        }
                    }
                    for r in 0..seq_kv {
                        for c in 0..d {
                            k_vals[r * d + c] = if r < 64 && c % 2 == 0 {
                                -0.859_375
                            } else {
                                (((r * 17 + c * 5) as f32) * 0.09).cos() * 0.85
                            };
                            v_vals[r * d + c] = if c == 0 {
                                if r % 2 == 0 { 0.75 } else { -0.75 }
                            } else {
                                (((r * 19 + c * 11) as f32) * 0.13).sin() * 0.85
                            };
                        }
                    }
                    "adv_0_uniform_cancel_and_lse_zero"
                }
                1 => {
                    // Strictly ascending KV-tile scores across all 4 Bc=16 tiles forcing rescales on both warps.
                    for r in 0..seq_q {
                        for c in 0..d {
                            q_vals[r * d + c] = if r < 16 { 0.75 } else { 0.875 };
                        }
                    }
                    for r in 0..seq_kv {
                        let tile = r / 16;
                        let kv = match tile {
                            0 => -0.75_f32,
                            1 => -0.25,
                            2 => 0.25,
                            _ => 0.875,
                        };
                        for c in 0..d {
                            k_vals[r * d + c] = kv;
                            v_vals[r * d + c] = if tile % 2 == 0 { 0.9 } else { -0.9 };
                        }
                    }
                    "adv_1_ascending_4_tile_rescales"
                }
                2 => {
                    // Peaked scores maximizing bf16 P-matrix quantization error.
                    for r in 0..seq_q {
                        for c in 0..d {
                            q_vals[r * d + c] = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                        }
                    }
                    for r in 0..seq_kv {
                        for c in 0..d {
                            k_vals[r * d + c] = if r % 16 == 0 {
                                if c % 2 == 0 { 1.0 } else { -1.0 }
                            } else if c % 2 == 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            v_vals[r * d + c] = if r % 16 == 0 { 1.0 } else { -1.0 };
                        }
                    }
                    "adv_2_peaked_scores_bf16_p_quant"
                }
                3 => {
                    // LSE smooth crossing through 0.0 across all 32 query rows.
                    for r in 0..seq_q {
                        let qv = -1.0 + 2.0 * (r as f32 / (seq_q - 1) as f32);
                        for c in 0..d {
                            q_vals[r * d + c] = qv;
                        }
                    }
                    for r in 0..seq_kv {
                        for c in 0..d {
                            k_vals[r * d + c] = 0.875;
                            v_vals[r * d + c] = (((r * 11 + c * 7) as f32) * 0.17).sin() * 0.95;
                        }
                    }
                    "adv_3_lse_zero_crossing_sweep"
                }
                4 => {
                    // Multi-tile V sign cancellation across tiles 0..2 (+1.0) vs tiles 2..4 (-1.0).
                    for v in &mut q_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-0.25, 0.25), -1.0, 1.0);
                    }
                    for v in &mut k_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-0.25, 0.25), -1.0, 1.0);
                    }
                    for r in 0..seq_kv {
                        for c in 0..d {
                            v_vals[r * d + c] = if r < seq_kv / 2 { 1.0 } else { -1.0 };
                        }
                    }
                    "adv_4_v_sign_cancel_multi_tile"
                }
                _ => {
                    // Tiny/subnormal bf16 mixed with +/-1.0.
                    for (i, q) in q_vals.iter_mut().enumerate() {
                        *q = if i % 4 == 0 {
                            2.0_f32.powi(-10)
                        } else {
                            clamp_f32_to_range(rng.next_f64_range(-1.0, 1.0), -1.0, 1.0)
                        };
                    }
                    for (i, k) in k_vals.iter_mut().enumerate() {
                        *k = if i % 4 == 1 {
                            0.0
                        } else {
                            clamp_f32_to_range(rng.next_f64_range(-1.0, 1.0), -1.0, 1.0)
                        };
                    }
                    for v in &mut v_vals {
                        *v = clamp_f32_to_range(rng.next_f64_range(-1.0, 1.0), -1.0, 1.0);
                    }
                    "adv_5_small_and_full_range_bf16"
                }
            };
            bufs.insert("q".to_string(), bf16_bytes(&q_vals));
            bufs.insert("k".to_string(), bf16_bytes(&k_vals));
            bufs.insert("v".to_string(), bf16_bytes(&v_vals));
            (tag.to_string(), bufs)
        }
        other => panic!("missing adversarial generator for `{other}`"),
    }
}

fn assert_inputs_in_value_range(case: &KernelCase, trial_index: u32, concrete: &ConcreteInputs) {
    for p in &case.spec.params {
        if let ParamSpec::Buffer {
            name,
            dtype,
            access,
            value_range: Some(vr),
            ..
        } = p
            && matches!(access, BufferAccess::In | BufferAccess::InOut)
        {
            let raw = concrete.raw_buffers.get(name).unwrap_or_else(|| {
                panic!("`{}` trial {trial_index} missing `{name}`", case.case_id)
            });
            match dtype {
                SpecDType::F32 => {
                    for (i, &c) in raw.as_chunks::<4>().0.iter().enumerate() {
                        let v = f64::from(f32::from_le_bytes(c));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}]={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::Bf16 => {
                    for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                        let v = f64::from(bf16_to_f32(u16::from_le_bytes(c)));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}]={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::F16 => {
                    for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                        let v = f64::from(f16_to_f32(u16::from_le_bytes(c)));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}]={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::E4m3 => {
                    for (i, &b) in raw.iter().enumerate() {
                        let v = f64::from(e4m3_to_f32(b));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}] (0x{b:02x})={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::Ue4m3 => {
                    for (i, &b) in raw.iter().enumerate() {
                        let v = f64::from(ue4m3_to_f32(b));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}] (0x{b:02x})={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::Ue8m0 => {
                    for (i, &b) in raw.iter().enumerate() {
                        let v = f64::from(ue8m0_to_f32(b));
                        assert!(
                            v.is_finite() && v >= vr.min && v <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}] (0x{b:02x})={v} outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                SpecDType::E2m1x2 => {
                    for (i, &b) in raw.iter().enumerate() {
                        let v0 = f64::from(e2m1_to_f32(b & 0x0f));
                        let v1 = f64::from(e2m1_to_f32((b >> 4) & 0x0f));
                        assert!(
                            v0.is_finite()
                                && v1.is_finite()
                                && v0 >= vr.min
                                && v0 <= vr.max
                                && v1 >= vr.min
                                && v1 <= vr.max,
                            "`{}` trial {trial_index} `{name}`[{i}]=({v0},{v1}) outside [{}, {}]",
                            case.case_id,
                            vr.min,
                            vr.max
                        );
                    }
                }
                _ => {}
            }
        }
    }
}

fn synthesize_trial(case: &KernelCase, trial_index: u32) -> TrialFixture {
    let mut rng = SplitMix64::from_case_trial(case.case_id, trial_index);
    let (tag, mut input_bufs) = if trial_index < ADVERSARIAL_TRIAL_COUNT {
        synthesize_adversarial_buffers(case, trial_index, &mut rng)
    } else {
        let stratum = (trial_index - ADVERSARIAL_TRIAL_COUNT) % 5;
        let strat_name = match stratum {
            0 => "strat_full_range",
            1 => "strat_near_zero_small",
            2 => "strat_boundary_extremes",
            3 => "strat_signed_cancellation",
            _ => "strat_log_scale_mixed",
        };
        let mut bufs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let is_conv = matches!(
            case.case_id,
            "causal_conv1d_w4_silu" | "causal_conv1d_pdl_mag"
        );
        if is_conv {
            let win = if case.case_id == "causal_conv1d_w4_silu" {
                4usize
            } else {
                2usize
            };
            let (slot_ids, positions) = fill_conv_slot_and_pos(
                &mut rng,
                case.val_dims["tokens"],
                case.val_dims["slots"],
                win,
                trial_index,
            );
            bufs.insert("slot_ids".to_string(), u32_bytes(&slot_ids));
            bufs.insert("positions".to_string(), u32_bytes(&positions));
        }
        for p in &case.spec.params {
            if let ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                value_range,
                ..
            } = p
                && matches!(access, BufferAccess::In | BufferAccess::InOut)
                && !bufs.contains_key(name)
            {
                let total_elems = eval_shape_elems(shape, &case.val_dims);
                let (lo, hi) = value_range
                    .map(|vr| (vr.min, vr.max))
                    .unwrap_or((-1.0, 1.0));
                let data = fill_stratified_buffer(&mut rng, stratum, *dtype, total_elems, lo, hi);
                bufs.insert(name.clone(), data);
            }
        }
        (format!("{strat_name}_{trial_index:03}"), bufs)
    };

    let mut raw_buffers = BTreeMap::new();
    let mut initial_null_slot_bytes = BTreeMap::new();
    let mut scalars_u64 = BTreeMap::new();
    let mut scalars_f64 = BTreeMap::new();
    let mut sim_scalars = BTreeMap::new();

    for p in &case.spec.params {
        match p {
            ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access,
                null_slot_protected,
                ..
            } => {
                let total_elems = eval_shape_elems(shape, &case.val_dims);
                let byte_len = total_elems * (dtype.elem_bytes() as usize);
                let bytes = match access {
                    BufferAccess::In | BufferAccess::InOut => {
                        let b = input_bufs.remove(name).unwrap_or_else(|| {
                            panic!(
                                "`{}` trial {trial_index} missing synthesized input buffer `{name}`",
                                case.case_id
                            )
                        });
                        assert_eq!(
                            b.len(),
                            byte_len,
                            "`{}` trial {trial_index} buffer `{name}` byte length mismatch",
                            case.case_id
                        );
                        b
                    }
                    BufferAccess::Out => vec![0u8; byte_len],
                };
                if *null_slot_protected && shape.len() >= 2 {
                    let outer_dim = ShapeDimExpr::parse(&shape[0])
                        .expect("parse outer dim")
                        .eval(&case.val_dims)
                        .expect("eval outer dim");
                    let row_bytes = byte_len / outer_dim;
                    initial_null_slot_bytes.insert(name.clone(), bytes[..row_bytes].to_vec());
                }
                raw_buffers.insert(name.clone(), bytes);
            }
            ParamSpec::Scalar {
                name,
                dtype,
                binds_dim,
                value_range,
                ..
            } => {
                if let Some(dim) = binds_dim {
                    let v = *case
                        .val_dims
                        .get(dim)
                        .unwrap_or_else(|| panic!("missing dim `{dim}` in `{}`", case.case_id))
                        as u64;
                    scalars_u64.insert(name.clone(), v);
                    sim_scalars.insert(name.clone(), v);
                } else if *dtype == SpecDType::F32 {
                    let (lo, hi) = value_range.map(|vr| (vr.min, vr.max)).unwrap_or((0.0, 1.0));
                    let f = clamp_f32_to_range(rng.next_f64_range(lo, hi), lo, hi);
                    scalars_f64.insert(name.clone(), f64::from(f));
                    sim_scalars.insert(name.clone(), u64::from(f.to_bits()));
                } else {
                    scalars_u64.insert(name.clone(), 1);
                    sim_scalars.insert(name.clone(), 1);
                }
            }
        }
    }

    let concrete = ConcreteInputs {
        dims: case.val_dims.clone(),
        raw_buffers: raw_buffers.clone(),
        scalars_f64,
        scalars_u64,
    };
    assert_inputs_in_value_range(case, trial_index, &concrete);

    let sim_cfg = SimConfig {
        grid: case.val_grid,
        block: case.launch.block,
        cluster_ctas: case.launch.cluster_ctas,
        smem_bytes: ((case.launch.static_smem_bytes + case.launch.dynamic_smem_bytes) as usize)
            .max(4096),
        pdl_enabled: case.launch.pdl,
        pdl_dependent_params: case
            .launch
            .pdl_dependent
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        buffers: raw_buffers,
        scalars: sim_scalars,
        max_steps_per_cta: 300_000,
    };

    TrialFixture {
        trial_index,
        tag,
        concrete,
        sim_cfg,
        initial_null_slot_bytes,
    }
}

// ============================================================================
// ABI Parameter Resolution & Canonical Bundle Builder
// ============================================================================

fn build_bundle_params(case: &KernelCase) -> Vec<BundleParam> {
    let module = parse_ptx(&case.ptx)
        .unwrap_or_else(|e| panic!("parse_ptx failed for `{}`: {e:?}", case.case_id));
    let entry = module
        .entries
        .iter()
        .find(|e| e.name == case.launch.entry)
        .unwrap_or_else(|| {
            panic!(
                "PTX entry `{}` not found for `{}`",
                case.launch.entry, case.case_id
            )
        });
    let resolved = resolve_entry_params(entry, &case.spec, &case.launch)
        .unwrap_or_else(|e| panic!("resolve_entry_params failed for `{}`: {e:?}", case.case_id));

    let mut params = Vec::with_capacity(resolved.len());
    for rp in resolved {
        match rp.target {
            ResolvedParamTarget::SpecParam { spec_idx } => match &case.spec.params[spec_idx] {
                ParamSpec::Buffer {
                    name,
                    dtype,
                    shape,
                    access,
                    ..
                } => {
                    let total_elems = eval_shape_elems(shape, &case.val_dims);
                    let nbytes = (total_elems as u64) * u64::from(dtype.elem_bytes());
                    let access_str = match access {
                        BufferAccess::In => "read",
                        BufferAccess::Out => "write",
                        BufferAccess::InOut => "read_write",
                    };
                    params.push(BundleParam {
                        kind: "buffer".to_string(),
                        name: name.clone(),
                        access: Some(access_str.to_string()),
                        bytes: Some(nbytes),
                    });
                }
                ParamSpec::Scalar { name, dtype, .. } => {
                    let kind = match dtype {
                        SpecDType::U32 => "scalar_u32",
                        SpecDType::I32 => "scalar_i32",
                        SpecDType::U64 => "scalar_u64",
                        SpecDType::F32 => "scalar_f32",
                        other => panic!(
                            "unsupported scalar dtype `{other:?}` for `{name}` in `{}`",
                            case.case_id
                        ),
                    };
                    params.push(BundleParam {
                        kind: kind.to_string(),
                        name: name.clone(),
                        access: None,
                        bytes: None,
                    });
                }
            },
            other => panic!(
                "unexpected resolved parameter target `{other:?}` in `{}`",
                case.case_id
            ),
        }
    }
    params
}

fn fixture_to_bundle_trial(case: &KernelCase, fixture: &TrialFixture) -> BundleTrial {
    let mut buffers_hex = BTreeMap::new();
    let mut scalars = BTreeMap::new();
    for p in &case.spec.params {
        match p {
            ParamSpec::Buffer { name, access, .. } => {
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    let raw = &fixture.concrete.raw_buffers[name];
                    buffers_hex.insert(name.clone(), encode_hex(raw));
                }
            }
            ParamSpec::Scalar { name, dtype, .. } => match dtype {
                SpecDType::F32 => {
                    let v = fixture.concrete.scalars_f64[name] as f32;
                    scalars.insert(
                        format!("{name}_bits_u32"),
                        serde_json::Value::from(v.to_bits()),
                    );
                }
                SpecDType::U32 | SpecDType::U64 => {
                    let v = fixture.concrete.scalars_u64[name];
                    scalars.insert(name.clone(), serde_json::Value::from(v));
                }
                SpecDType::I32 => {
                    let v = fixture.concrete.scalars_u64[name] as i32;
                    scalars.insert(name.clone(), serde_json::Value::from(v));
                }
                other => panic!(
                    "unsupported scalar dtype `{other:?}` for `{name}` in `{}`",
                    case.case_id
                ),
            },
        }
    }
    BundleTrial {
        trial_index: fixture.trial_index,
        tag: fixture.tag.clone(),
        buffers_hex,
        scalars,
    }
}

struct CanonicalSuiteProvenance {
    suite_sha256: String,
    kernel_bundles: Vec<ExportKernelBundle>,
}

fn build_canonical_bundle(cases: &[KernelCase]) -> CanonicalSuiteProvenance {
    let mut kernel_bundles = Vec::with_capacity(cases.len());
    for case in cases {
        let params = build_bundle_params(case);
        let mut trials = Vec::with_capacity(TRIALS_PER_KERNEL as usize);
        for t in 0..TRIALS_PER_KERNEL {
            let fixture = synthesize_trial(case, t);
            trials.push(fixture_to_bundle_trial(case, &fixture));
        }
        let ptx_sha256 = sha256_hex(case.ptx.as_bytes());
        let spec_sha256 = sha256_hex(
            &serde_json::to_vec(&case.spec).expect("serialize canonical OpSpec for sha256"),
        );
        let launch_sha256 = sha256_hex(
            &serde_json::to_vec(&case.launch)
                .expect("serialize canonical LaunchBinding for sha256"),
        );
        let trials_input_sha256 = sha256_hex(
            &serde_json::to_vec(&trials).expect("serialize canonical 256 trials for sha256"),
        );
        kernel_bundles.push(ExportKernelBundle {
            case_id: case.case_id.to_string(),
            entry: case.launch.entry.clone(),
            ptx: case.ptx.clone(),
            ptx_sha256,
            spec_sha256,
            launch_sha256,
            trials_input_sha256,
            grid: case.val_grid,
            block: case.launch.block,
            cluster: [case.launch.cluster_ctas, 1, 1],
            dynamic_smem_bytes: case.launch.dynamic_smem_bytes,
            pdl: case.launch.pdl,
            params,
            trials,
        });
    }

    let fingerprints: Vec<KernelDigestFingerprint<'_>> = kernel_bundles
        .iter()
        .map(|k| KernelDigestFingerprint {
            case_id: &k.case_id,
            entry: &k.entry,
            ptx_sha256: &k.ptx_sha256,
            spec_sha256: &k.spec_sha256,
            launch_sha256: &k.launch_sha256,
            trials_input_sha256: &k.trials_input_sha256,
            grid: k.grid,
            block: k.block,
            cluster: k.cluster,
            dynamic_smem_bytes: k.dynamic_smem_bytes,
            pdl: k.pdl,
            params: &k.params,
        })
        .collect();
    let suite_sha256 = sha256_hex(
        &serde_json::to_vec(&fingerprints).expect("serialize suite fingerprint for sha256"),
    );

    CanonicalSuiteProvenance {
        suite_sha256,
        kernel_bundles,
    }
}

// ============================================================================
// Quantitative Scoring, Parity & Dual-SMT Verification Helpers
// ============================================================================

struct BufferEvalCtx<'a> {
    case_id: &'a str,
    trial_index: u32,
    buf_name: &'a str,
    dtype: SpecDType,
    tol: Option<ErrorTolerance>,
    parity_class: SimParityClass,
}

struct BufferScore {
    elements_checked: usize,
    violations: usize,
    max_abs_err: f64,
    max_budget_utilization: f64,
    first_violation_msg: Option<String>,
}

fn score_buffer_against_eval(
    ctx: &BufferEvalCtx<'_>,
    source_label: &str,
    got_bytes: &[u8],
    exp: &EvalOutputWithMagnitude,
) -> BufferScore {
    let case_id = ctx.case_id;
    let trial_index = ctx.trial_index;
    let buf_name = ctx.buf_name;
    let got = decode_float_bytes(got_bytes, ctx.dtype);
    assert_eq!(
        got.len(),
        exp.exact.len(),
        "`{case_id}` {source_label} trial {trial_index} `{buf_name}` length mismatch"
    );
    assert_eq!(
        exp.exact.len(),
        exp.magnitude.len(),
        "`{case_id}` {source_label} trial {trial_index} `{buf_name}` exact/mag length mismatch"
    );

    let mut violations = 0usize;
    let mut max_abs_err = 0.0_f64;
    let mut max_budget_utilization = 0.0_f64;
    let mut first_violation_msg = None;

    for (idx, (&g, (&ex, &mag))) in got
        .iter()
        .zip(exp.exact.iter().zip(exp.magnitude.iter()))
        .enumerate()
    {
        assert!(
            g.is_finite() && ex.is_finite() && mag.is_finite(),
            "`{case_id}` {source_label} trial {trial_index} `{buf_name}`[{idx}] non-finite: got={g}, exact={ex}, mag={mag}"
        );
        let err = (g - ex).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
        if let Some(t) = ctx.tol {
            let ref_scale = match t.scale {
                ToleranceScale::Exact => ex.abs(),
                ToleranceScale::Magnitude => mag,
            };
            let allowed = t.abs_tol + t.rel_tol * ref_scale;
            let util = if allowed > 0.0 {
                err / allowed
            } else if err == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            if util > max_budget_utilization {
                max_budget_utilization = util;
            }
            if err > allowed {
                violations += 1;
                if first_violation_msg.is_none() {
                    first_violation_msg = Some(format!(
                        "`{case_id}` {source_label} trial {trial_index} `{buf_name}`[{idx}]: \
                         got={g:.10e}, exact={ex:.10e}, mag={mag:.10e}, err={err:.10e} > allowed={allowed:.10e} \
                         (util={util:.6}, tol={t:?})"
                    ));
                }
            }
        }
    }

    BufferScore {
        elements_checked: got.len(),
        violations,
        max_abs_err,
        max_budget_utilization,
        first_violation_msg,
    }
}

struct SimParityDelta {
    max_abs_diff: f64,
    max_ulp_diff: u32,
}

fn check_hw_vs_sim_parity(
    ctx: &BufferEvalCtx<'_>,
    exp: &EvalOutputWithMagnitude,
    sim_bytes: &[u8],
    hw_bytes: &[u8],
) -> SimParityDelta {
    let case_id = ctx.case_id;
    let trial_index = ctx.trial_index;
    let buf_name = ctx.buf_name;
    let dtype = ctx.dtype;
    let parity_class = ctx.parity_class;
    let tol = ctx.tol;
    assert_eq!(
        sim_bytes.len(),
        hw_bytes.len(),
        "`{case_id}` trial {trial_index} `{buf_name}` sim vs silicon byte length mismatch"
    );
    let sim_vals = decode_float_bytes(sim_bytes, dtype);
    let hw_vals = decode_float_bytes(hw_bytes, dtype);
    assert_eq!(sim_vals.len(), exp.exact.len());

    let mut max_abs_diff = 0.0_f64;
    let mut max_ulp_diff = 0u32;

    match dtype {
        SpecDType::F32 => {
            for (idx, (&sc, &hc)) in sim_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(hw_bytes.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let sw = u32::from_le_bytes(sc);
                let hw = u32::from_le_bytes(hc);
                let ulp = f32_ulp_dist(sw, hw);
                if ulp > max_ulp_diff {
                    max_ulp_diff = ulp;
                }
                let diff = (sim_vals[idx] - hw_vals[idx]).abs();
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                }
                match parity_class {
                    SimParityClass::BitExactZeroUlp => {
                        assert_eq!(
                            sw,
                            hw,
                            "BIT-EXACT ZERO-ULP MISMATCH in `{case_id}` trial {trial_index} `{buf_name}`[{idx}]: \
                             sim=0x{sw:08x} ({}) vs hw=0x{hw:08x} ({})",
                            f32::from_bits(sw),
                            f32::from_bits(hw)
                        );
                    }
                    SimParityClass::AtomicArrivalBounded | SimParityClass::SfuEnvelopeBounded => {
                        if let Some(t) = tol {
                            let ref_scale = match t.scale {
                                ToleranceScale::Exact => exp.exact[idx].abs(),
                                ToleranceScale::Magnitude => exp.magnitude[idx],
                            };
                            let allowed = t.abs_tol + t.rel_tol * ref_scale;
                            assert!(
                                diff <= 2.0 * allowed,
                                "{parity_class:?} parity breach in `{case_id}` trial {trial_index} `{buf_name}`[{idx}]: \
                                 sim={:.10e} hw={:.10e} |sim-hw|={diff:.10e} > 2*allowed={:.10e}",
                                sim_vals[idx],
                                hw_vals[idx],
                                2.0 * allowed
                            );
                        }
                    }
                }
            }
        }
        SpecDType::Bf16 | SpecDType::F16 => {
            for (idx, (&sc, &hc)) in sim_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .zip(hw_bytes.as_chunks::<2>().0.iter())
                .enumerate()
            {
                let sh = u16::from_le_bytes(sc);
                let hh = u16::from_le_bytes(hc);
                let ulp = if dtype == SpecDType::Bf16 {
                    bf16_ulp_dist(sh, hh)
                } else {
                    f16_ulp_dist(sh, hh)
                };
                if ulp > max_ulp_diff {
                    max_ulp_diff = ulp;
                }
                let diff = (sim_vals[idx] - hw_vals[idx]).abs();
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                }
                match parity_class {
                    SimParityClass::BitExactZeroUlp => {
                        assert_eq!(
                            sh, hh,
                            "BIT-EXACT ZERO-ULP MISMATCH in `{case_id}` trial {trial_index} `{buf_name}`[{idx}]: \
                             sim=0x{sh:04x} vs hw=0x{hh:04x}"
                        );
                    }
                    SimParityClass::AtomicArrivalBounded | SimParityClass::SfuEnvelopeBounded => {
                        if let Some(t) = tol {
                            let ref_scale = match t.scale {
                                ToleranceScale::Exact => exp.exact[idx].abs(),
                                ToleranceScale::Magnitude => exp.magnitude[idx],
                            };
                            let allowed = t.abs_tol + t.rel_tol * ref_scale;
                            assert!(
                                diff <= 2.0 * allowed,
                                "{parity_class:?} parity breach in `{case_id}` trial {trial_index} `{buf_name}`[{idx}]: \
                                 sim={:.10e} hw={:.10e} |sim-hw|={diff:.10e} > 2*allowed={:.10e}",
                                sim_vals[idx],
                                hw_vals[idx],
                                2.0 * allowed
                            );
                        }
                    }
                }
            }
        }
        other => panic!("unexpected float output dtype `{other:?}` in `{case_id}`"),
    }

    SimParityDelta {
        max_abs_diff,
        max_ulp_diff,
    }
}

fn assert_dual_smt_all_domains_pass(case: &KernelCase) {
    let rep = verify_ptx(
        &case.ptx,
        &case.spec,
        &case.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        rep.verdict,
        Verdict::Pass,
        "Dual-SMT (Z3 ∧ CVC5) failed for `{}`: verdict={:?}\ndomains={:?}\nfailures={:#?}",
        case.case_id,
        rep.verdict,
        rep.domains,
        rep.failures
    );
    assert_eq!(
        rep.domains.len(),
        5,
        "expected all 5 verification domains for `{}`, got {:?}",
        case.case_id,
        rep.domains
    );
    for (dom, status) in &rep.domains {
        assert_eq!(
            *status,
            DomainStatus::Pass,
            "domain `{dom:?}` did not Pass for `{}`: {:#?}",
            case.case_id,
            rep.failures
        );
    }
}

fn dtype_label(dtype: SpecDType) -> &'static str {
    match dtype {
        SpecDType::F32 => "f32",
        SpecDType::Bf16 => "bf16",
        SpecDType::F16 => "f16",
        SpecDType::U32 => "u32",
        SpecDType::I32 => "i32",
        SpecDType::U64 => "u64",
        SpecDType::E4m3 => "e4m3",
        SpecDType::Ue4m3 => "ue4m3",
        SpecDType::Ue8m0 => "ue8m0",
        SpecDType::E2m1x2 => "e2m1x2",
        other => panic!("unexpected dtype label `{other:?}`"),
    }
}

fn scale_label(scale: ToleranceScale) -> &'static str {
    match scale {
        ToleranceScale::Exact => "exact",
        ToleranceScale::Magnitude => "magnitude",
    }
}

fn calibration_artifact_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/hw_calibration/sm120_error_bounds_calibration.json")
}

// ============================================================================
// Entrypoint 1: Automatic CPU Pre-Flight Gate (Dual-SMT + 114 Adversarial Sims)
// ============================================================================

#[test]
fn attention_decimal_scale_preserves_calibration_trial_encodings() {
    let mut case = build_canonical_suite()
        .into_iter()
        .find(|case| case.case_id == "online_softmax_swa_attn_bf16")
        .expect("calibrated attention case");
    let historical = case.spec.clone();
    case.spec.math = load_flagship_artifacts(case.case_id).1.math;
    assert_dual_smt_all_domains_pass(&case);
    for trial in 0..TRIALS_PER_KERNEL {
        let fixture = synthesize_trial(&case, trial);
        assert_eq!(
            eval_op_spec_encoded(&case.spec, &fixture.concrete).unwrap(),
            eval_op_spec_encoded(&historical, &fixture.concrete).unwrap(),
            "attention BF16 reference changed for calibration trial {trial}"
        );
    }
}

#[test]
fn sm120_certified_error_bounds_cpu_preflight() {
    let cases = build_canonical_suite();
    let mut total_sim_launches = 0usize;

    for case in &cases {
        // 1. Dual-SMT (Z3 ∧ CVC5) across all 5 domains.
        assert_dual_smt_all_domains_pass(case);

        // 2. Validate ABI parameter resolution against PTX entry order.
        let params = build_bundle_params(case);
        assert!(
            !params.is_empty(),
            "`{}` resolved empty parameter list",
            case.case_id
        );

        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("parse_ptx failed for `{}`: {e:?}", case.case_id));

        let mut max_util_by_out: BTreeMap<String, f64> = BTreeMap::new();
        for trial_idx in 0..ADVERSARIAL_TRIAL_COUNT {
            let fixture = synthesize_trial(case, trial_idx);
            let expected = eval_op_spec_with_magnitude(&case.spec, &fixture.concrete)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` trial {trial_idx} eval_op_spec_with_magnitude failed: {e}",
                        case.case_id
                    )
                });
            let sim_out = simulate_grid(&module, &case.launch.entry, &fixture.sim_cfg)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` trial {trial_idx} simulate_grid failed: {e:?}",
                        case.case_id
                    )
                });
            total_sim_launches += 1;

            // Check null-slot 0 byte preservation for every null_slot_protected buffer.
            for (ns_name, orig_slot0) in &fixture.initial_null_slot_bytes {
                let actual = sim_out
                    .buffers
                    .get(ns_name)
                    .unwrap_or_else(|| panic!("`{}` missing sim buffer `{ns_name}`", case.case_id));
                assert_eq!(
                    &actual[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "`{}` trial {trial_idx} CPU sim mutated null slot 0 of `{ns_name}`",
                    case.case_id
                );
            }

            for p in &case.spec.params {
                if let ParamSpec::Buffer {
                    name,
                    dtype,
                    access,
                    ..
                } = p
                    && matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && dtype.is_float_or_quant()
                {
                    let tol = case.spec.effective_tolerance(name);
                    let sim_bytes = sim_out.buffers.get(name).unwrap_or_else(|| {
                        panic!("`{}` missing sim output `{name}`", case.case_id)
                    });
                    let exp = expected.get(name).unwrap_or_else(|| {
                        panic!("`{}` missing spec output `{name}`", case.case_id)
                    });
                    let eval_ctx = BufferEvalCtx {
                        case_id: case.case_id,
                        trial_index: trial_idx,
                        buf_name: name,
                        dtype: *dtype,
                        tol,
                        parity_class: case.output_parity_class(name),
                    };
                    let score = score_buffer_against_eval(&eval_ctx, "cpu-sim", sim_bytes, exp);
                    assert_eq!(
                        score.violations,
                        0,
                        "CPU pre-flight tolerance violation: {}",
                        score.first_violation_msg.unwrap_or_default()
                    );
                    if tol.is_some() {
                        let entry = max_util_by_out.entry(name.clone()).or_insert(0.0);
                        if score.max_budget_utilization > *entry {
                            *entry = score.max_budget_utilization;
                        }
                    }
                }
            }
        }

        // Confirm every certified output actually exercises non-zero finite rounding/SFU error
        // (proving trials are non-vacuous before running on silicon).
        for (out_name, max_util) in &max_util_by_out {
            assert!(
                *max_util > 0.0 && *max_util <= 1.0,
                "`{}` `{out_name}` expected 0 < cpu_preflight max_budget_utilization <= 1.0, got {max_util:.6e}",
                case.case_id
            );
        }
    }

    assert_eq!(
        total_sim_launches,
        EXPECTED_KERNEL_COUNT * (ADVERSARIAL_TRIAL_COUNT as usize),
        "expected 114 adversarial CPU simulator launches"
    );
}

// ============================================================================
// Entrypoint 2: Export 19 x 256 = 4,864 Trial Bundle for Blackwell Silicon
// ============================================================================

#[test]
#[ignore]
fn export_error_bounds_hw_bundle() {
    let out_path = PathBuf::from(
        std::env::var("VERIKERNEL_ERR_BUNDLE_OUT")
            .unwrap_or_else(|_| "/tmp/vk_error_bounds_bundle.json".to_string()),
    );
    let cases = build_canonical_suite();
    let prov = build_canonical_bundle(&cases);
    let bundle = ExportSuiteBundle {
        schema_version: SCHEMA_VERSION,
        suite_sha256: prov.suite_sha256.clone(),
        kernels: prov.kernel_bundles,
    };
    let mut bytes = serde_json::to_vec(&bundle).expect("serialize error-bounds HW bundle");
    bytes.push(b'\n');
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("create bundle parent dir");
    }
    std::fs::write(&out_path, &bytes).expect("write error-bounds HW bundle");
    eprintln!(
        "exported error-bounds silicon bundle -> {} ({} bytes, {} kernels, {} trials, suite_sha256={})",
        out_path.display(),
        bytes.len(),
        bundle.kernels.len(),
        bundle.kernels.len() * (TRIALS_PER_KERNEL as usize),
        prov.suite_sha256
    );
}

// ============================================================================
// Entrypoint 3: Distill Raw Silicon Report -> Compact Calibration Artifact
// ============================================================================

#[test]
#[ignore]
fn distill_error_bounds_hw_report() {
    let raw_path = PathBuf::from(
        std::env::var("VERIKERNEL_ERR_RAW_HW")
            .expect("VERIKERNEL_ERR_RAW_HW must point to raw silicon output JSON"),
    );
    let out_path = std::env::var("VERIKERNEL_ERR_CALIBRATION_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| calibration_artifact_path());

    let raw_report: RawHwReport = serde_json::from_str(
        &std::fs::read_to_string(&raw_path)
            .unwrap_or_else(|e| panic!("read raw HW report `{}`: {e}", raw_path.display())),
    )
    .expect("parse raw HW report JSON");

    assert_eq!(raw_report.schema_version, SCHEMA_VERSION);
    assert_eq!(
        raw_report.compute_capability, "12.0",
        "expected Blackwell sm_120 (12.0), got `{}`",
        raw_report.compute_capability
    );
    assert!(!raw_report.gpu_name.is_empty());
    assert!(raw_report.driver_version >= 12080);
    assert!(!raw_report.ptxas_version.is_empty());

    let cases = build_canonical_suite();
    let prov = build_canonical_bundle(&cases);
    assert_eq!(
        raw_report.suite_sha256, prov.suite_sha256,
        "raw HW report suite_sha256 drifted from canonical 19-kernel suite"
    );
    assert_eq!(raw_report.kernels.len(), cases.len());

    let mut distilled_kernels = Vec::with_capacity(cases.len());
    let mut total_certified_outputs = 0usize;
    let mut total_trials_executed = 0usize;
    let mut total_certified_violations = 0usize;

    for ((case, bk), hw_k) in cases
        .iter()
        .zip(prov.kernel_bundles.iter())
        .zip(raw_report.kernels.iter())
    {
        assert_eq!(hw_k.case_id, case.case_id);
        assert_eq!(hw_k.entry, case.launch.entry);
        assert_eq!(hw_k.ptx_sha256, bk.ptx_sha256);
        assert_eq!(hw_k.spec_sha256, bk.spec_sha256);
        assert_eq!(hw_k.launch_sha256, bk.launch_sha256);
        assert_eq!(hw_k.trials_input_sha256, bk.trials_input_sha256);
        assert!(
            hw_k.registers > 0,
            "missing register count for `{}`",
            case.case_id
        );
        assert_eq!(
            hw_k.spill_bytes, 0,
            "non-zero spill bytes for `{}`",
            case.case_id
        );
        assert_eq!(
            hw_k.smem_bytes, case.launch.static_smem_bytes,
            "ptxas smem_bytes mismatch for `{}`",
            case.case_id
        );
        assert!(
            !hw_k.sass_opcodes.is_empty(),
            "empty sass_opcodes for `{}`",
            case.case_id
        );
        assert_eq!(hw_k.trials.len(), TRIALS_PER_KERNEL as usize);

        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("parse_ptx failed for `{}`: {e:?}", case.case_id));

        let mut writable_bufs: Vec<(String, SpecDType, Option<ErrorTolerance>, SimParityClass)> =
            Vec::new();
        let mut outputs_agg: BTreeMap<String, OutputAggregateStats> = BTreeMap::new();
        for p in &case.spec.params {
            if let ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } = p
                && matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && dtype.is_float_or_quant()
            {
                let tol = case.spec.effective_tolerance(name);
                if tol.is_some() {
                    total_certified_outputs += 1;
                }
                let parity = case.output_parity_class(name);
                writable_bufs.push((name.clone(), *dtype, tol, parity));
                outputs_agg.insert(
                    name.clone(),
                    OutputAggregateStats {
                        dtype: dtype_label(*dtype).to_string(),
                        certified_tolerance: tol.map(|t| CertifiedToleranceSummary {
                            abs_tol: t.abs_tol,
                            rel_tol: t.rel_tol,
                            scale: scale_label(t.scale).to_string(),
                        }),
                        parity_class: parity,
                        total_elements_checked: 0,
                        violation_count: 0,
                        max_abs_err: -1.0,
                        max_abs_err_trial: 0,
                        max_budget_utilization: -1.0,
                        max_budget_utilization_trial: 0,
                        max_sim_vs_silicon_abs: -1.0,
                        max_sim_vs_silicon_ulp: 0,
                        max_sim_vs_silicon_trial: 0,
                        sim_trials_checked: 0,
                    },
                );
            }
        }

        let mut null_slot_preserved_all_trials = true;
        let mut first_violation_error: Option<String> = None;

        for (t_idx, hw_trial) in hw_k.trials.iter().enumerate() {
            let trial_index = t_idx as u32;
            assert_eq!(hw_trial.trial_index, trial_index);
            let fixture = synthesize_trial(case, trial_index);
            assert_eq!(hw_trial.tag, fixture.tag);
            total_trials_executed += 1;

            // Check null-slot preservation across all 256 trials.
            for (ns_name, orig_slot0) in &fixture.initial_null_slot_bytes {
                let hw_bytes = decode_hex(hw_trial.outputs_hex.get(ns_name).unwrap_or_else(|| {
                    panic!(
                        "`{}` trial {trial_index} missing silicon output `{ns_name}`",
                        case.case_id
                    )
                }));
                if &hw_bytes[..orig_slot0.len()] != orig_slot0.as_slice() {
                    null_slot_preserved_all_trials = false;
                }
                assert_eq!(
                    &hw_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "SILICON NULL-SLOT MUTATION in `{}` trial {trial_index} `{ns_name}`",
                    case.case_id
                );
            }

            let expected = eval_op_spec_with_magnitude(&case.spec, &fixture.concrete)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` trial {trial_index} eval_op_spec_with_magnitude failed: {e}",
                        case.case_id
                    )
                });

            // Run CPU simulator on every trial (all 4,864 trials) so sim-vs-silicon parity and
            // argmax_sim_vs_silicon are exact across the entire 256-trial sweep.
            let sim_out = simulate_grid(&module, &case.launch.entry, &fixture.sim_cfg)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` trial {trial_index} simulate_grid failed: {e:?}",
                        case.case_id
                    )
                });

            for (bname, dtype, tol, parity) in &writable_bufs {
                let hw_hex = hw_trial.outputs_hex.get(bname).unwrap_or_else(|| {
                    panic!(
                        "`{}` trial {trial_index} missing silicon output `{bname}`",
                        case.case_id
                    )
                });
                let hw_bytes = decode_hex(hw_hex);
                let exp = &expected[bname];
                let eval_ctx = BufferEvalCtx {
                    case_id: case.case_id,
                    trial_index,
                    buf_name: bname,
                    dtype: *dtype,
                    tol: *tol,
                    parity_class: *parity,
                };
                let score = score_buffer_against_eval(&eval_ctx, "silicon", &hw_bytes, exp);
                let sim_bytes = &sim_out.buffers[bname];
                let delta = check_hw_vs_sim_parity(&eval_ctx, exp, sim_bytes, &hw_bytes);

                let agg = outputs_agg.get_mut(bname).expect("output aggregate exists");
                agg.total_elements_checked += score.elements_checked;
                agg.violation_count += score.violations;
                agg.sim_trials_checked += 1;
                if tol.is_some() {
                    total_certified_violations += score.violations;
                }
                if first_violation_error.is_none() && score.first_violation_msg.is_some() {
                    first_violation_error = score.first_violation_msg;
                }
                if score.max_abs_err > agg.max_abs_err {
                    agg.max_abs_err = score.max_abs_err;
                    agg.max_abs_err_trial = trial_index;
                }
                if score.max_budget_utilization > agg.max_budget_utilization {
                    agg.max_budget_utilization = score.max_budget_utilization;
                    agg.max_budget_utilization_trial = trial_index;
                }
                if delta.max_abs_diff > agg.max_sim_vs_silicon_abs {
                    agg.max_sim_vs_silicon_abs = delta.max_abs_diff;
                    agg.max_sim_vs_silicon_trial = trial_index;
                }
                if delta.max_ulp_diff > agg.max_sim_vs_silicon_ulp {
                    agg.max_sim_vs_silicon_ulp = delta.max_ulp_diff;
                }
            }
        }

        // Fail loudly if ANY silicon element violated its certified ErrorTolerance.
        assert_eq!(
            first_violation_error,
            None,
            "SILICON CERTIFIED ERROR-TOLERANCE VIOLATION in `{}`: {}",
            case.case_id,
            first_violation_error.as_deref().unwrap_or("")
        );

        for (bname, agg) in &mut outputs_agg {
            if agg.max_abs_err < 0.0 {
                agg.max_abs_err = 0.0;
            }
            if agg.max_budget_utilization < 0.0 {
                agg.max_budget_utilization = 0.0;
            }
            if agg.max_sim_vs_silicon_abs < 0.0 {
                agg.max_sim_vs_silicon_abs = 0.0;
            }
            if agg.certified_tolerance.is_some() {
                assert_eq!(
                    agg.violation_count, 0,
                    "certified violations in `{}` `{bname}`",
                    case.case_id
                );
                assert!(
                    agg.max_budget_utilization > 0.0 && agg.max_budget_utilization <= 1.0,
                    "`{}` `{bname}` expected 0 < max_budget_utilization <= 1.0, got {:.6e}",
                    case.case_id,
                    agg.max_budget_utilization
                );
            }
        }

        // Select up to 8 pinned witness trials:
        // First pin every output's empirical worst-case trials (so offline CI replay reproduces
        // exact 256-trial maxima), then fill remaining slots with adversarial corner trials 0..6.
        let mut selected: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for (bname, agg) in &outputs_agg {
            if agg.certified_tolerance.is_some() {
                selected
                    .entry(agg.max_abs_err_trial)
                    .or_default()
                    .push(format!("argmax_abs_err:{bname}"));
                selected
                    .entry(agg.max_budget_utilization_trial)
                    .or_default()
                    .push(format!("argmax_budget_utilization:{bname}"));
            }
            selected
                .entry(agg.max_sim_vs_silicon_trial)
                .or_default()
                .push(format!("argmax_sim_vs_silicon:{bname}"));
        }
        for adv_idx in 0..ADVERSARIAL_TRIAL_COUNT {
            if let Some(reasons) = selected.get_mut(&adv_idx) {
                reasons.insert(0, "adversarial_corner".to_string());
            } else if selected.len() < MAX_PINNED_WITNESS_TRIALS {
                selected.insert(adv_idx, vec!["adversarial_corner".to_string()]);
            }
        }
        assert!(
            selected.len() <= MAX_PINNED_WITNESS_TRIALS,
            "`{}` pinned {} witness trials (> {MAX_PINNED_WITNESS_TRIALS})",
            case.case_id,
            selected.len()
        );

        let pinned_witness_trials: Vec<PinnedWitnessTrial> = selected
            .into_iter()
            .map(|(trial_index, selection_reasons)| {
                let t = &hw_k.trials[trial_index as usize];
                PinnedWitnessTrial {
                    trial_index,
                    tag: t.tag.clone(),
                    selection_reasons,
                    outputs_hex: t.outputs_hex.clone(),
                }
            })
            .collect();

        distilled_kernels.push(DistilledKernelReport {
            case_id: hw_k.case_id.clone(),
            entry: hw_k.entry.clone(),
            ptx_sha256: hw_k.ptx_sha256.clone(),
            spec_sha256: hw_k.spec_sha256.clone(),
            launch_sha256: hw_k.launch_sha256.clone(),
            trials_input_sha256: hw_k.trials_input_sha256.clone(),
            registers: hw_k.registers,
            smem_bytes: hw_k.smem_bytes,
            spill_bytes: hw_k.spill_bytes,
            sass_opcodes: hw_k.sass_opcodes.clone(),
            sim_parity_class: case.sim_parity_class,
            trials_evaluated: hw_k.trials.len(),
            null_slot_preserved_all_trials,
            outputs: outputs_agg,
            pinned_witness_trials,
        });
    }

    assert_eq!(total_certified_violations, 0);
    assert_eq!(total_certified_outputs, EXPECTED_CERTIFIED_OUTPUT_COUNT);
    assert_eq!(
        total_trials_executed,
        EXPECTED_KERNEL_COUNT * (TRIALS_PER_KERNEL as usize)
    );

    let report = DistilledCalibrationReport {
        schema_version: SCHEMA_VERSION,
        gpu_name: raw_report.gpu_name,
        compute_capability: raw_report.compute_capability,
        driver_version: raw_report.driver_version,
        ptxas_version: raw_report.ptxas_version,
        suite_sha256: raw_report.suite_sha256,
        trials_per_kernel: TRIALS_PER_KERNEL,
        total_kernels: distilled_kernels.len(),
        total_certified_outputs,
        total_trials_executed,
        total_certified_violations,
        kernels: distilled_kernels,
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).expect("create calibration artifact dir");
    }
    let mut json_bytes =
        serde_json::to_vec_pretty(&report).expect("serialize distilled calibration JSON");
    json_bytes.push(b'\n');
    std::fs::write(&out_path, &json_bytes).expect("write distilled calibration JSON");
    eprintln!(
        "distilled sm_120 error-bounds calibration artifact -> {} ({} bytes, {} kernels, {} certified outputs, {} trials, 0 violations)",
        out_path.display(),
        json_bytes.len(),
        report.total_kernels,
        report.total_certified_outputs,
        report.total_trials_executed
    );
}

// ============================================================================
// Entrypoint 4: Offline CI Gate (5-Check Cryptographic + Dual-SMT + Replay)
// ============================================================================

#[test]
fn sm120_certified_error_bounds_dual_smt_silicon_and_sim_parity() {
    let report_path = calibration_artifact_path();
    let report: DistilledCalibrationReport =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap_or_else(|e| {
            panic!(
                "missing silicon calibration artifact `{}`: {e}",
                report_path.display()
            )
        }))
        .expect("parse sm120_error_bounds_calibration.json");

    // Check 1: Hardware provenance & cryptographic SHA-256 freshness.
    assert_eq!(report.schema_version, SCHEMA_VERSION);
    assert_eq!(report.compute_capability, "12.0");
    assert!(!report.gpu_name.is_empty());
    assert!(report.driver_version >= 12080);
    assert!(!report.ptxas_version.is_empty());
    assert_eq!(report.trials_per_kernel, TRIALS_PER_KERNEL);
    assert_eq!(report.total_kernels, EXPECTED_KERNEL_COUNT);
    assert_eq!(
        report.total_certified_outputs,
        EXPECTED_CERTIFIED_OUTPUT_COUNT
    );
    assert_eq!(
        report.total_trials_executed,
        EXPECTED_KERNEL_COUNT * (TRIALS_PER_KERNEL as usize)
    );
    assert_eq!(report.total_certified_violations, 0);

    let cases = build_canonical_suite();
    let prov = build_canonical_bundle(&cases);
    assert_eq!(
        report.suite_sha256, prov.suite_sha256,
        "stale sm120_error_bounds_calibration.json: suite_sha256 drifted from current suite"
    );
    assert_eq!(report.kernels.len(), cases.len());

    let mut certified_outputs_verified = 0usize;

    for ((case, bk), rec) in cases
        .iter()
        .zip(prov.kernel_bundles.iter())
        .zip(report.kernels.iter())
    {
        // Check 1 (per-kernel): exact SHA-256 freshness + ptxas 0-spill / SASS provenance.
        assert_eq!(rec.case_id, case.case_id);
        assert_eq!(rec.entry, case.launch.entry);
        assert_eq!(
            rec.ptx_sha256, bk.ptx_sha256,
            "stale calibration report: PTX changed for `{}`",
            case.case_id
        );
        assert_eq!(
            rec.spec_sha256, bk.spec_sha256,
            "stale calibration report: OpSpec changed for `{}`",
            case.case_id
        );
        assert_eq!(
            rec.launch_sha256, bk.launch_sha256,
            "stale calibration report: LaunchBinding changed for `{}`",
            case.case_id
        );
        assert_eq!(
            rec.trials_input_sha256, bk.trials_input_sha256,
            "stale calibration report: 256-trial inputs changed for `{}`",
            case.case_id
        );
        assert!(
            rec.registers > 0,
            "missing register count for `{}`",
            case.case_id
        );
        assert_eq!(
            rec.spill_bytes, 0,
            "non-zero spill bytes for `{}`",
            case.case_id
        );
        assert_eq!(
            rec.smem_bytes, case.launch.static_smem_bytes,
            "ptxas smem_bytes mismatch for `{}`",
            case.case_id
        );
        assert!(
            !rec.sass_opcodes.is_empty(),
            "missing sass_opcodes for `{}`",
            case.case_id
        );
        assert_eq!(rec.sim_parity_class, case.sim_parity_class);
        assert_eq!(rec.trials_evaluated, TRIALS_PER_KERNEL as usize);
        assert!(
            rec.null_slot_preserved_all_trials,
            "null-slot preservation failed in 256-trial sweep for `{}`",
            case.case_id
        );

        // Check 2: Dual-SMT (Z3 ∧ CVC5) certification across all 5 domains.
        assert_dual_smt_all_domains_pass(case);

        // Check 3: 256-trial aggregate 0 violations & 0 < max_budget_utilization <= 1.0.
        let mut writable_bufs: Vec<(String, SpecDType, Option<ErrorTolerance>, SimParityClass)> =
            Vec::new();
        for p in &case.spec.params {
            if let ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } = p
                && matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && dtype.is_float_or_quant()
            {
                let tol = case.spec.effective_tolerance(name);
                let parity = case.output_parity_class(name);
                let agg = rec.outputs.get(name).unwrap_or_else(|| {
                    panic!(
                        "missing output aggregate `{name}` in calibration report for `{}`",
                        case.case_id
                    )
                });
                assert_eq!(agg.dtype, dtype_label(*dtype));
                assert_eq!(agg.parity_class, parity);
                assert!(agg.total_elements_checked > 0);
                assert_eq!(agg.violation_count, 0);
                assert_eq!(agg.sim_trials_checked, TRIALS_PER_KERNEL as usize);
                if parity == SimParityClass::BitExactZeroUlp {
                    assert_eq!(
                        agg.max_sim_vs_silicon_ulp, 0,
                        "non-zero ULP drift on BitExactZeroUlp `{}` `{name}`",
                        case.case_id
                    );
                    assert_eq!(
                        agg.max_sim_vs_silicon_abs, 0.0,
                        "non-zero abs drift on BitExactZeroUlp `{}` `{name}`",
                        case.case_id
                    );
                }
                if let Some(t) = tol {
                    certified_outputs_verified += 1;
                    let c = agg
                        .certified_tolerance
                        .as_ref()
                        .expect("certified_tolerance present");
                    assert_eq!(c.abs_tol, t.abs_tol);
                    assert_eq!(c.rel_tol, t.rel_tol);
                    assert_eq!(c.scale, scale_label(t.scale));
                    assert!(
                        agg.max_budget_utilization > 0.0 && agg.max_budget_utilization <= 1.0,
                        "`{}` `{name}` expected 0 < max_budget_utilization <= 1.0, got {:.6e}",
                        case.case_id,
                        agg.max_budget_utilization
                    );
                }
                writable_bufs.push((name.clone(), *dtype, tol, parity));
            }
        }
        assert_eq!(rec.outputs.len(), writable_bufs.len());

        // Check 4 & 5: Full offline CPU replay of every pinned witness trial against
        // `eval_op_spec_with_magnitude` AND `simulate_grid`, plus null-slot 0 byte preservation.
        assert!(
            !rec.pinned_witness_trials.is_empty()
                && rec.pinned_witness_trials.len() <= MAX_PINNED_WITNESS_TRIALS,
            "`{}` unexpected pinned witness count {}",
            case.case_id,
            rec.pinned_witness_trials.len()
        );

        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("parse_ptx failed for `{}`: {e:?}", case.case_id));
        let mut seen_witness_indices = BTreeSet::new();
        let mut replayed_max_abs: BTreeMap<String, f64> = BTreeMap::new();
        let mut replayed_max_util: BTreeMap<String, f64> = BTreeMap::new();
        let mut replayed_max_sim_diff: BTreeMap<String, f64> = BTreeMap::new();

        for witness in &rec.pinned_witness_trials {
            assert!(
                witness.trial_index < TRIALS_PER_KERNEL,
                "`{}` out-of-range witness trial {}",
                case.case_id,
                witness.trial_index
            );
            assert!(
                seen_witness_indices.insert(witness.trial_index),
                "`{}` duplicate witness trial {}",
                case.case_id,
                witness.trial_index
            );

            let fixture = synthesize_trial(case, witness.trial_index);
            assert_eq!(witness.tag, fixture.tag);

            // Check 5: Null-slot 0 byte-for-byte preservation on silicon AND simulator.
            let sim_out = simulate_grid(&module, &case.launch.entry, &fixture.sim_cfg)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` witness trial {} simulate_grid failed: {e:?}",
                        case.case_id, witness.trial_index
                    )
                });
            for (ns_name, orig_slot0) in &fixture.initial_null_slot_bytes {
                let hw_bytes = decode_hex(witness.outputs_hex.get(ns_name).unwrap_or_else(|| {
                    panic!(
                        "`{}` witness trial {} missing `{ns_name}`",
                        case.case_id, witness.trial_index
                    )
                }));
                assert_eq!(
                    &hw_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "silicon mutated null slot 0 of `{ns_name}` in `{}` trial {}",
                    case.case_id,
                    witness.trial_index
                );
                assert_eq!(
                    &sim_out.buffers[ns_name][..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "simulator mutated null slot 0 of `{ns_name}` in `{}` trial {}",
                    case.case_id,
                    witness.trial_index
                );
            }

            let expected = eval_op_spec_with_magnitude(&case.spec, &fixture.concrete)
                .unwrap_or_else(|e| {
                    panic!(
                        "`{}` witness trial {} eval_op_spec_with_magnitude failed: {e}",
                        case.case_id, witness.trial_index
                    )
                });

            assert_eq!(witness.outputs_hex.len(), writable_bufs.len());
            for (bname, dtype, tol, parity) in &writable_bufs {
                let hw_bytes = decode_hex(witness.outputs_hex.get(bname).unwrap_or_else(|| {
                    panic!(
                        "`{}` witness trial {} missing `{bname}`",
                        case.case_id, witness.trial_index
                    )
                }));
                let sim_bytes = &sim_out.buffers[bname];
                let exp = &expected[bname];

                let eval_ctx = BufferEvalCtx {
                    case_id: case.case_id,
                    trial_index: witness.trial_index,
                    buf_name: bname,
                    dtype: *dtype,
                    tol: *tol,
                    parity_class: *parity,
                };

                let hw_score =
                    score_buffer_against_eval(&eval_ctx, "silicon-witness", &hw_bytes, exp);
                assert_eq!(
                    hw_score.violations,
                    0,
                    "witness silicon tolerance violation: {}",
                    hw_score.first_violation_msg.unwrap_or_default()
                );

                let sim_score = score_buffer_against_eval(&eval_ctx, "sim-witness", sim_bytes, exp);
                assert_eq!(
                    sim_score.violations,
                    0,
                    "witness sim tolerance violation: {}",
                    sim_score.first_violation_msg.unwrap_or_default()
                );

                let delta = check_hw_vs_sim_parity(&eval_ctx, exp, sim_bytes, &hw_bytes);

                let e_abs = replayed_max_abs.entry(bname.clone()).or_insert(0.0);
                if hw_score.max_abs_err > *e_abs {
                    *e_abs = hw_score.max_abs_err;
                }
                let e_util = replayed_max_util.entry(bname.clone()).or_insert(0.0);
                if hw_score.max_budget_utilization > *e_util {
                    *e_util = hw_score.max_budget_utilization;
                }
                let e_sim = replayed_max_sim_diff.entry(bname.clone()).or_insert(0.0);
                if delta.max_abs_diff > *e_sim {
                    *e_sim = delta.max_abs_diff;
                }
            }
        }

        // Verify pinned witness trials faithfully reproduce the 256-trial worst-case maxima.
        for (bname, _, tol, _) in &writable_bufs {
            let agg = &rec.outputs[bname];
            if tol.is_some() {
                assert!(
                    seen_witness_indices.contains(&agg.max_abs_err_trial),
                    "`{}` `{bname}` missing argmax_abs_err trial {} from pinned witnesses",
                    case.case_id,
                    agg.max_abs_err_trial
                );
                assert!(
                    seen_witness_indices.contains(&agg.max_budget_utilization_trial),
                    "`{}` `{bname}` missing argmax_budget_utilization trial {} from pinned witnesses",
                    case.case_id,
                    agg.max_budget_utilization_trial
                );
                assert!(
                    (replayed_max_abs[bname] - agg.max_abs_err).abs()
                        <= 1e-12 * (1.0 + agg.max_abs_err),
                    "`{}` `{bname}` replayed max_abs_err {:.10e} != recorded {:.10e}",
                    case.case_id,
                    replayed_max_abs[bname],
                    agg.max_abs_err
                );
                assert!(
                    (replayed_max_util[bname] - agg.max_budget_utilization).abs() <= 1e-12,
                    "`{}` `{bname}` replayed max_budget_utilization {:.10e} != recorded {:.10e}",
                    case.case_id,
                    replayed_max_util[bname],
                    agg.max_budget_utilization
                );
            }
            assert!(
                seen_witness_indices.contains(&agg.max_sim_vs_silicon_trial),
                "`{}` `{bname}` missing argmax_sim_vs_silicon trial {} from pinned witnesses",
                case.case_id,
                agg.max_sim_vs_silicon_trial
            );
            assert!(
                (replayed_max_sim_diff[bname] - agg.max_sim_vs_silicon_abs).abs()
                    <= 1e-12 * (1.0 + agg.max_sim_vs_silicon_abs),
                "`{}` `{bname}` replayed max_sim_vs_silicon_abs {:.10e} != recorded {:.10e}",
                case.case_id,
                replayed_max_sim_diff[bname],
                agg.max_sim_vs_silicon_abs
            );
        }
    }

    assert_eq!(certified_outputs_verified, EXPECTED_CERTIFIED_OUTPUT_COUNT);
}
