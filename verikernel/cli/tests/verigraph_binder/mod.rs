//! End-to-end certified `VeriGraph` cut-to-`CheckedKernel` binder suite:
//! - Single untouched native `verimath::#[function]` branched diamond lowered into
//!   all 3 realizations (separate ops, fully fused, re-cut after `s` passing `{h, s}`)
//!   via `extract_cut_spec`, authored in `verikernel::build` Typed PTX, certified
//!   through `verikernel_check::verify` + `verify_certified_graph` -> `CheckedGraph`,
//!   and packaged into zero-spill `ptxas` ELF `.cubin` + `OpCandidateJson` artifacts.
//! - Complete negative-control battery: swapped `r0`/`r1` wiring across 2 certified
//!   kernels (both original and permuted call orders), swapped `CheckedKernel` for
//!   wrong cut, tampered/looser cut `OpSpec`, kernel count mismatch, and wrong `InOut`
//!   persistent state slot / dropped `null_slot_protected`.
//! - Real `verikernel verify-graph` and `verikernel package-graph` CLI subprocess tests.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use verikernel::{
    Def, Kernel, Launch, Reg32, Reg64, Result as DslResult, SpecialReg, TargetArch, build,
};
use verikernel_check::{CheckedKernel, GraphBindError, Verdict, verify, verify_certified_graph};
use verikernel_cli::{
    CallBindingJson, CallSubmissionJson, ExtentJson, GraphManifestJson, ModuleKindJson,
    OpCandidateJson, PackageSpec, SlotDeclJson, SlotKindJson, StorageJson, ValueRangeJson,
    package_checked_graph, sha256_hex,
};
use verikernel_format::freeze_spec;
use verimath::{
    Contract, CoreDy, CoreValueRange, Port, Real, Storage, Tensor, TolerancePolicy, ToleranceScale,
    Value, function,
};
use verimath_check::verigraph::{DependencyDiff, GraphViolation, extract_cut_spec};
use verimath_model::graph::{
    CallBinding, CallCut, CutInputSpec, CutOutputOverride, CutRegion, GraphSpec, SlotDecl,
    SlotKind, StateTransition,
};
use verimath_model::opspec::{Expr, Extent, Mode, OpSpec, ValueId};

const N: u64 = 4;

static BINDER_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_dir(label: &str) -> PathBuf {
    let seq = BINDER_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "verikernel-binder-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn dy(m: i128, e: i64) -> CoreDy {
    CoreDy { m, e }
}

fn input_range() -> CoreValueRange {
    CoreValueRange {
        lo: dy(-4, 0),
        hi: dy(4, 0),
    }
}

fn bounded_f32_n() -> Tensor<Real, 1> {
    Tensor::f32([N]).range(input_range())
}

fn unbounded_f32_n() -> Tensor<Real, 1> {
    Tensor::f32([N])
}

fn tol_exp(exp: i64) -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: dy(1, exp),
        rel_tol: dy(0, 0),
        scale: ToleranceScale::Exact,
    }
}

fn contract_tol(exp: i64) -> Contract {
    Contract::algebraic(tol_exp(exp))
}

fn cshape(len: u64) -> Vec<Extent> {
    vec![Extent::Const { val: len }]
}

// ============================================================================
// Single Untouched Reference `verimath::#[function]`s
// ============================================================================

/// Single untouched branched diamond used across all 3 realizations:
/// `h = 0.5 * x`, `s = 1.5 * h`, `y = s * w`, `z = 2.0 * h + 0.25`.
#[function(outputs(y, z))]
fn branched_scale_diamond(
    x: Value<Real, 1>,
    w: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>) {
    let h = x * CoreDy { m: 1, e: -1 };
    let s = h * CoreDy { m: 3, e: -1 };
    let y = s * w;
    let z = h * CoreDy { m: 1, e: 1 } + CoreDy { m: 1, e: -2 };
    (y, z)
}

/// Dual-branch reference for reordering and swapped-input (`r0`/`r1`) negative controls:
/// `y0 = (x * r0) * 0.5 + 0.25`, `y1 = (x * r1) * 0.5 + 0.25`.
#[function(outputs(y0, y1))]
fn dual_branch(
    x: Value<Real, 1>,
    r0: Value<Real, 1>,
    r1: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>) {
    let y0 = (x * r0) * CoreDy { m: 1, e: -1 } + CoreDy { m: 1, e: -2 };
    let y1 = (x * r1) * CoreDy { m: 1, e: -1 } + CoreDy { m: 1, e: -2 };
    (y0, y1)
}

/// Persistent two-state `InOut` reference (`state_a` null-slot-protected, `state_b` unprotected).
#[function(outputs(y, next_a = state_a, next_b = state_b))]
fn two_state_ref(
    x: Value<Real, 1>,
    state_a: Value<Real, 1>,
    state_b: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>, Value<Real, 1>) {
    let next_a = x * state_a;
    let next_b = state_b * CoreDy { m: 1, e: 1 };
    (next_a, next_a, next_b)
}

// ABI templates used solely to emit canonical `(P, L)` frames for extracted cuts.
// The authoritative `S` frame verified by `verikernel_check::verify` comes directly
// from `verikernel_format::freeze_spec(&extracted.spec)`.

#[function(outputs(o0))]
fn abi_1in_1out(i0: Value<Real, 1>) -> Value<Real, 1> {
    i0
}

#[function(outputs(o0, o1))]
fn abi_1in_2out(i0: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    (i0, i0)
}

#[function(outputs(o0))]
fn abi_2in_1out(i0: Value<Real, 1>, i1: Value<Real, 1>) -> Value<Real, 1> {
    i1 * i0
}

#[function(outputs(o0, o1))]
fn abi_3in_2out(
    i0: Value<Real, 1>,
    i1: Value<Real, 1>,
    i2: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>) {
    (i0 * i2, i1)
}

// ============================================================================
// Typed PTX Helpers & Cut Extraction Utilities
// ============================================================================

fn elem_addr<'k, A>(
    k: &mut Kernel<'k>,
    port: Port<'k, A, Real, 1>,
    byte_off: Def<'k, Reg64>,
) -> DslResult<Def<'k, Reg64>> {
    let base = k.rd()?;
    let base = k.ld_param_u64(base, port)?;
    let addr = k.rd()?;
    k.add_u64(addr, base, byte_off)
}

fn tid_byte_offset<'k>(k: &mut Kernel<'k>) -> DslResult<Def<'k, Reg64>> {
    let r: verikernel::Reg<'k, Reg32> = k.r()?;
    let tid = k.read_special(r, SpecialReg::TidX)?;
    let off = k.rd()?;
    k.mul_wide_u32(off, tid, 4)
}

fn grid_launch(entry: &str, target: TargetArch) -> Launch<'_> {
    Launch {
        entry,
        target,
        grid: [1, 1, 1],
        block: [N as u32, 1, 1],
    }
}

fn expr_deps(op: Expr) -> Vec<u32> {
    match op {
        Expr::Read { index, .. }
        | Expr::Unary { arg: index, .. }
        | Expr::Cast { arg: index, .. }
        | Expr::Quantize { arg: index, .. }
        | Expr::Decode { bits: index, .. } => vec![index.node],
        Expr::At { value, index, .. }
        | Expr::Binary {
            lhs: value,
            rhs: index,
            ..
        }
        | Expr::Let { value, body: index } => vec![value.node, index.node],
        Expr::If {
            cond,
            then_expr,
            else_expr,
        }
        | Expr::Reduce {
            lo: cond,
            hi: then_expr,
            body: else_expr,
            ..
        } => vec![cond.node, then_expr.node, else_expr.node],
        Expr::Fold { init, lo, hi, step } => vec![init.node, lo.node, hi.node, step.node],
        _ => vec![],
    }
}

/// Collect all DAG node IDs in `spec` reachable backwards from `roots`, stopping at `stop_set`.
fn collect_cut_nodes(spec: &OpSpec, roots: &[ValueId], stop_set: &[ValueId]) -> Vec<u32> {
    let stops: BTreeSet<u32> = stop_set.iter().map(|v| v.node).collect();
    let mut visited: BTreeSet<u32> = BTreeSet::new();
    let mut stack: Vec<u32> = roots.iter().map(|v| v.node).collect();
    while let Some(node) = stack.pop() {
        if stops.contains(&node) || !visited.insert(node) {
            continue;
        }
        for dep in expr_deps(spec.math.nodes[node as usize]) {
            if !stops.contains(&dep) && !visited.contains(&dep) {
                stack.push(dep);
            }
        }
    }
    visited.into_iter().collect()
}

/// Inspect the untouched `branched_scale_diamond` DAG to identify `(h, s, y, z)` node IDs.
fn locate_diamond_nodes(spec: &OpSpec) -> (ValueId, ValueId, ValueId, ValueId) {
    let y_id = spec.math.outputs[0].body;
    let z_id = spec.math.outputs[1].body;
    let Expr::Binary { lhs: s_id, .. } = spec.math.nodes[y_id.node as usize] else {
        panic!("expected `y = s * w` binary node");
    };
    let Expr::Binary { lhs: h_id, .. } = spec.math.nodes[s_id.node as usize] else {
        panic!("expected `s = h * 1.5` binary node");
    };
    (h_id, s_id, y_id, z_id)
}

/// Build canonical `(P, L)` frames for each cut kind using `verikernel::build`.
fn build_scale_1in_1out_pl(entry: &str, target: TargetArch, scale_bits: u32) -> (Vec<u8>, Vec<u8>) {
    let op = abi_1in_1out::freeze(
        abi_1in_1out::Tensors {
            i0: unbounded_f32_n(),
            o0: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let src = elem_addr(k, op.ports().i0, off)?;
        let dst = elem_addr(k, op.ports().o0, off)?;
        let reg = k.f32()?;
        let x = k.ld_global_f32(reg, src)?;
        let y = k.mul_rn_f32(reg, x, scale_bits)?;
        k.st_global_f32(dst, y)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn fma_imm_f32<'k>(
    k: &mut Kernel<'k>,
    dst: verikernel::Reg<'k, verikernel::RegF32>,
    x: Def<'k, verikernel::RegF32>,
    scale_bits: u32,
    bias_bits: u32,
) -> DslResult<Def<'k, verikernel::RegF32>> {
    let rs = k.f32()?;
    let rb = k.f32()?;
    let s = k.mov_f32(rs, scale_bits)?;
    let b = k.mov_f32(rb, bias_bits)?;
    k.fma_rn_f32(dst, x, s, b)
}

fn build_affine_1in_1out_pl(
    entry: &str,
    target: TargetArch,
    scale_bits: u32,
    bias_bits: u32,
) -> (Vec<u8>, Vec<u8>) {
    let op = abi_1in_1out::freeze(
        abi_1in_1out::Tensors {
            i0: unbounded_f32_n(),
            o0: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let src = elem_addr(k, op.ports().i0, off)?;
        let dst = elem_addr(k, op.ports().o0, off)?;
        let reg = k.f32()?;
        let x = k.ld_global_f32(reg, src)?;
        let y = fma_imm_f32(k, reg, x, scale_bits, bias_bits)?;
        k.st_global_f32(dst, y)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn build_mul_2in_1out_pl(entry: &str, target: TargetArch) -> (Vec<u8>, Vec<u8>) {
    let op = abi_2in_1out::freeze(
        abi_2in_1out::Tensors {
            i0: unbounded_f32_n(),
            i1: unbounded_f32_n(),
            o0: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let a_ptr = elem_addr(k, op.ports().i0, off)?;
        let b_ptr = elem_addr(k, op.ports().i1, off)?;
        let dst = elem_addr(k, op.ports().o0, off)?;
        let (ra, rb) = (k.f32()?, k.f32()?);
        let a = k.ld_global_f32(ra, a_ptr)?;
        let b = k.ld_global_f32(rb, b_ptr)?;
        let y = k.mul_rn_f32(ra, b, a)?;
        k.st_global_f32(dst, y)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn build_stage1_h_s_pl(entry: &str, target: TargetArch) -> (Vec<u8>, Vec<u8>) {
    let op = abi_1in_2out::freeze(
        abi_1in_2out::Tensors {
            i0: unbounded_f32_n(),
            o0: unbounded_f32_n(),
            o1: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let x_ptr = elem_addr(k, op.ports().i0, off)?;
        let h_ptr = elem_addr(k, op.ports().o0, off)?;
        let s_ptr = elem_addr(k, op.ports().o1, off)?;
        let (rh, rs) = (k.f32()?, k.f32()?);
        let x = k.ld_global_f32(rh, x_ptr)?;
        let h = k.mul_rn_f32(rh, x, 0.5f32.to_bits())?;
        k.st_global_f32(h_ptr, h)?;
        let s = k.mul_rn_f32(rs, h, 1.5f32.to_bits())?;
        k.st_global_f32(s_ptr, s)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn build_stage2_y_z_pl(entry: &str, target: TargetArch) -> (Vec<u8>, Vec<u8>) {
    // Buffer order emitted by `extract_cut_spec` for Stage 2:
    // 0: w (external_in_bufs = [1]), 1: h (cut_input 0), 2: s (cut_input 1), 3: y, 4: z.
    let op = abi_3in_2out::freeze(
        abi_3in_2out::Tensors {
            i0: unbounded_f32_n(),
            i1: unbounded_f32_n(),
            i2: unbounded_f32_n(),
            o0: unbounded_f32_n(),
            o1: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let w_ptr = elem_addr(k, op.ports().i0, off)?;
        let h_ptr = elem_addr(k, op.ports().i1, off)?;
        let s_ptr = elem_addr(k, op.ports().i2, off)?;
        let y_ptr = elem_addr(k, op.ports().o0, off)?;
        let z_ptr = elem_addr(k, op.ports().o1, off)?;
        let (rw, rh, rs) = (k.f32()?, k.f32()?, k.f32()?);
        let w = k.ld_global_f32(rw, w_ptr)?;
        let h = k.ld_global_f32(rh, h_ptr)?;
        let s = k.ld_global_f32(rs, s_ptr)?;
        let y = k.mul_rn_f32(rs, s, w)?;
        k.st_global_f32(y_ptr, y)?;
        let z = fma_imm_f32(k, rh, h, 2.0f32.to_bits(), 0.25f32.to_bits())?;
        k.st_global_f32(z_ptr, z)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn build_fused_diamond_submission(target: TargetArch, tol: i64) -> verikernel::Submission {
    let op = branched_scale_diamond::freeze(
        branched_scale_diamond::Tensors {
            x: bounded_f32_n(),
            w: bounded_f32_n(),
            y: unbounded_f32_n(),
            z: unbounded_f32_n(),
        },
        contract_tol(tol),
    )
    .unwrap();
    build(&op, grid_launch("fused_diamond_f32", target), |k, op| {
        let off = tid_byte_offset(k)?;
        let x_ptr = elem_addr(k, op.ports().x, off)?;
        let w_ptr = elem_addr(k, op.ports().w, off)?;
        let y_ptr = elem_addr(k, op.ports().y, off)?;
        let z_ptr = elem_addr(k, op.ports().z, off)?;
        let (rh, rs, rw) = (k.f32()?, k.f32()?, k.f32()?);
        let x = k.ld_global_f32(rh, x_ptr)?;
        let w = k.ld_global_f32(rw, w_ptr)?;
        let h = k.mul_rn_f32(rh, x, 0.5f32.to_bits())?;
        let s = k.mul_rn_f32(rs, h, 1.5f32.to_bits())?;
        let y = k.mul_rn_f32(rs, s, w)?;
        k.st_global_f32(y_ptr, y)?;
        let z = fma_imm_f32(k, rh, h, 2.0f32.to_bits(), 0.25f32.to_bits())?;
        k.st_global_f32(z_ptr, z)
    })
    .unwrap()
}

fn build_dual_branch_cut_pl(entry: &str, target: TargetArch) -> (Vec<u8>, Vec<u8>) {
    let op = abi_2in_1out::freeze(
        abi_2in_1out::Tensors {
            i0: unbounded_f32_n(),
            i1: unbounded_f32_n(),
            o0: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let sub = build(&op, grid_launch(entry, target), |k, op| {
        let off = tid_byte_offset(k)?;
        let a_ptr = elem_addr(k, op.ports().i0, off)?;
        let b_ptr = elem_addr(k, op.ports().i1, off)?;
        let dst = elem_addr(k, op.ports().o0, off)?;
        let (ra, rb) = (k.f32()?, k.f32()?);
        let a = k.ld_global_f32(ra, a_ptr)?;
        let b = k.ld_global_f32(rb, b_ptr)?;
        let prod = k.mul_rn_f32(ra, b, a)?;
        let out = fma_imm_f32(k, ra, prod, 0.5f32.to_bits(), 0.25f32.to_bits())?;
        k.st_global_f32(dst, out)
    })
    .unwrap();
    let (_, p, l) = sub.frames();
    (p.to_vec(), l.to_vec())
}

fn certify_kernel<'a>(label: &str, s: &'a [u8], p: &'a [u8], l: &'a [u8]) -> CheckedKernel<'a> {
    match verify(s, p, l, None).verdict {
        Verdict::Pass(k) => k,
        Verdict::Fail(v) => panic!("{label}: unexpected Fail({v:?})"),
        Verdict::Invalid(e) => panic!("{label}: unexpected Invalid({e:?})"),
        Verdict::Inconclusive(p) => panic!("{label}: unexpected Inconclusive({p:?})"),
    }
}

fn diamond_base_slots() -> Vec<SlotDecl> {
    vec![
        SlotDecl {
            kind: SlotKind::ExternalIn { ref_buf: 0 },
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: Some(input_range()),
        },
        SlotDecl {
            kind: SlotKind::ExternalIn { ref_buf: 1 },
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: Some(input_range()),
        },
        SlotDecl {
            kind: SlotKind::ExternalOut { ref_buf: 2 },
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        },
        SlotDecl {
            kind: SlotKind::ExternalOut { ref_buf: 3 },
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        },
    ]
}

fn verify_packaged_cubin(art: &verikernel_cli::PackagedArtifact, expected_sm: &str) {
    assert_eq!(art.target_sm, expected_sm);
    assert_eq!(art.sha256.len(), 64);
    assert!(art.cubin_bytes > 64);
    let cubin = fs::read(&art.cubin_path).unwrap();
    assert_eq!(&cubin[..4], b"\x7fELF");
    assert_eq!(sha256_hex(&cubin), art.sha256);
    let raw = fs::read_to_string(&art.candidate_path).unwrap();
    let decoded: OpCandidateJson = serde_json::from_str(&raw).unwrap();
    assert_eq!(decoded, art.candidate);
    assert_eq!(decoded.modules[0].kind, ModuleKindJson::Cubin);
    assert_eq!(decoded.modules[0].sha256, art.sha256);
}

// ============================================================================
// Test 1: Single Untouched `#[function]` -> All 3 Realizations -> CheckedGraph -> `.cubin`
// ============================================================================

#[test]
fn three_realizations_certified_graph_and_zero_spill_cubins() {
    let ref_op = branched_scale_diamond::freeze(
        branched_scale_diamond::Tensors {
            x: bounded_f32_n(),
            w: bounded_f32_n(),
            y: unbounded_f32_n(),
            z: unbounded_f32_n(),
        },
        contract_tol(-10),
    )
    .unwrap();
    let ref_spec = ref_op.data();
    let ref_bytes = freeze_spec(ref_spec).unwrap();
    let (h_id, s_id, y_id, z_id) = locate_diamond_nodes(ref_spec);
    let k_tol = tol_exp(-18);

    // Extract cut specs ONCE from the single untouched reference `#[function]`:
    // Realization 1 (4 separate ops): K1(x->h), K2(h->s), K3((w,s)->y), K4(h->z)
    let ext_k1 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[h_id], &[]),
            cut_inputs: vec![],
            intermediate_outputs: vec![CutOutputOverride {
                value: h_id,
                dtype: Storage::F32,
                shape: cshape(N),
                tolerance: None,
            }],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let ext_k2 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[s_id], &[h_id]),
            cut_inputs: vec![CutInputSpec {
                value: h_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![CutOutputOverride {
                value: s_id,
                dtype: Storage::F32,
                shape: cshape(N),
                tolerance: None,
            }],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let ext_k3 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y_id], &[s_id]),
            cut_inputs: vec![CutInputSpec {
                value: s_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let ext_k4 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[z_id], &[h_id]),
            cut_inputs: vec![CutInputSpec {
                value: h_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();

    // Realization 3 (re-cut after `s` passing BOTH `h` and `s`): Stage 1 `x -> (h, s)`, Stage 2 `(w, h, s) -> (y, z)`.
    let ext_s1 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[h_id, s_id], &[]),
            cut_inputs: vec![],
            intermediate_outputs: vec![
                CutOutputOverride {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
                CutOutputOverride {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
            ],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    assert_eq!(ext_s1.live_outs, vec![h_id, s_id]);
    let ext_s2 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y_id, z_id], &[h_id, s_id]),
            cut_inputs: vec![
                CutInputSpec {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    value_range: Some(input_range()),
                },
                CutInputSpec {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    value_range: Some(input_range()),
                },
            ],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    assert_eq!(ext_s2.external_in_bufs, vec![1]);
    assert_eq!(ext_s2.live_ins, vec![h_id, s_id]);
    assert_eq!(ext_s2.live_outs, vec![y_id, z_id]);

    let s_k1 = freeze_spec(&ext_k1.spec).unwrap();
    let s_k2 = freeze_spec(&ext_k2.spec).unwrap();
    let s_k3 = freeze_spec(&ext_k3.spec).unwrap();
    let s_k4 = freeze_spec(&ext_k4.spec).unwrap();
    let s_s1 = freeze_spec(&ext_s1.spec).unwrap();
    let s_s2 = freeze_spec(&ext_s2.spec).unwrap();

    for (target, expected_sm) in [
        (TargetArch::Sm90a, "sm_90a"),
        (TargetArch::Sm120a, "sm_120a"),
    ] {
        // ---- Realization 1: 4 separate ops ----
        let (p1, l1) = build_scale_1in_1out_pl("k1_half_f32", target, 0.5f32.to_bits());
        let (p2, l2) = build_scale_1in_1out_pl("k2_scale_f32", target, 1.5f32.to_bits());
        let (p3, l3) = build_mul_2in_1out_pl("k3_mul_f32", target);
        let (p4, l4) =
            build_affine_1in_1out_pl("k4_affine_f32", target, 2.0f32.to_bits(), 0.25f32.to_bits());
        let ck1 = certify_kernel("r1_k1", &s_k1, &p1, &l1);
        let ck2 = certify_kernel("r1_k2", &s_k2, &p2, &l2);
        let ck3 = certify_kernel("r1_k3", &s_k3, &p3, &l3);
        let ck4 = certify_kernel("r1_k4", &s_k4, &p4, &l4);

        let mut slots_r1 = diamond_base_slots();
        slots_r1.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        });
        slots_r1.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        });
        let g_r1 = GraphSpec {
            slots: slots_r1,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: verikernel_format::read_spec(&s_k1).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 4],
                    },
                },
                CallCut {
                    spec: verikernel_format::read_spec(&s_k2).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![4, 5],
                    },
                },
                CallCut {
                    spec: verikernel_format::read_spec(&s_k3).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![1, 5, 2],
                    },
                },
                CallCut {
                    spec: verikernel_format::read_spec(&s_k4).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![4, 3],
                    },
                },
            ],
        };
        let cg1 = verify_certified_graph(&ref_bytes, &g_r1, vec![ck1, ck2, ck3, ck4]).unwrap();
        assert_eq!(cg1.len(), 4);
        assert_eq!(cg1.certificate().verified_outputs, vec![2, 3]);
        for i in 0..4 {
            assert_eq!(cg1.emit_call(i).unwrap(), cg1.kernel(i).unwrap().emit());
        }
        assert!(cg1.emit_call(4).is_none());

        let out_r1 = fresh_dir(&format!("r1_{expected_sm}"));
        let specs_r1: Vec<PackageSpec> = ["k1_half", "k2_scale", "k3_mul", "k4_affine"]
            .iter()
            .enumerate()
            .map(|(i, op)| {
                let mut sp = PackageSpec::new(*op, format!("cand_{op}"), &out_r1, "test r1");
                sp.candidate_out = Some(out_r1.join(format!("cand_{i}_{op}.json")));
                sp
            })
            .collect();
        let pkg_r1 = package_checked_graph(&cg1, &specs_r1).unwrap();
        assert_eq!(pkg_r1.call_count, 4);
        assert_eq!(pkg_r1.artifacts.len(), 4);
        for art in &pkg_r1.artifacts {
            verify_packaged_cubin(art, expected_sm);
        }
        let _ = fs::remove_dir_all(&out_r1);

        // ---- Realization 2: fully fused single kernel ----
        let fused_sub = build_fused_diamond_submission(target, -18);
        let (sf, pf, lf) = fused_sub.frames();
        let ck_fused = certify_kernel("r2_fused", sf, pf, lf);
        let g_r2 = GraphSpec {
            slots: diamond_base_slots(),
            states: vec![],
            calls: vec![CallCut {
                spec: verikernel_format::read_spec(sf).unwrap(),
                binding: CallBinding {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![0, 1, 2, 3],
                },
            }],
        };
        let cg2 = verify_certified_graph(&ref_bytes, &g_r2, vec![ck_fused]).unwrap();
        assert_eq!(cg2.len(), 1);
        let out_r2 = fresh_dir(&format!("r2_{expected_sm}"));
        let pkg_r2 = package_checked_graph(
            &cg2,
            &[PackageSpec::new(
                "fused_diamond",
                "cand_fused_diamond",
                &out_r2,
                "test r2",
            )],
        )
        .unwrap();
        assert_eq!(pkg_r2.call_count, 1);
        verify_packaged_cubin(&pkg_r2.artifacts[0], expected_sm);
        let _ = fs::remove_dir_all(&out_r2);

        // ---- Realization 3: 2-stage re-cut after `s` passing `{h, s}` ----
        let (ps1, ls1) = build_stage1_h_s_pl("stage1_h_s_f32", target);
        let (ps2, ls2) = build_stage2_y_z_pl("stage2_y_z_f32", target);
        let ck_s1 = certify_kernel("r3_s1", &s_s1, &ps1, &ls1);
        let ck_s2 = certify_kernel("r3_s2", &s_s2, &ps2, &ls2);
        let mut slots_r3 = diamond_base_slots();
        slots_r3.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        });
        slots_r3.push(SlotDecl {
            kind: SlotKind::Intermediate,
            dtype: Storage::F32,
            shape: cshape(N),
            value_range: None,
        });
        let g_r3 = GraphSpec {
            slots: slots_r3,
            states: vec![],
            calls: vec![
                CallCut {
                    spec: verikernel_format::read_spec(&s_s1).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![0, 4, 5],
                    },
                },
                CallCut {
                    spec: verikernel_format::read_spec(&s_s2).unwrap(),
                    binding: CallBinding {
                        dims: vec![],
                        scalars: vec![],
                        buffers: vec![1, 4, 5, 2, 3],
                    },
                },
            ],
        };
        let cg3 = verify_certified_graph(&ref_bytes, &g_r3, vec![ck_s1, ck_s2]).unwrap();
        assert_eq!(cg3.len(), 2);
        let out_r3 = fresh_dir(&format!("r3_{expected_sm}"));
        let specs_r3 = vec![
            {
                let mut sp = PackageSpec::new("stage1_h_s", "cand_stage1_h_s", &out_r3, "test r3");
                sp.candidate_out = Some(out_r3.join("cand_0_stage1.json"));
                sp
            },
            {
                let mut sp = PackageSpec::new("stage2_y_z", "cand_stage2_y_z", &out_r3, "test r3");
                sp.candidate_out = Some(out_r3.join("cand_1_stage2.json"));
                sp
            },
        ];
        let pkg_r3 = package_checked_graph(&cg3, &specs_r3).unwrap();
        assert_eq!(pkg_r3.call_count, 2);
        for art in &pkg_r3.artifacts {
            verify_packaged_cubin(art, expected_sm);
        }
        let _ = fs::remove_dir_all(&out_r3);
    }
}

// ============================================================================
// Test 2: Dual-Branch Reordering + Complete Negative-Control Battery
// ============================================================================

#[test]
fn dual_branch_reordering_and_all_negative_controls() {
    let ref_op = dual_branch::freeze(
        dual_branch::Tensors {
            x: bounded_f32_n(),
            r0: bounded_f32_n(),
            r1: bounded_f32_n(),
            y0: unbounded_f32_n(),
            y1: unbounded_f32_n(),
        },
        contract_tol(-10),
    )
    .unwrap();
    let ref_spec = ref_op.data();
    let ref_bytes = freeze_spec(ref_spec).unwrap();
    let y0_id = ref_spec.math.outputs[0].body;
    let y1_id = ref_spec.math.outputs[1].body;
    let x_id = ref_op.with(|p| p.math().x.id()).unwrap();

    // Extract both branch cuts stopping at shared input `x_id`:
    // `external_in_bufs` carries `[r0]` (resp. `[r1]`), `live_ins` carries `[x_id]`.
    let ext_b0 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y0_id], &[x_id]),
            cut_inputs: vec![CutInputSpec {
                value: x_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![],
            default_tolerance: tol_exp(-18),
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let ext_b1 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y1_id], &[x_id]),
            cut_inputs: vec![CutInputSpec {
                value: x_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![],
            default_tolerance: tol_exp(-18),
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let s_b0 = freeze_spec(&ext_b0.spec).unwrap();
    let s_b1 = freeze_spec(&ext_b1.spec).unwrap();
    let (p_b, l_b) = build_dual_branch_cut_pl("branch_cut_f32", TargetArch::Sm120a);

    let make_dual_graph = |swap_r: bool, reorder: bool| {
        let slots = vec![
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 0 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 1 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 2 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 3 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: None,
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 4 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: None,
            },
        ];
        let (r_y0, r_y1) = if swap_r { (2, 1) } else { (1, 2) };
        let c0 = CallCut {
            spec: verikernel_format::read_spec(&s_b0).unwrap(),
            binding: CallBinding {
                dims: vec![],
                scalars: vec![],
                buffers: vec![r_y0, 0, 3],
            },
        };
        let c1 = CallCut {
            spec: verikernel_format::read_spec(&s_b1).unwrap(),
            binding: CallBinding {
                dims: vec![],
                scalars: vec![],
                buffers: vec![r_y1, 0, 4],
            },
        };
        let calls = if reorder { vec![c1, c0] } else { vec![c0, c1] };
        GraphSpec {
            slots,
            states: vec![],
            calls,
        }
    };

    // (A) Original call order -> Pass.
    let k0 = certify_kernel("dual_k0", &s_b0, &p_b, &l_b);
    let k1 = certify_kernel("dual_k1", &s_b1, &p_b, &l_b);
    assert!(
        verify_certified_graph(&ref_bytes, &make_dual_graph(false, false), vec![k0, k1]).is_ok()
    );

    // (B) Permuted independent call order -> Pass.
    let k0 = certify_kernel("dual_k0_p", &s_b0, &p_b, &l_b);
    let k1 = certify_kernel("dual_k1_p", &s_b1, &p_b, &l_b);
    assert!(
        verify_certified_graph(&ref_bytes, &make_dual_graph(false, true), vec![k1, k0]).is_ok()
    );

    // (C & D) Swapped r0/r1 across 2 certified CheckedKernels in BOTH original & permuted order -> Fail(WrongBufferRead).
    for reorder in [false, true] {
        let k0 = certify_kernel("dual_swap_k0", &s_b0, &p_b, &l_b);
        let k1 = certify_kernel("dual_swap_k1", &s_b1, &p_b, &l_b);
        let ks = if reorder { vec![k1, k0] } else { vec![k0, k1] };
        let err = verify_certified_graph(&ref_bytes, &make_dual_graph(true, reorder), ks)
            .err()
            .expect("expected swapped r0/r1 failure");
        assert!(
            matches!(
                err,
                GraphBindError::DecompositionFailed(ref v)
                    if matches!(
                        v.as_ref(),
                        GraphViolation::SemanticMismatch {
                            ref_buf: 3,
                            is_state: false,
                            diff: DependencyDiff::WrongBufferRead {
                                expected_buf: 1,
                                actual_buf: 2,
                            },
                            ..
                        }
                    )
            ),
            "unexpected swapped r0/r1 error (reorder={reorder}): {err:?}"
        );
    }

    // (E) Swapped CheckedKernel from a different cut (`mul_only` instead of `branch_cut`) -> CutSpecMismatch { call: 0 }.
    let wrong_op = abi_2in_1out::freeze(
        abi_2in_1out::Tensors {
            i0: bounded_f32_n(),
            i1: bounded_f32_n(),
            o0: unbounded_f32_n(),
        },
        contract_tol(-18),
    )
    .unwrap();
    let s_wrong = freeze_spec(wrong_op.data()).unwrap();
    let (p_wrong, l_wrong) = build_mul_2in_1out_pl("wrong_cut_f32", TargetArch::Sm120a);
    let k_wrong = certify_kernel("wrong_cut", &s_wrong, &p_wrong, &l_wrong);
    let k1 = certify_kernel("dual_k1_e", &s_b1, &p_b, &l_b);
    assert_eq!(
        verify_certified_graph(
            &ref_bytes,
            &make_dual_graph(false, false),
            vec![k_wrong, k1]
        )
        .err(),
        Some(GraphBindError::CutSpecMismatch { call: 0 })
    );

    // (F) Tampered / looser kernel vs tighter cut OpSpec: kernel verified under looser
    //     tolerance (`2^-16`), graph requires tighter cut tolerance (`2^-18`) -> CutSpecMismatch { call: 0 }.
    let ext_b0_loose = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y0_id], &[x_id]),
            cut_inputs: vec![CutInputSpec {
                value: x_id,
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            }],
            intermediate_outputs: vec![],
            default_tolerance: tol_exp(-16),
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let s_b0_loose = freeze_spec(&ext_b0_loose.spec).unwrap();
    let k0_loose = certify_kernel("dual_k0_loose", &s_b0_loose, &p_b, &l_b);
    let k1 = certify_kernel("dual_k1_f", &s_b1, &p_b, &l_b);
    assert_eq!(
        verify_certified_graph(
            &ref_bytes,
            &make_dual_graph(false, false),
            vec![k0_loose, k1]
        )
        .err(),
        Some(GraphBindError::CutSpecMismatch { call: 0 })
    );

    // (G) Kernel count mismatch -> KernelCountMismatch { expected: 2, actual: 1 }.
    let k0 = certify_kernel("dual_k0_g", &s_b0, &p_b, &l_b);
    assert_eq!(
        verify_certified_graph(&ref_bytes, &make_dual_graph(false, false), vec![k0]).err(),
        Some(GraphBindError::KernelCountMismatch {
            expected: 2,
            actual: 1,
        })
    );

    // (H) Wrong `InOut` persistent state slot & dropped `null_slot_protected`.
    let state_op = two_state_ref::freeze(
        two_state_ref::Tensors {
            x: bounded_f32_n(),
            state_a: bounded_f32_n().protect_first(),
            state_b: bounded_f32_n(),
            y: unbounded_f32_n(),
        },
        contract_tol(-10),
    )
    .unwrap();
    let state_ref_bytes = freeze_spec(state_op.data()).unwrap();
    let state_slots = || {
        vec![
            SlotDecl {
                kind: SlotKind::ExternalIn { ref_buf: 0 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::State { ref_buf: 1 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::State { ref_buf: 2 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: Some(input_range()),
            },
            SlotDecl {
                kind: SlotKind::ExternalOut { ref_buf: 3 },
                dtype: Storage::F32,
                shape: cshape(N),
                value_range: None,
            },
        ]
    };
    let g_wrong_state_slot = GraphSpec {
        slots: state_slots(),
        states: vec![
            StateTransition {
                ref_state_buf: 1,
                read_slot: 1,
                write_slot: 2,
                null_slot_protected: true,
            },
            StateTransition {
                ref_state_buf: 2,
                read_slot: 2,
                write_slot: 2,
                null_slot_protected: false,
            },
        ],
        calls: vec![],
    };
    assert_eq!(
        verify_certified_graph(&state_ref_bytes, &g_wrong_state_slot, vec![]).err(),
        Some(GraphBindError::DecompositionFailed(Box::new(
            GraphViolation::WrongStateSlot {
                ref_state_buf: 1,
                expected_slot: 1,
                actual_slot: 2,
            }
        )))
    );

    // (I) Dropped `null_slot_protected` on protected `state_a` -> ProtectedSlotViolation.
    let mut unprotected_state_k = verikernel_format::read_spec(&s_wrong).unwrap();
    unprotected_state_k.effects.access = vec![
        verimath_model::opspec::Access::In,
        verimath_model::opspec::Access::InOut,
        verimath_model::opspec::Access::Out,
    ];
    unprotected_state_k.effects.null_slot_protected = vec![false, false, false];
    unprotected_state_k
        .math
        .outputs
        .push(verimath_model::opspec::OutputDef {
            target: 1,
            body: unprotected_state_k.math.outputs[0].body,
        });
    let g_unprotected_state = GraphSpec {
        slots: state_slots(),
        states: vec![
            StateTransition {
                ref_state_buf: 1,
                read_slot: 1,
                write_slot: 1,
                null_slot_protected: true,
            },
            StateTransition {
                ref_state_buf: 2,
                read_slot: 2,
                write_slot: 2,
                null_slot_protected: false,
            },
        ],
        calls: vec![CallCut {
            spec: unprotected_state_k,
            binding: CallBinding {
                dims: vec![],
                scalars: vec![],
                buffers: vec![0, 1, 3],
            },
        }],
    };
    assert_eq!(
        verify_certified_graph(&state_ref_bytes, &g_unprotected_state, vec![]).err(),
        Some(GraphBindError::DecompositionFailed(Box::new(
            GraphViolation::ProtectedSlotViolation {
                call: 0,
                local_buf: 1,
                slot: 1,
            }
        )))
    );
}

// ============================================================================
// Test 3: `verikernel verify-graph` & `verikernel package-graph` CLI End-to-End
// ============================================================================

fn write_bytes(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, data).unwrap();
    PathBuf::from(name)
}

#[test]
fn cli_verify_graph_and_package_graph_subcommands_end_to_end() {
    let ref_op = branched_scale_diamond::freeze(
        branched_scale_diamond::Tensors {
            x: bounded_f32_n(),
            w: bounded_f32_n(),
            y: unbounded_f32_n(),
            z: unbounded_f32_n(),
        },
        contract_tol(-10),
    )
    .unwrap();
    let ref_spec = ref_op.data();
    let ref_bytes = freeze_spec(ref_spec).unwrap();
    let (h_id, s_id, y_id, z_id) = locate_diamond_nodes(ref_spec);
    let k_tol = tol_exp(-18);

    let ext_s1 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[h_id, s_id], &[]),
            cut_inputs: vec![],
            intermediate_outputs: vec![
                CutOutputOverride {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
                CutOutputOverride {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
            ],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let ext_s2 = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[y_id, z_id], &[h_id, s_id]),
            cut_inputs: vec![
                CutInputSpec {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    value_range: Some(input_range()),
                },
                CutInputSpec {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    value_range: Some(input_range()),
                },
            ],
            intermediate_outputs: vec![],
            default_tolerance: k_tol,
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let s1_bytes = freeze_spec(&ext_s1.spec).unwrap();
    let s2_bytes = freeze_spec(&ext_s2.spec).unwrap();
    let (p1, l1) = build_stage1_h_s_pl("cli_stage1_f32", TargetArch::Sm120a);
    let (p2, l2) = build_stage2_y_z_pl("cli_stage2_f32", TargetArch::Sm120a);

    let work_dir = fresh_dir("cli_graph");
    let ref_file = write_bytes(&work_dir, "ref.spec", &ref_bytes);
    let s1_file = write_bytes(&work_dir, "s1.spec", &s1_bytes);
    let p1_file = write_bytes(&work_dir, "s1.prog", &p1);
    let l1_file = write_bytes(&work_dir, "s1.launch", &l1);
    let s2_file = write_bytes(&work_dir, "s2.spec", &s2_bytes);
    let p2_file = write_bytes(&work_dir, "s2.prog", &p2);
    let l2_file = write_bytes(&work_dir, "s2.launch", &l2);

    let manifest = GraphManifestJson {
        ref_spec: ref_file,
        slots: vec![
            SlotDeclJson {
                kind: SlotKindJson::ExternalIn { ref_buf: 0 },
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: Some(ValueRangeJson::from_model(input_range())),
            },
            SlotDeclJson {
                kind: SlotKindJson::ExternalIn { ref_buf: 1 },
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: Some(ValueRangeJson::from_model(input_range())),
            },
            SlotDeclJson {
                kind: SlotKindJson::ExternalOut { ref_buf: 2 },
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: None,
            },
            SlotDeclJson {
                kind: SlotKindJson::ExternalOut { ref_buf: 3 },
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: None,
            },
            SlotDeclJson {
                kind: SlotKindJson::Intermediate,
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: None,
            },
            SlotDeclJson {
                kind: SlotKindJson::Intermediate,
                dtype: StorageJson::F32,
                shape: vec![ExtentJson::Const { val: N }],
                value_range: None,
            },
        ],
        states: vec![],
        calls: vec![
            CallSubmissionJson {
                spec: s1_file.clone(),
                cut_spec: None,
                program: p1_file,
                launch: l1_file,
                hints: None,
                binding: CallBindingJson {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![0, 4, 5],
                },
                op: Some("stage1_h_s".to_owned()),
                module_name: Some("cand_stage1_h_s".to_owned()),
                dim_params: BTreeMap::new(),
            },
            CallSubmissionJson {
                spec: s2_file,
                cut_spec: None,
                program: p2_file,
                launch: l2_file,
                hints: None,
                binding: CallBindingJson {
                    dims: vec![],
                    scalars: vec![],
                    buffers: vec![1, 4, 5, 2, 3],
                },
                op: Some("stage2_y_z".to_owned()),
                module_name: Some("cand_stage2_y_z".to_owned()),
                dim_params: BTreeMap::new(),
            },
        ],
    };

    let manifest_path = work_dir.join("graph.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_verikernel");

    // 1. `verikernel verify-graph --manifest ... --json` -> exit 0, PASS.
    let v_out = Command::new(bin)
        .args(["verify-graph", "--manifest"])
        .arg(&manifest_path)
        .arg("--json")
        .output()
        .expect("run verikernel verify-graph");
    assert!(
        v_out.status.success(),
        "verify-graph failed: {}",
        String::from_utf8_lossy(&v_out.stdout)
    );
    let v_json: serde_json::Value = serde_json::from_slice(&v_out.stdout).unwrap();
    assert_eq!(v_json["verdict"], "PASS");
    assert_eq!(v_json["calls"], 2);
    assert_eq!(v_json["verified_outputs"], serde_json::json!([2, 3]));

    // 2. `verikernel package-graph --manifest ... --out-dir ... --json` -> exit 0, 2 zero-spill ELF cubins.
    let pkg_dir = work_dir.join("out");
    let p_out = Command::new(bin)
        .args(["package-graph", "--manifest"])
        .arg(&manifest_path)
        .arg("--out-dir")
        .arg(&pkg_dir)
        .arg("--json")
        .output()
        .expect("run verikernel package-graph");
    assert!(
        p_out.status.success(),
        "package-graph failed: {}",
        String::from_utf8_lossy(&p_out.stdout)
    );
    let p_json: serde_json::Value = serde_json::from_slice(&p_out.stdout).unwrap();
    assert_eq!(p_json["verdict"], "PASS");
    let arts = p_json["artifacts"].as_array().unwrap();
    assert_eq!(arts.len(), 2);
    for art in arts {
        let cubin_path = PathBuf::from(art["cubin_path"].as_str().unwrap());
        let cand_path = PathBuf::from(art["candidate_path"].as_str().unwrap());
        let cubin = fs::read(&cubin_path).unwrap();
        assert_eq!(&cubin[..4], b"\x7fELF");
        assert_eq!(sha256_hex(&cubin), art["sha256"].as_str().unwrap());
        let cand: OpCandidateJson =
            serde_json::from_str(&fs::read_to_string(&cand_path).unwrap()).unwrap();
        assert_eq!(cand.modules[0].sha256, art["sha256"].as_str().unwrap());
    }

    // 3. Negative CLI test: tampered `cut_spec` (graph demands tighter `2^-19` cut spec
    //    than the `2^-18` spec frame the kernel was verified against) -> exit 1, CutSpecMismatch.
    let ext_s1_tight = extract_cut_spec(
        ref_spec,
        &CutRegion {
            nodes: collect_cut_nodes(ref_spec, &[h_id, s_id], &[]),
            cut_inputs: vec![],
            intermediate_outputs: vec![
                CutOutputOverride {
                    value: h_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
                CutOutputOverride {
                    value: s_id,
                    dtype: Storage::F32,
                    shape: cshape(N),
                    tolerance: None,
                },
            ],
            default_tolerance: tol_exp(-19),
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
        },
    )
    .unwrap();
    let tampered_file = write_bytes(
        &work_dir,
        "s1_tampered.spec",
        &freeze_spec(&ext_s1_tight.spec).unwrap(),
    );
    let mut bad_manifest = manifest;
    bad_manifest.calls[0].cut_spec = Some(tampered_file);
    let bad_path = work_dir.join("graph_tampered.json");
    fs::write(
        &bad_path,
        serde_json::to_string_pretty(&bad_manifest).unwrap(),
    )
    .unwrap();
    let bad_out = Command::new(bin)
        .args(["verify-graph", "--manifest"])
        .arg(&bad_path)
        .arg("--json")
        .output()
        .expect("run verikernel verify-graph on tampered cut");
    assert_eq!(bad_out.status.code(), Some(1));
    let bad_json: serde_json::Value = serde_json::from_slice(&bad_out.stdout).unwrap();
    assert_eq!(bad_json["verdict"], "FAIL");
    assert!(
        bad_json["detail"]
            .as_str()
            .unwrap()
            .contains("CutSpecMismatch"),
        "expected CutSpecMismatch detail, got {bad_json}"
    );

    let _ = fs::remove_dir_all(&work_dir);
}
