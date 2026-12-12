//! Coordinate-aware, guard-aware symbolic functional verifier (`functional` domain) built on
//! the tag-free N-D [`expr::TensorExpr`] IR and two-tier equivalence engine (`canon` + `smt_equiv`).
//!
//! Consumes the single-source `SiteLoweringTable` and owned `Cfg` recorded by `ptx::lower`:
//! - Lifts every global load/store (all vector lanes), slice-aware cooperative shared memory,
//!   `N`-stage `cp.async` ring buffers, warp/multi-warp reductions, `TopK`, `Quantize`, `@%p`
//!   predication, and `selp` into pure `TensorExpr`.
//! - Lowers all 14 `OpSpec.math` primitives via `SpecLowerCtx` and discharges equivalence in
//!   `NumericsMode::ExactBitwise` or two-tier `NumericsMode::ExactAlgebraic` (`Z3 ∧ CVC5`).
//! - Verifies dense `Out` buffer coverage (1D/2D/N-D, multi-warp MMA, TMA ranks `1..=5`) via
//!   quantifier-free constructive inverse witnesses (`QF_LIA` in `Z3 ∧ CVC5`).
//! - Verifies scalar/warp-dot, GQA/paged, and multi-warp Tensor-Core MMA tiled FlashAttention-2
//!   via real K/V loop lifting and `QF_UFNRA` inductive proofs in `Z3 ∧ CVC5`.

mod attention;
pub(crate) mod canon;
mod coverage;
pub(crate) mod expr;
mod lift;
mod mma;
pub(crate) mod smt_equiv;
pub(crate) mod spec_lower;

use super::{Domain, FailureDiagnostic, collect_core_accessed_buffers};
use crate::ptx::VarTable;
use crate::ptx::lower::{GlobalSiteMeta, LoweredKernel, TmaSiteMeta};
use crate::smt::{SmtResult, SolverMode};
use crate::spec::{
    BufferAccess, LaunchBinding, NumericsMode, OpSpec, ParamSpec, PointwiseOp, ScatterMode,
    SpecDType, TensorNode, ToleranceScale, normalize_axis,
};
use attention::verify_attention_lifted_qf_ufnra;
use canon::{EquivVerdict, canonicalize_algebraic, check_tensor_expr_equiv};
use coverage::{verify_dense_output_coverage_qf_lia, verify_dense_tma_output_coverage_qf_lia};
use expr::{
    BinaryMathOp, ExactAlg, ExprReduceKind, IdxAtom, IdxExpr, IdxGuard, RecordedStore, ScalarConst,
    StoreOp, TensorExpr, UnaryMathOp, expr_add, expr_binary, expr_div, expr_mul, expr_unary,
    has_opaque, subst_var,
};
use lift::{LiftCtx, LiftState, lift_cfg_region};
use mma::spec_buffer_ranks;
use spec_lower::SpecLowerCtx;
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{CmpOp, LinearCmp, LinearExpr};

/// Per-output functional equivalence metadata forwarded to the quantitative `numerics` verifier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedOutputEquiv {
    /// True iff `Domain::Functional` proved all stores to this output buffer match `OpSpec.math`
    /// (including dense `QF_LIA` output coverage for dense `Out` buffers).
    pub value_proved: bool,
    /// True iff `Domain::Functional` additionally proved cancellation-free magnitude non-inflation
    /// (`M_ptx(w) <= M_spec(w)`) for all stores to this output buffer.
    pub magnitude_non_inflated: bool,
    /// If the root producer node of this output in `OpSpec.math` is `CastBf16`/`CastF16`/`CastF32`,
    /// records that target dtype so `numerics` accounts for two-sided rounding in `eval_op_spec`.
    pub root_cast_dtype: Option<SpecDType>,
    /// True under `ExactAlgebraic` if the output depends on discontinuous `OpSpec.math` primitives
    /// (`Quantize`, `TopK`, non-root `Cast*`, `FloorDiv`/`FloorMod`/`Cmp*`, or float-predicate `Where`).
    pub discontinuous_spec: bool,
}

pub struct FunctionalOutcome {
    pub failures: Vec<FailureDiagnostic>,
    pub inconclusives: Vec<FailureDiagnostic>,
    pub extra_smt_checks: usize,
    pub verified_outputs: BTreeMap<String, VerifiedOutputEquiv>,
}

/// Verifies `OpSpec.math` functionally against the lowered PTX entry.
pub fn check_functional(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    launch: &LaunchBinding,
    mode: SolverMode,
    timeout_ms: u64,
) -> FunctionalOutcome {
    let mut failures = Vec::new();
    let mut inconclusives = Vec::new();
    let mut extra_smt_checks = 0usize;

    let (read_ids, written_ids) =
        collect_core_accessed_buffers(&lowered.core_prog, &lowered.launch_contract);
    let read_names: BTreeSet<&str> = read_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();
    let written_names: BTreeSet<&str> = written_ids
        .iter()
        .filter_map(|id| lowered.buffer_names.get(id).map(String::as_str))
        .collect();

    let mut input_param_names = BTreeSet::new();
    let mut dense_out_buffers = Vec::new();
    let mut output_param_names = BTreeSet::new();

    for p in &spec.params {
        if let ParamSpec::Buffer { name, access, .. } = p {
            if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                input_param_names.insert(name.as_str());
            }
            if matches!(access, BufferAccess::Out | BufferAccess::InOut) {
                output_param_names.insert(name.clone());
                if matches!(access, BufferAccess::Out) {
                    dense_out_buffers.push(name.clone());
                }
                if !written_names.contains(name.as_str()) {
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "MissingOutputStore".to_string(),
                        line: 1,
                        message: format!(
                            "output buffer `{name}` is never written by any global store"
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }
    }

    let mut verified_outputs: BTreeMap<String, VerifiedOutputEquiv> = output_param_names
        .iter()
        .map(|name| {
            let (root_cast_dtype, discontinuous_spec) = inspect_output_spec_numerics(name, spec);
            (
                name.clone(),
                VerifiedOutputEquiv {
                    value_proved: false,
                    magnitude_non_inflated: false,
                    root_cast_dtype,
                    discontinuous_spec,
                },
            )
        })
        .collect();

    // 1. Check every referenced `OpSpec.math` input buffer is actually loaded in PTX.
    for node in &spec.math {
        let refs: Vec<String> = node
            .read_input_names()
            .into_iter()
            .map(str::to_string)
            .collect();
        check_inputs_read(&refs, &input_param_names, &read_names, &mut failures);
        if let TensorNode::CausalConv1d { state_inout, .. } = node
            && !written_names.contains(state_inout.as_str())
        {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "MissingConvStateUpdate".to_string(),
                line: 1,
                message: format!("CausalConv1d rolling state `{state_inout}` is never updated"),
                witness: BTreeMap::new(),
            });
        }
    }

    // 2. Lift PTX CFG dataflow over the shared `SiteLoweringTable`.
    let cfg = &lowered.cfg;
    let mut ctx = LiftCtx::new(lowered, spec);
    let mut state = LiftState::default();
    lift_cfg_region(cfg, &mut state, &mut ctx);
    if ctx.budget_exhausted {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "LiftBudgetExhausted".to_string(),
            line: 1,
            message: "functional dataflow lifter exceeded CFG traversal budget".to_string(),
            witness: BTreeMap::new(),
        });
        return FunctionalOutcome {
            failures,
            inconclusives,
            extra_smt_checks,
            verified_outputs,
        };
    }

    // 3. Verify `TensorNode::Attention` nodes via real K/V loop + live guards + `QF_UFNRA` proof.
    let mut verified_attention_outs: BTreeSet<String> = BTreeSet::new();
    for node in &spec.math {
        if let TensorNode::Attention { out, out_lse, .. } = node {
            extra_smt_checks += 1;
            let ok = verify_attention_lifted_qf_ufnra(
                cfg,
                lowered,
                node,
                mode,
                timeout_ms,
                &mut failures,
                &mut inconclusives,
            );
            if ok {
                verified_attention_outs.insert(out.clone());
                if let Some(entry) = verified_outputs.get_mut(out) {
                    entry.value_proved = written_names.contains(out.as_str());
                    entry.magnitude_non_inflated = entry.value_proved;
                }
                if let Some(lse) = out_lse {
                    verified_attention_outs.insert(lse.clone());
                    if let Some(entry) = verified_outputs.get_mut(lse) {
                        entry.value_proved = written_names.contains(lse.as_str());
                    }
                }
            }
        }
    }

    // 4. Lower every `OpSpec.math` output port via `SpecLowerCtx` and check equivalence against
    //    every recorded PTX store via `canon::check_tensor_expr_equiv`.
    let mut spec_ctx = match SpecLowerCtx::new(spec, &lowered.var_table) {
        Ok(c) => c,
        Err(reason) => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SpecLowerError".to_string(),
                line: 1,
                message: format!("failed to lower OpSpec into TensorExpr: {reason}"),
                witness: BTreeMap::new(),
            });
            return FunctionalOutcome {
                failures,
                inconclusives,
                extra_smt_checks,
                verified_outputs,
            };
        }
    };

    let buf_ranks = spec_buffer_ranks(spec);
    let vars = &lowered.var_table;
    let mut scatter_outs: BTreeSet<String> = BTreeSet::new();

    for out_name in &output_param_names {
        let Some((node, _port)) = spec_ctx.producer_of(out_name) else {
            continue;
        };
        if matches!(node, TensorNode::Scatter { .. }) {
            scatter_outs.insert(out_name.clone());
        }
        if verified_attention_outs.contains(out_name) {
            continue;
        }
        if matches!(node, TensorNode::Attention { .. }) {
            continue;
        }
        let Some(store_list) = ctx.stores.get(out_name) else {
            if written_names.contains(out_name.as_str()) {
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "UnliftedOutputStore".to_string(),
                    line: 1,
                    message: format!("could not lift symbolic expression stored to `{out_name}`"),
                    witness: BTreeMap::new(),
                });
            }
            continue;
        };

        let need_mag = spec
            .effective_tolerance(out_name)
            .is_some_and(|t| t.scale == ToleranceScale::Magnitude);
        let mut all_stores_proved =
            !store_list.is_empty() && written_names.contains(out_name.as_str());
        let mut all_mag_non_inflated = all_stores_proved && need_mag;

        for st in store_list {
            if let Some(reason) = has_opaque(&st.val) {
                all_stores_proved = false;
                all_mag_non_inflated = false;
                inconclusives.push(FailureDiagnostic {
                    domain: Domain::Functional,
                    code: "OpaqueFunctionalExpr".to_string(),
                    line: st.line,
                    message: format!(
                        "output `{out_name}` stores unliftable expression ({reason}): `{}`",
                        st.val
                    ),
                    witness: BTreeMap::new(),
                });
                continue;
            }

            let dst_coords: Vec<IdxExpr> = st
                .dst_coords
                .iter()
                .map(|c| IdxExpr::from_linear_expanded(c, vars, &lowered.buffer_names, &buf_ranks))
                .collect();

            if let TensorNode::Scatter { .. } = node {
                let (proved, mag_ok) = verify_scatter_store(
                    out_name,
                    node,
                    st,
                    &dst_coords,
                    &mut spec_ctx,
                    spec,
                    vars,
                    mode,
                    timeout_ms,
                    need_mag,
                    &mut extra_smt_checks,
                    &mut failures,
                    &mut inconclusives,
                );
                all_stores_proved &= proved;
                all_mag_non_inflated &= mag_ok;
                continue;
            }

            let expected = match spec_ctx.lower_output(out_name, &dst_coords) {
                Ok(e) => e,
                Err(reason) => {
                    all_stores_proved = false;
                    all_mag_non_inflated = false;
                    inconclusives.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "SpecLowerError".to_string(),
                        line: st.line,
                        message: format!(
                            "could not lower OpSpec output `{out_name}` at store site: {reason}"
                        ),
                        witness: BTreeMap::new(),
                    });
                    continue;
                }
            };

            let (actual_cmp, expected_cmp) = match st.op {
                StoreOp::Write => (st.val.clone(), expected),
                StoreOp::AtomicAdd => {
                    match adapt_atomic_add_equivalence(
                        out_name,
                        &dst_coords,
                        &st.val,
                        &expected,
                        spec,
                        vars,
                    ) {
                        Some(pair) => pair,
                        None => {
                            all_stores_proved = false;
                            all_mag_non_inflated = false;
                            failures.push(FailureDiagnostic {
                                domain: Domain::Functional,
                                code: "StoredExprMismatch".to_string(),
                                line: st.line,
                                message: format!(
                                    "atomic add `{}` to `{out_name}` does not match OpSpec `{expected}`",
                                    st.val
                                ),
                                witness: BTreeMap::new(),
                            });
                            continue;
                        }
                    }
                }
            };

            match check_tensor_expr_equiv(
                &actual_cmp,
                &expected_cmp,
                &st.store_guards,
                spec.numerics.mode,
                spec,
                vars,
                mode,
                timeout_ms,
            ) {
                EquivVerdict::Proved { via_smt } => {
                    if via_smt {
                        extra_smt_checks += 1;
                    }
                    if need_mag && all_mag_non_inflated {
                        all_mag_non_inflated &= check_magnitude_non_inflated(
                            &actual_cmp,
                            &expected_cmp,
                            &st.store_guards,
                            spec,
                            vars,
                            mode,
                            timeout_ms,
                            &mut extra_smt_checks,
                        );
                    }
                }
                EquivVerdict::Refuted { reason, witness } => {
                    all_stores_proved = false;
                    all_mag_non_inflated = false;
                    failures.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "StoredExprMismatch".to_string(),
                        line: st.line,
                        message: format!("output `{out_name}` stores `{}`: {reason}", st.val),
                        witness,
                    });
                }
                EquivVerdict::Inconclusive { reason } => {
                    all_stores_proved = false;
                    all_mag_non_inflated = false;
                    inconclusives.push(FailureDiagnostic {
                        domain: Domain::Functional,
                        code: "OpaqueFunctionalExpr".to_string(),
                        line: st.line,
                        message: format!("output `{out_name}` equivalence inconclusive: {reason}"),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }

        if let Some(entry) = verified_outputs.get_mut(out_name) {
            entry.value_proved = all_stores_proved;
            entry.magnitude_non_inflated = all_stores_proved && all_mag_non_inflated;
        }
    }

    // 5. Quantifier-free constructive inverse output coverage (`QF_LIA` in `Z3 ∧ CVC5`) for dense `Out` buffers.
    let global_clean = failures.is_empty() && inconclusives.is_empty();
    for out_name in &dense_out_buffers {
        if scatter_outs.contains(out_name) {
            continue;
        }
        if !global_clean {
            if let Some(entry) = verified_outputs.get_mut(out_name) {
                entry.value_proved = false;
                entry.magnitude_non_inflated = false;
            }
            continue;
        }
        let store_sites: Vec<(u32, &GlobalSiteMeta)> = lowered
            .sites
            .global_sites
            .iter()
            .filter(|(_, g)| g.is_store && g.buf_name == *out_name)
            .map(|(&site_id, g)| (site_id, g))
            .collect();
        let Some(bc) = lowered.launch_contract.buffers.iter().find(|b| {
            lowered.buffer_names.get(&b.buf_id).map(String::as_str) == Some(out_name.as_str())
        }) else {
            if let Some(entry) = verified_outputs.get_mut(out_name) {
                entry.value_proved = false;
                entry.magnitude_non_inflated = false;
            }
            continue;
        };
        let nd_dims: Option<Vec<LinearExpr>> = spec_ctx.inferred_shape(out_name).and_then(|sh| {
            sh.dims
                .iter()
                .map(|d| {
                    spec_ctx
                        .lower_shape_dim_expr(d)
                        .ok()
                        .and_then(|ie| ie.to_linear_with_table(vars))
                })
                .collect()
        });

        let fail_before = failures.len();
        let inc_before = inconclusives.len();
        if !store_sites.is_empty() {
            extra_smt_checks += 1;
            verify_dense_output_coverage_qf_lia(
                out_name,
                bc,
                nd_dims.as_deref(),
                &store_sites,
                lowered,
                launch,
                mode,
                timeout_ms,
                &mut failures,
                &mut inconclusives,
            );
        } else {
            let tma_store_sites: Vec<(u32, &TmaSiteMeta)> = lowered
                .sites
                .tma_sites
                .iter()
                .filter(|(_, t)| t.is_store && t.buf_name == *out_name)
                .map(|(&site_id, t)| (site_id, t))
                .collect();
            if !tma_store_sites.is_empty() {
                extra_smt_checks += 1;
                verify_dense_tma_output_coverage_qf_lia(
                    out_name,
                    bc,
                    nd_dims.as_deref(),
                    &tma_store_sites,
                    lowered,
                    launch,
                    mode,
                    timeout_ms,
                    &mut failures,
                    &mut inconclusives,
                );
            } else if let Some(entry) = verified_outputs.get_mut(out_name) {
                entry.value_proved = false;
                entry.magnitude_non_inflated = false;
            }
        }
        if (failures.len() > fail_before || inconclusives.len() > inc_before)
            && let Some(entry) = verified_outputs.get_mut(out_name)
        {
            entry.value_proved = false;
            entry.magnitude_non_inflated = false;
        }
    }

    FunctionalOutcome {
        failures,
        inconclusives,
        extra_smt_checks,
        verified_outputs,
    }
}

fn is_inout_buf(name: &str, spec: &OpSpec) -> bool {
    spec.params.iter().any(|p| {
        matches!(
            p,
            ParamSpec::Buffer {
                name: bn,
                access: BufferAccess::InOut,
                ..
            } if bn == name
        )
    })
}

/// Adapts an `InOut` `StoreOp::AtomicAdd` (`buf[dst] += val`) against an `OpSpec` target expression:
/// - In-place update `buf[dst] + delta`: compares `val` against `delta`.
/// - Parallel atomic reduction `Sum_{0..W} body`: sums `val` across the free coordinate variable
///   (e.g. `tid.x` or `warpid`) not appearing in `dst_coords`, then compares against `expected`.
fn adapt_atomic_add_equivalence(
    out_name: &str,
    dst_coords: &[IdxExpr],
    val: &TensorExpr,
    expected: &TensorExpr,
    spec: &OpSpec,
    vars: &VarTable,
) -> Option<(TensorExpr, TensorExpr)> {
    if !is_inout_buf(out_name, spec) {
        return None;
    }
    // 1. `buf[dst] + delta`
    if let TensorExpr::Binary {
        op: BinaryMathOp::Add,
        lhs,
        rhs,
    } = expected
    {
        let is_self_load = |e: &TensorExpr| {
            matches!(
                e,
                TensorExpr::Load { buf, coords }
                    if buf == out_name && coords.len() == dst_coords.len()
                        && coords.iter().zip(dst_coords).all(|(a, b)| a.normalize_atomic(vars) == b.normalize_atomic(vars))
            )
        };
        if is_self_load(lhs) {
            return Some((val.clone(), (**rhs).clone()));
        }
        if is_self_load(rhs) {
            return Some((val.clone(), (**lhs).clone()));
        }
    }

    // 2. Parallel atomic `Reduce::Sum` over a free thread/warp coordinate.
    if let TensorExpr::Reduce {
        kind: ExprReduceKind::Sum,
        ..
    } = expected
    {
        let mut dst_vars = BTreeSet::new();
        for c in dst_coords {
            c.collect_vars(&mut dst_vars);
            c.normalize_atomic(vars).collect_vars(&mut dst_vars);
        }
        // Prefer `tid.x`, then `laneid`, then `warpid`, then any bounded coord in `val` disjoint from `dst_coords`.
        let mut val_vars = BTreeSet::new();
        collect_expr_vars(val, &mut val_vars);
        let preferred = ["tid.x", "laneid", "warpid"];
        let free_var = preferred
            .iter()
            .filter_map(|n| vars.id_of(n))
            .find(|vid| {
                !dst_vars.contains(vid)
                    && (val_vars.contains(vid) || val_vars_contain_atomic(val, *vid, vars))
                    && vars.get(*vid).and_then(|v| v.min_val) == Some(0)
                    && vars.get(*vid).and_then(|v| v.max_val).is_some()
            })
            .or_else(|| {
                vars.all()
                    .iter()
                    .find(|v| {
                        v.is_coord
                            && !dst_vars.contains(&v.id)
                            && val_vars.contains(&v.id)
                            && v.min_val == Some(0)
                            && v.max_val.is_some()
                    })
                    .map(|v| v.id)
            })?;
        let max_v = vars.get(free_var)?.max_val?;
        let hi = IdxExpr::constant(max_v.checked_add(1)?);
        let bid = 900_000u32;
        let body = subst_var(val, free_var, &IdxExpr::bound(bid));
        let summed = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: bid,
            lo: IdxExpr::zero(),
            hi,
            step: 1,
            body: Box::new(body),
        };
        return Some((summed, expected.clone()));
    }

    None
}

fn val_vars_contain_atomic(e: &TensorExpr, vid: u32, vars: &VarTable) -> bool {
    let target = IdxExpr::var(vid).normalize_atomic(vars);
    let mut target_vars = BTreeSet::new();
    target.collect_vars(&mut target_vars);
    let mut expr_vars = BTreeSet::new();
    collect_expr_vars(e, &mut expr_vars);
    !target_vars.is_empty() && target_vars.is_subset(&expr_vars)
}

fn collect_expr_vars(e: &TensorExpr, out: &mut BTreeSet<u32>) {
    match e {
        TensorExpr::Load { coords, .. } => {
            for c in coords {
                c.collect_vars(out);
            }
        }
        TensorExpr::Unary { arg, .. } => collect_expr_vars(arg, out),
        TensorExpr::Binary { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        TensorExpr::Fma { a, b, c } => {
            collect_expr_vars(a, out);
            collect_expr_vars(b, out);
            collect_expr_vars(c, out);
        }
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            for g in cond {
                g.lhs.collect_vars(out);
                g.rhs.collect_vars(out);
            }
            collect_expr_vars(then_val, out);
            collect_expr_vars(else_val, out);
        }
        TensorExpr::Reduce { lo, hi, body, .. } => {
            lo.collect_vars(out);
            hi.collect_vars(out);
            collect_expr_vars(body, out);
        }
        TensorExpr::DequantElem {
            code_coords,
            scale_coords,
            tensor_scale,
            ..
        } => {
            for c in code_coords {
                c.collect_vars(out);
            }
            for c in scale_coords {
                c.collect_vars(out);
            }
            if let Some(ts) = tensor_scale {
                collect_expr_vars(ts, out);
            }
        }
        TensorExpr::QuantizeCode {
            input,
            scale,
            tensor_scale,
            ..
        } => {
            collect_expr_vars(input, out);
            collect_expr_vars(scale, out);
            if let Some(ts) = tensor_scale {
                collect_expr_vars(ts, out);
            }
        }
        TensorExpr::QuantizeScale {
            amax, tensor_scale, ..
        } => {
            collect_expr_vars(amax, out);
            if let Some(ts) = tensor_scale {
                collect_expr_vars(ts, out);
            }
        }
        TensorExpr::Const(_) | TensorExpr::ScalarParam(_) | TensorExpr::Opaque(_) => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_scatter_store(
    out_name: &str,
    node: &TensorNode,
    st: &RecordedStore,
    dst_coords: &[IdxExpr],
    spec_ctx: &mut SpecLowerCtx<'_>,
    spec: &OpSpec,
    vars: &VarTable,
    mode: SolverMode,
    timeout_ms: u64,
    need_mag: bool,
    extra_smt_checks: &mut usize,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) -> (bool, bool) {
    let TensorNode::Scatter {
        base,
        indices,
        axis,
        batch_dims,
        mode: scatter_mode,
        null_index,
        ..
    } = node
    else {
        return (false, false);
    };

    let expected_op = match scatter_mode {
        ScatterMode::Write => StoreOp::Write,
        ScatterMode::Add => StoreOp::AtomicAdd,
    };
    if st.op != expected_op {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: st.line,
            message: format!(
                "Scatter `{out_name}` requires {:?} store, got {:?}",
                expected_op, st.op
            ),
            witness: BTreeMap::new(),
        });
        return (false, false);
    }

    let Some(base_sh) = spec_ctx.inferred_shape(base).cloned() else {
        inconclusives.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "SpecLowerError".to_string(),
            line: st.line,
            message: format!("unknown Scatter `{out_name}` base shape `{base}`"),
            witness: BTreeMap::new(),
        });
        return (false, false);
    };
    let rank = base_sh.dims.len();
    let Ok(ax) = normalize_axis(*axis, rank) else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: st.line,
            message: format!("Scatter `{out_name}` axis {axis} out of bounds for rank {rank}"),
            witness: BTreeMap::new(),
        });
        return (false, false);
    };
    if dst_coords.len() != rank {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: st.line,
            message: format!(
                "Scatter `{out_name}` destination rank ({}) disagrees with base rank ({rank})",
                dst_coords.len()
            ),
            witness: BTreeMap::new(),
        });
        return (false, false);
    }

    // Destination coordinate along `axis` must be `LoadInt(indices, idx_coords)`.
    let target_ax = &dst_coords[ax];
    let Some((
        IdxAtom::LoadInt {
            buf: idx_buf,
            coords: idx_c,
        },
        1,
    )) = (target_ax.constant == 0 && target_ax.terms.len() == 1)
        .then(|| target_ax.terms.iter().next())
        .flatten()
    else {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: st.line,
            message: format!(
                "Scatter `{out_name}` destination axis {ax} is `{target_ax}`, expected indirect index load from `{indices}`"
            ),
            witness: BTreeMap::new(),
        });
        return (false, false);
    };
    if idx_buf != indices || idx_c.len() < *batch_dims {
        failures.push(FailureDiagnostic {
            domain: Domain::Functional,
            code: "StoredExprMismatch".to_string(),
            line: st.line,
            message: format!(
                "Scatter `{out_name}` reads scatter indices from `{idx_buf}`, expected `{indices}`"
            ),
            witness: BTreeMap::new(),
        });
        return (false, false);
    }

    // Reconstruct source `values` coordinates from `(dst_coords, idx_c)`.
    let b = *batch_dims;
    let mut src_coords = Vec::new();
    src_coords.extend_from_slice(&dst_coords[..b]);
    src_coords.extend_from_slice(&dst_coords[b..ax]);
    src_coords.extend_from_slice(&idx_c[b..]);
    src_coords.extend_from_slice(&dst_coords[ax + 1..]);

    let scatter_spec = match spec_ctx.lower_scatter_update(node, &src_coords) {
        Ok(s) => s,
        Err(reason) => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "SpecLowerError".to_string(),
                line: st.line,
                message: format!("failed to lower Scatter `{out_name}`: {reason}"),
                witness: BTreeMap::new(),
            });
            return (false, false);
        }
    };

    // If `null_index` is configured, verify `store_guards` excludes `null_index`.
    if let Some(null_id) = *null_index {
        let null_guard = vec![IdxGuard::new(
            target_ax.clone(),
            CmpOp::Ne,
            IdxExpr::constant(null_id),
        )];
        *extra_smt_checks += 1;
        if smt_equiv::check_guard_implied_qf_lia(
            &null_guard,
            &st.store_guards,
            &[],
            vars,
            mode,
            timeout_ms,
        ) != Some(true)
        {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "StoredExprMismatch".to_string(),
                line: st.line,
                message: format!(
                    "Scatter `{out_name}` does not guard against null_index={null_id} before storing"
                ),
                witness: BTreeMap::new(),
            });
            return (false, false);
        }
    }

    match check_tensor_expr_equiv(
        &st.val,
        &scatter_spec.value,
        &st.store_guards,
        spec.numerics.mode,
        spec,
        vars,
        mode,
        timeout_ms,
    ) {
        EquivVerdict::Proved { via_smt } => {
            if via_smt {
                *extra_smt_checks += 1;
            }
            let mag_ok = if need_mag {
                check_magnitude_non_inflated(
                    &st.val,
                    &scatter_spec.value,
                    &st.store_guards,
                    spec,
                    vars,
                    mode,
                    timeout_ms,
                    extra_smt_checks,
                )
            } else {
                false
            };
            (true, mag_ok)
        }
        EquivVerdict::Refuted { reason, witness } => {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "StoredExprMismatch".to_string(),
                line: st.line,
                message: format!("Scatter `{out_name}` stores `{}`: {reason}", st.val),
                witness,
            });
            (false, false)
        }
        EquivVerdict::Inconclusive { reason } => {
            inconclusives.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "OpaqueFunctionalExpr".to_string(),
                line: st.line,
                message: format!("Scatter `{out_name}` equivalence inconclusive: {reason}"),
                witness: BTreeMap::new(),
            });
            (false, false)
        }
    }
}

/// Inspects `OpSpec.math` ancestry of `out_name` to identify root precision casts (`CastBf16`/
/// `CastF16`/`CastF32`) and discontinuous primitives that cannot be certified under `ExactAlgebraic`.
fn inspect_output_spec_numerics(out_name: &str, spec: &OpSpec) -> (Option<SpecDType>, bool) {
    let mut producers: BTreeMap<&str, &TensorNode> = BTreeMap::new();
    for node in &spec.math {
        for out in node.output_names() {
            producers.insert(out, node);
        }
    }
    let root_cast_dtype = producers.get(out_name).and_then(|node| match node {
        TensorNode::Pointwise { func, .. } => match func {
            PointwiseOp::CastBf16 => Some(SpecDType::Bf16),
            PointwiseOp::CastF16 => Some(SpecDType::F16),
            PointwiseOp::CastF32 => Some(SpecDType::F32),
            _ => None,
        },
        _ => None,
    });
    if spec.numerics.mode == NumericsMode::ExactBitwise {
        return (root_cast_dtype, false);
    }

    let int_params: BTreeSet<&str> = spec
        .params
        .iter()
        .filter_map(|p| match p {
            ParamSpec::Buffer { name, dtype, .. } | ParamSpec::Scalar { name, dtype, .. }
                if !dtype.is_float_or_quant() =>
            {
                Some(name.as_str())
            }
            _ => None,
        })
        .collect();

    fn walk_discontinuous<'a>(
        name: &'a str,
        depth: usize,
        producers: &BTreeMap<&'a str, &'a TensorNode>,
        int_params: &BTreeSet<&'a str>,
        visited: &mut BTreeSet<&'a str>,
    ) -> bool {
        if !visited.insert(name) {
            return false;
        }
        let Some(&node) = producers.get(name) else {
            return false;
        };
        match node {
            TensorNode::Quantize { .. } | TensorNode::TopK { .. } => return true,
            TensorNode::Pointwise { func, inputs, .. } => {
                if depth > 0
                    && matches!(
                        func,
                        PointwiseOp::CastBf16 | PointwiseOp::CastF16 | PointwiseOp::CastF32
                    )
                {
                    return true;
                }
                if matches!(
                    func,
                    PointwiseOp::FloorDiv
                        | PointwiseOp::Mod
                        | PointwiseOp::CmpEq
                        | PointwiseOp::CmpLt
                        | PointwiseOp::CmpLe
                ) {
                    return true;
                }
                if matches!(func, PointwiseOp::Where)
                    && inputs
                        .first()
                        .is_none_or(|c| !int_params.contains(c.as_str()))
                {
                    return true;
                }
            }
            _ => {}
        }
        for inp in node.read_input_names() {
            if walk_discontinuous(inp, depth + 1, producers, int_params, visited) {
                return true;
            }
        }
        false
    }

    let mut visited = BTreeSet::new();
    let discontinuous = walk_discontinuous(out_name, 0, &producers, &int_params, &mut visited);
    (root_cast_dtype, discontinuous)
}

fn scalar_const_abs(sc: &ScalarConst) -> ScalarConst {
    let exact = match sc.exact {
        ExactAlg::Dyadic { num, shift } => ExactAlg::normalized_dyadic(num.saturating_abs(), shift),
        ExactAlg::Rational { num, den } => {
            ExactAlg::normalized_rational(num.saturating_abs(), den.saturating_abs())
        }
        ExactAlg::InvSqrt(n) => ExactAlg::InvSqrt(n),
        ExactAlg::Log2E => ExactAlg::Log2E,
        ExactAlg::Ln2 => ExactAlg::Ln2,
    };
    ScalarConst {
        f32_bits: sc.f32_bits & 0x7fff_ffff,
        exact,
    }
}

/// Pure syntactic cancellation-free magnitude dual `M(expr)` matching `spec::eval`'s `EvalTensor.mag`.
pub(crate) fn magnitude_dual(expr: &TensorExpr) -> TensorExpr {
    match expr {
        TensorExpr::Const(sc) => TensorExpr::Const(scalar_const_abs(sc)),
        TensorExpr::ScalarParam(_) | TensorExpr::Load { .. } => {
            expr_unary(UnaryMathOp::Abs, expr.clone())
        }
        TensorExpr::DequantElem {
            format,
            codes_buf,
            code_coords,
            scales_buf,
            scale_coords,
            tensor_scale,
        } => {
            let core_abs = expr_unary(
                UnaryMathOp::Abs,
                TensorExpr::DequantElem {
                    format: *format,
                    codes_buf: codes_buf.clone(),
                    code_coords: code_coords.clone(),
                    scales_buf: scales_buf.clone(),
                    scale_coords: scale_coords.clone(),
                    tensor_scale: None,
                },
            );
            match tensor_scale {
                Some(ts) => expr_mul(core_abs, magnitude_dual(ts)),
                None => core_abs,
            }
        }
        TensorExpr::Unary { op, arg } => match op {
            UnaryMathOp::Neg | UnaryMathOp::Abs | UnaryMathOp::RoundTo(_) => magnitude_dual(arg),
            UnaryMathOp::Sqrt => expr_unary(UnaryMathOp::Sqrt, magnitude_dual(arg)),
            other => expr_unary(UnaryMathOp::Abs, expr_unary(*other, (**arg).clone())),
        },
        TensorExpr::Binary { op, lhs, rhs } => match op {
            BinaryMathOp::Add | BinaryMathOp::Sub => {
                expr_add(magnitude_dual(lhs), magnitude_dual(rhs))
            }
            BinaryMathOp::Mul => expr_mul(magnitude_dual(lhs), magnitude_dual(rhs)),
            BinaryMathOp::Div => expr_div(
                magnitude_dual(lhs),
                expr_unary(UnaryMathOp::Abs, (**rhs).clone()),
            ),
            BinaryMathOp::Max | BinaryMathOp::Min => {
                expr_binary(BinaryMathOp::Max, magnitude_dual(lhs), magnitude_dual(rhs))
            }
            other => expr_unary(
                UnaryMathOp::Abs,
                expr_binary(*other, (**lhs).clone(), (**rhs).clone()),
            ),
        },
        TensorExpr::Fma { a, b, c } => expr_add(
            expr_mul(magnitude_dual(a), magnitude_dual(b)),
            magnitude_dual(c),
        ),
        TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } => TensorExpr::Ite {
            cond: cond.clone(),
            then_val: Box::new(magnitude_dual(then_val)),
            else_val: Box::new(magnitude_dual(else_val)),
        },
        TensorExpr::Reduce {
            kind,
            bound_id,
            lo,
            hi,
            step,
            body,
        } => match kind {
            ExprReduceKind::Sum => TensorExpr::Reduce {
                kind: ExprReduceKind::Sum,
                bound_id: *bound_id,
                lo: lo.clone(),
                hi: hi.clone(),
                step: *step,
                body: Box::new(magnitude_dual(body)),
            },
            ExprReduceKind::Max | ExprReduceKind::Min => TensorExpr::Reduce {
                kind: ExprReduceKind::Max,
                bound_id: *bound_id,
                lo: lo.clone(),
                hi: hi.clone(),
                step: *step,
                body: Box::new(magnitude_dual(body)),
            },
            ExprReduceKind::ArgMax => expr_unary(UnaryMathOp::Abs, expr.clone()),
        },
        TensorExpr::QuantizeCode { .. }
        | TensorExpr::QuantizeScale { .. }
        | TensorExpr::Opaque(_) => expr_unary(UnaryMathOp::Abs, expr.clone()),
    }
}

/// Proves cancellation-free magnitude non-inflation `M(actual) <= M(expected)` under `guards`.
#[allow(clippy::too_many_arguments)]
fn check_magnitude_non_inflated(
    actual: &TensorExpr,
    expected: &TensorExpr,
    guards: &[LinearCmp],
    spec: &OpSpec,
    vars: &VarTable,
    mode: SolverMode,
    timeout_ms: u64,
    extra_smt_checks: &mut usize,
) -> bool {
    let m_actual = magnitude_dual(actual);
    let m_expected = magnitude_dual(expected);
    match check_tensor_expr_equiv(
        &m_actual,
        &m_expected,
        guards,
        NumericsMode::ExactAlgebraic,
        spec,
        vars,
        mode,
        timeout_ms,
    ) {
        EquivVerdict::Proved { via_smt } => {
            if via_smt {
                *extra_smt_checks += 1;
            }
            true
        }
        EquivVerdict::Refuted { .. } | EquivVerdict::Inconclusive { .. } => {
            let a_can = canonicalize_algebraic(&m_actual, guards, spec, vars);
            let e_can = canonicalize_algebraic(&m_expected, guards, spec, vars);
            *extra_smt_checks += 1;
            smt_equiv::check_expr_leq_smt(&a_can, &e_can, guards, vars, mode, timeout_ms)
                == SmtResult::Proved
        }
    }
}

fn check_inputs_read(
    inputs: &[String],
    param_inputs: &BTreeSet<&str>,
    read_names: &BTreeSet<&str>,
    failures: &mut Vec<FailureDiagnostic>,
) {
    for inp in inputs {
        if param_inputs.contains(inp.as_str()) && !read_names.contains(inp.as_str()) {
            failures.push(FailureDiagnostic {
                domain: Domain::Functional,
                code: "UnusedSpecInput".to_string(),
                line: 1,
                message: format!(
                    "OpSpec input buffer `{inp}` is referenced by math DAG but never loaded in PTX"
                ),
                witness: BTreeMap::new(),
            });
        }
    }
}
