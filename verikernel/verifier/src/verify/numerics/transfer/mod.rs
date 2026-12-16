//! Outward-rounded dyadic PTX instruction transfer functions consuming `crate::hw_numerics`.

mod arith;
mod int_range;
mod mem;
mod mma;

pub(super) use arith::{
    eval_add_est, eval_minmax_est, eval_real_add_unrounded, eval_real_mul_unrounded,
};
pub(super) use int_range::refine_state_for_branch;
pub(super) use mem::{extract_global_store_value, smem_span_from_offset, spec_float_param_est};
pub(super) use mma::{
    eval_mma_dot_unrounded, eval_mma_subnormal_abs, eval_wgmma_ab_intervals,
    eval_wgmma_dot_unrounded, eval_wgmma_subnormal_abs,
};

use super::domain::{
    BlockState, FloatInterval, IntRange, RegVal, RsqrtSqBound, SmemSummary, SqLowerBound,
    invalidate_stale_sq_lbs, min_pos_normal_f16, min_pos_normal_f32,
};
use super::error::{ErrorEnvelope, dy_abs_diff_up};
use super::exp_range::{ExpRangeTag, invalidate_stale_exp_tags};
use super::softmax::{SoftmaxTag, invalidate_stale_softmax_tags};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::lower::LoweredKernel;
use crate::spec::{LaunchBinding, NumericsMode, OpSpec, SpecDType, TensorMapOobFill, ValueRange};
use crate::verify::functional::basis::SpecBasis;
use crate::verify::{Domain, FailureDiagnostic};
use std::collections::{BTreeMap, BTreeSet};

// The graph carries already rounded values. Treating a reloaded intermediate
// as a fresh exact parameter would discard all upstream error.
fn buffer_est(
    inputs: Option<&BTreeMap<String, FloatInterval>>,
    name: &str,
    dtype: SpecDType,
    range: Option<ValueRange>,
    require_finite: bool,
) -> FloatInterval {
    match inputs {
        Some(values) => values
            .get(name)
            .cloned()
            .unwrap_or_else(FloatInterval::unknown),
        None => spec_float_param_est(name, dtype, range, false, require_finite),
    }
}

/// Context shared by instruction transfer functions across CFG and loop passes.
pub(super) struct TransferCtx<'a> {
    pub(super) lowered: &'a LoweredKernel,
    pub(super) spec: &'a OpSpec,
    pub(super) launch: &'a LaunchBinding,
    pub(super) verified_smem_regions: &'a BTreeSet<u32>,
    pub(super) spec_basis: Option<SpecBasis>,
    pub(super) const_tables: BTreeMap<String, RegVal>,
    pub(super) published_tma_smem: SmemSummary,
    pub(super) nonempty_tile_max: Option<u32>,
    pub(super) inputs: Option<&'a BTreeMap<String, FloatInterval>>,
}

impl<'a> TransferCtx<'a> {
    pub(super) fn new(
        lowered: &'a LoweredKernel,
        spec: &'a OpSpec,
        launch: &'a LaunchBinding,
        verified_smem_regions: &'a BTreeSet<u32>,
        inputs: Option<&'a BTreeMap<String, FloatInterval>>,
    ) -> Self {
        let spec_basis = (spec.numerics.mode == NumericsMode::ExactAlgebraic)
            .then(|| SpecBasis::from_spec(spec));
        let const_tables =
            mem::build_const_table_summaries(&lowered.data_decls, spec_basis.as_ref());
        // Pre-populate published TMA G2S tile summaries from all lowered TMA load sites so
        // consumer loops with nested `MbarrierSpin` waits see producer-loop TMA loads cleanly.
        let mut published_tma_smem = SmemSummary::default();
        for tma in lowered.sites.tma_sites.values() {
            if tma.is_store {
                continue;
            }
            let span =
                smem_span_from_offset(&tma.smem_byte_offset, tma.tile_bytes, &lowered.var_table);
            if let Some((dt, vr)) = mem::spec_buffer_info(spec, &tma.buf_name)
                && dt.is_float_or_quant()
            {
                let mut est =
                    buffer_est(inputs, &tma.buf_name, dt, vr, spec.numerics.require_finite);
                let oob = tma
                    .map_name
                    .as_ref()
                    .and_then(|m| launch.tensor_maps.get(m))
                    .map(|b| b.oob_fill)
                    .unwrap_or(TensorMapOobFill::Zero);
                if oob == TensorMapOobFill::Zero {
                    est = FloatInterval::join(
                        &est,
                        &FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO),
                    );
                } else {
                    est = FloatInterval::unknown();
                }
                published_tma_smem.record_write(tma.smem_region_id, span, Some(dt), est, false);
            } else {
                published_tma_smem.record_write(
                    tma.smem_region_id,
                    span,
                    None,
                    FloatInterval::unknown(),
                    true,
                );
            }
        }
        Self {
            lowered,
            spec,
            launch,
            verified_smem_regions,
            spec_basis,
            const_tables,
            published_tma_smem,
            nonempty_tile_max: None,
            inputs,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FloatOpEnv {
    pub(super) fmt: FloatFormat,
    pub(super) rmode: FloatRoundMode,
    pub(super) ftz: bool,
}

impl FloatOpEnv {
    pub(super) fn from_inst(inst: &PtxInst) -> Self {
        Self {
            fmt: inst_float_format(inst),
            rmode: inst.parse_float_round_mode(),
            ftz: inst.has_modifier("ftz"),
        }
    }
}

/// Extracts all non-discard destination register names written by an instruction's first operand.
pub(super) fn collect_dst_reg_names(op: &Operand) -> Vec<&str> {
    let mut out = Vec::new();
    op.for_each_defined_reg(|r| out.push(r));
    out
}

pub(super) fn is_float_inst(inst: &PtxInst) -> bool {
    inst.modifiers.iter().any(|m| {
        matches!(
            m.as_str(),
            "f16" | "f16x2" | "bf16" | "bf16x2" | "f32" | "f64"
        )
    })
}

pub(super) fn is_f16_inst(inst: &PtxInst) -> bool {
    inst.modifiers
        .iter()
        .any(|m| matches!(m.as_str(), "f16" | "f16x2"))
}

pub(super) fn min_pos_normal_for(inst: &PtxInst) -> Dy {
    if is_f16_inst(inst) {
        min_pos_normal_f16()
    } else {
        min_pos_normal_f32()
    }
}

pub(super) fn min_nonzero_for(inst: &PtxInst) -> Dy {
    if inst.has_modifier("ftz") {
        min_pos_normal_for(inst)
    } else if is_f16_inst(inst) {
        Dy::pow2(-24)
    } else {
        Dy::pow2(-149)
    }
}

pub(super) fn inst_float_format(inst: &PtxInst) -> FloatFormat {
    for m in &inst.modifiers {
        match m.as_str() {
            "f64" => return FloatFormat::F64,
            "f32" => return FloatFormat::F32,
            "bf16" | "bf16x2" => return FloatFormat::Bf16,
            "f16" | "f16x2" => return FloatFormat::F16,
            _ => {}
        }
    }
    FloatFormat::F32
}

pub(super) fn ptx_float_mod_matches_dtype(inst: &PtxInst, dt: SpecDType) -> bool {
    match dt {
        SpecDType::F32 => inst.has_modifier("f32"),
        SpecDType::F16 => inst.has_modifier("f16") || inst.has_modifier("f16x2"),
        SpecDType::Bf16 => inst.has_modifier("bf16") || inst.has_modifier("bf16x2"),
        _ => false,
    }
}

/// BF16 and FP16 have the same storage width. A wrong decoder or a wrong store
/// changes the value even when the operator permits non-finite results.
pub(super) fn check_half_formats(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    line: u32,
    failures: &mut Vec<FailureDiagnostic>,
    inconclusives: &mut Vec<FailureDiagnostic>,
) {
    let diag = |code: &str, detail: String| FailureDiagnostic {
        domain: Domain::Numerics,
        code: code.to_owned(),
        line,
        message: format!("`{}` {detail}", inst.full_mnemonic()),
        witness: BTreeMap::new(),
    };
    let (expected, count) = match inst.opcode.as_str() {
        "cvt" => (
            arith::cvt_types(inst).and_then(|(_, src)| arith::ptx_narrow_packed_dtype(src)),
            1,
        ),
        "ld" | "st" => {
            let Some(site) = ctx.lowered.sites.global_sites.get(&inst.site_id) else {
                return;
            };
            let Some((dtype @ (SpecDType::F16 | SpecDType::Bf16), _)) =
                mem::spec_buffer_info(ctx.spec, &site.buf_name)
            else {
                return;
            };
            if is_float_inst(inst) && !ptx_float_mod_matches_dtype(inst, dtype) {
                failures.push(diag(
                    "FloatFormatMismatch",
                    format!("accesses buffer `{}` declared as {dtype:?}", site.buf_name),
                ));
            }
            if !site.is_store {
                return;
            }
            (Some(dtype), 1)
        }
        "abs" | "neg" | "copysign" | "add" | "sub" | "mul" | "div" | "mad" | "fma" | "max"
        | "min" | "rcp" | "rsqrt" | "sqrt" | "ex2" | "lg2" | "tanh" | "sin" | "cos" | "selp"
        | "setp" => {
            let dtype = match inst_float_format(inst) {
                FloatFormat::Bf16 => SpecDType::Bf16,
                FloatFormat::F16 => SpecDType::F16,
                _ => return,
            };
            // selp and setp may have a trailing predicate operand.
            let count = if matches!(inst.opcode.as_str(), "selp" | "setp") {
                2
            } else {
                inst.operands.len()
            };
            (Some(dtype), count)
        }
        _ => return,
    };
    let Some(expected @ (SpecDType::F16 | SpecDType::Bf16)) = expected else {
        return;
    };
    for src in inst.operands.iter().skip(1).take(count) {
        src.for_each_defined_reg(|name| {
            let actual = match st.regs.get(name) {
                Some(RegVal::Packed { dtype, .. }) if *dtype == expected => return,
                Some(RegVal::Packed { dtype, .. }) => format!("{dtype:?}"),
                Some(RegVal::Scalar { fmt, .. }) => format!("{fmt:?}"),
                Some(RegVal::Unknown) | None => {
                    inconclusives.push(diag(
                        "UnprovedFloatFormat",
                        format!("expects {expected:?} in `{name}`, register format is unknown"),
                    ));
                    return;
                }
            };
            failures.push(diag(
                "FloatFormatMismatch",
                format!("expects {expected:?} in `{name}`, got {actual}"),
            ));
        });
    }
}

pub(super) fn eval_operand_reg_val(
    op: &Operand,
    st: &BlockState,
    basis: Option<&SpecBasis>,
) -> RegVal {
    match op {
        Operand::ImmF32Bits(bits) => RegVal::Scalar {
            fmt: FloatFormat::F32,
            est: FloatInterval::from_f32_bits_with_basis(*bits, basis),
        },
        Operand::ImmF64Bits(bits) => RegVal::Scalar {
            fmt: FloatFormat::F64,
            est: FloatInterval::from_f64_bits(*bits),
        },
        // Raw integer literals are never interpreted as decoded floats.
        Operand::ImmInt(_) => RegVal::Unknown,
        Operand::Reg(r) => st.regs.get(r).cloned().unwrap_or(RegVal::Unknown),
        _ => RegVal::Unknown,
    }
}

/// Evaluates `op` as a floating-point operand matching `fmt`, failing closed to `Unknown` on
/// any register representation mismatch.
pub(super) fn eval_float_operand(
    op: &Operand,
    fmt: FloatFormat,
    st: &BlockState,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    eval_operand_reg_val(op, st, basis)
        .as_float_interval(fmt)
        .unwrap_or_else(FloatInterval::unknown)
}

/// Wraps a floating-point interval produced in `fmt` into its canonical typed `RegVal`.
pub(super) fn wrap_float_reg(fmt: FloatFormat, est: FloatInterval) -> RegVal {
    match fmt {
        FloatFormat::F32 | FloatFormat::F64 => RegVal::Scalar { fmt, est },
        FloatFormat::F16 => RegVal::Packed {
            dtype: SpecDType::F16,
            est,
        },
        FloatFormat::Bf16 => RegVal::Packed {
            dtype: SpecDType::Bf16,
            est,
        },
        _ => RegVal::Unknown,
    }
}

/// Transfers a single PTX instruction over `st`, updating `st.smem` on shared-memory writes.
pub(super) fn transfer_inst(inst: &PtxInst, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    let op = inst.opcode.as_str();

    // Side-effecting shared-memory staging operations (`st.shared`, `st.async`, `cp.async`, TMA G2S).
    if let Some(site) = ctx.lowered.sites.shared_sites.get(&inst.site_id)
        && site.is_store
    {
        mem::record_shared_store(
            inst,
            site.region_id,
            &site.byte_offset,
            site.width_bytes,
            st,
            ctx,
        );
        return;
    }
    if let Some(cp) = ctx.lowered.sites.cp_async_sites.get(&inst.site_id) {
        let span = smem_span_from_offset(
            &cp.dst_byte_offset,
            cp.dst_width_bytes,
            &ctx.lowered.var_table,
        );
        let clear_err = st.inexact_control
            || inst
                .guard
                .as_ref()
                .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));
        if let Some((dt, vr)) = mem::spec_buffer_info(ctx.spec, &cp.src_buf_name)
            && dt.is_float_or_quant()
        {
            let mut est = buffer_est(
                ctx.inputs,
                &cp.src_buf_name,
                dt,
                vr,
                ctx.spec.numerics.require_finite,
            );
            if cp.src_guard.is_some() || inst.operands.len() >= 4 {
                est =
                    FloatInterval::join(&est, &FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO));
            }
            if clear_err {
                est.err = None;
                est.ex2_pos_inf_min_ideal_exp = None;
            }
            st.smem
                .record_write(cp.dst_region_id, span, Some(dt), est, false);
        } else {
            st.smem
                .record_write(cp.dst_region_id, span, None, FloatInterval::unknown(), true);
        }
        return;
    }
    if let Some(tma) = ctx.lowered.sites.tma_sites.get(&inst.site_id) {
        if !tma.is_store {
            let span = smem_span_from_offset(
                &tma.smem_byte_offset,
                tma.tile_bytes,
                &ctx.lowered.var_table,
            );
            let clear_err = st.inexact_control
                || inst
                    .guard
                    .as_ref()
                    .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));
            if let Some((dt, vr)) = mem::spec_buffer_info(ctx.spec, &tma.buf_name)
                && dt.is_float_or_quant()
            {
                let mut est = buffer_est(
                    ctx.inputs,
                    &tma.buf_name,
                    dt,
                    vr,
                    ctx.spec.numerics.require_finite,
                );
                let oob = tma
                    .map_name
                    .as_ref()
                    .and_then(|m| ctx.launch.tensor_maps.get(m))
                    .map(|b| b.oob_fill)
                    .unwrap_or(TensorMapOobFill::Zero);
                match oob {
                    TensorMapOobFill::Zero => {
                        est = FloatInterval::join(
                            &est,
                            &FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO),
                        );
                    }
                    TensorMapOobFill::NanRequestZeroFma => {
                        est.intrinsic_nan = true;
                    }
                }
                if clear_err {
                    est.err = None;
                    est.ex2_pos_inf_min_ideal_exp = None;
                }
                st.smem
                    .record_write(tma.smem_region_id, span, Some(dt), est, false);
            } else {
                st.smem.record_write(
                    tma.smem_region_id,
                    span,
                    None,
                    FloatInterval::unknown(),
                    true,
                );
            }
        }
        return;
    }

    // `mma.sync` and Hopper `wgmma` have tuple destinations with per-register accumulator correspondence.
    if op == "mma" {
        mma::transfer_mma(inst, st, ctx);
        return;
    }
    if op == "wgmma" {
        mma::transfer_wgmma(inst, st, ctx);
        return;
    }
    if op == "setmaxnreg" {
        return;
    }

    // Track inexact floating-point predicates (`setp`, `.pred` combinators, `DualReg(_, p)`)
    // so downstream `selp` / `@%p` / `bra` soundly bound hardware-vs-ideal branch-flip discrepancy.
    if op == "setp" {
        update_setp_predicates(inst, st, ctx);
        return;
    }
    if update_pred_combinator(inst, st) {
        return;
    }

    let Some(dst_op) = inst.operands.first() else {
        return;
    };
    let dst_regs = collect_dst_reg_names(dst_op);
    if dst_regs.is_empty() {
        return;
    }

    // Track cross-lane provenance for low-precision accumulator checks.
    let is_cross_lane_src = op == "shfl"
        || (op == "ld" && ctx.lowered.sites.shared_sites.contains_key(&inst.site_id))
        || (op == "atom"
            && ctx
                .lowered
                .sites
                .atomic_sites
                .get(&inst.site_id)
                .is_some_and(|a| !a.is_global));
    if is_cross_lane_src {
        for &r in &dst_regs {
            st.from_cross_lane.insert(r.to_string());
        }
    }

    // Update integer register interval & provenance tracking in parallel.
    let computed_int = int_range::transfer_int_inst(inst, st, ctx);
    let computed_int_def = int_range::extract_int_def(inst);

    let mut new_tag: Option<SoftmaxTag> = None;
    let mut new_exp_tag: Option<ExpRangeTag> = None;
    let mut new_sq_lbs: Option<BTreeMap<String, SqLowerBound>> = None;
    let mut new_rsqrt_lbs: Option<BTreeMap<String, RsqrtSqBound>> = None;
    let min_norm = min_pos_normal_for(inst);
    let env = FloatOpEnv::from_inst(inst);
    let dst_count = dst_regs.len() as u32;
    let basis = ctx.spec_basis.as_ref();

    let mut computed = match op {
        "ld" if inst.has_modifier("const") => mem::transfer_ld_const(inst, dst_count, ctx),
        "ld" if ctx.lowered.sites.global_sites.contains_key(&inst.site_id) => {
            mem::transfer_ld_global(inst, dst_count, ctx)
        }
        "multimem"
            if inst.has_modifier("ld_reduce")
                && ctx.lowered.sites.global_sites.contains_key(&inst.site_id) =>
        {
            mem::transfer_multimem_ld_reduce(inst, dst_count, ctx)
        }
        "ld" if ctx.lowered.sites.shared_sites.contains_key(&inst.site_id) => {
            mem::transfer_ld_shared(inst, dst_count, ctx, &st.smem)
        }
        "ldmatrix" if ctx.lowered.sites.shared_sites.contains_key(&inst.site_id) => {
            mem::transfer_ldmatrix(inst, ctx, &st.smem)
        }
        "ld" if inst.has_modifier("param") => mem::transfer_ld_param(inst, ctx),
        "mov" => {
            match inst.operands.get(1) {
                Some(Operand::Reg(sr)) => {
                    if let Some(tag) = st.tags.get(sr) {
                        new_tag = Some(tag.clone());
                    }
                    if let Some(etag) = st.exp_tags.get(sr) {
                        new_exp_tag = Some(etag.clone());
                    }
                    if let Some(lbs) = st.sq_sum_lbs.get(sr) {
                        new_sq_lbs = Some(lbs.clone());
                    }
                    if let Some(lbs) = st.rsqrt_sq_lbs.get(sr) {
                        new_rsqrt_lbs = Some(lbs.clone());
                    }
                }
                Some(Operand::ImmF32Bits(bits)) => {
                    new_exp_tag = Some(ExpRangeTag::ConstF32(*bits));
                }
                _ => {}
            }
            inst.operands
                .get(1)
                .map_or(RegVal::Unknown, |src| eval_operand_reg_val(src, st, basis))
        }
        "cvt" => arith::transfer_cvt(inst, st, ctx, &mut new_tag, &mut new_exp_tag),
        "copysign" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_copysign(inst, st, env.fmt, basis))
        }
        "abs" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_abs(inst, st, env.fmt, env.ftz, basis),
        ),
        "neg" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_neg(inst, st, env.fmt, env.ftz, basis, &mut new_exp_tag),
        ),
        "min" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_minmax(inst, st, env.fmt, false, basis),
        ),
        "max" if is_float_inst(inst) => {
            let mut est = arith::transfer_max(inst, st, env.fmt, basis, &mut new_tag);
            // The paged MMA proof establishes that lane 0 of each four-lane
            // row contributes column 0 (iv < length) through both butterflies.
            // Discard only the exact -Inf mask, never overflow or NaN flags.
            if ctx.nonempty_tile_max == Some(inst.site_id)
                && est.finite_range.is_some()
                && !est.may_be_nan()
                && !est.overflow_neg_inf
            {
                est.intrinsic_neg_inf = false;
            }
            wrap_float_reg(env.fmt, est)
        }
        "sub" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_sub(inst, st, env, basis, &mut new_tag, &mut new_exp_tag),
        ),
        "add" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_add(
                inst,
                st,
                env,
                ctx,
                &mut new_tag,
                &mut new_sq_lbs,
                &mut new_exp_tag,
            ),
        ),
        "mul" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_mul(inst, st, env, min_norm, ctx, &mut new_tag, &mut new_sq_lbs),
        ),
        "fma" | "mad" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_fma(
                inst,
                st,
                env,
                min_norm,
                ctx,
                &mut new_sq_lbs,
                &mut new_exp_tag,
            ),
        ),
        "div" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_div(inst, st, env, basis, &mut new_tag),
        ),
        "rcp" => wrap_float_reg(
            env.fmt,
            arith::transfer_rcp(inst, st, env, basis, &mut new_tag),
        ),
        "sqrt" => wrap_float_reg(env.fmt, arith::transfer_sqrt(inst, st, env, basis)),
        "rsqrt" => wrap_float_reg(
            env.fmt,
            arith::transfer_rsqrt(inst, st, env.fmt, env.ftz, basis, &mut new_rsqrt_lbs),
        ),
        "ex2" => wrap_float_reg(
            env.fmt,
            arith::transfer_ex2(
                inst,
                st,
                env.fmt,
                env.ftz,
                basis,
                &mut new_tag,
                &mut new_exp_tag,
            ),
        ),
        "lg2" => wrap_float_reg(
            env.fmt,
            arith::transfer_lg2(inst, st, env.fmt, env.ftz, basis),
        ),
        "tanh" => wrap_float_reg(
            env.fmt,
            arith::transfer_tanh(inst, st, env.fmt, env.ftz, basis),
        ),
        "sin" | "cos" => wrap_float_reg(env.fmt, arith::transfer_trig(inst, st, env.fmt, basis)),
        "shfl" => transfer_shfl(inst, st, basis, &mut new_tag),
        "selp" => match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                let va = eval_operand_reg_val(a, st, basis);
                let vb = eval_operand_reg_val(b, st, basis);
                let joined = RegVal::join(&va, &vb);
                let pred_inexact = inst
                    .operands
                    .get(3)
                    .is_some_and(|p| operand_is_inexact_pred(p, &st.inexact_preds));
                if pred_inexact {
                    add_branch_flip_discrepancy(&va, &vb, joined)
                } else {
                    joined
                }
            }
            _ => RegVal::Unknown,
        },
        "xor" | "and" | "or" | "shl" | "shr" => {
            arith::transfer_bitwise_float_idiom(inst, st, basis, &mut new_exp_tag)
        }
        _ => RegVal::Unknown,
    };

    if st.inexact_control {
        computed.clear_err();
        new_tag = None;
        new_exp_tag = None;
        new_sq_lbs = None;
        new_rsqrt_lbs = None;
    }

    let guard_inexact = inst
        .guard
        .as_ref()
        .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));

    let issued_magic_id = if matches!(op, "fma" | "mad")
        && let Some(ExpRangeTag::MagicExpInt { magic_id, .. }) = &new_exp_tag
    {
        Some(*magic_id)
    } else {
        None
    };

    for &r in &dst_regs {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        invalidate_stale_exp_tags(&mut st.exp_tags, r, issued_magic_id);
        invalidate_stale_sq_lbs(&mut st.sq_sum_lbs, &mut st.rsqrt_sq_lbs, r);
        st.int_defs.retain(|k, def| k != r && def.src_reg() != r);
        st.int_preds.retain(|_, cmp| cmp.reg != r);
        if inst.guard.is_some() {
            let prev = st.regs.get(r).cloned().unwrap_or(RegVal::Unknown);
            let joined = RegVal::join(&prev, &computed);
            let mut final_val = if guard_inexact {
                add_branch_flip_discrepancy(&prev, &computed, joined)
            } else {
                joined
            };
            if st.inexact_control {
                final_val.clear_err();
            }
            st.regs.insert(r.to_string(), final_val);
            st.tags.remove(r);
            st.exp_tags.remove(r);
            match (st.int_ranges.get(r).copied(), computed_int) {
                (Some(pi), Some(ci)) => {
                    st.int_ranges.insert(r.to_string(), IntRange::join(pi, ci));
                }
                _ => {
                    st.int_ranges.remove(r);
                }
            }
        } else {
            st.regs.insert(r.to_string(), computed.clone());
            match &new_tag {
                Some(tag) => {
                    st.tags.insert(r.to_string(), tag.clone());
                }
                None => {
                    st.tags.remove(r);
                }
            }
            match &new_exp_tag {
                Some(etag) if !etag.references_reg(r) => {
                    st.exp_tags.insert(r.to_string(), etag.clone());
                }
                _ => {
                    st.exp_tags.remove(r);
                }
            }
            if let Some(lbs) = &new_sq_lbs
                && !lbs.is_empty()
            {
                let mut filtered = lbs.clone();
                filtered.remove(r);
                if !filtered.is_empty() {
                    st.sq_sum_lbs.insert(r.to_string(), filtered);
                }
            }
            if let Some(lbs) = &new_rsqrt_lbs
                && !lbs.is_empty()
            {
                let mut filtered = lbs.clone();
                filtered.remove(r);
                if !filtered.is_empty() {
                    st.rsqrt_sq_lbs.insert(r.to_string(), filtered);
                }
            }
            if let Some(ci) = computed_int {
                st.int_ranges.insert(r.to_string(), ci);
            } else {
                st.int_ranges.remove(r);
            }
            if let Some(ref def) = computed_int_def
                && def.src_reg() != r
            {
                st.int_defs.insert(r.to_string(), def.clone());
            }
        }
    }
}

fn operand_is_inexact_pred(op: &Operand, inexact_preds: &BTreeSet<String>) -> bool {
    match op {
        Operand::Reg(r) | Operand::Ident(r) => {
            let name = r.strip_prefix('!').unwrap_or(r);
            inexact_preds.contains(name)
        }
        _ => false,
    }
}

fn update_setp_predicates(inst: &PtxInst, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    let Some(dst_op) = inst.operands.first() else {
        return;
    };
    let mut preds = Vec::new();
    dst_op.for_each_defined_reg(|p| preds.push(p));
    if preds.is_empty() {
        return;
    }
    let guard_inexact = inst
        .guard
        .as_ref()
        .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));
    let extra_pred_inexact = inst
        .operands
        .get(3)
        .is_some_and(|p| operand_is_inexact_pred(p, &st.inexact_preds));
    let src_inexact = if is_float_inst(inst) {
        let fmt = inst_float_format(inst);
        let ftz = inst.has_modifier("ftz");
        let basis = ctx.spec_basis.as_ref();
        match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                let ba = eval_float_operand(a, fmt, st, basis).apply_input_ftz(fmt, ftz);
                let bb = eval_float_operand(b, fmt, st, basis).apply_input_ftz(fmt, ftz);
                let both_exact = ba.is_strictly_finite()
                    && bb.is_strictly_finite()
                    && ba.err.is_some_and(|e| e.max_abs_err.is_zero())
                    && bb.err.is_some_and(|e| e.max_abs_err.is_zero());
                let disjoint = if let (Some((alo, ahi)), Some((blo, bhi)), Some(ea), Some(eb)) =
                    (ba.finite_range, bb.finite_range, ba.err, bb.err)
                {
                    let a_lo = alo.min(ea.ideal_lo);
                    let a_hi = ahi.max(ea.ideal_hi);
                    let b_lo = blo.min(eb.ideal_lo);
                    let b_hi = bhi.max(eb.ideal_hi);
                    ba.is_strictly_finite()
                        && bb.is_strictly_finite()
                        && (a_hi < b_lo || b_hi < a_lo)
                } else {
                    false
                };
                !(both_exact || disjoint)
            }
            _ => true,
        }
    } else {
        false
    };
    let int_cmp = int_range::extract_int_setp_cmp(inst);
    let inexact = st.inexact_control || src_inexact || guard_inexact || extra_pred_inexact;
    for p in preds {
        if inexact {
            st.inexact_preds.insert(p.to_string());
        } else if inst.guard.is_none() {
            st.inexact_preds.remove(p);
        }
        if let Some(ref cmp) = int_cmp {
            st.int_preds.insert(p.to_string(), cmp.clone());
        } else {
            st.int_preds.remove(p);
        }
    }
}

/// Propagates inexact predicate taint across `.pred` combinators (`and`, `or`, `xor`, `not`,
/// `mov`, `selp`, `vote`) and `DualReg(_, p)` predicate destinations.
/// Returns `true` iff `inst` is a pure `.pred` instruction fully handled here.
fn update_pred_combinator(inst: &PtxInst, st: &mut BlockState) -> bool {
    let op = inst.opcode.as_str();
    let guard_inexact = inst
        .guard
        .as_ref()
        .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));
    let src_pred_inexact = inst
        .operands
        .iter()
        .skip(1)
        .any(|o| operand_is_inexact_pred(o, &st.inexact_preds));
    let inexact = st.inexact_control || guard_inexact || src_pred_inexact;

    if inst.has_modifier("pred")
        && matches!(op, "and" | "or" | "xor" | "not" | "mov" | "selp" | "vote")
    {
        let mut dst_preds = Vec::new();
        if let Some(dst_op) = inst.operands.first() {
            dst_op.for_each_defined_reg(|p| dst_preds.push(p));
        }
        for p in dst_preds {
            if inexact {
                st.inexact_preds.insert(p.to_string());
            } else if inst.guard.is_none() {
                st.inexact_preds.remove(p);
            }
            let forwarded = if inst.guard.is_none()
                && let Some(Operand::Reg(src_p)) = inst.operands.get(1)
                && let Some(src_cmp) = st.int_preds.get(src_p).cloned()
            {
                match op {
                    "not" => Some(src_cmp.negated()),
                    "mov" => Some(src_cmp),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(fc) = forwarded {
                st.int_preds.insert(p.to_string(), fc);
            } else {
                st.int_preds.remove(p);
            }
        }
        return true;
    }

    if let Some(Operand::DualReg(_, p)) = inst.operands.first()
        && p != "_"
    {
        if inexact {
            st.inexact_preds.insert(p.clone());
        } else if inst.guard.is_none() {
            st.inexact_preds.remove(p);
        }
    }
    false
}

fn reg_val_est(rv: &RegVal) -> Option<&FloatInterval> {
    match rv {
        RegVal::Scalar { est, .. } | RegVal::Packed { est, .. } => Some(est),
        RegVal::Unknown => None,
    }
}

/// Replaces `joined.err` with a sound pure-additive envelope covering all four `(hw, ideal)`
/// branch combinations when a `selp` or `@%p` write depends on an inexact floating-point predicate.
pub(super) fn add_branch_flip_discrepancy(a: &RegVal, b: &RegVal, mut joined: RegVal) -> RegVal {
    let flipped_env = match (reg_val_est(a), reg_val_est(b)) {
        (Some(ea), Some(eb)) if ea.is_strictly_finite() && eb.is_strictly_finite() => {
            if let (Some((alo, ahi)), Some((blo, bhi)), Some(erra), Some(errb)) =
                (ea.finite_range, eb.finite_range, ea.err, eb.err)
            {
                let flip_ab =
                    dy_abs_diff_up(ahi, errb.ideal_lo).max(dy_abs_diff_up(alo, errb.ideal_hi));
                let flip_ba =
                    dy_abs_diff_up(bhi, erra.ideal_lo).max(dy_abs_diff_up(blo, erra.ideal_hi));
                let worst = erra
                    .max_abs_err
                    .max(errb.max_abs_err)
                    .max(flip_ab)
                    .max(flip_ba);
                Some(
                    ErrorEnvelope {
                        ideal_lo: erra.ideal_lo.min(errb.ideal_lo),
                        ideal_hi: erra.ideal_hi.max(errb.ideal_hi),
                        mag_lo: erra.mag_lo.min(errb.mag_lo),
                        mag_hi: erra.mag_hi.max(errb.mag_hi),
                        exact_rel: Dy::ZERO,
                        exact_abs: worst,
                        mag_rel: Dy::ZERO,
                        mag_abs: worst,
                        max_abs_err: worst,
                    }
                    .tighten(),
                )
            } else {
                None
            }
        }
        _ => None,
    };
    match &mut joined {
        RegVal::Scalar { est, .. } | RegVal::Packed { est, .. } => {
            est.err = flipped_env;
        }
        RegVal::Unknown => {}
    }
    joined
}

fn transfer_shfl(
    inst: &PtxInst,
    st: &BlockState,
    basis: Option<&SpecBasis>,
    new_tag: &mut Option<SoftmaxTag>,
) -> RegVal {
    if inst.has_modifier("bfly")
        && let (
            Some(Operand::Reg(sr)),
            Some(Operand::ImmInt(bval)),
            Some(Operand::ImmInt(cval)),
            Some(Operand::ImmInt(mask)),
        ) = (
            inst.operands.get(1),
            inst.operands.get(2),
            inst.operands.get(3),
            inst.operands.get(4),
        )
        && matches!(*bval, 1 | 2 | 4 | 8 | 16)
        && (*cval & 0x1f) == 31
        && ((*cval >> 8) & 0x1f) == 0
        && (*mask as u32) == 0xffff_ffff
    {
        *new_tag = Some(SoftmaxTag::ShflBfly {
            src_reg: sr.clone(),
            xor_mask: *bval as u32,
        });
    }
    inst.operands
        .get(1)
        .map_or(RegVal::Unknown, |o| eval_operand_reg_val(o, st, basis))
}
