//! Tensor Core `mma.sync` transfer functions and unrounded K-term dot-product evaluation.

use super::arith::{eval_real_add_unrounded, eval_real_mul_unrounded};
use super::{
    TransferCtx, add_branch_flip_discrepancy, eval_float_operand, eval_operand_reg_val,
    smem_span_from_offset, wrap_float_reg,
};
use crate::hw_numerics::{
    Dy, FloatFormat, FloatRoundMode, MAX_MANTISSA_BITS, mma_step_error_for_arch,
    mma_subnormal_anchor_abs_for_arch, sm90_wgmma_step_error, wgmma_subnormal_anchor_abs,
};
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst, WgmmaDescriptor};
use crate::spec::SpecDType;
use crate::verify::functional::basis::SpecBasis;
use crate::verify::numerics::domain::{
    BlockState, FloatInterval, IntRange, RegVal, invalidate_stale_sq_lbs, range_abs_max,
    range_abs_min,
};
use crate::verify::numerics::error::{err_mma_dot_scale, err_mma_step};
use crate::verify::numerics::softmax::invalidate_stale_softmax_tags;
use verikernel_core::ir::{DType, MmaKind, TargetArch, WgmmaInputKind, WgmmaKind};

fn mma_operand_dtypes_and_k(kind: MmaKind) -> (SpecDType, SpecDType, Option<SpecDType>, i64) {
    match kind {
        MmaKind::M16N8K16Bf16 => (SpecDType::Bf16, SpecDType::Bf16, None, 16i64),
        MmaKind::M16N8K16F16 => (SpecDType::F16, SpecDType::F16, None, 16i64),
        MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => (
            if a_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            if b_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            None,
            32i64,
        ),
        MmaKind::M16N8K32MxFp8 => (
            SpecDType::E4m3,
            SpecDType::E4m3,
            Some(SpecDType::Ue8m0),
            32i64,
        ),
        MmaKind::M16N8K64NvFp4 => (
            SpecDType::E2m1x2,
            SpecDType::E2m1x2,
            Some(SpecDType::Ue4m3),
            64i64,
        ),
    }
}

fn wgmma_operand_dtypes_and_k(kind: WgmmaKind) -> (SpecDType, SpecDType, i64) {
    match kind.input {
        WgmmaInputKind::Bf16 => (SpecDType::Bf16, SpecDType::Bf16, 16i64),
        WgmmaInputKind::F16 => (SpecDType::F16, SpecDType::F16, 16i64),
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => (
            if a_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            if b_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            32i64,
        ),
    }
}

fn negate_interval_if(mut est: FloatInterval, neg: bool) -> FloatInterval {
    if !neg {
        return est;
    }
    est.finite_range = est.finite_range.map(|(lo, hi)| (hi.neg(), lo.neg()));
    std::mem::swap(&mut est.intrinsic_pos_inf, &mut est.intrinsic_neg_inf);
    std::mem::swap(&mut est.overflow_pos_inf, &mut est.overflow_neg_inf);
    est.err = est
        .err
        .map(|e| crate::verify::numerics::error::ErrorEnvelope {
            ideal_lo: e.ideal_hi.neg(),
            ideal_hi: e.ideal_lo.neg(),
            ..e
        });
    est
}

/// Evaluates the exact unrounded K-term dot-product interval `sum_{k=0..K-1} a_k * b_k (* sfa * sfb)`
/// for `inst`, requiring exact packed `RegVal::Packed` dtype matches on `A`, `B`, `sfa`, and `sfb`.
pub(in super::super) fn eval_mma_dot_unrounded(
    inst: &PtxInst,
    kind: MmaKind,
    st: &BlockState,
) -> Option<FloatInterval> {
    let (exp_a, exp_b, exp_scale, k_len) = mma_operand_dtypes_and_k(kind);
    let a_est = extract_mma_packed_tuple(inst.operands.get(1), exp_a, st)?;
    let b_est = extract_mma_packed_tuple(inst.operands.get(2), exp_b, st)?;
    let mut prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &a_est, &b_est);

    if let Some(sdt) = exp_scale {
        let sa = extract_mma_packed_operand(inst.operands.get(4), sdt, st)?;
        let sb = extract_mma_packed_operand(inst.operands.get(6), sdt, st)?;
        let s_prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &sa, &sb);
        prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &prod, &s_prod);
    }

    let prod_err = prod.err;
    let k_est = FloatInterval::finite_interval(Dy::from_int(k_len), Dy::from_int(k_len));
    let mut dot = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &prod, &k_est);
    dot.err = prod_err.map(|pe| err_mma_dot_scale(pe, k_len));
    Some(dot)
}

/// Computes the extra Tensor Core subnormal alignment anchor error for `inst` from its `A`/`B`/scale ranges.
pub(in super::super) fn eval_mma_subnormal_abs(
    inst: &PtxInst,
    arch: TargetArch,
    kind: MmaKind,
    out_is_f16: bool,
    st: &BlockState,
) -> Dy {
    let (exp_a, exp_b, exp_scale, _) = mma_operand_dtypes_and_k(kind);
    let (Some(a_est), Some(b_est)) = (
        extract_mma_packed_tuple(inst.operands.get(1), exp_a, st),
        extract_mma_packed_tuple(inst.operands.get(2), exp_b, st),
    ) else {
        return Dy::ZERO;
    };
    let (Some((alo, ahi)), Some((blo, bhi))) = (a_est.finite_range, b_est.finite_range) else {
        return Dy::ZERO;
    };
    let scale_prod_hi = if let Some(sdt) = exp_scale {
        match (
            extract_mma_packed_operand(inst.operands.get(4), sdt, st).and_then(|e| e.finite_range),
            extract_mma_packed_operand(inst.operands.get(6), sdt, st).and_then(|e| e.finite_range),
        ) {
            (Some((salo, sahi)), Some((sblo, sbhi))) => {
                range_abs_max(salo, sahi).mul_up(range_abs_max(sblo, sbhi))
            }
            _ => return Dy::ZERO,
        }
    } else {
        Dy::ONE
    };
    mma_subnormal_anchor_abs_for_arch(
        arch,
        kind,
        out_is_f16,
        range_abs_min(alo, ahi),
        range_abs_max(alo, ahi),
        range_abs_min(blo, bhi),
        range_abs_max(blo, bhi),
        scale_prod_hi,
    )
}

fn eval_wgmma_ab_intervals(
    inst: &PtxInst,
    desc: &WgmmaDescriptor,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Option<(FloatInterval, FloatInterval, i64)> {
    let (exp_a, exp_b, k_len) = wgmma_operand_dtypes_and_k(desc.kind);
    let site = ctx.lowered.sites.wgmma_sites.get(&inst.site_id)?;
    let neg_a = matches!(inst.operands.get(4), Some(Operand::ImmInt(v)) if *v < 0);
    let neg_b = matches!(inst.operands.get(5), Some(Operand::ImmInt(v)) if *v < 0);
    let a_est = if desc.a_in_regs {
        extract_mma_packed_tuple(inst.operands.get(1), exp_a, st)?
    } else {
        let rid = site.a_region_id?;
        let off = site.a_byte_offset.as_ref()?;
        let span = smem_span_from_offset(off, site.a_sbo_bytes.max(32));
        let (dt, est) = st
            .smem
            .read_verified(rid, span, ctx.verified_smem_regions)?;
        if dt != exp_a {
            return None;
        }
        est
    };
    let b_span = smem_span_from_offset(&site.b_byte_offset, site.b_sbo_bytes.max(32));
    let (b_dt, b_est) =
        st.smem
            .read_verified(site.b_region_id, b_span, ctx.verified_smem_regions)?;
    if b_dt != exp_b {
        return None;
    }
    Some((
        negate_interval_if(a_est, neg_a),
        negate_interval_if(b_est, neg_b),
        k_len,
    ))
}

pub(in super::super) fn eval_wgmma_dot_unrounded(
    inst: &PtxInst,
    desc: &WgmmaDescriptor,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Option<FloatInterval> {
    let (a_est, b_est, k_len) = eval_wgmma_ab_intervals(inst, desc, st, ctx)?;
    let prod = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &a_est, &b_est);
    let prod_err = prod.err;
    let k_est = FloatInterval::finite_interval(Dy::from_int(k_len), Dy::from_int(k_len));
    let mut dot = eval_real_mul_unrounded(&Operand::Discard, &Operand::ImmInt(0), &prod, &k_est);
    dot.err = prod_err.map(|pe| err_mma_dot_scale(pe, k_len));
    Some(dot)
}

pub(in super::super) fn eval_wgmma_subnormal_abs(
    inst: &PtxInst,
    desc: &WgmmaDescriptor,
    out_is_f16: bool,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Dy {
    let Some((a_est, b_est, _)) = eval_wgmma_ab_intervals(inst, desc, st, ctx) else {
        return Dy::ZERO;
    };
    let (Some((alo, ahi)), Some((blo, bhi))) = (a_est.finite_range, b_est.finite_range) else {
        return Dy::ZERO;
    };
    wgmma_subnormal_anchor_abs(
        desc.kind,
        out_is_f16,
        range_abs_min(alo, ahi),
        range_abs_max(alo, ahi),
        range_abs_min(blo, bhi),
        range_abs_max(blo, bhi),
    )
}

pub(super) fn transfer_mma(inst: &PtxInst, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    let Some(Operand::Tuple(d_ops)) = inst.operands.first() else {
        return;
    };
    let d_regs: Vec<&str> = d_ops
        .iter()
        .filter_map(|o| match o {
            Operand::Reg(r) if r != "_" => Some(r.as_str()),
            _ => None,
        })
        .collect();
    if d_regs.is_empty() {
        return;
    }

    let Ok(desc) = MmaDescriptor::parse(inst) else {
        for &r in &d_regs {
            invalidate_stale_softmax_tags(&mut st.tags, r);
            invalidate_stale_sq_lbs(&mut st.sq_sum_lbs, &mut st.rsqrt_sq_lbs, r);
            st.regs.insert(r.to_string(), RegVal::Unknown);
            st.tags.remove(r);
            st.int_ranges.remove(r);
        }
        return;
    };
    let kind = desc.kind;
    let out_is_f16 = desc.d_dtype == DType::F16;

    let arch = ctx.lowered.launch_contract.target_sm;
    let basis = ctx.spec_basis.as_ref();
    let dot_opt = eval_mma_dot_unrounded(inst, kind, st);
    let sub_abs = eval_mma_subnormal_abs(inst, arch, kind, out_is_f16, st);
    let c_ests: Vec<FloatInterval> = match inst.operands.get(3) {
        Some(Operand::Tuple(c_ops)) => c_ops
            .iter()
            .map(|c_op| {
                if out_is_f16 {
                    eval_f16_mma_accum_operand(c_op, st, basis)
                } else {
                    eval_float_operand(c_op, FloatFormat::F32, st, basis)
                }
            })
            .collect(),
        _ => Vec::new(),
    };

    let out_fmt = if out_is_f16 {
        FloatFormat::F16
    } else {
        FloatFormat::F32
    };
    let (step_rel, step_abs) = mma_step_error_for_arch(arch, kind, out_is_f16);
    let step_abs_eff = step_abs.add_up(sub_abs).cap_up(MAX_MANTISSA_BITS);

    let mut new_vals = Vec::with_capacity(d_regs.len());
    for idx in 0..d_regs.len() {
        let reg_val = if let Some(dot) = &dot_opt {
            let c_est = c_ests
                .get(idx)
                .cloned()
                .unwrap_or_else(FloatInterval::unknown);
            let mut sum = eval_real_add_unrounded(dot, &c_est);
            // Add hardware BFMA truncation & rounding slack using PRE-cancellation magnitude
            // (`|dot|_max + |c|_max`) plus subnormal anchor slack (`sub_abs`).
            if let Some((lo, hi)) = sum.finite_range {
                let dot_mag = dot
                    .finite_range
                    .map_or(Dy::ZERO, |(dl, dh)| range_abs_max(dl, dh));
                let c_mag = c_est
                    .finite_range
                    .map_or(Dy::ZERO, |(cl, ch)| range_abs_max(cl, ch));
                let pre_cancel_mag = dot_mag.add_up(c_mag).max(range_abs_max(lo, hi));
                let slack = pre_cancel_mag.mul_up(step_rel).add_up(step_abs_eff);
                sum.finite_range = Some((
                    lo.sub_down(slack).cap_down(MAX_MANTISSA_BITS),
                    hi.add_up(slack).cap_up(MAX_MANTISSA_BITS),
                ));
            }
            let same_sign_terms = match (dot.err, c_est.err) {
                (Some(de), Some(ce)) => {
                    de.is_cancellation_free_sign_definite()
                        && ce.is_cancellation_free_sign_definite()
                        && ((de.ideal_lo >= Dy::ZERO && ce.ideal_lo >= Dy::ZERO)
                            || (de.ideal_hi <= Dy::ZERO && ce.ideal_hi <= Dy::ZERO))
                }
                _ => false,
            };
            sum.err = sum
                .err
                .map(|se| err_mma_step(se, step_rel, step_abs_eff, same_sign_terms));
            // Exponent > emax overflows to +/-Inf on both `HMMA.F32` (RZ) and `HMMA.F16` (RNE).
            let out = sum.clamp_to_format_overflow(out_fmt, FloatRoundMode::Rn, false);
            wrap_float_reg(out_fmt, out)
        } else {
            RegVal::Unknown
        };
        new_vals.push(reg_val);
    }

    let guard_inexact = inst
        .guard
        .as_ref()
        .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));

    for (&r, mut val) in d_regs.iter().zip(new_vals) {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        invalidate_stale_sq_lbs(&mut st.sq_sum_lbs, &mut st.rsqrt_sq_lbs, r);
        if st.inexact_control {
            val.clear_err();
        }
        if inst.guard.is_some() {
            let prev = st.regs.get(r).cloned().unwrap_or(RegVal::Unknown);
            let joined = RegVal::join(&prev, &val);
            let mut final_val = if guard_inexact {
                add_branch_flip_discrepancy(&prev, &val, joined)
            } else {
                joined
            };
            if st.inexact_control {
                final_val.clear_err();
            }
            st.regs.insert(r.to_string(), final_val);
        } else {
            st.regs.insert(r.to_string(), val);
        }
        st.tags.remove(r);
        st.int_ranges.remove(r);
    }
}

pub(super) fn transfer_wgmma(inst: &PtxInst, st: &mut BlockState, ctx: &TransferCtx<'_>) {
    if !inst.has_modifier("mma_async") {
        return;
    }
    let Some(Operand::Tuple(d_ops)) = inst.operands.first() else {
        return;
    };
    let d_regs: Vec<&str> = d_ops
        .iter()
        .filter_map(|o| match o {
            Operand::Reg(r) if r != "_" => Some(r.as_str()),
            _ => None,
        })
        .collect();
    if d_regs.is_empty() {
        return;
    }
    let Ok(desc) = WgmmaDescriptor::parse(inst) else {
        for &r in &d_regs {
            invalidate_stale_softmax_tags(&mut st.tags, r);
            invalidate_stale_sq_lbs(&mut st.sq_sum_lbs, &mut st.rsqrt_sq_lbs, r);
            st.regs.insert(r.to_string(), RegVal::Unknown);
            st.tags.remove(r);
            st.int_ranges.remove(r);
        }
        return;
    };
    let out_is_f16 = desc.d_dtype == DType::F16;
    let out_fmt = if out_is_f16 {
        FloatFormat::F16
    } else {
        FloatFormat::F32
    };
    let basis = ctx.spec_basis.as_ref();
    let dot_opt = eval_wgmma_dot_unrounded(inst, &desc, st, ctx);
    let sub_abs = eval_wgmma_subnormal_abs(inst, &desc, out_is_f16, st, ctx);
    let scale_d_zero = match inst.operands.get(3) {
        Some(Operand::ImmInt(0)) => true,
        Some(Operand::Reg(r)) => st.int_ranges.get(r) == Some(&IntRange { lo: 0, hi: 0 }),
        _ => false,
    };
    let (step_rel, step_abs) = sm90_wgmma_step_error(desc.kind, out_is_f16);
    let step_abs_eff = step_abs.add_up(sub_abs).cap_up(MAX_MANTISSA_BITS);

    let mut new_vals = Vec::with_capacity(d_regs.len());
    for (idx, d_op) in d_ops.iter().enumerate() {
        if idx >= d_regs.len() {
            break;
        }
        let reg_val = if let Some(dot) = &dot_opt {
            let c_est = if scale_d_zero {
                FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO)
            } else if out_is_f16 {
                eval_f16_mma_accum_operand(d_op, st, basis)
            } else {
                eval_float_operand(d_op, FloatFormat::F32, st, basis)
            };
            let mut sum = eval_real_add_unrounded(dot, &c_est);
            if let Some((lo, hi)) = sum.finite_range {
                let dot_mag = dot
                    .finite_range
                    .map_or(Dy::ZERO, |(dl, dh)| range_abs_max(dl, dh));
                let c_mag = c_est
                    .finite_range
                    .map_or(Dy::ZERO, |(cl, ch)| range_abs_max(cl, ch));
                let pre_cancel_mag = dot_mag.add_up(c_mag).max(range_abs_max(lo, hi));
                let slack = pre_cancel_mag.mul_up(step_rel).add_up(step_abs_eff);
                sum.finite_range = Some((
                    lo.sub_down(slack).cap_down(MAX_MANTISSA_BITS),
                    hi.add_up(slack).cap_up(MAX_MANTISSA_BITS),
                ));
            }
            let same_sign_terms = match (dot.err, c_est.err) {
                (Some(de), Some(ce)) => {
                    de.is_cancellation_free_sign_definite()
                        && ce.is_cancellation_free_sign_definite()
                        && ((de.ideal_lo >= Dy::ZERO && ce.ideal_lo >= Dy::ZERO)
                            || (de.ideal_hi <= Dy::ZERO && ce.ideal_hi <= Dy::ZERO))
                }
                _ => false,
            };
            sum.err = sum
                .err
                .map(|se| err_mma_step(se, step_rel, step_abs_eff, same_sign_terms));
            let out = sum.clamp_to_format_overflow(out_fmt, FloatRoundMode::Rn, false);
            wrap_float_reg(out_fmt, out)
        } else {
            RegVal::Unknown
        };
        new_vals.push(reg_val);
    }

    let guard_inexact = inst
        .guard
        .as_ref()
        .is_some_and(|g| st.inexact_preds.contains(&g.pred_reg));

    for (&r, mut val) in d_regs.iter().zip(new_vals) {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        invalidate_stale_sq_lbs(&mut st.sq_sum_lbs, &mut st.rsqrt_sq_lbs, r);
        if st.inexact_control {
            val.clear_err();
        }
        if inst.guard.is_some() {
            let prev = st.regs.get(r).cloned().unwrap_or(RegVal::Unknown);
            let joined = RegVal::join(&prev, &val);
            let mut final_val = if guard_inexact {
                add_branch_flip_discrepancy(&prev, &val, joined)
            } else {
                joined
            };
            if st.inexact_control {
                final_val.clear_err();
            }
            st.regs.insert(r.to_string(), final_val);
        } else {
            st.regs.insert(r.to_string(), val);
        }
        st.tags.remove(r);
        st.int_ranges.remove(r);
    }
}

fn eval_f16_mma_accum_operand(
    c_op: &Operand,
    st: &BlockState,
    basis: Option<&SpecBasis>,
) -> FloatInterval {
    match eval_operand_reg_val(c_op, st, basis) {
        RegVal::Packed {
            dtype: SpecDType::F16,
            est,
        } => est,
        _ => match c_op {
            Operand::Reg(r) if st.int_ranges.get(r) == Some(&IntRange { lo: 0, hi: 0 }) => {
                FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO)
            }
            Operand::ImmInt(0) => FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO),
            _ => FloatInterval::unknown(),
        },
    }
}

fn extract_mma_packed_tuple(
    op: Option<&Operand>,
    expected: SpecDType,
    st: &BlockState,
) -> Option<FloatInterval> {
    let Operand::Tuple(items) = op? else {
        return None;
    };
    let mut acc: Option<FloatInterval> = None;
    for item in items {
        let est = extract_mma_packed_operand(Some(item), expected, st)?;
        acc = Some(match acc {
            None => est,
            Some(prev) => FloatInterval::join(&prev, &est),
        });
    }
    acc
}

fn extract_mma_packed_operand(
    op: Option<&Operand>,
    expected: SpecDType,
    st: &BlockState,
) -> Option<FloatInterval> {
    match eval_operand_reg_val(op?, st, None) {
        RegVal::Packed { dtype, est } if dtype == expected => Some(est),
        _ => None,
    }
}
