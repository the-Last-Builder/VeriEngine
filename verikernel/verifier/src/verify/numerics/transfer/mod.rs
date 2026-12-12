//! Outward-rounded dyadic PTX instruction transfer functions consuming `crate::hw_numerics`.

mod arith;
mod int_range;
mod mem;
mod mma;

pub(super) use arith::{
    eval_minmax_est, eval_real_mul_unrounded, online_softmax_l_init_valid, prob_covers_max_of,
};
pub(super) use mem::{extract_global_store_value, smem_span_from_offset, spec_float_param_est};
pub(super) use mma::{detect_mma_kind, eval_mma_dot_unrounded};

use super::domain::{
    BlockState, FloatInterval, IntRange, RegVal, SoftmaxTag, invalidate_stale_softmax_tags,
    min_pos_normal_f16, min_pos_normal_f32,
};
use crate::hw_numerics::{Dy, FloatFormat, FloatRoundMode};
use crate::ptx::ast::{Operand, PtxInst};
use crate::ptx::lower::LoweredKernel;
use crate::spec::{LaunchBinding, OpSpec, SpecDType, TensorMapOobFill};
use std::collections::{BTreeMap, BTreeSet};

/// Context shared by instruction transfer functions across CFG and loop passes.
pub(super) struct TransferCtx<'a> {
    pub(super) lowered: &'a LoweredKernel,
    pub(super) spec: &'a OpSpec,
    pub(super) launch: &'a LaunchBinding,
    pub(super) verified_smem_regions: &'a BTreeSet<u32>,
    pub(super) const_tables: BTreeMap<String, RegVal>,
}

impl<'a> TransferCtx<'a> {
    pub(super) fn new(
        lowered: &'a LoweredKernel,
        spec: &'a OpSpec,
        launch: &'a LaunchBinding,
        verified_smem_regions: &'a BTreeSet<u32>,
    ) -> Self {
        let const_tables = mem::build_const_table_summaries(&lowered.data_decls);
        Self {
            lowered,
            spec,
            launch,
            verified_smem_regions,
            const_tables,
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
            rmode: inst_round_mode(inst),
            ftz: inst.has_modifier("ftz"),
        }
    }
}

/// Extracts all non-discard destination register names written by an instruction's first operand.
pub(super) fn collect_dst_reg_names(op: &Operand) -> Vec<&str> {
    let mut out = Vec::new();
    match op {
        Operand::Reg(r) if r != "_" => out.push(r.as_str()),
        Operand::DualReg(r, _) if r != "_" => out.push(r.as_str()),
        Operand::Tuple(items) => {
            for it in items {
                if let Operand::Reg(r) = it
                    && r != "_"
                {
                    out.push(r.as_str());
                }
            }
        }
        _ => {}
    }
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

pub(super) fn inst_round_mode(inst: &PtxInst) -> FloatRoundMode {
    for m in &inst.modifiers {
        match m.as_str() {
            "rz" | "rzi" => return FloatRoundMode::Rz,
            "rm" | "rmi" => return FloatRoundMode::Rm,
            "rp" | "rpi" => return FloatRoundMode::Rp,
            "rn" | "rni" => return FloatRoundMode::Rn,
            _ => {}
        }
    }
    FloatRoundMode::Rn
}

pub(super) fn ptx_float_mod_matches_dtype(inst: &PtxInst, dt: SpecDType) -> bool {
    match dt {
        SpecDType::F32 => inst.has_modifier("f32"),
        SpecDType::F16 => inst.has_modifier("f16") || inst.has_modifier("f16x2"),
        SpecDType::Bf16 => inst.has_modifier("bf16") || inst.has_modifier("bf16x2"),
        _ => false,
    }
}

pub(super) fn eval_operand_reg_val(op: &Operand, st: &BlockState) -> RegVal {
    match op {
        Operand::ImmF32Bits(bits) => RegVal::Scalar {
            fmt: FloatFormat::F32,
            est: FloatInterval::from_f32_bits(*bits),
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
pub(super) fn eval_float_operand(op: &Operand, fmt: FloatFormat, st: &BlockState) -> FloatInterval {
    match (fmt, eval_operand_reg_val(op, st)) {
        (
            FloatFormat::F32,
            RegVal::Scalar {
                fmt: FloatFormat::F32,
                est,
            },
        ) => est,
        (
            FloatFormat::F64,
            RegVal::Scalar {
                fmt: FloatFormat::F64,
                est,
            },
        ) => est,
        (
            FloatFormat::F16,
            RegVal::Packed {
                dtype: SpecDType::F16,
                est,
            },
        ) => est,
        (
            FloatFormat::Bf16,
            RegVal::Packed {
                dtype: SpecDType::Bf16,
                est,
            },
        ) => est,
        _ => FloatInterval::unknown(),
    }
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
        );
        return;
    }
    if let Some(cp) = ctx.lowered.sites.cp_async_sites.get(&inst.site_id) {
        let span = smem_span_from_offset(&cp.dst_byte_offset, cp.dst_width_bytes);
        if let Some((dt, vr)) = mem::spec_buffer_info(ctx.spec, &cp.src_buf_name)
            && dt.is_float_or_quant()
        {
            let mut est = spec_float_param_est(
                &cp.src_buf_name,
                dt,
                vr,
                false,
                ctx.spec.numerics.require_finite,
            );
            if cp.src_guard.is_some() || inst.operands.len() >= 4 {
                est =
                    FloatInterval::join(&est, &FloatInterval::finite_interval(Dy::ZERO, Dy::ZERO));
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
            let span = smem_span_from_offset(&tma.smem_byte_offset, tma.tile_bytes);
            if let Some((dt, vr)) = mem::spec_buffer_info(ctx.spec, &tma.buf_name)
                && dt.is_float_or_quant()
            {
                let mut est = spec_float_param_est(
                    &tma.buf_name,
                    dt,
                    vr,
                    false,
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

    // `mma.sync` has a 4-register destination tuple with per-register accumulator correspondence.
    if op == "mma" {
        mma::transfer_mma(inst, st);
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

    // Update integer register interval tracking in parallel.
    let computed_int = int_range::transfer_int_inst(inst, st, ctx);

    let mut new_tag: Option<SoftmaxTag> = None;
    let min_norm = min_pos_normal_for(inst);
    let env = FloatOpEnv::from_inst(inst);
    let dst_count = dst_regs.len() as u32;

    let computed = match op {
        "ld" if inst.has_modifier("const") => mem::transfer_ld_const(inst, dst_count, ctx),
        "ld" if ctx.lowered.sites.global_sites.contains_key(&inst.site_id) => {
            mem::transfer_ld_global(inst, dst_count, ctx)
        }
        "ld" if ctx.lowered.sites.shared_sites.contains_key(&inst.site_id) => {
            mem::transfer_ld_shared(inst, dst_count, ctx, &st.smem)
        }
        "ldmatrix" if ctx.lowered.sites.shared_sites.contains_key(&inst.site_id) => {
            mem::transfer_ldmatrix(inst, ctx, &st.smem)
        }
        "ld" if inst.has_modifier("param") => mem::transfer_ld_param(inst, ctx),
        "mov" => inst
            .operands
            .get(1)
            .map_or(RegVal::Unknown, |src| eval_operand_reg_val(src, st)),
        "cvt" => arith::transfer_cvt(inst, st, ctx),
        "copysign" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_copysign(inst, st, env.fmt))
        }
        "abs" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_abs(inst, st, env.fmt))
        }
        "neg" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_neg(inst, st, env.fmt))
        }
        "min" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_minmax(inst, st, env.fmt, false))
        }
        "max" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_max(inst, st, env.fmt, &mut new_tag),
        ),
        "sub" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_sub(inst, st, env, &mut new_tag))
        }
        "add" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_add(inst, st, env, ctx, &mut new_tag),
        ),
        "mul" if is_float_inst(inst) => wrap_float_reg(
            env.fmt,
            arith::transfer_mul(inst, st, env, min_norm, ctx, &mut new_tag),
        ),
        "fma" | "mad" if is_float_inst(inst) => {
            wrap_float_reg(env.fmt, arith::transfer_fma(inst, st, env, ctx))
        }
        "div" if is_float_inst(inst) => wrap_float_reg(env.fmt, arith::transfer_div(inst, st, env)),
        "rcp" => wrap_float_reg(env.fmt, arith::transfer_rcp(inst, st, env)),
        "sqrt" => wrap_float_reg(env.fmt, arith::transfer_sqrt(inst, st, env)),
        "rsqrt" => wrap_float_reg(env.fmt, arith::transfer_rsqrt(inst, st, env.fmt, env.ftz)),
        "ex2" => wrap_float_reg(
            env.fmt,
            arith::transfer_ex2(inst, st, env.fmt, env.ftz, &mut new_tag),
        ),
        "lg2" => wrap_float_reg(env.fmt, arith::transfer_lg2(inst, st, env.fmt, env.ftz)),
        "tanh" => wrap_float_reg(env.fmt, arith::transfer_tanh(inst, st, env.fmt, env.ftz)),
        "sin" | "cos" => wrap_float_reg(env.fmt, arith::transfer_trig(inst, st, env.fmt)),
        "shfl" => transfer_shfl(inst, st, &mut new_tag),
        "selp" => match (inst.operands.get(1), inst.operands.get(2)) {
            (Some(a), Some(b)) => {
                RegVal::join(&eval_operand_reg_val(a, st), &eval_operand_reg_val(b, st))
            }
            _ => RegVal::Unknown,
        },
        "xor" | "and" | "or" | "shl" | "shr" => arith::transfer_bitwise_float_idiom(inst, st),
        _ => RegVal::Unknown,
    };

    for &r in &dst_regs {
        invalidate_stale_softmax_tags(&mut st.tags, r);
        if inst.guard.is_some() {
            let prev = st.regs.get(r).cloned().unwrap_or(RegVal::Unknown);
            st.regs
                .insert(r.to_string(), RegVal::join(&prev, &computed));
            st.tags.remove(r);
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
            if let Some(ci) = computed_int {
                st.int_ranges.insert(r.to_string(), ci);
            } else {
                st.int_ranges.remove(r);
            }
        }
    }
}

fn transfer_shfl(inst: &PtxInst, st: &BlockState, new_tag: &mut Option<SoftmaxTag>) -> RegVal {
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
        .map_or(RegVal::Unknown, |o| eval_operand_reg_val(o, st))
}
