//! Integer register interval transfer functions with modular bit-width wraparound soundness
//! for `cvt.<float>.<int>` bounds and packed zero-accumulator detection.

use super::mem::spec_buffer_info;
use super::{TransferCtx, is_float_inst};
use crate::ptx::ast::{Operand, PredGuard, PtxInst};
use crate::spec::{ParamSpec, ShapeDimExpr, SpecDType};
use crate::verify::numerics::domain::{BlockState, IntDef, IntPredCmp, IntRange};
use verikernel_core::ir::CmpOp;

/// Exact closed integer interval for a PTX signed or unsigned integer type modifier.
pub(super) fn int_width_bounds(ty: &str) -> Option<IntRange> {
    match ty {
        "u8" => Some(IntRange::new(0, i128::from(u8::MAX))),
        "s8" => Some(IntRange::new(i128::from(i8::MIN), i128::from(i8::MAX))),
        "u16" => Some(IntRange::new(0, i128::from(u16::MAX))),
        "s16" => Some(IntRange::new(i128::from(i16::MIN), i128::from(i16::MAX))),
        "u32" => Some(IntRange::new(0, i128::from(u32::MAX))),
        "s32" => Some(IntRange::new(i128::from(i32::MIN), i128::from(i32::MAX))),
        "u64" => Some(IntRange::new(0, i128::from(u64::MAX))),
        "s64" => Some(IntRange::new(i128::from(i64::MIN), i128::from(i64::MAX))),
        _ => None,
    }
}

fn bit_or_int_width_bounds(ty: &str) -> Option<IntRange> {
    match ty {
        "b8" => int_width_bounds("u8"),
        "b16" => int_width_bounds("u16"),
        "b32" => int_width_bounds("u32"),
        "b64" => int_width_bounds("u64"),
        other => int_width_bounds(other),
    }
}

/// Returns the destination integer representation bounds for a PTX integer/bit instruction.
fn inst_int_dst_width(inst: &PtxInst) -> Option<IntRange> {
    let op = inst.opcode.as_str();
    if op == "cvt" {
        return inst
            .modifiers
            .iter()
            .find_map(|m| bit_or_int_width_bounds(m.as_str()));
    }
    if matches!(op, "mul" | "mad") && inst.has_modifier("wide") {
        if inst.has_modifier("u16") {
            return int_width_bounds("u32");
        }
        if inst.has_modifier("s16") {
            return int_width_bounds("s32");
        }
        if inst.has_modifier("u32") {
            return int_width_bounds("u64");
        }
        if inst.has_modifier("s32") {
            return int_width_bounds("s64");
        }
        return None;
    }
    inst.modifiers
        .iter()
        .rev()
        .find_map(|m| bit_or_int_width_bounds(m.as_str()))
}

/// Returns the source operand integer width bounds for a PTX integer/bit instruction.
fn inst_int_src_width(inst: &PtxInst) -> Option<IntRange> {
    let op = inst.opcode.as_str();
    if op == "cvt" {
        return inst
            .modifiers
            .iter()
            .filter_map(|m| bit_or_int_width_bounds(m.as_str()))
            .nth(1);
    }
    if matches!(op, "mul" | "mad") && inst.has_modifier("wide") {
        if inst.has_modifier("u16") {
            return int_width_bounds("u16");
        }
        if inst.has_modifier("s16") {
            return int_width_bounds("s16");
        }
        if inst.has_modifier("u32") {
            return int_width_bounds("u32");
        }
        if inst.has_modifier("s32") {
            return int_width_bounds("s32");
        }
        return None;
    }
    inst_int_dst_width(inst)
}

/// Preserves `computed` iff it lies entirely within `width`; otherwise widens to full `width`
/// to account for modular two's-complement wraparound (never clamps).
fn wrap_to_int_width(computed: Option<IntRange>, width: Option<IntRange>) -> Option<IntRange> {
    match width {
        Some(w) => match computed {
            Some(r) if r.lo >= w.lo && r.hi <= w.hi => Some(r),
            _ => Some(w),
        },
        None => computed,
    }
}

fn fit_to_width(r: IntRange, width: Option<IntRange>) -> IntRange {
    match width {
        Some(w) if r.lo < w.lo || r.hi > w.hi => w,
        _ => r,
    }
}

fn spec_int_dtype_bounds(dtype: SpecDType) -> Option<IntRange> {
    match dtype {
        SpecDType::U8 => Some(IntRange::new(0, i128::from(u8::MAX))),
        SpecDType::U16 => Some(IntRange::new(0, i128::from(u16::MAX))),
        SpecDType::U32 => Some(IntRange::new(0, i128::from(u32::MAX))),
        SpecDType::I32 => Some(IntRange::new(i128::from(i32::MIN), i128::from(i32::MAX))),
        SpecDType::U64 => Some(IntRange::new(0, i128::from(u64::MAX))),
        _ => None,
    }
}

pub(super) fn eval_int_operand(
    op: &Operand,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Option<IntRange> {
    match op {
        Operand::ImmInt(v) => Some(IntRange::single(i128::from(*v))),
        Operand::Reg(r) => {
            if let Some(&ir) = st.int_ranges.get(r) {
                return Some(ir);
            }
            special_reg_int_range(r, ctx)
        }
        Operand::Ident(s) => special_reg_int_range(s, ctx),
        _ => None,
    }
}

fn special_reg_int_range(name: &str, ctx: &TransferCtx<'_>) -> Option<IntRange> {
    let blk = ctx.launch.block;
    let grid_hi = |axis: usize| -> Option<i128> {
        let expr = ShapeDimExpr::parse(&ctx.launch.grid[axis]).ok()?;
        let (_, hi) = expr.value_bounds(&ctx.spec.dims);
        hi.and_then(|v| i128::try_from(v).ok())
    };
    match name {
        "%tid.x" => Some(IntRange::new(0, i128::from(blk[0].saturating_sub(1)))),
        "%tid.y" => Some(IntRange::new(0, i128::from(blk[1].saturating_sub(1)))),
        "%tid.z" => Some(IntRange::new(0, i128::from(blk[2].saturating_sub(1)))),
        "%ntid.x" => Some(IntRange::single(i128::from(blk[0]))),
        "%ntid.y" => Some(IntRange::single(i128::from(blk[1]))),
        "%ntid.z" => Some(IntRange::single(i128::from(blk[2]))),
        "%laneid" => Some(IntRange::new(0, 31)),
        "%warpid" => {
            let warps = ctx.launch.block_threads().div_ceil(32).saturating_sub(1);
            Some(IntRange::new(0, i128::from(warps)))
        }
        "%cluster_ctarank" => Some(IntRange::new(
            0,
            i128::from(ctx.launch.cluster_ctas.max(1).saturating_sub(1)),
        )),
        "%ctaid.x" => grid_hi(0).map(|h| IntRange::new(0, (h - 1).max(0))),
        "%ctaid.y" => grid_hi(1).map(|h| IntRange::new(0, (h - 1).max(0))),
        "%ctaid.z" => grid_hi(2).map(|h| IntRange::new(0, (h - 1).max(0))),
        "%nctaid.x" => {
            let expr = ShapeDimExpr::parse(&ctx.launch.grid[0]).ok()?;
            let (lo, hi) = expr.value_bounds(&ctx.spec.dims);
            Some(IntRange::new(
                i128::try_from(lo).ok()?,
                i128::try_from(hi?).ok()?,
            ))
        }
        "%nctaid.y" => {
            let expr = ShapeDimExpr::parse(&ctx.launch.grid[1]).ok()?;
            let (lo, hi) = expr.value_bounds(&ctx.spec.dims);
            Some(IntRange::new(
                i128::try_from(lo).ok()?,
                i128::try_from(hi?).ok()?,
            ))
        }
        "%nctaid.z" => {
            let expr = ShapeDimExpr::parse(&ctx.launch.grid[2]).ok()?;
            let (lo, hi) = expr.value_bounds(&ctx.spec.dims);
            Some(IntRange::new(
                i128::try_from(lo).ok()?,
                i128::try_from(hi?).ok()?,
            ))
        }
        _ => None,
    }
}

/// Transfers integer register intervals for sound `cvt.<float>.<int>` bounds.
pub(super) fn transfer_int_inst(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
) -> Option<IntRange> {
    let op = inst.opcode.as_str();
    match op {
        "mov" => eval_int_operand(inst.operands.get(1)?, st, ctx),
        "ld" if inst.has_modifier("param") => {
            let param_name = match inst.operands.get(1) {
                Some(Operand::Mem { base, offset: 0 }) => base.as_str(),
                Some(Operand::Ident(base)) => base.as_str(),
                _ => return None,
            };
            let spec_name = ctx
                .lowered
                .sites
                .param_to_spec
                .get(param_name)
                .map(String::as_str)
                .unwrap_or(param_name);
            if spec_name == "zero" {
                return Some(IntRange::single(0));
            }
            let ParamSpec::Scalar {
                dtype,
                binds_dim,
                positive,
                value_range,
                ..
            } = ctx.spec.params.iter().find(|p| p.name() == spec_name)?
            else {
                return None;
            };
            if dtype.is_float_or_quant() {
                return None;
            }
            if let Some(vr) = value_range {
                return Some(IntRange::new(vr.min.floor() as i128, vr.max.ceil() as i128));
            }
            if let Some(dim_name) = binds_dim
                && let Some(db) = ctx.spec.dims.get(dim_name)
            {
                if let Some(eq) = db.eq {
                    return Some(IntRange::single(i128::from(eq)));
                }
                let lo = i128::from(db.min.unwrap_or(u64::from(*positive)));
                if let Some(mx) = db.max {
                    return Some(IntRange::new(lo, i128::from(mx)));
                }
            }
            let mut r = spec_int_dtype_bounds(*dtype)?;
            if *positive {
                r.lo = r.lo.max(1);
            }
            Some(r)
        }
        "ld" if ctx.lowered.sites.global_sites.contains_key(&inst.site_id) => {
            let site = ctx.lowered.sites.global_sites.get(&inst.site_id)?;
            let (dt, vr) = spec_buffer_info(ctx.spec, &site.buf_name)?;
            if dt.is_float_or_quant() {
                return None;
            }
            if let Some(vr) = vr {
                return Some(IntRange::new(vr.min.floor() as i128, vr.max.ceil() as i128));
            }
            spec_int_dtype_bounds(dt)
        }
        "add" if !is_float_inst(inst) => {
            let width = inst_int_dst_width(inst);
            wrap_to_int_width(eval_int_add(inst, st, ctx, width), width)
        }
        "sub" if !is_float_inst(inst) => {
            let width = inst_int_dst_width(inst);
            wrap_to_int_width(eval_int_sub(inst, st, ctx, width), width)
        }
        "mul" if !is_float_inst(inst) => {
            let dst_w = inst_int_dst_width(inst);
            if inst.has_modifier("hi") {
                return wrap_to_int_width(None, dst_w);
            }
            let src_w = inst_int_src_width(inst);
            wrap_to_int_width(eval_int_mul(inst, st, ctx, src_w), dst_w)
        }
        "mad" if !is_float_inst(inst) => {
            let dst_w = inst_int_dst_width(inst);
            if inst.has_modifier("hi") {
                return wrap_to_int_width(None, dst_w);
            }
            let src_w = inst_int_src_width(inst);
            wrap_to_int_width(eval_int_mad(inst, st, ctx, src_w, dst_w), dst_w)
        }
        "shl" => {
            let dst_w = inst_int_dst_width(inst);
            wrap_to_int_width(eval_int_shl(inst, st, ctx, dst_w), dst_w)
        }
        "shr" => {
            let width = inst_int_dst_width(inst);
            let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, width);
            let Operand::ImmInt(sh) = inst.operands.get(2)? else {
                return None;
            };
            if *sh < 0 || *sh > 31 || a.lo < 0 {
                return None;
            }
            let sh = *sh as u32;
            Some(IntRange::new(a.lo >> sh, a.hi >> sh))
        }
        "and" => {
            let (other_op, mask) = match (inst.operands.get(1)?, inst.operands.get(2)?) {
                (other, Operand::ImmInt(m)) | (Operand::ImmInt(m), other) if *m >= 0 => {
                    (other, i128::from(*m))
                }
                _ => return None,
            };
            let width = inst_int_dst_width(inst);
            let exact = eval_int_operand(other_op, st, ctx)
                .and_then(|r| eval_small_nonneg_bit_and(r, mask));
            wrap_to_int_width(Some(exact.unwrap_or_else(|| IntRange::new(0, mask))), width)
        }
        "min" if !is_float_inst(inst) => {
            let width = inst_int_dst_width(inst);
            let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, width);
            let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, width);
            Some(IntRange::new(a.lo.min(b.lo), a.hi.min(b.hi)))
        }
        "max" if !is_float_inst(inst) => {
            let width = inst_int_dst_width(inst);
            let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, width);
            let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, width);
            Some(IntRange::new(a.lo.max(b.lo), a.hi.max(b.hi)))
        }
        "selp" => {
            let a = eval_int_operand(inst.operands.get(1)?, st, ctx)?;
            let b = eval_int_operand(inst.operands.get(2)?, st, ctx)?;
            Some(IntRange::join(a, b))
        }
        "cvt" if !is_float_inst(inst) => {
            let src_w = inst_int_src_width(inst);
            let dst_w = inst_int_dst_width(inst);
            let raw =
                eval_int_operand(inst.operands.get(1)?, st, ctx).map(|r| fit_to_width(r, src_w));
            wrap_to_int_width(raw, dst_w)
        }
        _ => None,
    }
}

fn eval_int_add(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    width: Option<IntRange>,
) -> Option<IntRange> {
    let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, width);
    let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, width);
    Some(IntRange::new(
        a.lo.checked_add(b.lo)?,
        a.hi.checked_add(b.hi)?,
    ))
}

fn eval_int_sub(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    width: Option<IntRange>,
) -> Option<IntRange> {
    let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, width);
    let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, width);
    Some(IntRange::new(
        a.lo.checked_sub(b.hi)?,
        a.hi.checked_sub(b.lo)?,
    ))
}

fn eval_int_mul(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    src_w: Option<IntRange>,
) -> Option<IntRange> {
    let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, src_w);
    let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, src_w);
    let c1 = a.lo.checked_mul(b.lo)?;
    let c2 = a.lo.checked_mul(b.hi)?;
    let c3 = a.hi.checked_mul(b.lo)?;
    let c4 = a.hi.checked_mul(b.hi)?;
    Some(IntRange::new(
        c1.min(c2).min(c3).min(c4),
        c1.max(c2).max(c3).max(c4),
    ))
}

fn eval_int_mad(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    src_w: Option<IntRange>,
    dst_w: Option<IntRange>,
) -> Option<IntRange> {
    let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, src_w);
    let b = fit_to_width(eval_int_operand(inst.operands.get(2)?, st, ctx)?, src_w);
    let c = fit_to_width(eval_int_operand(inst.operands.get(3)?, st, ctx)?, dst_w);
    let c1 = a.lo.checked_mul(b.lo)?;
    let c2 = a.lo.checked_mul(b.hi)?;
    let c3 = a.hi.checked_mul(b.lo)?;
    let c4 = a.hi.checked_mul(b.hi)?;
    let plo = c1.min(c2).min(c3).min(c4);
    let phi = c1.max(c2).max(c3).max(c4);
    Some(IntRange::new(
        plo.checked_add(c.lo)?,
        phi.checked_add(c.hi)?,
    ))
}

fn eval_int_shl(
    inst: &PtxInst,
    st: &BlockState,
    ctx: &TransferCtx<'_>,
    dst_w: Option<IntRange>,
) -> Option<IntRange> {
    let a = fit_to_width(eval_int_operand(inst.operands.get(1)?, st, ctx)?, dst_w);
    let Operand::ImmInt(sh) = inst.operands.get(2)? else {
        return None;
    };
    if *sh < 0 || *sh > 63 {
        return None;
    }
    let sh = *sh as u32;
    Some(IntRange::new(a.lo.checked_shl(sh)?, a.hi.checked_shl(sh)?))
}

fn eval_small_nonneg_bit_and(r: IntRange, mask: i128) -> Option<IntRange> {
    if r.lo < 0 || mask < 0 || r.hi - r.lo > 64 {
        return None;
    }
    let mut lo = i128::MAX;
    let mut hi = i128::MIN;
    for x in r.lo..=r.hi {
        let v = x & mask;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo <= hi).then_some(IntRange::new(lo, hi))
}

/// Extracts single-source integer provenance for sound branch-guard refinement.
pub(super) fn extract_int_def(inst: &PtxInst) -> Option<IntDef> {
    if is_float_inst(inst) || inst.guard.is_some() {
        return None;
    }
    let op = inst.opcode.as_str();
    match op {
        "mov" => match inst.operands.get(1)? {
            Operand::Reg(s) => Some(IntDef::Mov(s.clone())),
            _ => None,
        },
        "add" => match (inst.operands.get(1)?, inst.operands.get(2)?) {
            (Operand::Reg(s), Operand::ImmInt(c)) | (Operand::ImmInt(c), Operand::Reg(s)) => {
                Some(IntDef::AddConst(s.clone(), i128::from(*c)))
            }
            _ => None,
        },
        "sub" => match (inst.operands.get(1)?, inst.operands.get(2)?) {
            (Operand::Reg(s), Operand::ImmInt(c)) => {
                Some(IntDef::AddConst(s.clone(), -i128::from(*c)))
            }
            _ => None,
        },
        "min" => match (inst.operands.get(1)?, inst.operands.get(2)?) {
            (Operand::Reg(s), Operand::ImmInt(c)) | (Operand::ImmInt(c), Operand::Reg(s)) => {
                Some(IntDef::MinConst(s.clone(), i128::from(*c)))
            }
            _ => None,
        },
        "max" => match (inst.operands.get(1)?, inst.operands.get(2)?) {
            (Operand::Reg(s), Operand::ImmInt(c)) | (Operand::ImmInt(c), Operand::Reg(s)) => {
                Some(IntDef::MaxConst(s.clone(), i128::from(*c)))
            }
            _ => None,
        },
        "and" => match (inst.operands.get(1)?, inst.operands.get(2)?) {
            (Operand::Reg(s), Operand::ImmInt(m)) | (Operand::ImmInt(m), Operand::Reg(s))
                if *m >= 0 =>
            {
                Some(IntDef::BitAndConst(s.clone(), i128::from(*m)))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Extracts an integer constant comparison `reg <op> const` from a non-float `setp` instruction.
pub(super) fn extract_int_setp_cmp(inst: &PtxInst) -> Option<IntPredCmp> {
    if is_float_inst(inst)
        || inst.guard.is_some()
        || inst.has_modifier("and")
        || inst.has_modifier("or")
        || inst.has_modifier("xor")
    {
        return None;
    }
    let op = inst.parse_setp_cmp()?;
    match (inst.operands.get(1)?, inst.operands.get(2)?) {
        (Operand::Reg(r), Operand::ImmInt(c)) => Some(IntPredCmp {
            reg: r.clone(),
            op,
            rhs: i128::from(*c),
        }),
        (Operand::ImmInt(c), Operand::Reg(r)) => {
            let flipped = match op {
                CmpOp::Eq => CmpOp::Eq,
                CmpOp::Ne => CmpOp::Ne,
                CmpOp::Lt => CmpOp::Gt,
                CmpOp::Le => CmpOp::Ge,
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Ge => CmpOp::Le,
            };
            Some(IntPredCmp {
                reg: r.clone(),
                op: flipped,
                rhs: i128::from(*c),
            })
        }
        _ => None,
    }
}

/// Intersects `r` with `x <op> rhs`, returning `None` if the intersection is provably empty.
fn intersect_int_cmp(r: IntRange, op: CmpOp, rhs: i128) -> Option<IntRange> {
    match op {
        CmpOp::Eq => {
            if rhs >= r.lo && rhs <= r.hi {
                Some(IntRange::single(rhs))
            } else {
                None
            }
        }
        CmpOp::Ne => {
            if r.lo == rhs && r.hi == rhs {
                None
            } else if r.lo == rhs {
                Some(IntRange::new(r.lo + 1, r.hi))
            } else if r.hi == rhs {
                Some(IntRange::new(r.lo, r.hi - 1))
            } else {
                Some(r)
            }
        }
        CmpOp::Lt => {
            let hi = r.hi.min(rhs.saturating_sub(1));
            (r.lo <= hi).then_some(IntRange::new(r.lo, hi))
        }
        CmpOp::Le => {
            let hi = r.hi.min(rhs);
            (r.lo <= hi).then_some(IntRange::new(r.lo, hi))
        }
        CmpOp::Gt => {
            let lo = r.lo.max(rhs.saturating_add(1));
            (lo <= r.hi).then_some(IntRange::new(lo, r.hi))
        }
        CmpOp::Ge => {
            let lo = r.lo.max(rhs);
            (lo <= r.hi).then_some(IntRange::new(lo, r.hi))
        }
    }
}

/// Refines `st` along a `CondBranch` edge (`taken = true` for `target`, `false` for `fallthrough`),
/// returning `None` iff the edge is provably infeasible under `st.int_ranges` and `st.int_defs`.
pub(in super::super) fn refine_state_for_branch(
    st: &BlockState,
    guard: &PredGuard,
    taken: bool,
) -> Option<BlockState> {
    let Some(base_cmp) = st.int_preds.get(&guard.pred_reg) else {
        return Some(st.clone());
    };
    let effective_true = if guard.negated { !taken } else { taken };
    let cmp = if effective_true {
        base_cmp.clone()
    } else {
        base_cmp.negated()
    };

    let mut out = st.clone();
    if let Some(&cur_r) = out.int_ranges.get(&cmp.reg) {
        let refined = intersect_int_cmp(cur_r, cmp.op, cmp.rhs)?;
        out.int_ranges.insert(cmp.reg.clone(), refined);
    }

    // Propagate tightened integer intervals both backward (through small-range `BitAndConst` and
    // `AddConst` / `Mov`) and forward (through `Mov`, `AddConst`, `MinConst`, `MaxConst`,
    // `BitAndConst`) to a bounded fixed point.
    for _ in 0..6 {
        let mut changed = false;
        let defs: Vec<(String, IntDef)> = out
            .int_defs
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (dst, def) in &defs {
            // Backward refinement (`dst` -> `src`).
            if let Some(&dr) = out.int_ranges.get(dst)
                && let Some(&sr) = out.int_ranges.get(def.src_reg())
            {
                let refined_src = match def {
                    IntDef::Mov(_) => {
                        let lo = sr.lo.max(dr.lo);
                        let hi = sr.hi.min(dr.hi);
                        if lo > hi {
                            return None;
                        }
                        Some(IntRange::new(lo, hi))
                    }
                    IntDef::AddConst(_, c) => {
                        if let (Some(nlo), Some(nhi)) =
                            (dr.lo.checked_sub(*c), dr.hi.checked_sub(*c))
                        {
                            let lo = sr.lo.max(nlo);
                            let hi = sr.hi.min(nhi);
                            if lo > hi {
                                return None;
                            }
                            Some(IntRange::new(lo, hi))
                        } else {
                            None
                        }
                    }
                    IntDef::BitAndConst(_, mask)
                        if sr.lo >= 0 && *mask >= 0 && sr.hi - sr.lo <= 64 =>
                    {
                        let mut lo = i128::MAX;
                        let mut hi = i128::MIN;
                        for x in sr.lo..=sr.hi {
                            let v = x & *mask;
                            if v >= dr.lo && v <= dr.hi {
                                lo = lo.min(x);
                                hi = hi.max(x);
                            }
                        }
                        if lo > hi {
                            return None;
                        }
                        Some(IntRange::new(lo, hi))
                    }
                    _ => None,
                };
                if let Some(nsr) = refined_src
                    && nsr != sr
                {
                    out.int_ranges.insert(def.src_reg().to_string(), nsr);
                    changed = true;
                }
            }

            // Forward refinement (`src` -> `dst`).
            if let Some(&sr) = out.int_ranges.get(def.src_reg()) {
                let fwd = match def {
                    IntDef::Mov(_) => Some(sr),
                    IntDef::AddConst(_, c) => {
                        match (sr.lo.checked_add(*c), sr.hi.checked_add(*c)) {
                            (Some(lo), Some(hi)) => Some(IntRange::new(lo, hi)),
                            _ => None,
                        }
                    }
                    IntDef::MinConst(_, c) => Some(IntRange::new(sr.lo.min(*c), sr.hi.min(*c))),
                    IntDef::MaxConst(_, c) => Some(IntRange::new(sr.lo.max(*c), sr.hi.max(*c))),
                    IntDef::BitAndConst(_, mask) => eval_small_nonneg_bit_and(sr, *mask),
                };
                if let Some(fr) = fwd {
                    let merged = match out.int_ranges.get(dst).copied() {
                        Some(cur) => {
                            let lo = cur.lo.max(fr.lo);
                            let hi = cur.hi.min(fr.hi);
                            if lo > hi {
                                return None;
                            }
                            IntRange::new(lo, hi)
                        }
                        None => fr,
                    };
                    if out.int_ranges.get(dst).copied() != Some(merged) {
                        out.int_ranges.insert(dst.clone(), merged);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    Some(out)
}
