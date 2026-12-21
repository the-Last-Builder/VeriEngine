//! Symbolic pure steppers for 32-bit affine address arithmetic (`AddU32`, `MadLoU32`).
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
pub use super::prefetch_sym_step_add_swizzle::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

fn pf_step_add_imm_smem(
    st: &PfSymFile,
    dst_r: Reg32,
    lhs_r: Reg32,
    d: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: d } },
            },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() || env.stages > 16
        || env.slot_stride > 1048576 || env.epi_off > 1048576 || env.n_blks > 16 {
        return None;
    }
    let epi_end: u64 = (env.epi_off as u64) + (env.n_blks as u64) * 8192;
    let pipe_end: u64 = pf_mul_u64(env.stages, env.slot_stride);
    let arena_lim: u64 = if epi_end > pipe_end {
        epi_end
    } else {
        pipe_end
    };
    let val = match st.r[lhs_r.id as usize] {
        PfSymU32::SmemAddr { region, slot_kind, stride, off } if (region == env.arena_region && ((
        slot_kind == 0 && (off as u64) + (d as u64) < arena_lim) || (slot_kind != 0 && stride
            == env.slot_stride && (off as u64) + (d as u64) < (env.slot_stride as u64)))) || ((
        region == env.full_region || region == env.empty_region) && slot_kind == 0 && (off as u64)
            + (d as u64) < (env.stages as u64) * 8) => PfSymU32::SmemAddr {
            region,
            slot_kind,
            stride,
            off: ((off as u64) + (d as u64)) as u32,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: d } };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, lhs_r);
            if let PfSymU32::SmemAddr { slot_kind, stride, off, .. } = val {
                let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
                if slot_kind != 0 {
                    assert(slot * (stride as int) + (off as int) < (ec.stages as int) * (
                    stride as int)) by (nonlinear_arith)
                        requires
                            0 <= slot < ec.stages as int,
                            0 <= off < stride,
                    ;
                }
            }
            let v = pf_eval_u32(l, place, ctx, ec, val)->Some_0;
            assert(0 <= v < 4294967296);
            assert(spec_eval_add_u32(th, lhs_r, U32Operand::Imm { val: d }) == Ok(v));
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_add_imm(
    st: &PfSymFile,
    dst_r: Reg32,
    lhs_r: Reg32,
    d: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: d } },
            },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
        return None;
    }
    if matches!(st.r[lhs_r.id as usize], PfSymU32::SmemAddr { .. }) {
        return pf_step_add_imm_smem(st, dst_r, lhs_r, d, l, env);
    }
    let val = match st.r[lhs_r.id as usize] {
        PfSymU32::NBasePlus { tile_n, off } if tile_n == env.tile_n && (off as u64) + (d as u64) < (
        tile_n as u64) => PfSymU32::NBasePlus { tile_n, off: off + d },
        PfSymU32::CSlot if d == 1 => PfSymU32::CSlotPlus1,
        PfSymU32::PSlot if d == 1 => PfSymU32::PSlotPlus1,
        PfSymU32::LoopK if d == 64 => PfSymU32::LoopKNext,
        PfSymU32::LoopKProd if d == 64 => PfSymU32::LoopKProdNext,
        PfSymU32::LaneColPlus(off) if off <= 128 && d <= 128 => PfSymU32::LaneColPlus(off + d),
        PfSymU32::LaneLo16 if d <= 64 => PfSymU32::LocalRow { row_mode: 0, extra: d },
        PfSymU32::RowOff { tile_m, extra } if tile_m == env.tile_m && extra <= 32 && d <= 32
            && extra + d + 8 <= tile_m => PfSymU32::RowOff { tile_m, extra: extra + d },
        PfSymU32::ColOff { tile_n, extra } if tile_n == env.tile_n && extra <= 32 && d <= 32
            && extra + d + 7 <= tile_n => PfSymU32::ColOff { tile_n, extra: extra + d },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: d } };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, lhs_r);
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

#[verifier::rlimit(40)]
fn pf_step_add_reg(
    st: &PfSymFile,
    dst_r: Reg32,
    lhs_r: Reg32,
    rr: Reg32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg: rr } },
            },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() || (rr.id as usize)
        >= st.r.len() {
        return None;
    }
    let val = match (st.r[lhs_r.id as usize], st.r[rr.id as usize]) {
        (PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: 0 }, PfSymU32::Const(c)) if (
        region == env.full_region || region == env.empty_region) && (c as u64) < (env.stages as u64)
            * 8 => PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: c },
        (
            PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: 0 },
            PfSymU32::CSlotOff8,
        ) if region == env.full_region || region == env.empty_region => PfSymU32::SmemAddr {
            region,
            slot_kind: 1,
            stride: 8,
            off: 0,
        },
        (
            PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: 0 },
            PfSymU32::PSlotOff8,
        ) if region == env.full_region || region == env.empty_region => PfSymU32::SmemAddr {
            region,
            slot_kind: 2,
            stride: 8,
            off: 0,
        },
        (PfSymU32::MBase(tm), PfSymU32::QuadId) if tm >= 8 && tm == env.tile_m => PfSymU32::RowOff {
            tile_m: tm,
            extra: 0,
        },
        (PfSymU32::NBasePlus { tile_n, off: 0 }, PfSymU32::PairCol) if tile_n >= 8 && tile_n
            == env.tile_n => PfSymU32::ColOff { tile_n, extra: 0 },
        _ => return pf_step_add_swz(st, dst_r, lhs_r, rr, l, env),
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg: rr } };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, lhs_r);
            lemma_pf_agrees_r(st, ac, th, iv, rr);
            if let PfSymU32::SmemAddr { slot_kind, .. } = val {
                let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
                assert(slot * 8 < (ec.stages as int) * 8);
            }
            let v = pf_eval_u32(l, place, ctx, ec, val)->Some_0;
            assert(0 <= v < 4294967296);
            assert(spec_eval_add_u32(th, lhs_r, U32Operand::Reg { reg: rr }) == Ok(v));
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_mad_smem(
    st: &PfSymFile,
    dst_r: Reg32,
    a_r: Reg32,
    b_u32: U32Operand,
    c_r: Reg32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (a_r.id as usize) >= st.r.len() || (c_r.id as usize)
        >= st.r.len() {
        return None;
    }
    let val = match (st.r[a_r.id as usize], b_u32, st.r[c_r.id as usize]) {
        (
            PfSymU32::CSlot,
            U32Operand::Imm { val: st_s },
            PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: 0 },
        ) if region == env.arena_region && st_s > 0 && st_s == env.slot_stride => {
            PfSymU32::SmemAddr { region, slot_kind: 1, stride: st_s, off: 0 }
        },
        (
            PfSymU32::PSlot,
            U32Operand::Imm { val: st_s },
            PfSymU32::SmemAddr { region, slot_kind: 0, stride: 0, off: 0 },
        ) if region == env.arena_region && st_s > 0 && st_s == env.slot_stride => {
            PfSymU32::SmemAddr { region, slot_kind: 2, stride: st_s, off: 0 }
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, a_r);
            lemma_pf_agrees_r(st, ac, th, iv, c_r);
            let slot = pf_eval_slot(val->SmemAddr_slot_kind, ec.stages, ec.iter);
            assert(slot * (env.slot_stride as int) < (ec.stages as int) * (env.slot_stride as int))
                by (nonlinear_arith)
                requires
                    0 <= slot < ec.stages as int,
                    env.slot_stride > 0,
            ;
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

#[verifier::rlimit(40)]
fn pf_step_mad_row(
    st: &PfSymFile,
    dst_r: Reg32,
    a_r: Reg32,
    b_u32: U32Operand,
    c_r: Reg32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (a_r.id as usize) >= st.r.len() || (c_r.id as usize)
        >= st.r.len() {
        return None;
    }
    let val = match (st.r[a_r.id as usize], b_u32, st.r[c_r.id as usize]) {
        (PfSymU32::WarpId, U32Operand::Imm { val: 16u32 }, PfSymU32::LaneLo16) => {
            PfSymU32::LocalRow { row_mode: 1, extra: 0 }
        },
        (PfSymU32::LaneLo16, U32Operand::Imm { val: 128u32 }, PfSymU32::LaneColPlus(co)) if co
            <= 128 => PfSymU32::SwzLin { row_mode: 0, row_extra: 0, col_off: co },
        (
            PfSymU32::LocalRow { row_mode, extra },
            U32Operand::Imm { val: 128u32 },
            PfSymU32::LaneColPlus(co),
        ) if extra <= 128 && co <= 128 => PfSymU32::SwzLin {
            row_mode,
            row_extra: extra,
            col_off: co,
        },
        (
            PfSymU32::RowOff { tile_m, extra: re },
            U32Operand::Imm { val: sn },
            PfSymU32::ColOff { tile_n, extra: ce },
        ) if env.num_threads == 32 && tile_m == env.tile_m && tile_n == env.tile_n && sn
            == env.n_val && re <= 32 && ce <= 32 && re + 8 <= tile_m && ce + 7 <= tile_n => {
            PfSymU32::FlatOut { tile_m, tile_n, r_extra: re, c_extra: ce, stride_n: sn }
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, a_r);
            lemma_pf_agrees_r(st, ac, th, iv, c_r);
            if let PfSymU32::FlatOut { tile_m, tile_n, r_extra, c_extra, stride_n } = val {
                let r = (ctx.coords.cta_y as int) * (tile_m as int) + (ctx.coords.lane_id as int)
                    / 4 + (r_extra as int);
                let c = (ctx.coords.cta_x as int) * (tile_n as int) + 2 * ((
                ctx.coords.lane_id as int) % 4) + (c_extra as int);
                assert(0 <= r * (stride_n as int) + c < (env.m_val as int) * (env.n_val as int))
                    by (nonlinear_arith)
                    requires
                        0 <= r < env.m_val as int,
                        0 <= c < env.n_val as int,
                        stride_n == env.n_val,
                ;
            }
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

/// Dispatcher for `AddU32` and `MadLoU32`.
pub(super) fn pf_step_add_mad(
    st: &PfSymFile,
    inst: &KernelInst,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: *inst },
            *st,
            out->Some_0,
        ),
{
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: d } } => {
            pf_step_add_imm(st, dst_r, lhs_r, d, l, env)
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg: rr } } => {
            pf_step_add_reg(st, dst_r, lhs_r, rr, l, env)
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            if let Some(n) = pf_step_mad_smem(st, dst_r, a_r, b_u32, c_r, l, env) {
                Some(n)
            } else {
                pf_step_mad_row(st, dst_r, a_r, b_u32, c_r, l, env)
            }
        },
        _ => None,
    }
}

} // verus!
