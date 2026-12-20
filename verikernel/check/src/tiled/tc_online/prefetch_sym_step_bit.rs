//! Symbolic pure steppers for bit-ops (`ShlB32`, `ShrU32`, `AndB32`, `XorB32`),
//! decomposed into one small helper per opcode.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::sym_arith::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_shl_small(x: int, sh: u32)
    requires
        0 <= x,
        (sh == 1 && x < 4) || (sh == 3 && x < 64) || (sh == 4 && x < 8),
    ensures
        sh == 1 ==> spec_shl_b32(x, 1u32) == 2 * x,
        sh == 3 ==> spec_shl_b32(x, 3u32) == 8 * x,
        sh == 4 ==> spec_shl_b32(x, 4u32) == 16 * x,
{
    reveal_with_fuel(spec_shl_iter, 6);
}

proof fn lemma_shr_small(x: int, sh: u32)
    requires
        0 <= x < 4294967296,
        sh == 2 || sh == 4 || sh == 5 || sh == 7,
    ensures
        sh == 2 ==> spec_shr_u32(x, 2u32) == x / 4,
        sh == 4 ==> spec_shr_u32(x, 4u32) == x / 16,
        sh == 5 ==> spec_shr_u32(x, 5u32) == x / 32,
        sh == 7 ==> spec_shr_u32(x, 7u32) == x / 128,
{
    reveal_with_fuel(spec_shr_iter, 9);
}

proof fn lemma_and_small(x: int, mask: u32)
    requires
        0 <= x < 4294967296,
        (mask == 127 && x < 128) || (mask == 15 && x < 32) || (mask == 3 && x < 32) || (mask == 7
            && x < 8192) || mask == 0x3fff,
    ensures
        mask == 127 ==> spec_and_b32(x, 127u32) == x,
        mask == 15 ==> spec_and_b32(x, 15u32) == x % 16,
        mask == 3 ==> spec_and_b32(x, 3u32) == x % 4,
        mask == 7 ==> spec_and_b32(x, 7u32) == ((x as u32 & 7u32) as int),
        mask == 0x3fff ==> spec_and_b32(x, 0x3fffu32) == x % 16384,
{
    let u = x as u32;
    lemma_and_b32(u, mask);
    if mask == 127 {
        assert((u & 127u32) == u) by (bit_vector)
            requires
                u < 128u32,
        ;
    } else if mask == 15 {
        assert((u & 15u32) == u % 16u32) by (bit_vector);
    } else if mask == 3 {
        assert((u & 3u32) == u % 4u32) by (bit_vector);
    } else if mask == 0x3fff {
        assert((u & 0x3fffu32) == u % 16384u32) by (bit_vector);
    }
}

fn pf_step_shl(
    st: &PfSymFile,
    dst_r: Reg32,
    src_r: Reg32,
    shift: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[src_r.id as usize], shift) {
        (PfSymU32::Const(c), 3u32) if c < 64 => PfSymU32::Const(c * 8),
        (PfSymU32::CSlot, 3u32) => PfSymU32::CSlotOff8,
        (PfSymU32::PSlot, 3u32) => PfSymU32::PSlotOff8,
        (PfSymU32::LaneHi16, 4u32) => PfSymU32::LaneColPlus(0),
        (PfSymU32::LaneMod4, 1u32) => PfSymU32::PairCol,
        (PfSymU32::SwzMask { row_mode, row_extra, col_off }, 4u32) => PfSymU32::SwzShl4 {
            row_mode,
            row_extra,
            col_off,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::ShlB32 { dst_r, src_r, shift };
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
            lemma_pf_agrees_r(st, ac, th, iv, src_r);
            let sv = pf_eval_u32(l, place, ctx, ec, st.r@[src_r.id as int])->Some_0;
            if let PfSymU32::SwzMask { row_mode, row_extra, col_off } = st.r@[src_r.id as int] {
                let u = (pf_swz_lin_val(ctx, row_mode, row_extra, col_off) / 128) as u32;
                assert((u & 7u32) < 8u32) by (bit_vector);
            }
            lemma_shl_small(sv, shift);
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_shr(
    st: &PfSymFile,
    dst_r: Reg32,
    src_r: Reg32,
    shift: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::ShrU32 { dst_r, src_r, shift } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[src_r.id as usize], shift) {
        (PfSymU32::TidX, 5u32) => PfSymU32::WarpId,
        (PfSymU32::LaneId, 2u32) => PfSymU32::QuadId,
        (PfSymU32::LaneId, 4u32) => PfSymU32::LaneHi16,
        (PfSymU32::SwzLin { row_mode, row_extra, col_off }, 7u32) if row_extra <= 128 && col_off
            <= 128 => PfSymU32::SwzShr7 { row_mode, row_extra, col_off },
        (PfSymU32::SmemAddr { region, slot_kind, stride, off }, 4u32) if (region == env.arena_region
            && stride == env.slot_stride && off < env.slot_stride) => PfSymU32::GmmaShr4 {
            region,
            slot_kind,
            stride,
            off,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::ShrU32 { dst_r, src_r, shift };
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
            lemma_pf_agrees_r(st, ac, th, iv, src_r);
            let sv = pf_eval_u32(l, place, ctx, ec, st.r@[src_r.id as int])->Some_0;
            lemma_shr_small(sv, shift);
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_and(
    st: &PfSymFile,
    dst_r: Reg32,
    src_r: Reg32,
    mask: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r, src_r, mask } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (src_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[src_r.id as usize], mask) {
        (PfSymU32::TidX, 127u32) => PfSymU32::TidX,
        (PfSymU32::LaneId, 15u32) => PfSymU32::LaneLo16,
        (PfSymU32::LaneId, 3u32) => PfSymU32::LaneMod4,
        (PfSymU32::SwzShr7 { row_mode, row_extra, col_off }, 7u32) if row_extra <= 128 && col_off
            <= 128 => PfSymU32::SwzMask { row_mode, row_extra, col_off },
        (PfSymU32::GmmaShr4 { region, slot_kind, stride, off }, 0x3fffu32) if region
            == env.arena_region && stride == env.slot_stride && off < env.slot_stride => {
            PfSymU32::GmmaLo14 { region, slot_kind, stride, off }
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AndB32 { dst_r, src_r, mask };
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
            lemma_pf_agrees_r(st, ac, th, iv, src_r);
            let sv = pf_eval_u32(l, place, ctx, ec, st.r@[src_r.id as int])->Some_0;
            lemma_and_small(sv, mask);
            if let PfSymU32::GmmaShr4 { region, slot_kind, stride, off } = st.r@[src_r.id as int] {
                let base = pf_reg_base_opt(l, place, region)->Some_0;
                let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
                let full = base + slot * (stride as int) + (off as int);
                assert(slot * (stride as int) + (off as int) < (ec.stages as int) * (stride as int))
                    by (nonlinear_arith)
                    requires
                        0 <= slot < ec.stages as int,
                        0 <= off < stride,
                ;
                assert((full / 16) % 16384 == (full % 262144) / 16) by {
                    let u = full as u32;
                    assert(((u / 16u32) % 16384u32) == ((u % 262144u32) / 16u32)) by (bit_vector);
                }
            }
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_xor(
    st: &PfSymFile,
    dst_r: Reg32,
    lhs_r: Reg32,
    rhs_u32: U32Operand,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[lhs_r.id as usize], rhs_u32) {
        (PfSymU32::CPar, U32Operand::Imm { val: 1u32 }) => PfSymU32::CParFlip,
        (PfSymU32::PPar, U32Operand::Imm { val: 1u32 }) => PfSymU32::PParFlip,
        (PfSymU32::SwzLin { row_mode, row_extra, col_off }, U32Operand::Reg { reg: rr }) if (
        rr.id as usize) < st.r.len() && row_extra <= 128 && col_off <= 128 && eq_pf_u32(
            st.r[rr.id as usize],
            PfSymU32::SwzShl4 { row_mode, row_extra, col_off },
        ) => PfSymU32::SwzOff { row_mode, row_extra, col_off },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 };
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
            match (st.r@[lhs_r.id as int], rhs_u32) {
                (
                    PfSymU32::SwzLin { row_mode, row_extra, col_off },
                    U32Operand::Reg { reg: rr },
                ) => {
                    lemma_pf_agrees_r(st, ac, th, iv, rr);
                    let off = pf_swz_lin_val(ctx, row_mode, row_extra, col_off);
                    lemma_xor_swizzle_eq(off, SwizzleKind::Xor128B);
                },
                _ => {
                    let sv = pf_eval_u32(l, place, ctx, ec, st.r@[lhs_r.id as int])->Some_0;
                    let svu = sv as u32;
                    lemma_xor_b32(svu, 1u32);
                    assert((svu ^ 1u32) as int == 1 - (svu as int)) by (bit_vector)
                        requires
                            svu < 2u32,
                    ;
                },
            }
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

/// Dispatcher for bitwise pure instructions.
pub(super) fn pf_step_bit(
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
        KernelInst::ShlB32 { dst_r, src_r, shift } => pf_step_shl(st, dst_r, src_r, shift, l, env),
        KernelInst::ShrU32 { dst_r, src_r, shift } => pf_step_shr(st, dst_r, src_r, shift, l, env),
        KernelInst::AndB32 { dst_r, src_r, mask } => pf_step_and(st, dst_r, src_r, mask, l, env),
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => pf_step_xor(
            st,
            dst_r,
            lhs_r,
            rhs_u32,
            l,
            env,
        ),
        _ => None,
    }
}

} // verus!
