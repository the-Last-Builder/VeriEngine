//! Symbolic pure steppers for basic instructions (`ReadSpecial`, `MovU32`,
//! `MovF32`, `SmemBase`, `MulLoU32`), decomposed into one small helper per opcode.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_check::spec_laws::rounding::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

fn pf_step_read_special(
    st: &PfSymFile,
    dst_r: Reg32,
    reg: SpecialReg,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r, reg } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match reg {
        SpecialReg::TidX => PfSymU32::TidX,
        SpecialReg::LaneId => PfSymU32::LaneId,
        SpecialReg::CtaIdX => PfSymU32::CtaX,
        SpecialReg::CtaIdY => PfSymU32::CtaY,
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::ReadSpecial { dst_r, reg };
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
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_mov_u32(
    st: &PfSymFile,
    dst_r: Reg32,
    src_u32: U32Operand,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, src_u32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match src_u32 {
        U32Operand::Imm { val } => PfSymU32::Const(val),
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::MovU32 { dst_r, src_u32 };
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
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_mov_f32(
    st: &PfSymFile,
    dst_f: RegF32,
    src_f32: F32Operand,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_f.id as usize) >= st.f.len() || st.f.len() > u32::MAX as usize
        || !matches!(src_f32, F32Operand::Bits { bits: 0 }) {
        return None;
    }
    let mut next = st.clone_file();
    next.f.set(dst_f.id as usize, PfSymF32::Zero);
    proof {
        reveal(pf_pure_line_ok);
        lemma_zero(false);
        let inst = KernelInst::MovF32 { dst_f, src_f32 };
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
            reveal(PfSymFile::agrees);
            assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real);
            let th2 = spec_with_pc(spec_set_f(th, dst_f.id, 0), th.pc + 1);
            let iv2 = ideal_transfer(inst, th, iv)->Some_0;
            assert(iv2.regs == iv.regs.remove(dst_f.id));
            assert forall|i: int| 0 <= i < next.f@.len() implies match pf_eval_f32(
                ec,
                #[trigger] next.f@[i],
            ) {
                Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
                    == Some(bits) && ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == Some(cut) && (
                next.f@[i] matches PfSymF32::Acc(k) && (k as int) < ec.acc_has_override.len()
                    && ec.acc_has_override[k as int] ==> iv2.regs.get(i as u32) == Some(cut)),
                None => true,
            } by {
                if i == dst_f.id as int {
                    assert(ideal_reg(th2, iv2, dst_f) == Some(
                        verimath_model::analysis::Cut::point(0real),
                    ));
                } else {
                    assert(st.f@[i] == next.f@[i]);
                    assert(iv2.regs.get(i as u32) == iv.regs.get(i as u32));
                    assert(ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == ideal_reg(
                        th,
                        iv,
                        RegF32 { id: i as u32 },
                    ));
                }
            }
        }
    }
    Some(next)
}

fn pf_step_smem_base(
    st: &PfSymFile,
    dst_r: Reg32,
    region_id: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::SmemBase { dst_r, region_id } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (region_id != env.arena_region && region_id
        != env.full_region && region_id != env.empty_region) {
        return None;
    }
    let mut next = st.clone_file();
    next.r.set(
        dst_r.id as usize,
        PfSymU32::SmemAddr { region: region_id, slot_kind: 0, stride: 0, off: 0 },
    );
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::SmemBase { dst_r, region_id };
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
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

fn pf_step_mul_lo(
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
            FlatPtxLine::Inst { inst: KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (lhs_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[lhs_r.id as usize], rhs_u32) {
        (PfSymU32::CtaY, U32Operand::Imm { val: tm }) if tm == env.tile_m => PfSymU32::MBase(tm),
        (PfSymU32::CtaX, U32Operand::Imm { val: tn }) if tn == env.tile_n => PfSymU32::NBasePlus {
            tile_n: tn,
            off: 0,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 };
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

/// Dispatcher for basic pure instructions.
pub(super) fn pf_step_basic(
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
        KernelInst::ReadSpecial { dst_r, reg } => pf_step_read_special(st, dst_r, reg, l, env),
        KernelInst::MovU32 { dst_r, src_u32 } => pf_step_mov_u32(st, dst_r, src_u32, l, env),
        KernelInst::MovF32 { dst_f, src_f32 } => pf_step_mov_f32(st, dst_f, src_f32, l, env),
        KernelInst::SmemBase { dst_r, region_id } => pf_step_smem_base(
            st,
            dst_r,
            region_id,
            l,
            env,
        ),
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => pf_step_mul_lo(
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
