//! Symbolic pure steppers for predicates and select (`SetpU32`, `SelpU32`).
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

proof fn lemma_pf_agrees_set_p(
    st: PfSymFile,
    next: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    dst: Pred,
)
    requires
        st.agrees(ac, th, iv),
        next.r@ == st.r@ && next.rd@ == st.rd@ && next.p@.len() == st.p@.len() && next.f@ == st.f@,
        (dst.id as int) < st.p@.len(),
        forall|i: int| 0 <= i < st.p@.len() && i != dst.id as int ==> next.p@[i] == st.p@[i],
    ensures
        forall|b: bool|
            (match pf_eval_pred(ac.ctx, ac.ec, next.p@[dst.id as int]) {
                Some(eb) => b == eb,
                None => true,
            }) ==> next.agrees(ac, spec_with_pc(spec_set_p(th, dst.id, b), th.pc + 1), iv),
{
    reveal(PfSymFile::agrees);
    assert forall|b: bool|
        (match pf_eval_pred(ac.ctx, ac.ec, next.p@[dst.id as int]) {
            Some(eb) => b == eb,
            None => true,
        }) implies next.agrees(ac, spec_with_pc(spec_set_p(th, dst.id, b), th.pc + 1), iv) by {
        let th2 = spec_with_pc(spec_set_p(th, dst.id, b), th.pc + 1);
        assert forall|i: int| 0 <= i < next.f@.len() implies match pf_eval_f32(
            ac.ec,
            #[trigger] next.f@[i],
        ) {
            Some((bits, cut)) => 0 <= bits < 4294967296
                && verimath_model::opspec::Storage::F32.finite(bits) && th2.f[i] == Some(bits)
                && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
            next.f@[i] matches PfSymF32::Acc(k) && (k as int) < ac.ec.acc_has_override.len()
                && ac.ec.acc_has_override[k as int] ==> iv.regs.get(i as u32) == Some(cut)),
            None => true,
        } by {
            assert(st.f@[i] == next.f@[i]);
            assert(ideal_reg(th2, iv, RegF32 { id: i as u32 }) == ideal_reg(
                th,
                iv,
                RegF32 { id: i as u32 },
            ));
        }
    }
}

fn pf_step_setp(
    st: &PfSymFile,
    dst_p: Pred,
    op: CmpOp,
    lhs_r: Reg32,
    rhs_u32: U32Operand,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_p.id as usize) >= st.p.len() || (lhs_r.id as usize) >= st.r.len() {
        return None;
    }
    let ls = st.r[lhs_r.id as usize];
    let pv = match (op, ls, rhs_u32) {
        (CmpOp::Eq, PfSymU32::TidX, U32Operand::Imm { val: 0u32 }) => PfSymPred::IsLeader,
        (CmpOp::Eq, PfSymU32::LaneId, U32Operand::Imm { val: 0u32 }) if env.num_threads == 32 => {
            PfSymPred::IsLeader
        },
        (CmpOp::Lt, PfSymU32::LoopK, U32Operand::Reg { reg: rr }) => {
            if (rr.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[rr.id as usize],
                PfSymU32::Const(env.k_val),
            ) {
                return None;
            }
            PfSymPred::LoopCond
        },
        (CmpOp::Lt, PfSymU32::LoopKProd, U32Operand::Reg { reg: rr }) => {
            if (rr.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[rr.id as usize],
                PfSymU32::Const(env.k_val),
            ) {
                return None;
            }
            PfSymPred::HasMore
        },
        (CmpOp::Eq, PfSymU32::CSlotPlus1, U32Operand::Imm { val: stg }) if stg == env.stages => {
            PfSymPred::CWrap
        },
        (CmpOp::Eq, PfSymU32::PSlotPlus1, U32Operand::Imm { val: stg }) if stg == env.stages => {
            PfSymPred::PWrap
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.p.set(dst_p.id as usize, pv);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 };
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
            if let U32Operand::Reg { reg: rr } = rhs_u32 {
                assert(st.r@[rr.id as int] == PfSymU32::Const(env.k_val));
                lemma_pf_agrees_r(st, ac, th, iv, rr);
            }
            lemma_pf_agrees_set_p(*st, next, ac, th, iv, dst_p);
        }
    }
    Some(next)
}

fn pf_step_selp(
    st: &PfSymFile,
    dst_r: Reg32,
    a_u32: U32Operand,
    b_u32: U32Operand,
    pred: Pred,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } },
            *st,
            out->Some_0,
        ),
{
    if (dst_r.id as usize) >= st.r.len() || (pred.id as usize) >= st.p.len() {
        return None;
    }
    let val = match (a_u32, b_u32, st.p[pred.id as usize]) {
        (U32Operand::Imm { val: 0u32 }, U32Operand::Reg { reg: br }, PfSymPred::CWrap) => {
            if (br.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[br.id as usize],
                PfSymU32::CSlotPlus1,
            ) {
                return None;
            }
            PfSymU32::CSlotAdv
        },
        (U32Operand::Reg { reg: ar }, U32Operand::Reg { reg: br }, PfSymPred::CWrap) => {
            if (ar.id as usize) >= st.r.len() || (br.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[ar.id as usize],
                PfSymU32::CParFlip,
            ) || !eq_pf_u32(st.r[br.id as usize], PfSymU32::CPar) {
                return None;
            }
            PfSymU32::CParAdv
        },
        (U32Operand::Imm { val: 0u32 }, U32Operand::Reg { reg: br }, PfSymPred::PWrap) => {
            if (br.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[br.id as usize],
                PfSymU32::PSlotPlus1,
            ) {
                return None;
            }
            PfSymU32::PSlotAdv
        },
        (U32Operand::Reg { reg: ar }, U32Operand::Reg { reg: br }, PfSymPred::PWrap) => {
            if (ar.id as usize) >= st.r.len() || (br.id as usize) >= st.r.len() || !eq_pf_u32(
                st.r[ar.id as usize],
                PfSymU32::PParFlip,
            ) || !eq_pf_u32(st.r[br.id as usize], PfSymU32::PPar) {
                return None;
            }
            PfSymU32::PParAdv
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.r.set(dst_r.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred };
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
            lemma_pf_agrees_p(st, ac, th, iv, pred);
            if let U32Operand::Reg { reg: ar } = a_u32 {
                lemma_pf_agrees_r(st, ac, th, iv, ar);
            }
            if let U32Operand::Reg { reg: br } = b_u32 {
                lemma_pf_agrees_r(st, ac, th, iv, br);
            }
            match st.p@[pred.id as int] {
                PfSymPred::CWrap => lemma_pf_slot_advance(ec.iter, ec.stages, 0),
                PfSymPred::PWrap => lemma_pf_slot_advance(
                    ec.iter + (ec.stages - 1) as nat,
                    ec.stages,
                    1,
                ),
                _ => {},
            }
            let v = pf_eval_u32(l, place, ctx, ec, val)->Some_0;
            assert(0 <= v < 4294967296);
            assert(spec_eval_selp_u32(th, a_u32, b_u32, pred) == Ok(v));
            lemma_pf_agrees_set_r(*st, next, ac, th, iv, dst_r);
        }
    }
    Some(next)
}

/// Dispatcher for `SetpU32` and `SelpU32`.
pub(super) fn pf_step_pred_selp(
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
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => pf_step_setp(
            st,
            dst_p,
            op,
            lhs_r,
            rhs_u32,
            l,
            env,
        ),
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => pf_step_selp(
            st,
            dst_r,
            a_u32,
            b_u32,
            pred,
            l,
            env,
        ),
        _ => None,
    }
}

} // verus!
