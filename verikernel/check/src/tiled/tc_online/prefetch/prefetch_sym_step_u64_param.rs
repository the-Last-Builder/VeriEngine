//! Parameter loads, widening conversions, and agreement for 64-bit register writes.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_pf_agrees_set_rd(
    st: PfSymFile,
    next: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    dst: Reg64,
)
    requires
        st.agrees(ac, th, iv),
        next.r@ == st.r@ && next.rd@.len() == st.rd@.len() && next.p@ == st.p@ && next.f@ == st.f@,
        (dst.id as int) < st.rd@.len(),
        forall|i: int| 0 <= i < st.rd@.len() && i != dst.id as int ==> next.rd@[i] == st.rd@[i],
        match pf_eval_u64(&ac.l, ac.place, ac.ctx, ac.ec, next.rd@[dst.id as int]) {
            Some(v) => 0 <= v < 18446744073709551616,
            None => true,
        },
    ensures
        forall|v: int|
            0 <= v < 18446744073709551616 && (match pf_eval_u64(
                &ac.l,
                ac.place,
                ac.ctx,
                ac.ec,
                next.rd@[dst.id as int],
            ) {
                Some(ev) => v == ev,
                None => true,
            }) ==> next.agrees(ac, spec_with_pc(spec_set_rd(th, dst.id, v), th.pc + 1), iv),
{
    reveal(PfSymFile::agrees);
    assert forall|v: int|
        0 <= v < 18446744073709551616 && (match pf_eval_u64(
            &ac.l,
            ac.place,
            ac.ctx,
            ac.ec,
            next.rd@[dst.id as int],
        ) {
            Some(ev) => v == ev,
            None => true,
        }) implies next.agrees(ac, spec_with_pc(spec_set_rd(th, dst.id, v), th.pc + 1), iv) by {
        let th2 = spec_with_pc(spec_set_rd(th, dst.id, v), th.pc + 1);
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

pub(super) fn pf_step_ld_param_u64(
    st: &PfSymFile,
    dst_rd: Reg64,
    param_id: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd, param_id } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (param_id as usize) >= l.params.len()
        || !matches!(l.params[param_id as usize].kind, CoreParamKind::Ptr { .. }) || param_id
        != env.out_buf || env.num_threads != 32 {
        return None;
    }
    let mut next = st.clone_file();
    next.rd.set(dst_rd.id as usize, PfSymU64::PtrBuf(param_id));
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::LoadParamU64 { dst_rd, param_id };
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
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

pub(super) fn pf_step_ld_param_tma(
    st: &PfSymFile,
    dst_rd: Reg64,
    param_id: u32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::LoadParamTensorMap { dst_rd, param_id } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (param_id as usize) >= l.params.len() {
        return None;
    }
    let map_id = match l.params[param_id as usize].kind {
        CoreParamKind::TensorMap { map_id } => map_id,
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(dst_rd.id as usize, PfSymU64::TmaDesc { param_id, map_id });
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::LoadParamTensorMap { dst_rd, param_id };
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
            assert(l.params@[param_id as int].kind is TensorMap);
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

pub(super) fn pf_step_cvt_u64(
    st: &PfSymFile,
    dst_rd: Reg64,
    src_r: Reg32,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::CvtU64U32 { dst_rd, src_r } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (src_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match st.r[src_r.id as usize] {
        PfSymU32::GmmaLo14 { region, slot_kind, stride, off } if region == env.arena_region
            && stride == env.slot_stride && off < env.slot_stride => PfSymU64::GmmaWide {
            region,
            slot_kind,
            stride,
            off,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(dst_rd.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::CvtU64U32 { dst_rd, src_r };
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
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

} // verus!
