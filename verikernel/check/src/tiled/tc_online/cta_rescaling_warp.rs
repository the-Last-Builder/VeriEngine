//! Construct the hardware and ideal warp transition from the same pre-shuffle snapshot.
use super::cta_ctx::*;
use super::cta_wgmma_seq::*;
use super::types::*;
use crate::model_proofs::warp::shuffle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::shuffle::*;
use verikernel_model::warp::*;
use vstd::prelude::*;

verus! {

pub open spec fn shuffle_context(ctx: TcCtaCtx, w: int) -> ShflWarpCtx {
    ShflWarpCtx {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members(),
        g: w,
    }
}

pub open spec fn shuffle_ideals(st: CtaState, w: int) -> Seq<IdealValues> {
    Seq::new(32, |l: int| IdealValues { regs: st.ideal_regs[32 * w + l], words: st.global_ideal })
}

pub open spec fn shuffle_result(c: ShflWarpCtx, pre: CtaState, pc: nat) -> CtaState {
    let n = c.contexts.len();
    let b = 32 * c.g;
    let inst = c.lines[pc as int]->Inst_inst;
    let lanes = pre.threads.subrange(b, b + 32);
    let v = shuffle_ideals(pre, c.g);
    let th = shuffle_step(c.lines, lanes)->Some_0;
    let iv = ideal_shuffle_step(c.lines, lanes, v)->Some_0;
    let join = vclock_join_range(pre.vclock, b, b + 32, n);
    let clk = join.update(b, join[b] + 1);
    let acq = tma_acq_join_range(pre.tma_acquired, b, b + 32);
    CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if b <= t < b + 32 {
                    th[t - b]
                } else {
                    pre.threads[t]
                },
        ),
        ideal_regs: Seq::new(
            n,
            |t: int|
                if b <= t < b + 32 {
                    iv[t - b].regs
                } else {
                    pre.ideal_regs[t]
                },
        ),
        vclock: Seq::new(
            n,
            |t: int|
                if b <= t < b + 32 {
                    clk
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if b <= t < b + 32 {
                    acq
                } else {
                    pre.tma_acquired[t]
                },
        ),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, b, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, b, inst),
        ..pre
    }
}

pub open spec fn shuffle_ready_at(c: ShflWarpCtx, pre: CtaState, pc: nat) -> bool {
    let b = 32 * c.g;
    let inst = c.lines[pc as int]->Inst_inst;
    &&& cta_state_shapes(pre, c.contexts.len())
    &&& 0 <= b && b + 32 <= c.contexts.len() && pc < c.lines.len()
    &&& c.lines[pc as int] is Inst
    &&& (inst matches KernelInst::ShflSyncBflyF32 { offset, clamp: 31, membermask: u32::MAX, .. }
        && offset < 32)
    &&& (forall|l: int|
        0 <= l < 32 ==> {
            let th = #[trigger] pre.threads[b + l];
            &&& th.pc == pc && spec_state_well_formed(th)
            &&& pre.warp_branch_history[b + l] == pre.warp_branch_history[b]
            &&& inst->ShflSyncBflyF32_dst_f.id < th.f.len()
            &&& spec_current_f(th, inst->ShflSyncBflyF32_src_f) is Ok
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, b + l, inst)
        })
}

pub proof fn lemma_shuffle_execute(c: ShflWarpCtx, pre: CtaState, pc: nat)
    requires
        shuffle_ready_at(c, pre, pc),
    ensures
        cta_step_warp(
            &c.l,
            c.svc,
            c.c,
            c.place,
            c.lines,
            c.contexts,
            pre,
            shuffle_result(c, pre, pc),
            c.g,
            pc,
        ),
        cta_state_shapes(shuffle_result(c, pre, pc), c.contexts.len()),
{
    let n = c.contexts.len();
    let b = 32 * c.g;
    let inst = c.lines[pc as int]->Inst_inst;
    let lanes = pre.threads.subrange(b, b + 32);
    let v = shuffle_ideals(pre, c.g);
    let dst = inst->ShflSyncBflyF32_dst_f;
    let src = inst->ShflSyncBflyF32_src_f;
    let off = inst->ShflSyncBflyF32_offset;
    assert forall|l: int| 0 <= l < 32 implies {
        let th = #[trigger] lanes[l];
        &&& th.pc == pc && spec_state_well_formed(th)
        &&& dst.id < th.f.len()
        &&& spec_current_f(th, src) is Ok
        &&& pre.warp_branch_history[b + l] == pre.warp_branch_history[b]
    } by {
        touch(pre.threads[b + l]);
        assert(lanes[l] == pre.threads[b + l]);
    }
    assert(lanes[0].pc == pc);
    assert(warp_ready(c.lines, lanes));
    let th = lemma_shuffle_commit(c.lines, lanes, dst, src, off);
    let iv = lemma_ideal_shuffle_commit(c.lines, lanes, v);
    let post = shuffle_result(c, pre, pc);
    assert(post.threads.subrange(b, b + 32) =~= th);
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] iv[l]).words == pre.global_ideal by {
        assert(iv[l] == write_ideal_reg(v[l], dst, v[shuffle_peer(l, off)].regs.get(src.id)));
    }
    assert(shuffle_ideals(post, c.g) =~= iv);
    lemma_vclock_join_ge(pre.vclock, b, b + 32, n, b, b);
    assert forall|t: int| b <= t < b + 32 implies #[trigger] wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        t,
        inst,
    ) by {
        touch(pre.threads[b + (t - b)]);
        assert(pre.threads[t].pc == pc);
    }
    reveal(cta_step_warp);
}

pub proof fn lemma_shuffle_unique(c: ShflWarpCtx, pre: CtaState, post: CtaState, pc: nat)
    requires
        cta_state_shapes(pre, c.contexts.len()),
        cta_state_shapes(post, c.contexts.len()),
        cta_step_warp(&c.l, c.svc, c.c, c.place, c.lines, c.contexts, pre, post, c.g, pc),
        c.lines[pc as int] matches FlatPtxLine::Inst { inst: KernelInst::ShflSyncBflyF32 { .. } },
    ensures
        post == shuffle_result(c, pre, pc),
{
    reveal(cta_step_warp);
    let b = 32 * c.g;
    let lanes = pre.threads.subrange(b, b + 32);
    let v = shuffle_ideals(pre, c.g);
    let out = shuffle_result(c, pre, pc);
    assert(shuffle_step(c.lines, lanes) == Some(post.threads.subrange(b, b + 32)));
    assert(ideal_shuffle_step(c.lines, lanes, v) == Some(shuffle_ideals(post, c.g)));
    assert(post.threads =~= out.threads);
    assert(post.ideal_regs =~= out.ideal_regs) by {
        assert forall|t: int| 0 <= t < c.contexts.len() implies #[trigger] post.ideal_regs[t]
            == out.ideal_regs[t] by {
            if b <= t < b + 32 {
                assert(shuffle_ideals(post, c.g)[t - b].regs == post.ideal_regs[t]);
            } else {
                assert(post.threads[t] == pre.threads[t]);
            }
        }
    }
}

} // verus!
