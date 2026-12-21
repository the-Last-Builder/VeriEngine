//! Selection of the two max and two mass butterfly pairs.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_warp::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::model_proofs::warp::shuffle::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::shuffle::*;
use vstd::prelude::*;

verus! {

pub open spec fn rescaling_no_pending(st: CtaState, t: int) -> bool {
    forall|pi: int|
        0 <= pi < st.pending_wgmmas.len() ==> (#[trigger] st.pending_wgmmas[pi]).warpgroup != (t
            / 128) as nat
}

proof fn lemma_rescaling_epoch(ctx: TcCtaCtx, pc: nat, it: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        rescaling_in_range(ctx.plan.pcs, pc),
    ensures
        tc_wg_epoch_of(ctx, it, pc) % tc_wgmma_ops_per_iter(ctx.geo()) == 4 * ctx.geo().d_halves
            + 3,
{
    lemma_hopper_pcs_order(ctx);
    let n = tc_wgmma_ops_per_iter(ctx.geo());
    let ns = (4 * ctx.geo().d_halves) as nat;
    assert(tc_wg_epoch_of(ctx, it, pc) == it * n + (ns + 3));
    if ctx.geo().d_halves == 1 {
        assert(n == 14 && ns == 4);
        assert((it * 14 + 7) % 14 == 7);
    } else {
        assert(n == 18 && ns == 8);
        assert((it * 18 + 11) % 18 == 11);
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_rescaling_pending(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g),
        rescaling_in_range(ctx.plan.pcs, st.threads[t].pc),
    ensures
        rescaling_no_pending(st, t),
{
    lemma_prologue_geo_facts(ctx);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_pcs_order(ctx);
        reveal(tc_wgmma_local_inv);
        let wg = t / 128;
        let leader = 128 * wg;
        let n = tc_wgmma_ops_per_iter(ctx.geo());
        let ns = (4 * ctx.geo().d_halves) as nat;
        assert(tc_hopper_wg_ok(ctx, st, g, wg));
        touch(st.threads[leader + t % 128]);
        let pc = st.threads[t].pc;
        let e = tc_wg_epoch_of(ctx, g.th[leader].iter, st.threads[leader].pc);
        assert(e == tc_wg_epoch_of(ctx, g.th[t].iter, pc));
        lemma_rescaling_epoch(ctx, pc, g.th[t].iter);
        assert(e % n == ns + 3);
        assert(wg_pending(st.pending_wgmmas, wg as nat).len() == 0);
        assert forall|i: int| 0 <= i < st.pending_wgmmas.len() implies (
        #[trigger] st.pending_wgmmas[i]).warpgroup != wg as nat by {
            if st.pending_wgmmas[i].warpgroup == wg as nat {
                lemma_filter_elem_in(st.pending_wgmmas, wg as nat, i);
            }
        }
    } else {
        reveal(tc_inv_pending);
    }
}

proof fn lemma_local_sum_ready(ctx: TcCtaCtx, x: RescalingLane, t: int)
    requires
        ctx.wf(),
        x.th.pc == ctx.plan.pcs.sum_shfl0_pc,
        lane_sums(ctx, x, t, 0),
    ensures
        spec_current_f(x.th, ctx.plan.lp.f_sc[0]) is Ok,
{
    lemma_rescaling_plan(ctx);
    let m = local_terms(ctx, x, t, 0);
    let n = ctx.geo().bc as int / 4;
    let i = 4 * ((n - 1) / 2) + (n - 1) % 2;
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    assert(weight_sum(ctx, i) < x.th.pc);
    touch(stripe_mass(m, t % 4, n as nat));
    assert(mass_reg(x, ctx.plan.lp.f_sc[0], stripe_mass(m, t % 4, n as nat), n as nat, n as nat));
}

proof fn lemma_shuffle_source(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        tc_rescaling_local_inv(ctx, st, g),
        rescaling_pc_is_warp(ctx.plan.pcs, st.threads[t].pc),
    ensures
        spec_current_f(
            st.threads[t],
            rescaling_shuffle_inst(ctx, st.threads[t].pc)->ShflSyncBflyF32_src_f,
        ) is Ok,
{
    lemma_rescaling_plan(ctx);
    let p = ctx.plan.pcs;
    let pc = st.threads[t].pc;
    let x = rescaling_lane(st, g, t);
    let f = ctx.plan.lp.f_sc;
    assert(tc_rescaling_max_ok(ctx, st, g, t) && tc_rescaling_ex2_ok(ctx, st, g, t)) by {
        reveal(tc_rescaling_local_inv);
        assert(tc_rescaling_s1_ok(ctx, st, g, t));
    }
    if pc < p.ex2_pc {
        reveal(lane_max_ok);
        if pc < p.max_shfl1_pc {
            assert(spec_current_f(x.th, f[0]) is Ok);
        } else {
            assert(spec_current_f(x.th, f[1]) is Ok);
        }
    } else {
        reveal(lane_ex2_ok);
        if pc == p.sum_shfl0_pc {
            assert(weight_band(ctx, x, t));
            lemma_local_sum_ready(ctx, x, t);
        } else if pc < p.sum_shfl1_pc {
            assert(spec_current_f(x.th, f[0]) is Ok);
        } else {
            assert(spec_current_f(x.th, f[1]) is Ok);
        }
    }
}

pub open spec fn rescaling_rendezvous(ctx: TcCtaCtx, st: CtaState, w: int) -> bool {
    let pc = st.threads[32 * w].pc;
    &&& 0 <= w < ctx.n_threads() / 32
    &&& rescaling_pc_is_warp(ctx.plan.pcs, pc)
    &&& (forall|l: int| 0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc)
    &&& rescaling_no_pending(st, 32 * w)
}

pub proof fn lemma_rescaling_shuffle_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        tc_rescaling_local_inv(ctx, st, g),
        rescaling_rendezvous(ctx, st, w),
    ensures
        shuffle_ready_at(shuffle_context(ctx, w), st, st.threads[32 * w].pc),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] g.th[32 * w + l]).iter == g.th[32 * w].iter,
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let b = 32 * w;
    let pc = st.threads[b].pc;
    lemma_rescaling_line_scope(ctx, pc);
    let inst = rescaling_shuffle_inst(ctx, pc);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    assert forall|l: int| #![trigger st.threads[b+l]] #![trigger g.th[b+l]] 0 <= l < 32 implies {
        let th = st.threads[b + l];
        &&& g.th[b + l].iter == g.th[b].iter
        &&& th.pc == pc && spec_state_well_formed(th)
        &&& st.warp_branch_history[b + l] == st.warp_branch_history[b]
        &&& inst->ShflSyncBflyF32_dst_f.id < th.f.len()
        &&& spec_current_f(th, inst->ShflSyncBflyF32_src_f) is Ok
        &&& wgmma_reg_hazard_free(st.pending_wgmmas, b + l, inst)
    } by {
        touch((st.threads[b + l], st.threads[b]));
        lemma_rescaling_same_phase(ctx, st, g, b, b + l);
        assert(g.th[b + l].iter == g.th[b].iter);
        assert((b + l) / 128 == b / 128);
        lemma_shuffle_source(ctx, st, g, b + l);
    }
}

pub proof fn lemma_rescaling_shuffle_step(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    w: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_rescaling_local_inv(ctx, st, g),
        rescaling_rendezvous(ctx, st, w),
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
            post,
        ),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
            post,
            w,
            st.threads[32 * w].pc,
        ),
        cta_state_shapes(post, ctx.n_threads()),
        post == shuffle_result(shuffle_context(ctx, w), st, st.threads[32 * w].pc),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] post.threads[32 * w + l]).pc == st.threads[32 * w].pc + 1,
        forall|u: int|
            0 <= u < ctx.n_threads() && !(32 * w <= u < 32 * w + 32) ==> #[trigger] post.threads[u]
                == st.threads[u],
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_shuffle_ready(ctx, st, g, w);
    let pc = st.threads[32 * w].pc;
    let c = shuffle_context(ctx, w);
    lemma_shuffle_execute(c, st, pc);
    let post = shuffle_result(c, st, pc);
    let lanes = st.threads.subrange(32 * w, 32 * w + 32);
    let next = post.threads.subrange(32 * w, 32 * w + 32);
    assert(shuffle_step(ctx.lines(), lanes) == Some(next)) by {
        reveal(cta_step_warp);
    }
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.threads[32 * w + l]).pc == pc
        + 1 by {
        lemma_shuffle_lane(ctx.lines(), lanes, next, l);
        assert(next[l] == post.threads[32 * w + l]);
    }
    reveal(cta_step);
    post
}

} // verus!
