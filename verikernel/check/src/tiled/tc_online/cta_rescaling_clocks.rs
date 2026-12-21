//! Barrier visibility and shared-memory clocks across a rescaling shuffle.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_plan::*;
use super::cta_mma_wframe_aux::*;
use super::cta_mma_wframe_smem::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_warp::*;
use super::cta_wgmma_order::*;
use super::cta_wgmma_smem_frame::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn shuffle_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int) -> bool {
    let b = 32 * w;
    let pc = pre.threads[b].pc;
    &&& rescaling_rendezvous(ctx, pre, w)
    &&& post == shuffle_result(shuffle_context(ctx, w), pre, pc)
    &&& cta_state_shapes(post, ctx.n_threads())
    &&& (forall|l: int| 0 <= l < 32 ==> (#[trigger] post.threads[b + l]).pc == pc + 1)
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() && !(b <= u < b + 32) ==> #[trigger] post.threads[u]
            == pre.threads[u])
}

pub(super) proof fn lemma_acquired_range(a: Seq<Map<int, nat>>, lo: int, hi: int, t: int, mb: int)
    requires
        0 <= lo <= t < hi <= a.len(),
        a[t].dom().contains(mb),
    ensures
        tma_acq_join_range(a, lo, hi).dom().contains(mb),
        tma_acq_join_range(a, lo, hi)[mb] >= a[t][mb],
    decreases hi - lo,
{
    if t < hi - 1 {
        lemma_acquired_range(a, lo, hi - 1, t, mb);
    }
}

pub(super) proof fn lemma_shuffle_clocks(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int)
    requires
        ctx.wf(),
        cta_state_shapes(pre, ctx.n_threads()),
        shuffle_frame(ctx, pre, post, w),
    ensures
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
{
    lemma_prologue_geo_facts(ctx);
    let leader = 32 * w;
    let n = ctx.n_threads();
    lemma_vclock_join_ge(pre.vclock, leader, leader + 32, n, leader, leader);
    assert forall|t: int, u: int| 0 <= t < n && 0 <= u < n implies post.vclock[t][u]
        >= pre.vclock[t][u] by {
        if leader <= t < leader + 32 {
            lemma_vclock_join_ge(pre.vclock, leader, leader + 32, n, t, u);
        }
    }
    assert forall|t: int, mb: int|
        0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 32 {
            lemma_acquired_range(pre.tma_acquired, leader, leader + 32, t, mb);
        }
    }
}

pub proof fn lemma_shuffle_smem(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        ctx.geo().backend == TcBackend::MmaSync ==> tc_mma_local_inv(ctx, pre, g),
    ensures
        tc_inv_smem(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let b = 32 * w;
    let pc = pre.threads[b].pc;
    reveal(tc_inv_shapes);
    lemma_shuffle_clocks(ctx, pre, post, w);
    if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        reveal(tc_inv_threads);
        assert(g.q_phase is Ready);
        assert(tc_th_loop_ok(ctx, pre, g, b));
        let f = MmaWarpFrame { pre, post, g, g2: g, gw: w, pc, read_rows: None, read_in_q: false };
        lemma_mma_warp_smem_ok(ctx, f);
    } else {
        lemma_hopper_pcs_order(ctx);
        let lp = &ctx.plan.lp;
        assert forall|t: int| 0 <= t < ctx.n_threads() implies ((#[trigger] post.threads[t]).pc
            > lp.vt_bar_post_pc) == (pre.threads[t].pc > lp.vt_bar_post_pc) && ((lp.vt_start_pc
            <= post.threads[t].pc < lp.vt_fence_pc) ==> (lp.vt_start_pc <= pre.threads[t].pc
            < lp.vt_fence_pc)) by {
            if b <= t < b + 32 {
                assert(pre.threads[b + (t - b)].pc == pc && post.threads[b + (t - b)].pc == pc + 1);
            }
        }
        lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_shuffle_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
    ensures
        tc_inv_barriers(ctx, post, g),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_barriers);
    let leader = 32 * w;
    let pc = pre.threads[leader].pc;
    lemma_shuffle_clocks(ctx, pre, post, w);
    assert(post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat <==> pre.threads[0].pc > (
    ctx.plan.pcs.bar0_pc - 2) as nat) by {
        if w == 0 {
            assert(pre.threads[32 * w + 0].pc == pc && post.threads[32 * w + 0].pc == pc + 1);
        } else {
            assert(post.threads[0] == pre.threads[0]);
        }
    }
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < ctx.geo().stages implies match g.slots[si as int] {
        TcSlotPhase::Filling { ep, .. } if ep > 0 => (forall|u: int|
            0 <= u < ctx.n_threads() ==> post.vclock[0][u] >= post.barrier_phase_vclock[(
                ctx.empty_bar_addr(si),
                (ep - 1) as nat,
            )][u]) && tma_has_acquired(
            post.tma_acquired[0],
            ctx.full_bar_addr(si),
            (ep - 1) as nat,
        ),
        _ => true,
    } by {
        assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(0) + 8 * (si as int));
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 => {
                if w == 0 {
                    lemma_tma_acq_join_ge(
                        pre.tma_acquired,
                        0,
                        32,
                        0,
                        ctx.full_bar_addr(si),
                        (ep - 1) as nat,
                    );
                }
            },
            _ => {},
        }
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let gt = #[trigger] g.th[t];
        let qb = ctx.q_bar_addr();
        &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(post, t, qb)
            && (forall|si: nat|
            si < ctx.geo().stages ==> barrier_visible_to(post, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> post.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
            post.tma_acquired[t],
            qb,
            0nat,
        ))
        &&& (!gt.q_waited ==> !post.consumer_cursor[t].dom().contains(qb))
        &&& (forall|si: nat|
            si < ctx.geo().stages ==> {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = gt.slot_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
                &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                    post.tma_acquired[t],
                    fm,
                    (lap - 1) as nat,
                ))
            })
        &&& (t == 0 ==> forall|si: nat|
            si < ctx.geo().stages ==> {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = gt.empty_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
            })
    } by {
        assert(g.th[t].iter <= ctx.num_iters() && pre.threads[t].pc < ctx.lines().len());
        if leader <= t < leader + 32 {
            let lane = t - leader;
            assert(pre.threads[32 * w + lane].pc == pc);
            assert(barrier_visible_to(pre, t, ctx.q_bar_addr()));
            let qow = pre.barrier_init_owner[ctx.q_bar_addr()] as int;
            assert(0 <= qow < ctx.n_threads() && post.vclock[t].len() == ctx.n_threads()
                && post.vclock[t][qow] >= pre.vclock[t][qow]);
            assert forall|si: nat| si < ctx.geo().stages implies barrier_visible_to(
                post,
                t,
                #[trigger] ctx.full_bar_addr(si),
            ) && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
                let fm = ctx.full_bar_addr(si);
                let em = ctx.empty_bar_addr(si);
                assert(barrier_visible_to(pre, t, fm) && barrier_visible_to(pre, t, em));
                let fow = pre.barrier_init_owner[fm] as int;
                let eow = pre.barrier_init_owner[em] as int;
                assert(0 <= fow < ctx.n_threads() && post.vclock[t][fow] >= pre.vclock[t][fow]);
                assert(0 <= eow < ctx.n_threads() && post.vclock[t][eow] >= pre.vclock[t][eow]);
            }
            if g.th[t].q_waited {
                lemma_tma_acq_join_ge(
                    pre.tma_acquired,
                    leader,
                    leader + 32,
                    t,
                    ctx.q_bar_addr(),
                    0nat,
                );
            }
            assert forall|si: nat| si < ctx.geo().stages implies {
                let fm = #[trigger] ctx.full_bar_addr(si);
                let lap = g.th[t].slot_laps[si as int];
                lap > 0 ==> tma_has_acquired(post.tma_acquired[t], fm, (lap - 1) as nat)
            } by {
                let fm = ctx.full_bar_addr(si);
                let lap = g.th[t].slot_laps[si as int];
                assert(g.th[t].slot_laps[si as int] == lap);
                if lap > 0 {
                    assert(tma_has_acquired(pre.tma_acquired[t], fm, (lap - 1) as nat));
                    lemma_tma_acq_join_ge(
                        pre.tma_acquired,
                        leader,
                        leader + 32,
                        t,
                        fm,
                        (lap - 1) as nat,
                    );
                }
            }
        } else {
            assert(post.threads[t] == pre.threads[t]);
        }
    }
}

} // verus!
