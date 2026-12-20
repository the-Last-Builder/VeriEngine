//! Barrier preservation under monotone vector clocks.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Monotone `vclock` / `tma_acquired` frame for `tc_inv_barriers` when barriers & cursors are unchanged.
pub proof fn lemma_hopper_vclock_mono_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_inv_barriers(ctx, pre, g),
        ctx.n_threads() > 0,
        pre.threads[0].pc > ctx.plan.pcs.bar0_pc as nat && post.threads[0].pc
            > ctx.plan.pcs.bar0_pc as nat,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> ((#[trigger] post.threads[t]).pc
                > ctx.plan.pcs.bar0_pc as nat) == (pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_barriers(ctx, post, g),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    assert(pre.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat && post.threads[0].pc > (
    ctx.plan.pcs.bar0_pc - 2) as nat);
    assert forall|t: int| 0 <= t < n implies {
        let gt = #[trigger] g.th[t];
        &&& (post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(post, t, qb)
            && (forall|si: nat|
            si < geo.stages ==> barrier_visible_to(post, t, #[trigger] ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si))))
        &&& (gt.q_waited ==> post.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
            post.tma_acquired[t],
            qb,
            0nat,
        ))
        &&& (!gt.q_waited ==> !post.consumer_cursor[t].dom().contains(qb))
        &&& (forall|si: nat|
            si < geo.stages ==> {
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
            si < geo.stages ==> {
                let em = #[trigger] ctx.empty_bar_addr(si);
                let lap = gt.empty_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
            })
    } by {
        touch((g.th[t], post.threads[t], pre.tma_acquired[t].dom().contains(qb)));
        if post.threads[t].pc > ctx.plan.pcs.bar0_pc as nat {
            assert(barrier_visible_to(pre, t, qb));
            let ow = pre.barrier_init_owner[qb] as int;
            assert(0 <= ow < n && post.vclock[t][ow] >= pre.vclock[t][ow]);
            assert forall|si: nat| si < geo.stages implies barrier_visible_to(
                post,
                t,
                #[trigger] ctx.full_bar_addr(si),
            ) && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
                let fm = ctx.full_bar_addr(si);
                let em = ctx.empty_bar_addr(si);
                assert(barrier_visible_to(pre, t, fm) && barrier_visible_to(pre, t, em));
                let of = pre.barrier_init_owner[fm] as int;
                let oe = pre.barrier_init_owner[em] as int;
                assert(post.vclock[t][of] >= pre.vclock[t][of] && post.vclock[t][oe]
                    >= pre.vclock[t][oe]);
            }
        }
        assert forall|si: nat| si < geo.stages implies {
            let fm = #[trigger] ctx.full_bar_addr(si);
            g.th[t].slot_laps[si as int] > 0 ==> tma_has_acquired(
                post.tma_acquired[t],
                fm,
                (g.th[t].slot_laps[si as int] - 1) as nat,
            )
        } by {
            let fm = ctx.full_bar_addr(si);
            if g.th[t].slot_laps[si as int] > 0 {
                assert(pre.tma_acquired[t].dom().contains(fm));
            }
        }
    }
    assert forall|si: nat| si < geo.stages implies {
        let fm = #[trigger] ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 => (forall|u: int|
                0 <= u < n ==> post.vclock[0][u] >= post.barrier_phase_vclock[(
                    em,
                    (ep - 1) as nat,
                )][u]) && tma_has_acquired(post.tma_acquired[0], fm, (ep - 1) as nat),
            _ => true,
        }
    } by {
        let fm = ctx.full_bar_addr(si);
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, .. } if ep > 0 => {
                assert(pre.tma_acquired[0].dom().contains(fm));
            },
            _ => {},
        }
    }
}

} // verus!
