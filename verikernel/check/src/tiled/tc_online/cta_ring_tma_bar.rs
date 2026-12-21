//! Load completion advances a barrier only after the last expected byte.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_tma::*;
use super::cta_ring_tma_layout::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::cta_tma_tx::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Completed-tile `tc_inv_barriers` update (`rem == 0`).
#[verifier::rlimit(20)]
pub(super) proof fn lemma_tma_done_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    idx: int,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g) && tc_inv_pending(ctx, pre, g) && tc_inv_shapes(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
        g2 == tc_tma_done_ghost(ctx, pre, g, idx),
        ({
            let ld = pre.pending_loads[idx];
            let next_b = phase::change(
                pre.barriers[ld.mbar_addr],
                phase::Change::Complete(ld.remaining_bytes as u32),
            )->Some_0;
            &&& phase::change(
                pre.barriers[ld.mbar_addr],
                phase::Change::Complete(ld.remaining_bytes as u32),
            ) is Some
            &&& post.barriers == pre.barriers.insert(ld.mbar_addr, next_b)
            &&& post.pending_loads == pre.pending_loads.remove(idx)
            &&& post.threads == pre.threads && post.vclock == pre.vclock
            &&& post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
            &&& post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
        }),
        forall|u: int, si: nat|
            0 <= u < ctx.n_threads() && si < ctx.geo().stages && (
            #[trigger] g.slots[si as int]) is Filling ==> (#[trigger] g.th[u]).slot_laps[si as int]
                <= g.slots[si as int]->Filling_ep,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tma_has_acquired);
    hide(tc_pending_load_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    reveal(tc_inv_shapes);
    lemma_bar_addrs_disjoint(ctx);
    let ld = pre.pending_loads[idx];
    let mb = ld.mbar_addr;
    let geo = ctx.geo();
    let n = ctx.n_threads();
    if mb != ctx.q_bar_addr() {
        let si = choose|si: nat| si < geo.stages && mb == ctx.full_bar_addr(si);
        assert(si < geo.stages && mb == ctx.full_bar_addr(si));
        assert forall|s: nat| s < geo.stages && #[trigger] ctx.full_bar_addr(s) == mb implies s
            == si by {}
    }
    assert(ld.remaining_bytes <= 8192);
    lemma_pending_rem_remove(pre.pending_loads, idx, mb);
    lemma_pending_rem_remove(pre.pending_loads, idx, ctx.q_bar_addr());
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < geo.stages implies tc_pending_rem(
        post.pending_loads,
        ctx.full_bar_addr(si),
    ) == (if ctx.full_bar_addr(si) == mb {
        tc_pending_rem(pre.pending_loads, mb) - ld.remaining_bytes
    } else {
        tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(si)) as int
    }) by {
        lemma_pending_rem_remove(pre.pending_loads, idx, ctx.full_bar_addr(si));
    }
    lemma_unarrived_all_false(n);
    reveal(tc_inv_barriers);
    assert forall|a: int| #[trigger]
        post.barriers.dom().contains(a) implies pre.barriers.dom().contains(a) by {}
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g2.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
        si < geo.stages implies tc_bar_slot_ok(ctx, post, g2, si) by {
        assert(tc_bar_slot_ok(ctx, pre, g, si) && ctx.empty_bar_addr(si) != mb);
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < n implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
        if post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat {
            assert(barrier_visible_to(pre, u, ctx.q_bar_addr()));
            assert forall|si: nat|
                #![trigger ctx.full_bar_addr(si)]
                si < geo.stages implies barrier_visible_to(post, u, ctx.full_bar_addr(si))
                && barrier_visible_to(post, u, ctx.empty_bar_addr(si)) by {
                assert(barrier_visible_to(pre, u, ctx.full_bar_addr(si)) && barrier_visible_to(
                    pre,
                    u,
                    ctx.empty_bar_addr(si),
                ));
            }
        }
        assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < geo.stages implies {
            let fm = ctx.full_bar_addr(si);
            let lap = g2.th[u].slot_laps[si as int];
            &&& (lap == 0 ==> !post.consumer_cursor[u].dom().contains(fm))
            &&& (lap > 0 ==> post.consumer_cursor[u].get(fm) == Some(lap) && tma_has_acquired(
                post.tma_acquired[u],
                fm,
                (lap - 1) as nat,
            ) && (post.barriers.dom().contains(fm) && post.barriers[fm].generation == lap
                ==> post.barriers[fm].observed))
        } by {
            let fm = ctx.full_bar_addr(si);
            if fm == mb && g.slots[si as int] is Filling {
                assert(g.th[u].slot_laps[si as int] <= g.slots[si as int]->Filling_ep);
            }
        }
    }
}

} // verus!
