//! Transaction arrival and barrier accounting for a KV ring slot.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// `tc_unarrived_count(all_false)` equals `n` by induction on `n`.
pub proof fn lemma_unarrived_all_false(n: nat)
    ensures
        tc_unarrived_count(Seq::new(n, |_: int| false)) == n,
    decreases n,
{
    reveal(Seq::filter);
    let s = Seq::new(n, |_: int| false);
    if n == 0 {
        assert(s =~= Seq::empty());
    } else {
        let prev = Seq::new((n - 1) as nat, |_: int| false);
        assert(s.drop_last() =~= prev);
        assert(!s.last());
        lemma_unarrived_all_false((n - 1) as nat);
    }
}

/// Readiness for `MbarrierArriveExpectTx(full[si], 2 * kv_tile_bytes)`.
pub proof fn lemma_kv_expect_tx_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, si: nat)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        si < ctx.geo().stages,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        g.slots[si as int] is Filling,
        g.slots[si as int]->Filling_issued == (2 * ctx.geo().d_halves) as nat,
        !g.slots[si as int]->Filling_expect_done,
    ensures
        2 * ctx.geo().kv_tile_bytes <= 1048575,
        barrier_visible_to(pre, 0, ctx.full_bar_addr(si)),
        phase::change(
            pre.barriers[ctx.full_bar_addr(si)],
            phase::Change::Arrive((2 * ctx.geo().kv_tile_bytes) as u32),
        ) is Some,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_geo_byte_sizes(ctx);
    let b = ctx.geo().kv_half_bytes as nat;
    let h = ctx.geo().d_halves as nat;
    assert((2 * h) * b == 2 * (h * b)) by (nonlinear_arith);
    reveal(tc_inv_barriers);
    assert(tc_bar_thread_ok(ctx, pre, g, 0) && tc_bar_slot_ok(ctx, pre, g, si));
}

/// Preserve `tc_inv_barriers` across `MbarrierArriveExpectTx(full[si], 2 * kv_tile_bytes)`.
pub(super) proof fn lemma_kv_expect_tx_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    si: nat,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        si < ctx.geo().stages && g.slots.len() == ctx.geo().stages as nat && g.th.len()
            == ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.threads[0].pc > ctx.pm.bar0_pc as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.slots[si as int] is Filling && g.slots[si as int]->Filling_issued == (2
            * ctx.geo().d_halves) as nat,
        !g.slots[si as int]->Filling_expect_done,
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let iter = g.slots[si as int]->Filling_iter;
            let fm = ctx.full_bar_addr(si);
            let n = ctx.n_threads();
            let rem = tc_pending_rem(pre.pending_loads, fm);
            let next_slot = if rem == 0 {
                TcSlotPhase::Readable { ep, iter, arrived: Seq::new(n, |_: int| false) }
            } else {
                TcSlotPhase::Filling {
                    ep,
                    iter,
                    issued: (2 * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }
            };
            let key = (fm, ep);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            let tx = (2 * ctx.geo().kv_tile_bytes) as u32;
            &&& g2 == (TcCtaGhost { slots: g.slots.update(si as int, next_slot), ..g })
            &&& phase::change(pre.barriers[fm], phase::Change::Arrive(tx)) is Some
            &&& post.barriers == pre.barriers.insert(
                fm,
                phase::change(pre.barriers[fm], phase::Change::Arrive(tx))->Some_0,
            )
            &&& post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock.insert(
                key,
                vclock_max_two(prev_pvc, pre.vclock[0]),
            )
            &&& post.barrier_phase_tma == pre.barrier_phase_tma.insert(
                key,
                map_max_nat(prev_pacq, pre.tma_acquired[0]),
            )
            &&& post.vclock == pre.vclock.update(0, vclock_tick(pre.vclock[0], 0))
            &&& post.pending_loads == pre.pending_loads
            &&& post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
        }),
        pre.vclock.len() == ctx.n_threads() && pre.vclock[0].len() == ctx.n_threads(),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g.th[u]).slot_laps.len()
                == ctx.geo().stages as nat && g.th[u].slot_laps[si as int]
                <= g.slots[si as int]->Filling_ep,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_pending_rem);
    hide(tma_has_acquired);
    hide(tc_bar_thread_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let fm = ctx.full_bar_addr(si);
    let ep = g.slots[si as int]->Filling_ep;
    let n = ctx.n_threads();
    let rem = tc_pending_rem(pre.pending_loads, fm);
    let h = geo.d_halves as nat;
    let b = geo.kv_half_bytes as nat;
    assert((2 * h) * b == 2 * (h * b)) by (nonlinear_arith);
    if rem == 0 {
        lemma_unarrived_all_false(n);
    }
    reveal(tc_inv_barriers);
    assert forall|sj: nat|
        #![trigger ctx.full_bar_addr(sj)]
        #![trigger g2.slots[sj as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, sj)]
        sj < geo.stages implies tc_bar_slot_ok(ctx, post, g2, sj) by {
        assert(tc_bar_slot_ok(ctx, pre, g, sj));
        assert(ctx.empty_bar_addr(sj) != fm && (sj != si ==> ctx.full_bar_addr(sj) != fm));
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < n implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(g2.th[u] == g.th[u] && g.th[u].slot_laps[si as int] <= ep);
        reveal(tc_bar_thread_ok);
        assert(tc_bar_thread_ok(ctx, pre, g, u));
        if post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat {
            assert(barrier_visible_to(pre, u, ctx.q_bar_addr()));
            assert forall|sj: nat|
                #![trigger ctx.full_bar_addr(sj)]
                sj < geo.stages implies barrier_visible_to(post, u, ctx.full_bar_addr(sj))
                && barrier_visible_to(post, u, ctx.empty_bar_addr(sj)) by {
                assert(barrier_visible_to(pre, u, ctx.full_bar_addr(sj)) && barrier_visible_to(
                    pre,
                    u,
                    ctx.empty_bar_addr(sj),
                ));
            }
        }
    }
}

/// Preserve clauses 1..5 across `MbarrierArriveExpectTx(full[si], 2 * kv_tile_bytes)`.
pub proof fn lemma_kv_expect_tx_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    si: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        si < ctx.geo().stages,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        pre.threads[0].pc + 1 < ctx.plan.pcs.loop_exit_pc as nat,
        (pre.threads[0].pc < ctx.pm.loop_hdr_pc as nat) == (pre.threads[0].pc + 1
            < ctx.pm.loop_hdr_pc as nat),
        g.slots[si as int] is Filling && g.slots[si as int]->Filling_issued == (2
            * ctx.geo().d_halves) as nat,
        !g.slots[si as int]->Filling_expect_done,
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let fm = ctx.full_bar_addr(si);
            let n = ctx.n_threads();
            let key = (fm, ep);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            let tx = (2 * ctx.geo().kv_tile_bytes) as u32;
            &&& phase::change(pre.barriers[fm], phase::Change::Arrive(tx)) is Some
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
                barriers: pre.barriers.insert(
                    fm,
                    phase::change(pre.barriers[fm], phase::Change::Arrive(tx))->Some_0,
                ),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[0]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[0]),
                ),
                vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
                wgmma_unfenced_r: post.wgmma_unfenced_r,
                ..pre
            })
            &&& post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len()
        }),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g.th[u]).slot_laps[si as int]
                <= g.slots[si as int]->Filling_ep,
        tc_bar_epoch_of(ctx, g.th[0].iter, pre.threads[0].pc + 1) == tc_bar_epoch_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Block) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Block,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warp) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Warp,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warpgroup)
            == tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc, CollectiveScope::Warpgroup),
        (pre.threads[0].pc + 1 > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[0].pc
            > ctx.plan.lp.vt_bar_post_pc as nat),
        (pre.threads[0].pc + 1 >= ctx.plan.lp.vt_start_pc as nat && pre.threads[0].pc + 1
            < ctx.plan.lp.vt_fence_pc as nat) == (pre.threads[0].pc
            >= ctx.plan.lp.vt_start_pc as nat && pre.threads[0].pc
            < ctx.plan.lp.vt_fence_pc as nat),
    ensures
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let iter = g.slots[si as int]->Filling_iter;
            let rem = tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(si));
            let next_slot = if rem == 0 {
                TcSlotPhase::Readable {
                    ep,
                    iter,
                    arrived: Seq::new(ctx.n_threads(), |_: int| false),
                }
            } else {
                TcSlotPhase::Filling {
                    ep,
                    iter,
                    issued: (2 * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }
            };
            g2 == (TcCtaGhost { slots: g.slots.update(si as int, next_slot), ..g })
        }),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    super::cta_tma_update::lemma_kv_arrival_update(ctx, pre, post, g, si)
}

} // verus!
