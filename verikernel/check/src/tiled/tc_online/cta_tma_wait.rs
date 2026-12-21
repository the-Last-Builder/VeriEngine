//! Reusable `MbarrierWaitParity` preservation lemmas for Q (`q_bar`),
//! consumer KV (`full[si]`), and producer KV (`empty[si]`, both `ep == 0`
//! `init_empty_poll` and `ep > 0` reuse) across prologue and loop.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
pub(super) use super::cta_tma_smem::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Preserve `tc_inv_barriers` when thread `t` completes a wait on `addr` (`ready && !init_empty`).
pub(super) proof fn lemma_wait_barriers_update(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g.slots.len()
            == ctx.geo().stages as nat,
        g2.q_phase == g.q_phase && g2.slots == g.slots,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u] && g2.th[u]
                == g.th[u],
        pre.threads[t].pc > ctx.plan.pcs.bar0_pc as nat && post.threads[t].pc
            > ctx.plan.pcs.bar0_pc as nat,
        (post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat) == (pre.threads[0].pc > (
        ctx.plan.pcs.bar0_pc - 2) as nat),
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma && post.pending_loads == pre.pending_loads,
        post.barriers.dom() == pre.barriers.dom(),
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) ==> post.barriers[mb].address
                == pre.barriers[mb].address && post.barriers[mb].generation
                == pre.barriers[mb].generation && post.barriers[mb].expected
                == pre.barriers[mb].expected && post.barriers[mb].pending
                == pre.barriers[mb].pending && post.barriers[mb].debt == pre.barriers[mb].debt && (
            pre.barriers[mb].observed ==> post.barriers[mb].observed),
        forall|u: int, k: int|
            0 <= u < ctx.n_threads() && 0 <= k < ctx.n_threads() ==> (#[trigger] post.vclock[u][k])
                >= pre.vclock[u][k],
        forall|u: int, mb: int, ep: nat|
            0 <= u < ctx.n_threads() && #[trigger] tma_has_acquired(pre.tma_acquired[u], mb, ep)
                ==> tma_has_acquired(post.tma_acquired[u], mb, ep),
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.consumer_cursor[u]
                == pre.consumer_cursor[u],
        tc_bar_thread_ok(ctx, post, g2, t),
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_pending_rem);
    hide(tc_unarrived_count);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_barriers);
    let geo = ctx.geo();
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g2.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
        si < geo.stages implies tc_bar_slot_ok(ctx, post, g2, si) by {
        assert(tc_bar_slot_ok(ctx, pre, g, si));
        let fm = ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        if pre.barriers.dom().contains(fm) {
            assert(post.barriers[fm].generation == pre.barriers[fm].generation);
        }
        if pre.barriers.dom().contains(em) {
            assert(post.barriers[em].generation == pre.barriers[em].generation);
        }
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        if u != t {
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
                if pre.barriers.dom().contains(fm) {
                    assert(post.barriers[fm].generation == pre.barriers[fm].generation);
                }
            }
        }
    }
}

/// Clocks increase after a successful non-initial wait.
pub(super) proof fn lemma_mbar_wait_post_props(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    t: int,
    addr: int,
    cursor: nat,
)
    requires
        0 <= t < pre.threads.len() && cta_state_shapes(pre, pre.threads.len()),
        pre.barriers.dom().contains(addr),
        (pre.threads[t].pc as int) < ctx.lines().len(),
        ctx.lines()[pre.threads[t].pc as int] is Inst,
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is MbarrierWaitParity,
        ({
            let inst = ctx.lines()[pre.threads[t].pc as int]->Inst_inst;
            let pred = inst->MbarrierWaitParity_pred;
            (pred.id as int) < pre.threads[t].p.len() && post == mbar_wait_post(
                pre,
                t,
                pre.threads[t],
                pred,
                addr,
                pre.barriers[addr],
                cursor,
                false,
                inst,
                true,
            )
        }),
    ensures
        cta_state_shapes(post, pre.threads.len()),
        post.barriers.dom() == pre.barriers.dom() && post.barriers[addr].observed,
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) ==> post.barriers[mb].address
                == pre.barriers[mb].address && post.barriers[mb].generation
                == pre.barriers[mb].generation && post.barriers[mb].expected
                == pre.barriers[mb].expected && post.barriers[mb].pending
                == pre.barriers[mb].pending && post.barriers[mb].debt == pre.barriers[mb].debt && (
            pre.barriers[mb].observed ==> post.barriers[mb].observed),
        forall|u: int, k: int|
            0 <= u < pre.threads.len() && 0 <= k < pre.threads.len() ==> (
            #[trigger] post.vclock[u][k]) >= pre.vclock[u][k],
        pre.barrier_phase_vclock.dom().contains((addr, cursor)) && pre.barrier_phase_vclock[(
            addr,
            cursor,
        )].len() == pre.threads.len() ==> forall|k: int|
            0 <= k < pre.threads.len() ==> (#[trigger] post.vclock[t][k])
                >= pre.barrier_phase_vclock[(addr, cursor)][k],
        forall|u: int, mb: int, ep: nat|
            0 <= u < pre.threads.len() && #[trigger] tma_has_acquired(pre.tma_acquired[u], mb, ep)
                ==> tma_has_acquired(post.tma_acquired[u], mb, ep),
        tma_has_acquired(post.tma_acquired[t], addr, cursor),
        pre.barrier_phase_tma.dom().contains((addr, cursor)) ==> forall|mb: int, ep: nat|
         #[trigger]
            tma_has_acquired(pre.barrier_phase_tma[(addr, cursor)], mb, ep) ==> tma_has_acquired(
                post.tma_acquired[t],
                mb,
                ep,
            ),
        post.consumer_cursor[t] == pre.consumer_cursor[t].insert(addr, cursor + 1),
        forall|u: int|
            0 <= u < pre.threads.len() && u != t ==> post.consumer_cursor[u]
                == pre.consumer_cursor[u],
{
    let n = pre.threads.len();
    let key = (addr, cursor);
    assert forall|u: int, mb: int, ep: nat|
        0 <= u < n && #[trigger] tma_has_acquired(
            pre.tma_acquired[u],
            mb,
            ep,
        ) implies tma_has_acquired(post.tma_acquired[u], mb, ep) by {
        if u == t {
            let acq0 = if pre.barrier_phase_tma.dom().contains(key) {
                map_max_nat(pre.tma_acquired[t], pre.barrier_phase_tma[key])
            } else {
                pre.tma_acquired[t]
            };
            assert(acq0.dom().contains(mb) && acq0[mb] >= pre.tma_acquired[t][mb]);
        }
    }
    if pre.barrier_phase_tma.dom().contains(key) {
        assert forall|mb: int, ep: nat| #[trigger]
            tma_has_acquired(pre.barrier_phase_tma[key], mb, ep) implies tma_has_acquired(
            post.tma_acquired[t],
            mb,
            ep,
        ) by {
            let acq0 = map_max_nat(pre.tma_acquired[t], pre.barrier_phase_tma[key]);
            assert(acq0.dom().contains(mb) && acq0[mb] >= pre.barrier_phase_tma[key][mb]);
        }
    }
}

/// Preserve clauses 1..5 across `MbarrierWaitParity(q_bar, 0, top_p)` at `q_wait_pc + 1` (both `ready` branches).
pub proof fn lemma_q_wait_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    ready: bool,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        pre.threads[t].pc == (ctx.pm.q_wait_pc + 1) as nat && !g.th[t].q_waited,
        ctx.lines()[pre.threads[t].pc as int] is Inst
            && ctx.lines()[pre.threads[t].pc as int]->Inst_inst is MbarrierWaitParity
            && ctx.lines()[pre.threads[t].pc as int]->Inst_inst->MbarrierWaitParity_pred
            == ctx.pm.top_p,
        ready ==> phase::parity_passes(pre.barriers[ctx.q_bar_addr()], 0),
        post == mbar_wait_post(
            pre,
            t,
            pre.threads[t],
            ctx.pm.top_p,
            ctx.q_bar_addr(),
            pre.barriers[ctx.q_bar_addr()],
            0nat,
            false,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
            ready,
        ),
    ensures
        g2 == (if ready {
            TcCtaGhost { th: g.th.update(t, TcThreadGhost { q_waited: true, ..g.th[t] }), ..g }
        } else {
            g
        }),
        ready ==> g.q_phase is Ready || g.q_phase is ReusedForO,
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let qb = ctx.q_bar_addr();
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && (ctx.pm.top_p.id as int) < pre.threads[t].p.len()
        && spec_state_well_formed(pre.threads[t]) && spec_state_reg_counts_match(
        pre.threads[t],
        &ctx.p,
    )) by {
        reveal(tc_inv_shapes);
        lemma_plan_extract_prologue(ctx);
        reveal(tc_prologue_valid);
    }
    assert(pre.barriers.dom().contains(qb) && (ready ==> g.q_phase is Ready
        || g.q_phase is ReusedForO) && tc_bar_thread_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, pre, g, t));
    }
    let g2 = if ready {
        TcCtaGhost { th: g.th.update(t, TcThreadGhost { q_waited: true, ..g.th[t] }), ..g }
    } else {
        g
    };
    assert(g.th[t].iter == 0) by {
        reveal(tc_inv_threads);
        let _ = pre.threads[t];
    }
    if !ready {
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        lemma_tc_barriers_cong(ctx, pre, post, g, g2);
        lemma_tc_smem_cong(ctx, pre, post, g, g2);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    } else {
        lemma_mbar_wait_post_props(ctx, pre, post, t, qb, 0nat);
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        assert(tc_bar_thread_ok(ctx, post, g2, t)) by {
            assert(barrier_visible_to(pre, t, qb) && barrier_visible_to(post, t, qb));
            assert forall|si: nat|
                #![trigger ctx.full_bar_addr(si)]
                si < ctx.geo().stages implies barrier_visible_to(post, t, ctx.full_bar_addr(si))
                && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
                assert(barrier_visible_to(pre, t, ctx.full_bar_addr(si)) && barrier_visible_to(
                    pre,
                    t,
                    ctx.empty_bar_addr(si),
                ));
            }
            assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < ctx.geo().stages implies {
                let fm = ctx.full_bar_addr(si);
                let lap = g2.th[t].slot_laps[si as int];
                &&& (lap == 0 ==> !post.consumer_cursor[t].dom().contains(fm))
                &&& (lap > 0 ==> post.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                    post.tma_acquired[t],
                    fm,
                    (lap - 1) as nat,
                ) && (post.barriers.dom().contains(fm) && post.barriers[fm].generation == lap
                    ==> post.barriers[fm].observed))
            } by {
                assert(ctx.full_bar_addr(si) != qb);
            }
            if t == 0 {
                assert forall|si: nat|
                    #![trigger ctx.empty_bar_addr(si)]
                    si < ctx.geo().stages implies {
                    let em = ctx.empty_bar_addr(si);
                    let lap = g2.th[0].empty_laps[si as int];
                    &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                    &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
                } by {
                    assert(ctx.empty_bar_addr(si) != qb);
                }
            }
        }
        lemma_wait_barriers_update(ctx, pre, post, g, g2, t);
        lemma_wait_smem_monotone(ctx, pre, post, g, g2, t);
        lemma_tc_pending_cong(ctx, pre, post, g, g2);
        lemma_tc_events_cong(ctx, pre, post, g, g2);
    }
    g2
}

/// Unchanged tile contents and increasing clocks preserve each slot's reader obligations.
pub(super) proof fn lemma_wait_slot_reads(ctx: TcCtaCtx, pre: CtaState, post: CtaState)
    requires
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        forall|si: nat, ep: nat|
            #![trigger post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)]]
            si < ctx.geo().stages ==> {
                let key = (ctx.empty_bar_addr(si), ep);
                &&& post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]
                &&& (pre.barrier_phase_vclock.dom().contains(key)
                    ==> post.barrier_phase_vclock.dom().contains(key))
            },
        post.barriers.dom() == pre.barriers.dom(),
        forall|u: int, k: int|
            0 <= u < ctx.n_threads() && 0 <= k < ctx.n_threads() ==> (#[trigger] post.vclock[u][k])
                >= pre.vclock[u][k],
    ensures
        forall|si: nat, dh: int, v: bool, it: nat, ep: nat|
            #![trigger tc_kv_tile_ok(ctx, post, si, dh, v, it, ep)]
            tc_kv_tile_ok(ctx, pre, si, dh, v, it, ep) ==> tc_kv_tile_ok(
                ctx,
                post,
                si,
                dh,
                v,
                it,
                ep,
            ),
        forall|si: nat, ep: nat, a: int|
            #![trigger tc_slot_empty_byte_ok(ctx, post, si, ep, a)]
            si < ctx.geo().stages && tc_slot_empty_byte_ok(ctx, pre, si, ep, a)
                ==> tc_slot_empty_byte_ok(ctx, post, si, ep, a),
        forall|si: nat, ep: nat, arr: Seq<bool>|
            #![trigger tc_slot_readable_reads_ok(ctx, post, si, ep, arr)]
            si < ctx.geo().stages && tc_slot_readable_reads_ok(ctx, pre, si, ep, arr)
                ==> tc_slot_readable_reads_ok(ctx, post, si, ep, arr),
{
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_kv_tile_ok);
    assert forall|si: nat, dh: int, v: bool, it: nat, ep: nat|
        #![trigger tc_kv_tile_ok(ctx, post, si, dh, v, it, ep)]
        tc_kv_tile_ok(ctx, pre, si, dh, v, it, ep) implies tc_kv_tile_ok(
        ctx,
        post,
        si,
        dh,
        v,
        it,
        ep,
    ) by {
        reveal(tc_kv_tile_ok);
    }
    assert forall|si: nat, ep: nat, a: int|
        #![trigger tc_slot_empty_byte_ok(ctx, post, si, ep, a)]
        si < ctx.geo().stages && tc_slot_empty_byte_ok(
            ctx,
            pre,
            si,
            ep,
            a,
        ) implies tc_slot_empty_byte_ok(ctx, post, si, ep, a) by {
        reveal(tc_slot_empty_byte_ok);
        if ep > 0 {
            let key = (ctx.empty_bar_addr(si), (ep - 1) as nat);
            assert(post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]);
        }
    }
    assert forall|si: nat, ep: nat, arr: Seq<bool>|
        #![trigger tc_slot_readable_reads_ok(ctx, post, si, ep, arr)]
        si < ctx.geo().stages && tc_slot_readable_reads_ok(
            ctx,
            pre,
            si,
            ep,
            arr,
        ) implies tc_slot_readable_reads_ok(ctx, post, si, ep, arr) by {
        reveal(tc_slot_readable_reads_ok);
        let key = (ctx.empty_bar_addr(si), ep);
        assert(post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]);
        let k0 = ctx.k_slot_addr(si, 0);
        assert forall|a: int|
            k0 <= a < k0 + 2 * ctx.geo().kv_tile_bytes
                && #[trigger] post.smem_last_reads.dom().contains(a) implies forall|r: nat|
         #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads() && (
            if arr[r as int] {
                post.barrier_phase_vclock.dom().contains(key)
                    && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                    && post.barrier_phase_vclock[key][r as int] >= post.smem_last_reads[a][r]
            } else {
                post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
            }) by {
            assert(pre.smem_last_reads.dom().contains(a));
        }
    }
}

} // verus!
