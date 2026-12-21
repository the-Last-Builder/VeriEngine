//! Fast per-clause congruence / frame lemmas for `tc_inv_barriers`,
//! `tc_inv_pending`, and `tc_inv_events` (re-exporting `lemma_tc_smem_cong`
//! from `cta_inv_frame_smem.rs` and `lemma_tc_th_unchanged_ok` from `cta_inv_frame_th.rs`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
pub use super::cta_inv_frame_smem::*;
pub use super::cta_inv_frame_th::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Helper: `tc_pending_load_ok` depends only on `g.q_phase` and `g.slots`.
pub proof fn lemma_pending_load_ok_cong(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    pl: PendingTmaLoad,
)
    requires
        g2.q_phase == g.q_phase && g2.slots == g.slots,
        tc_pending_load_ok(ctx, g, pl),
    ensures
        tc_pending_load_ok(ctx, g2, pl),
{
    let geo = ctx.geo();
    if pl.mbar_addr == ctx.q_bar_addr() && pl.map_id == geo.q_map_id && pl.generation == 0
        && pl.total_bytes == 8192 && match g.q_phase {
        TcQPhase::Filling { issued, .. } => exists|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < issued as int && pl.smem_addr == ctx.q_tile_addr(w, dh) && pl.coords == seq![
                64 * dh,
                ctx.q_cta_row0() + 64 * w,
                ctx.cta_head(),
                ctx.cta_batch(),
            ],
        _ => false,
    } {
        match g.q_phase {
            TcQPhase::Filling { issued, .. } => {
                let (w, dh) = choose|w: int, dh: int|
                    0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (
                    geo.d_halves as int) + dh < issued as int && pl.smem_addr == ctx.q_tile_addr(
                        w,
                        dh,
                    ) && pl.coords == seq![
                        64 * dh,
                        ctx.q_cta_row0() + 64 * w,
                        ctx.cta_head(),
                        ctx.cta_batch(),
                    ];
                assert(0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && pl.smem_addr
                    == ctx.q_tile_addr(w, dh));
            },
            _ => {},
        }
    } else {
        let (si, ep, iter, issued, expect_done, dh) = choose|
            si: nat,
            ep: nat,
            iter: nat,
            issued: nat,
            expect_done: bool,
            dh: int,
        |
            si < geo.stages && 0 <= dh < geo.d_halves as int && g.slots[si as int] == (
            TcSlotPhase::Filling { ep, iter, issued, expect_done }) && pl.mbar_addr
                == ctx.full_bar_addr(si) && pl.generation == ep && pl.total_bytes
                == geo.kv_half_bytes as nat && pl.coords == seq![
                64 * dh,
                (iter as int) * (geo.bc as int),
                ctx.kv_head(),
                ctx.cta_batch(),
            ] && ((pl.map_id == geo.k_map_id && 2 * dh < issued as int && pl.smem_addr
                == ctx.k_slot_addr(si, dh)) || (pl.map_id == geo.v_map_id && 2 * dh + 1
                < issued as int && pl.smem_addr == ctx.v_slot_addr(si, dh)));
        assert(si < geo.stages && 0 <= dh < geo.d_halves as int && g2.slots[si as int] == (
        TcSlotPhase::Filling { ep, iter, issued, expect_done }));
    }
}

/// Helper: `tc_pending_wgmma_ok` depends only on `g.q_phase`, `g.slots`, `g.vt`.
pub proof fn lemma_pending_wgmma_ok_cong(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    pw: PendingWgmma,
)
    requires
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt,
        tc_pending_wgmma_ok(ctx, g, pw),
    ensures
        tc_pending_wgmma_ok(ctx, g2, pw),
{
    let geo = ctx.geo();
    if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
        let q_wg = ctx.q_wg_smem_base(pw.warpgroup as int);
        let cs = choose|cs: nat|
            cs < geo.stages && g.slots[cs as int] is Readable && (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (q_wg <= r && r + 16 <= q_wg + (geo.q_wg_bytes as int))
                    || (ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (
                geo.kv_tile_bytes as int)));
        assert(cs < geo.stages && g2.slots[cs as int] is Readable);
    }
}

/// Helper: `tc_pending_store_ok` depends only on `g.q_phase` and `g.epi`.
pub proof fn lemma_pending_store_ok_cong(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    ps: PendingTmaStore,
)
    requires
        g2.q_phase == g.q_phase && g2.epi == g.epi,
        tc_pending_store_ok(ctx, g, ps),
    ensures
        tc_pending_store_ok(ctx, g2, ps),
{
    let geo = ctx.geo();
    let (w, dh) = choose|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && ps.smem_addr
            == ctx.q_tile_addr(w, dh) && ps.coords == seq![
            64 * dh,
            ctx.q_cta_row0() + 64 * w,
            ctx.cta_head(),
            ctx.cta_batch(),
        ] && !g.epi.store_retired[w * (geo.d_halves as int) + dh] && ps.smem_read_done
            == g.epi.store_read[w * (geo.d_halves as int) + dh] && (ps.smem_read_done
            ==> ps.snapshot_bytes.len() == 4096 && ps.snapshot_ideals.len() == 4096 && (forall|
            k: int,
        |
            0 <= k < 4096 ==> {
                let row = ctx.q_cta_row0() + 64 * w + k / 64;
                let col = 64 * dh + k % 64;
                &&& (#[trigger] ps.snapshot_bytes[k]).len() == 2
                &&& ps.snapshot_ideals[k] == tc_out_ideal(ctx, row, col)
                &&& tc_out_bf16_ok(
                    ctx,
                    row,
                    col,
                    (ps.snapshot_bytes[k][0] + 256 * ps.snapshot_bytes[k][1]) as u16,
                )
            }));
    assert(0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && ps.smem_addr
        == ctx.q_tile_addr(w, dh) && !g2.epi.store_retired[w * (geo.d_halves as int) + dh]
        && ps.smem_read_done == g2.epi.store_read[w * (geo.d_halves as int) + dh]);
}

/// Frame lemma for `tc_inv_pending` when pending queues and `(q_phase, slots, vt, epi)` are unchanged.
pub proof fn lemma_tc_pending_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_pending(ctx, pre, g),
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas == pre.pending_wgmmas,
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
    ensures
        tc_inv_pending(ctx, post, g2),
{
    hide(tc_pending_load_ok);
    hide(tc_pending_store_ok);
    hide(tc_pending_wgmma_ok);
    reveal(tc_inv_pending);
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
        ctx,
        g2,
        #[trigger] post.pending_loads[i],
    ) by {
        lemma_pending_load_ok_cong(ctx, g, g2, pre.pending_loads[i]);
    }
    assert forall|i: int| 0 <= i < post.pending_stores.len() implies tc_pending_store_ok(
        ctx,
        g2,
        #[trigger] post.pending_stores[i],
    ) by {
        lemma_pending_store_ok_cong(ctx, g, g2, pre.pending_stores[i]);
    }
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
        ctx,
        g2,
        #[trigger] post.pending_wgmmas[pi],
    ) by {
        lemma_pending_wgmma_ok_cong(ctx, g, g2, pre.pending_wgmmas[pi]);
    }
}

/// Frame lemma for `tc_inv_events` when `events`, `global_ideal`, and `g.epi` are unchanged.
pub proof fn lemma_tc_events_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_events(ctx, pre, g),
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        g2.epi == g.epi,
    ensures
        tc_inv_events(ctx, post, g2),
{
    reveal(tc_inv_events);
}

/// Helper: KV ring-slot barrier clause congruence of `tc_inv_barriers`.
proof fn lemma_tc_barriers_slots_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_barriers(ctx, pre, g),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.pending_loads == pre.pending_loads && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired,
        g2.slots == g.slots,
        (post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat) == (pre.threads[0].pc > (
        ctx.plan.pcs.bar0_pc - 2) as nat),
    ensures
        forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger g2.slots[si as int]]
            #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
            si < ctx.geo().stages ==> tc_bar_slot_ok(ctx, post, g2, si),
{
    hide(tc_c_slot);
    hide(tc_unarrived_count);
    hide(tc_pending_rem);
    hide(tma_has_acquired);
    reveal(tc_inv_barriers);
}

/// Pure single-barrier visibility congruence (isolated from outer quantifiers).
proof fn lemma_bar_vis_cong(pre: CtaState, post: CtaState, u: int, mb: int)
    requires
        barrier_visible_to(pre, u, mb),
        0 <= u < pre.vclock.len() && post.vclock.len() == pre.vclock.len() && post.vclock[u]
            == pre.vclock[u],
        post.barriers.dom().contains(mb) && post.barriers[mb] == pre.barriers[mb],
        post.barrier_init_owner.get(mb) == pre.barrier_init_owner.get(mb),
        pre.barrier_released.get(mb) == Some(true) ==> post.barrier_released.get(mb) == Some(true)
            && post.barrier_release_clock.get(mb) == pre.barrier_release_clock.get(mb),
    ensures
        barrier_visible_to(post, u, mb),
{
}

/// Single-thread congruence for `tc_bar_thread_ok` (zero outer quantifier nesting!).
pub proof fn lemma_bar_thread_ok_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        tc_bar_thread_ok(ctx, pre, g, u),
        0 <= u < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        post.vclock.len() == ctx.n_threads() && pre.vclock.len() == ctx.n_threads(),
        post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat ==> pre.threads[u].pc
            > ctx.plan.pcs.bar0_pc as nat && post.vclock[u] == pre.vclock[u],
        g2.th[u].q_waited == g.th[u].q_waited && g2.th[u].slot_laps == g.th[u].slot_laps
            && g2.th[u].empty_laps == g.th[u].empty_laps,
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) ==> post.barriers.dom().contains(mb)
                && post.barriers[mb] == pre.barriers[mb] && post.barrier_init_owner.get(mb)
                == pre.barrier_init_owner.get(mb) && (pre.barrier_released.get(mb) == Some(true)
                ==> post.barrier_released.get(mb) == Some(true) && post.barrier_release_clock.get(
                mb,
            ) == pre.barrier_release_clock.get(mb)),
        forall|mb: int| #[trigger]
            post.barriers.dom().contains(mb) && !pre.barriers.dom().contains(mb)
                ==> post.barriers[mb].generation == 0,
    ensures
        tc_bar_thread_ok(ctx, post, g2, u),
{
    hide(barrier_visible_to);
    hide(tma_has_acquired);
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    if post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat {
        assert(pre.barriers.dom().contains(qb)) by {
            reveal(barrier_visible_to);
        }
        lemma_bar_vis_cong(pre, post, u, qb);
        assert forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            si < geo.stages implies barrier_visible_to(post, u, ctx.full_bar_addr(si))
            && barrier_visible_to(post, u, ctx.empty_bar_addr(si)) by {
            let fm = ctx.full_bar_addr(si);
            let em = ctx.empty_bar_addr(si);
            assert(barrier_visible_to(pre, u, fm) && barrier_visible_to(pre, u, em));
            assert(pre.barriers.dom().contains(fm) && pre.barriers.dom().contains(em)) by {
                reveal(barrier_visible_to);
            }
            lemma_bar_vis_cong(pre, post, u, fm);
            lemma_bar_vis_cong(pre, post, u, em);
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
            assert(post.barriers[fm] == pre.barriers[fm]);
        } else if post.barriers.dom().contains(fm) {
            assert(post.barriers[fm].generation == 0);
        }
    }
}

/// Helper: per-thread barrier visibility & cursor congruence of `tc_inv_barriers`.
proof fn lemma_tc_barriers_threads_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_barriers(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.vclock.len() == ctx.n_threads() && post.vclock == pre.vclock,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        forall|u: int|
            0 <= u < ctx.n_threads() && (#[trigger] post.threads[u]).pc
                > ctx.plan.pcs.bar0_pc as nat ==> pre.threads[u].pc > ctx.plan.pcs.bar0_pc as nat,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).q_waited == g.th[u].q_waited
                && g2.th[u].slot_laps == g.th[u].slot_laps && g2.th[u].empty_laps
                == g.th[u].empty_laps,
    ensures
        forall|u: int|
            #![trigger g2.th[u]]
            #![trigger post.threads[u]]
            #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
            0 <= u < ctx.n_threads() ==> tc_bar_thread_ok(ctx, post, g2, u),
{
    hide(tc_bar_slot_ok);
    hide(tc_bar_thread_ok);
    reveal(tc_inv_barriers);
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
        lemma_bar_thread_ok_cong(ctx, pre, post, g, g2, u);
    }
}

/// Frame lemma for `tc_inv_barriers` when barrier maps/clocks/cursors/loads and `(q_phase, slots)` are unchanged.
pub proof fn lemma_tc_barriers_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_barriers(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.vclock.len() == ctx.n_threads() && post.vclock == pre.vclock,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        ctx.n_threads() > 0,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.pending_loads == pre.pending_loads,
        post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        g2.q_phase == g.q_phase && g2.slots == g.slots,
        (post.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat) == (pre.threads[0].pc > (
        ctx.plan.pcs.bar0_pc - 2) as nat),
        forall|u: int|
            0 <= u < ctx.n_threads() && (#[trigger] post.threads[u]).pc
                > ctx.plan.pcs.bar0_pc as nat ==> pre.threads[u].pc > ctx.plan.pcs.bar0_pc as nat,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).q_waited == g.th[u].q_waited
                && g2.th[u].slot_laps == g.th[u].slot_laps && g2.th[u].empty_laps
                == g.th[u].empty_laps,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_bar_slot_ok);
    hide(tc_bar_thread_ok);
    hide(tc_pending_rem);
    lemma_tc_barriers_slots_cong(ctx, pre, post, g, g2);
    lemma_tc_barriers_threads_cong(ctx, pre, post, g, g2);
    reveal(tc_inv_barriers);
    let qb = ctx.q_bar_addr();
    assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies mb == qb || exists|
        si: nat,
    |
        si < ctx.geo().stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si)) by {
        assert(pre.barriers.dom().contains(mb));
    }
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g2.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
        si < ctx.geo().stages implies tc_bar_slot_ok(ctx, post, g2, si) by {}
    assert forall|t: int|
        #![trigger g2.th[t]]
        #![trigger post.threads[t]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, t)]
        0 <= t < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, t) by {}
}

} // verus!
