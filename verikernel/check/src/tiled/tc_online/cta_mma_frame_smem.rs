//! Blackwell pure single-thread SMEM invariant preservation helpers.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_swz::*;
pub use super::cta_mma_th_frame::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `Filling` single-`(si, dh)` helper when all SMEM/clock/pending fields match.
pub proof fn lemma_mma_pure_smem_filling_dh(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    si: nat,
    dh: int,
)
    requires
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_smem(ctx, pre, g),
        g.slots.len() == ctx.geo().stages as nat && si < ctx.geo().stages,
        0 <= dh < ctx.geo().d_halves as int && g.slots[si as int] is Filling,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.pending_loads == pre.pending_loads,
    ensures
        ({
            let geo = ctx.geo();
            let ep = g.slots[si as int]->Filling_ep;
            let iter = g.slots[si as int]->Filling_iter;
            let issued = g.slots[si as int]->Filling_issued;
            let kb = ctx.k_slot_addr(si, dh);
            let vb = ctx.v_slot_addr(si, dh);
            let hb = geo.kv_half_bytes as int;
            &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                post.pending_loads,
                kb,
                hb as nat,
            ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep))
            &&& (2 * dh >= issued as int ==> forall|a: int|
                kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
            &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                post.pending_loads,
                vb,
                hb as nat,
            ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep))
            &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
        }),
{
    hide(tc_kv_tile_ok);
    reveal(tc_inv_smem);
    let geo = ctx.geo();
    match g.slots[si as int] {
        TcSlotPhase::Filling { ep, iter, issued, .. } => {
            if tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep) {
                lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, false, iter, ep));
            }
            let kb = ctx.k_slot_addr(si, dh);
            let vb = ctx.v_slot_addr(si, dh);
            let hb = geo.kv_half_bytes as int;
            assert(2 * dh < issued as int && smem_free_of_pending_loads(
                post.pending_loads,
                kb,
                hb as nat,
            ) ==> tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
            if 2 * dh >= issued as int {
                assert forall|a: int| kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                }
            }
            if 2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                post.pending_loads,
                vb,
                hb as nat,
            ) {
                assert(tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep));
                lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, true, iter, ep));
            }
            if 2 * dh + 1 >= issued as int {
                assert forall|a: int| vb <= a < vb + hb implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                }
            }
        },
        _ => {},
    }
}

/// Preserve `tc_inv_smem` when `g.q_phase is Ready` and all SMEM/clock/pending/slot fields match.
pub proof fn lemma_mma_pure_smem_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_smem(ctx, pre, g),
        g.q_phase is Ready && g2.q_phase == g.q_phase,
        g.slots.len() == ctx.geo().stages as nat && g2.slots == g.slots,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.pending_loads == pre.pending_loads,
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_kv_tile_ok);
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    let geo = ctx.geo();
    assert forall|a: int| #[trigger] post.smem.dom().contains(a) implies ctx.arena_base() <= a
        < ctx.arena_base() + (geo.arena_bytes as int) by {
        assert(pre.smem.dom().contains(a));
    }
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
            && spec_smem_write_observed(post, o, a)
    } by {
        assert(pre.smem_unpublished_generic.dom().contains(a));
    }
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies #[trigger] tc_q_tile_ok(
        ctx,
        post,
        w,
        dh,
    ) by {
        assert(tc_q_tile_ok(ctx, pre, w, dh));
        let base = ctx.q_tile_addr(w, dh);
        assert forall|a: int|
            base <= a < base + 8192 && #[trigger] post.smem_last_reads.dom().contains(
                a,
            ) implies forall|r: nat| #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r] by {
            assert(pre.smem.dom().contains(a));
            assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies (
            r as int) < ctx.n_threads() && post.vclock[r as int][r as int]
                >= post.smem_last_reads[a][r] by {
                assert(pre.smem_last_reads[a].dom().contains(r));
            }
        }
        lemma_mma_q_tile_reads(ctx, pre, post, w, dh);
    }
    assert forall|si: nat| si < geo.stages implies mma_slot_smem_ok(
        ctx,
        post,
        si,
        #[trigger] g2.slots[si as int],
    ) by {
        assert(g2.slots[si as int] == g.slots[si as int]);
        match g2.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(
                    post,
                    a,
                ) by {
                    assert(tc_smem_fresh(pre, a));
                }
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                assert forall|dh: int|
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep)]
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep)]
                    0 <= dh < geo.d_halves as int implies tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) by {
                    assert(tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
                    lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, false, iter, ep));
                    lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, true, iter, ep));
                }
                assert(tc_slot_readable_reads_ok(ctx, pre, si, ep, arrived));
                let k0 = ctx.k_slot_addr(si, 0);
                let span = (2 * geo.kv_tile_bytes) as int;
                let key = (ctx.empty_bar_addr(si), ep);
                assert forall|a: int|
                    k0 <= a < k0 + span && #[trigger] post.smem_last_reads.dom().contains(
                        a,
                    ) implies forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads() && (
                    if arrived[r as int] {
                        post.barrier_phase_vclock.dom().contains(key)
                            && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                            && post.barrier_phase_vclock[key][r as int]
                            >= post.smem_last_reads[a][r]
                    } else {
                        post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                    }) by {
                    assert(pre.smem_last_reads.dom().contains(a));
                    assert forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) implies (r as int)
                        < ctx.n_threads() && (if arrived[r as int] {
                        post.barrier_phase_vclock.dom().contains(key)
                            && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                            && post.barrier_phase_vclock[key][r as int]
                            >= post.smem_last_reads[a][r]
                    } else {
                        post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                    }) by {
                        assert(pre.smem_last_reads[a].dom().contains(r));
                    }
                }
                assert(tc_slot_readable_reads_ok(ctx, post, si, ep, arrived));
            },
            TcSlotPhase::Empty { ep } => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int|
                    k0 <= a < k0 + (2
                        * geo.kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                }
            },
            TcSlotPhase::Filling { ep, iter, issued, .. } => {
                assert forall|dh: int|
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep)]
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep)]
                    #![trigger ctx.k_slot_addr(si, dh)]
                    #![trigger ctx.v_slot_addr(si, dh)]
                    0 <= dh < geo.d_halves as int implies {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep))
                    &&& (2 * dh >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            ep,
                            a,
                        ))
                    &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep))
                    &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            ep,
                            a,
                        ))
                } by {
                    lemma_mma_pure_smem_filling_dh(ctx, pre, post, g, si, dh);
                }
            },
        }
    }
}

} // verus!
