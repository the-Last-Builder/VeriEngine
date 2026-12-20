//! Preservation of KV ring slots under unchanged shared memory and pending loads.
use super::cta_ctx::*;
use super::cta_inv::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Helper: `TcSlotPhase::Filling` arm of `lemma_tc_smem_slots_cong`.
proof fn lemma_tc_smem_slot_filling_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    si: nat,
    ep: nat,
    iter: nat,
)
    requires
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barrier_phase_vclock == pre.barrier_phase_vclock,
    ensures
        forall|dh: int|
            #![trigger ctx.k_slot_addr(si, dh)]
            0 <= dh < ctx.geo().d_halves as int ==> {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = ctx.geo().kv_half_bytes as int;
                &&& (tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep) ==> tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ))
                &&& (tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep) ==> tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    true,
                    iter,
                    ep,
                ))
                &&& (forall|a: int|
                    kb <= a < kb + hb && tc_slot_empty_byte_ok(ctx, pre, si, ep, a)
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
                &&& (forall|a: int|
                    vb <= a < vb + hb && tc_slot_empty_byte_ok(ctx, pre, si, ep, a)
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
            },
{
}

/// Helper: KV ring-slot congruence of `tc_inv_smem`.
pub(super) proof fn lemma_tc_smem_slots_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.vclock == pre.vclock,
        g2.slots == g.slots,
    ensures
        forall|si: nat|
            si < ctx.geo().stages ==> match #[trigger] g2.slots[si as int] {
                TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                    let k0 = ctx.k_slot_addr(si, 0);
                    forall|a: int|
                        k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int
                            ==> #[trigger] tc_smem_fresh(post, a)
                },
                TcSlotPhase::Readable { ep, iter, arrived } => {
                    &&& (forall|dh: int|
                        0 <= dh < ctx.geo().d_halves as int ==> #[trigger] tc_kv_tile_ok(
                            ctx,
                            post,
                            si,
                            dh,
                            false,
                            iter,
                            ep,
                        ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep))
                    &&& tc_slot_readable_reads_ok(ctx, post, si, ep, arrived)
                },
                TcSlotPhase::Empty { ep } => {
                    let k0 = ctx.k_slot_addr(si, 0);
                    forall|a: int|
                        k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int
                            ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a)
                },
                TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
                    #![trigger ctx.k_slot_addr(si, dh)]
                    0 <= dh < ctx.geo().d_halves as int ==> {
                        let kb = ctx.k_slot_addr(si, dh);
                        let vb = ctx.v_slot_addr(si, dh);
                        let hb = ctx.geo().kv_half_bytes as int;
                        &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            kb,
                            hb as nat,
                        ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep) && (forall|a: int|
                            kb <= a < kb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(
                                a,
                            )))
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
                        ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) && (forall|a: int|
                            vb <= a < vb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(
                                a,
                            )))
                        &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                            vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep,
                                a,
                            ))
                    },
            },
{
    reveal(tc_inv_smem);
    let geo = ctx.geo();
    assert forall|si: nat|
        #![trigger g2.slots[si as int]]
        si < geo.stages implies match g2.slots[si as int] {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(post, a)
        },
        TcSlotPhase::Readable { ep, iter, arrived } => {
            &&& (forall|dh: int|
                0 <= dh < geo.d_halves as int ==> #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep))
            &&& tc_slot_readable_reads_ok(ctx, post, si, ep, arrived)
        },
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                )
        },
        TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
            #![trigger ctx.k_slot_addr(si, dh)]
            0 <= dh < geo.d_halves as int ==> {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = geo.kv_half_bytes as int;
                &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                    post.pending_loads,
                    kb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep) && (forall|a: int|
                    kb <= a < kb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                &&& (2 * dh >= issued as int ==> forall|a: int|
                    kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
                &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                    post.pending_loads,
                    vb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) && (forall|a: int|
                    vb <= a < vb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                    vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
            },
    } by {
        assert(g2.slots[si as int] == g.slots[si as int]);
        match g.slots[si as int] {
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
                    0 <= dh < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) by {
                    assert(tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
                    assert(tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep));
                }
                assert(tc_slot_readable_reads_ok(ctx, pre, si, ep, arrived));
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
                lemma_tc_smem_slot_filling_cong(ctx, pre, post, si, ep, iter);
            },
        }
    }
}

} // verus!
