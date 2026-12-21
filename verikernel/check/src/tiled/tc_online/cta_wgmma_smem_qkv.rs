//! Shared input tiles and ring slots under monotone clocks.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_smem_frame::*;
use super::cta_wgmma_smem_regions::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_hopper_qkv_mono(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barriers.dom() == pre.barriers.dom() && slot_clocks_preserved(
            ctx,
            pre,
            post,
            g,
        ),
        forall|t: int, u: int|
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u]
                >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
    ensures
        hopper_qkv_smem(ctx, post, g.q_phase, g.epi, g.slots),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_swz_half_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    reveal(tc_inv_shapes);
    lemma_smem_parts(ctx, pre, g);
    reveal(hopper_qkv_smem);
    let geo = ctx.geo();
    if g.q_phase is Uninit || g.q_phase is Init {
        assert forall|a: int|
            ctx.arena_base() <= a < ctx.arena_base()
                + geo.q_bytes as int implies #[trigger] tc_smem_fresh(post, a) by {
            lemma_smem_fresh_eq(pre, post, a);
        }
    }
    assert forall|w: int, dh: int|
        #![trigger tc_q_tile_ok(ctx, post, w, dh)]
        #![trigger ctx.q_tile_addr(w, dh)]
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies {
        let base = ctx.q_tile_addr(w, dh);
        &&& (tc_q_tile_ok(ctx, pre, w, dh) ==> tc_q_tile_ok(ctx, post, w, dh))
        &&& (g.q_phase is Filling && w * (geo.d_halves as int) + dh
            >= g.q_phase->Filling_issued as int ==> forall|a: int|
            base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(post, a))
    } by {
        touch(tc_q_tile_ok(ctx, pre, w, dh));
        if tc_q_tile_ok(ctx, pre, w, dh) {
            lemma_q_tile_ok_mono(ctx, pre, post, w, dh);
        }
        if let TcQPhase::Filling { issued, .. } = g.q_phase {
            if w * (geo.d_halves as int) + dh >= issued as int {
                assert forall|a: int|
                    ctx.q_tile_addr(w, dh) <= a < ctx.q_tile_addr(w, dh)
                        + 8192 implies #[trigger] tc_smem_fresh(post, a) by {
                    lemma_smem_fresh_eq(pre, post, a);
                }
            }
        }
    }
    if g.q_phase is ReusedForO {
        assert forall|w: int, dh: int, r: int, c: int|
            #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c
                < 64 implies {
            let gw = 4 * w + r / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if dh * 4 + c / 16 < g.epi.warps_done[gw] as int {
                g.epi.bar1_done ==> smem_byte_readable(
                    post.vclock[0],
                    post.tma_acquired[0],
                    post,
                    phys,
                    true,
                ) && smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, phys + 1, true)
            } else {
                forall|lane: int|
                    0 <= lane < 32 ==> smem_byte_writable(
                        #[trigger] post.vclock[32 * gw + lane],
                        post.tma_acquired[32 * gw + lane],
                        post,
                        phys,
                        false,
                    ) && smem_byte_writable(
                        post.vclock[32 * gw + lane],
                        post.tma_acquired[32 * gw + lane],
                        post,
                        phys + 1,
                        false,
                    )
            }
        } by {
            let gw = 4 * w + r / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if dh * 4 + c / 16 < g.epi.warps_done[gw] as int {
                if g.epi.bar1_done {
                    lemma_smem_byte_rw_mono(pre, post, 0, phys, true);
                    lemma_smem_byte_rw_mono(pre, post, 0, phys + 1, true);
                }
            } else {
                assert forall|lane: int| 0 <= lane < 32 implies smem_byte_writable(
                    #[trigger] post.vclock[32 * gw + lane],
                    post.tma_acquired[32 * gw + lane],
                    post,
                    phys,
                    false,
                ) && smem_byte_writable(
                    post.vclock[32 * gw + lane],
                    post.tma_acquired[32 * gw + lane],
                    post,
                    phys + 1,
                    false,
                ) by {
                    let u = 32 * gw + lane;
                    assert(pre.vclock[32 * gw + lane] == pre.vclock[u]);
                    lemma_smem_byte_rw_mono(pre, post, u, phys, false);
                    lemma_smem_byte_rw_mono(pre, post, u, phys + 1, false);
                }
            }
        }
    }
    assert forall|si: nat| si < geo.stages implies hopper_slot(
        ctx,
        post,
        si,
        #[trigger] g.slots[si as int],
    ) by {
        assert(hopper_slot(ctx, pre, si, g.slots[si as int]));
        if !(g.slots[si as int] is Readable) {
            assert forall|ep: nat| #[trigger]
                post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)]
                    == pre.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)] by {}
        }
        match g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                assert forall|a: int|
                    ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2
                        * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(post, a) by {
                    assert(tc_smem_fresh(pre, a));
                    lemma_smem_fresh_eq(pre, post, a);
                }
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                lemma_slot_reads_mono(ctx, pre, post, si, ep, arrived);
                touch(tc_kv_tile_ok(ctx, post, si, 0, false, iter, ep));
                touch(tc_kv_tile_ok(ctx, post, si, 1, false, iter, ep));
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
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, false), (iter, ep));
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, true), (iter, ep));
                }
            },
            TcSlotPhase::Empty { ep } => {
                assert forall|a: int|
                    ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2
                        * geo.kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                    lemma_slot_empty_eq(ctx, pre, post, si, ep, a);
                }
            },
            TcSlotPhase::Filling { ep: e2, iter: i2, issued, .. } => {
                touch(tc_kv_tile_ok(ctx, pre, si, 0, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, pre, si, 1, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, post, si, 0, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, post, si, 1, false, i2, e2));
                assert forall|dh2: int|
                    #![trigger ctx.k_slot_addr(si, dh2)]
                    #![trigger ctx.v_slot_addr(si, dh2)]
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh2, false, i2, e2)]
                    0 <= dh2 < geo.d_halves as int implies {
                    let kb = ctx.k_slot_addr(si, dh2);
                    let vb = ctx.v_slot_addr(si, dh2);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh2 < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh2, false, i2, e2))
                    &&& (2 * dh2 >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            e2,
                            a,
                        ))
                    &&& (2 * dh2 + 1 < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh2, true, i2, e2))
                    &&& (2 * dh2 + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            e2,
                            a,
                        ))
                } by {
                    touch(ctx.k_slot_addr(si, dh2));
                    touch(tc_kv_tile_ok(ctx, pre, si, dh2, false, i2, e2));
                    let kb = ctx.k_slot_addr(si, dh2);
                    let vb = ctx.v_slot_addr(si, dh2);
                    let hb = geo.kv_half_bytes as int;
                    if 2 * dh2 < issued && smem_free_of_pending_loads(
                        post.pending_loads,
                        kb,
                        hb as nat,
                    ) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh2, false), (i2, e2));
                    }
                    if 2 * dh2 + 1 < issued && smem_free_of_pending_loads(
                        post.pending_loads,
                        vb,
                        hb as nat,
                    ) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh2, true), (i2, e2));
                    }
                    if 2 * dh2 >= issued as int {
                        assert forall|a: int|
                            kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            e2,
                            a,
                        ) by {
                            lemma_slot_empty_eq(ctx, pre, post, si, e2, a);
                        }
                    }
                    if 2 * dh2 + 1 >= issued as int {
                        assert forall|a: int|
                            vb <= a < vb + hb implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            e2,
                            a,
                        ) by {
                            lemma_slot_empty_eq(ctx, pre, post, si, e2, a);
                        }
                    }
                }
            },
        }
    }
}

} // verus!
