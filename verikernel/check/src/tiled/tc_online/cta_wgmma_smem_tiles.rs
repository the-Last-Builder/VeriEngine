//! Transfer the live input tiles across writes to the transpose region.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::plan_types::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_vt_input_tiles(ctx: TcCtaCtx, mid: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_smem(ctx, mid, g),
        g.q_phase is Ready,
        post.pending_loads == mid.pending_loads,
        post.barrier_phase_vclock == mid.barrier_phase_vclock,
        forall|r: int|
            #![trigger post.vclock[r][r]]
            #![trigger mid.vclock[r][r]]
            0 <= r < ctx.n_threads() ==> post.vclock[r][r] >= mid.vclock[r][r],
        forall|a: int|
            #![trigger post.smem.get(a)]
            #![trigger post.smem.dom().contains(a)]
            #![trigger post.smem_last_reads.dom().contains(a)]
            #![trigger post.smem_unpublished_generic.dom().contains(a)]
            a < ctx.vt_base() ==> {
                &&& post.smem.get(a) == mid.smem.get(a) && post.smem_ideal.get(a)
                    == mid.smem_ideal.get(a)
                &&& post.smem_last_reads.get(a) == mid.smem_last_reads.get(a)
                &&& post.smem_tma_sync.get(a) == mid.smem_tma_sync.get(a)
                &&& (!mid.smem_unpublished_generic.dom().contains(a)
                    ==> !post.smem_unpublished_generic.dom().contains(a)
                    && post.smem_last_write.get(a) == mid.smem_last_write.get(a))
            },
    ensures
        hopper_qkv_smem(ctx, post, g.q_phase, g.epi, g.slots),
{
    hide(tma_swizzle_addr);
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_smem_fresh);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_smem_parts(ctx, mid, g);
    reveal(hopper_qkv_smem);
    let geo = ctx.geo();
    assert forall|a: int|
        ctx.arena_base() <= a < ctx.vt_base() && #[trigger] tc_smem_fresh(
            mid,
            a,
        ) implies tc_smem_fresh(post, a) by {
        reveal(tc_smem_fresh);
        touch(post.smem.get(a));
    }
    assert forall|w: int, dh2: int|
        0 <= w < geo.n_wgs as int && 0 <= dh2 < geo.d_halves as int implies #[trigger] tc_q_tile_ok(
        ctx,
        post,
        w,
        dh2,
    ) by {
        assert(tc_q_tile_ok(ctx, mid, w, dh2));
        reveal(tc_q_tile_ok);
        touch(ctx.q_tile_addr(w, dh2));
        assert forall|r: int, c: int|
            #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh2), r, c)]
            0 <= r < 64 && 0 <= c < 64 implies {
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh2), r, c);
            smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys]
                == smem_halves(mid.smem)[phys] && post.smem_ideal.get(phys) == mid.smem_ideal.get(
                phys,
            )
        } by {
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh2), r, c);
            crate::tiled::pipeline_ring::lemma_tma_tile_swizzle_match(
                SwizzleKind::Xor128B,
                ctx.q_tile_addr(w, dh2),
                r,
                2 * c,
                64,
                128,
            );
            assert(phys + 1 < ctx.vt_base());
            touch(post.smem.get(phys));
            touch(post.smem.get(phys + 1));
        }
    }
    assert forall|si: nat, dh2: int, is_v: bool, it2: nat, ep2: nat|
        si < geo.stages && 0 <= dh2 < geo.d_halves as int && #[trigger] tc_kv_tile_ok(
            ctx,
            mid,
            si,
            dh2,
            is_v,
            it2,
            ep2,
        ) implies tc_kv_tile_ok(ctx, post, si, dh2, is_v, it2, ep2) by {
        reveal(tc_kv_tile_ok);
        touch(ctx.k_slot_addr(si, dh2));
        let base = tc_kv_tile_base(ctx, si, dh2, is_v);
        assert forall|a: int| base <= a < base + 8192 implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& !post.smem_last_write.dom().contains(a)
            &&& post.smem_tma_sync.get(a) == Some((ctx.full_bar_addr(si), ep2))
        } by {
            assert(mid.smem.dom().contains(a));
            touch(post.smem.get(a));
        }
        assert forall|r: int, c: int|
            #![trigger tc_swz_half_addr(base, r, c)]
            0 <= r < 64 && 0 <= c < 64 implies {
            let phys = tc_swz_half_addr(base, r, c);
            smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys]
                == smem_halves(mid.smem)[phys] && post.smem_ideal.get(phys) == mid.smem_ideal.get(
                phys,
            )
        } by {
            let phys = tc_swz_half_addr(base, r, c);
            crate::tiled::pipeline_ring::lemma_tma_tile_swizzle_match(
                SwizzleKind::Xor128B,
                base,
                r,
                2 * c,
                64,
                128,
            );
            assert(phys + 1 < ctx.vt_base());
            touch(post.smem.get(phys));
            touch(post.smem.get(phys + 1));
        }
    }
    assert forall|si: nat| si < geo.stages implies hopper_slot(
        ctx,
        post,
        si,
        #[trigger] g.slots[si as int],
    ) by {
        assert(hopper_slot(ctx, mid, si, g.slots[si as int]));
        touch(g.slots[si as int]);
        touch(ctx.k_slot_addr(si, 0));
        match g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                assert forall|a: int|
                    ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2
                        * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(post, a) by {
                    touch(tc_smem_fresh(mid, a));
                }
            },
            TcSlotPhase::Readable { ep: e2, iter: i2, arrived: arr2 } => {
                reveal(tc_slot_readable_reads_ok);
                let k0 = ctx.k_slot_addr(si, 0);
                let key = (ctx.empty_bar_addr(si), e2);
                assert forall|a: int|
                    k0 <= a < k0 + 2 * geo.kv_tile_bytes
                        && #[trigger] post.smem_last_reads.dom().contains(a) implies forall|r: nat|
                 #[trigger]
                    post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads() && (
                    if arr2[r as int] {
                        post.barrier_phase_vclock.dom().contains(key)
                            && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                            && post.barrier_phase_vclock[key][r as int]
                            >= post.smem_last_reads[a][r]
                    } else {
                        post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                    }) by {
                    assert(mid.smem_last_reads.dom().contains(a) && mid.smem_last_reads[a]
                        == post.smem_last_reads[a]);
                }
                assert forall|dh2: int|
                    0 <= dh2 < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh2,
                    false,
                    i2,
                    e2,
                ) && tc_kv_tile_ok(ctx, post, si, dh2, true, i2, e2) by {
                    touch(ctx.k_slot_addr(si, dh2));
                    touch(tc_kv_tile_ok(ctx, mid, si, dh2, false, i2, e2));
                }
            },
            TcSlotPhase::Empty { ep: e2 } => {
                reveal(tc_slot_empty_byte_ok);
                assert forall|a: int|
                    ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2
                        * geo.kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    e2,
                    a,
                ) by {
                    touch(post.smem.get(a));
                    touch(tc_slot_empty_byte_ok(ctx, mid, si, e2, a));
                }
            },
            TcSlotPhase::Filling { ep: e2, iter: i2, issued, .. } => {
                reveal(tc_slot_empty_byte_ok);
                touch(tc_kv_tile_ok(ctx, mid, si, 0, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, mid, si, 1, false, i2, e2));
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
                    touch(tc_kv_tile_ok(ctx, mid, si, dh2, false, i2, e2));
                    let kb = ctx.k_slot_addr(si, dh2);
                    let vb = ctx.v_slot_addr(si, dh2);
                    let hb = geo.kv_half_bytes as int;
                    if 2 * dh2 >= issued as int {
                        assert forall|a: int|
                            kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            e2,
                            a,
                        ) by {
                            touch(post.smem.get(a));
                            touch(tc_slot_empty_byte_ok(ctx, mid, si, e2, a));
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
                            touch(post.smem.get(a));
                            touch(tc_slot_empty_byte_ok(ctx, mid, si, e2, a));
                        }
                    }
                }
            },
        }
    }
}

} // verus!
