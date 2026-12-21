//! Blackwell warp-collective SMEM invariant preservation lemma.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_wframe_aux::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Preserve `tc_inv_smem` across a Blackwell warp step (`LdMatrixX4B16` or `MmaSync`).
pub proof fn lemma_mma_warp_smem_ok(ctx: TcCtaCtx, f: MmaWarpFrame)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_smem(ctx, f.pre, f.g),
        0 <= f.gw < 4 && f.g.q_phase is Ready,
        f.g2.q_phase == f.g.q_phase && f.g2.slots == f.g.slots,
        f.pre.vclock.len() == 128 && f.g.th.len() == 128 && f.g.slots.len()
            == ctx.geo().stages as nat,
        forall|t: int| 0 <= t < 128 ==> (#[trigger] f.pre.vclock[t]).len() == 128,
        ({
            let leader = 32 * f.gw;
            let cs = tc_c_slot(ctx.geo().stages as nat, f.g.th[leader].iter);
            let vc_w = vclock_join_range(f.pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(f.pre.tma_acquired, leader, leader + 32);
            let clk_w = vc_w[leader] + 1;
            let vc_after = vc_w.update(leader, clk_w);
            &&& f.g.slots[cs as int] is Readable && !f.g.slots[cs as int]->Readable_arrived[leader]
            &&& f.post.smem == f.pre.smem && f.post.smem_ideal == f.pre.smem_ideal
            &&& f.post.smem_last_write == f.pre.smem_last_write
            &&& f.post.smem_tma_sync == f.pre.smem_tma_sync
            &&& f.post.smem_unpublished_generic == f.pre.smem_unpublished_generic
            &&& f.post.barrier_phase_vclock == f.pre.barrier_phase_vclock
            &&& f.post.pending_loads == f.pre.pending_loads
            &&& f.post.vclock == Seq::new(
                128,
                |t: int|
                    if leader <= t < leader + 32 {
                        vc_after
                    } else {
                        f.pre.vclock[t]
                    },
            )
            &&& f.post.tma_acquired == Seq::new(
                128,
                |t: int|
                    if leader <= t < leader + 32 {
                        acq_w
                    } else {
                        f.pre.tma_acquired[t]
                    },
            )
            &&& (forall|t: int, u: int|
                0 <= t < 128 && 0 <= u < 128 ==> f.post.vclock[t][u] >= f.pre.vclock[t][u])
            &&& match f.read_rows {
                None => f.post.smem_last_reads == f.pre.smem_last_reads,
                Some(rows) => {
                    &&& f.post.smem_last_reads == record_smem_reads_rows(
                        f.pre.smem_last_reads,
                        rows,
                        leader as nat,
                        clk_w,
                    )
                    &&& (forall|r: int| #[trigger]
                        rows.contains(r) ==> if f.read_in_q {
                            ctx.arena_base() <= r && r + 16 <= ctx.arena_base() + (
                            ctx.geo().q_bytes as int)
                        } else {
                            ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
                            ctx.geo().kv_tile_bytes as int)
                        })
                },
            }
        }),
    ensures
        tc_inv_smem(ctx, f.post, f.g2),
{
    hide(TcCtaCtx::q_half);
    hide(tc_kv_tile_ok);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    let leader = 32 * f.gw;
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, f.g.th[leader].iter);
    let vc_w = vclock_join_range(f.pre.vclock, leader, leader + 32, 128);
    lemma_vclock_join_ge(f.pre.vclock, leader, leader + 32, 128, leader, leader);
    let clk_w = vc_w[leader] + 1;
    assert forall|a: int| #[trigger] f.post.smem_unpublished_generic.dom().contains(a) implies {
        let o = f.post.smem_unpublished_generic[a] as int;
        0 <= o < 128 && f.post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
            f.post,
            o,
            a,
        )
    } by {
        let o = f.pre.smem_unpublished_generic[a] as int;
        assert(0 <= o < 128 && f.pre.smem_last_write.dom().contains(a) && spec_smem_write_observed(
            f.pre,
            o,
            a,
        ));
        let w = f.pre.smem_last_write[a].0 as int;
        assert(0 <= w < 128 && f.post.vclock[o].len() == 128 && f.post.vclock[o][w]
            >= f.pre.vclock[o][w]);
    }
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies #[trigger] tc_q_tile_ok(
        ctx,
        f.post,
        w,
        dh,
    ) by {
        assert(tc_q_tile_ok(ctx, f.pre, w, dh));
        let base = ctx.q_tile_addr(w, dh);
        assert forall|a: int|
            base <= a < base + 8192 && #[trigger] f.post.smem_last_reads.dom().contains(
                a,
            ) implies forall|r: nat| #[trigger]
            f.post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && f.post.vclock[r as int][r as int] >= f.post.smem_last_reads[a][r] by {
            assert(f.pre.smem.dom().contains(a));
            assert forall|r: nat| #[trigger] f.post.smem_last_reads[a].dom().contains(r) implies (
            r as int) < 128 && f.post.vclock[r as int][r as int]
                >= f.post.smem_last_reads[a][r] by {
                if f.read_rows is Some && byte_in_rows16(f.read_rows->Some_0, a) && r
                    == leader as nat {
                    assert(f.post.vclock[leader][leader] == clk_w);
                } else {
                    assert(f.pre.smem_last_reads.dom().contains(a)
                        && f.pre.smem_last_reads[a].dom().contains(r));
                    assert(f.post.vclock[r as int][r as int] >= f.pre.vclock[r as int][r as int]);
                }
            }
        }
        lemma_mma_q_tile_reads(ctx, f.pre, f.post, w, dh);
    }
    assert forall|si: nat| si < geo.stages implies mma_slot_smem_ok(
        ctx,
        f.post,
        si,
        #[trigger] f.g2.slots[si as int],
    ) by {
        let k0 = ctx.k_slot_addr(si, 0);
        let span = (2 * geo.kv_tile_bytes) as int;
        if f.read_rows is Some && (si != cs || f.read_in_q) {
            lemma_mma_slot_disjoint(ctx, si, cs);
            let rows = f.read_rows->Some_0;
            assert forall|a: int| k0 <= a < k0 + span implies !byte_in_rows16(rows, a) by {
                if byte_in_rows16(rows, a) {
                    let r = choose|r: int| #[trigger] rows.contains(r) && r <= a < r + 16;
                    assert(false);
                }
            }
        }
        assert(f.g2.slots[si as int] == f.g.slots[si as int]);
        match f.g2.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                assert forall|a: int| k0 <= a < k0 + span implies #[trigger] tc_smem_fresh(
                    f.post,
                    a,
                ) by {
                    assert(tc_smem_fresh(f.pre, a));
                }
            },
            TcSlotPhase::Empty { ep } => {
                assert forall|a: int| k0 <= a < k0 + span implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    f.post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, f.pre, si, ep, a));
                }
            },
            TcSlotPhase::Filling { ep, iter, issued, .. } => {
                assert(si != cs);
                assert forall|a: int| k0 <= a < k0 + span implies (
                #[trigger] f.post.smem_last_reads.dom().contains(a))
                    == f.pre.smem_last_reads.dom().contains(a) by {
                    if f.read_rows is Some {
                        assert(!byte_in_rows16(f.read_rows->Some_0, a));
                    }
                }
                assert forall|dh: int|
                    #![trigger tc_kv_tile_ok(ctx, f.post, si, dh, false, iter, ep)]
                    #![trigger tc_kv_tile_ok(ctx, f.post, si, dh, true, iter, ep)]
                    #![trigger ctx.k_slot_addr(si, dh)]
                    #![trigger ctx.v_slot_addr(si, dh)]
                    0 <= dh < geo.d_halves as int implies {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                        f.post.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, f.post, si, dh, false, iter, ep) && (forall|a: int|
                        kb <= a < kb + hb ==> !#[trigger] f.post.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            f.post,
                            si,
                            ep,
                            a,
                        ))
                    &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        f.post.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, f.post, si, dh, true, iter, ep) && (forall|a: int|
                        vb <= a < vb + hb ==> !#[trigger] f.post.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            f.post,
                            si,
                            ep,
                            a,
                        ))
                } by {
                    if tc_kv_tile_ok(ctx, f.pre, si, dh, false, iter, ep) {
                        lemma_mma_kv_tile_ok_same(ctx, f.pre, f.post, (si, dh, false, iter, ep));
                    }
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    assert(2 * dh < issued as int && smem_free_of_pending_loads(
                        f.post.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, f.pre, si, dh, false, iter, ep));
                    if 2 * dh >= issued as int {
                        assert forall|a: int|
                            kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            f.post,
                            si,
                            ep,
                            a,
                        ) by {
                            assert(tc_slot_empty_byte_ok(ctx, f.pre, si, ep, a));
                        }
                    }
                    if 2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        f.post.pending_loads,
                        vb,
                        hb as nat,
                    ) {
                        assert(tc_kv_tile_ok(ctx, f.pre, si, dh, true, iter, ep));
                        lemma_mma_kv_tile_ok_same(ctx, f.pre, f.post, (si, dh, true, iter, ep));
                    }
                    if 2 * dh + 1 >= issued as int {
                        assert forall|a: int|
                            vb <= a < vb + hb implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            f.post,
                            si,
                            ep,
                            a,
                        ) by {
                            assert(tc_slot_empty_byte_ok(ctx, f.pre, si, ep, a));
                        }
                    }
                }
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                assert forall|dh: int|
                    #![trigger tc_kv_tile_ok(ctx, f.post, si, dh, false, iter, ep)]
                    #![trigger tc_kv_tile_ok(ctx, f.post, si, dh, true, iter, ep)]
                    0 <= dh < geo.d_halves as int implies tc_kv_tile_ok(
                    ctx,
                    f.post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, f.post, si, dh, true, iter, ep) by {
                    assert(tc_kv_tile_ok(ctx, f.pre, si, dh, false, iter, ep));
                    lemma_mma_kv_tile_ok_same(ctx, f.pre, f.post, (si, dh, false, iter, ep));
                    lemma_mma_kv_tile_ok_same(ctx, f.pre, f.post, (si, dh, true, iter, ep));
                }
                assert(tc_slot_readable_reads_ok(ctx, f.pre, si, ep, arrived));
                assert forall|a: int|
                    k0 <= a < k0 + span && #[trigger] f.post.smem_last_reads.dom().contains(
                        a,
                    ) implies forall|r: nat| #[trigger]
                    f.post.smem_last_reads[a].dom().contains(r) ==> (r as int) < 128 && (
                    if arrived[r as int] {
                        f.post.barrier_phase_vclock.dom().contains((ctx.empty_bar_addr(si), ep))
                            && f.post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)].len()
                            == 128 && f.post.barrier_phase_vclock[(
                            ctx.empty_bar_addr(si),
                            ep,
                        )][r as int] >= f.post.smem_last_reads[a][r]
                    } else {
                        f.post.vclock[r as int][r as int] >= f.post.smem_last_reads[a][r]
                    }) by {
                    assert forall|r: nat| #[trigger]
                        f.post.smem_last_reads[a].dom().contains(r) implies (r as int) < 128 && (
                    if arrived[r as int] {
                        f.post.barrier_phase_vclock.dom().contains((ctx.empty_bar_addr(si), ep))
                            && f.post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)].len()
                            == 128 && f.post.barrier_phase_vclock[(
                            ctx.empty_bar_addr(si),
                            ep,
                        )][r as int] >= f.post.smem_last_reads[a][r]
                    } else {
                        f.post.vclock[r as int][r as int] >= f.post.smem_last_reads[a][r]
                    }) by {
                        if f.read_rows is Some && byte_in_rows16(f.read_rows->Some_0, a) && r
                            == leader as nat {
                            assert(si == cs && !f.read_in_q);
                            assert(f.post.vclock[leader][leader] == clk_w);
                        } else {
                            assert(f.pre.smem_last_reads.dom().contains(a)
                                && f.pre.smem_last_reads[a].dom().contains(r));
                            assert(f.post.vclock[r as int][r as int]
                                >= f.pre.vclock[r as int][r as int]);
                        }
                    }
                }
                assert(tc_slot_readable_reads_ok(ctx, f.post, si, ep, arrived));
            },
        }
    }
}

} // verus!
