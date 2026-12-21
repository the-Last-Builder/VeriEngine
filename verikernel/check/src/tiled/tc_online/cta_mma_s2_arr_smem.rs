//! Blackwell Stage-2 MbarrierArrive SMEM invariant preservation proof.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_arr_aux::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use vstd::prelude::*;

verus! {

/// Preserve `tc_inv_smem` across `MbarrierArrive(ce)` on slot `cs`.
pub proof fn lemma_s2_arr_smem_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        s2_arr_step_rel(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    let geo = ctx.geo();
    let cs = tc_c_slot(geo.stages as nat, g.th[t].iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let key = (em, ep);
    assert(g.q_phase is Ready) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc && pre.threads[t].pc
            <= ctx.plan.pcs.epi_bar0_pc as nat);
    }
    assert(arrived.len() == 128) by {
        reveal(tc_inv_barriers);
        assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
    }
    lemma_arrived_filter_flip(arrived, t);
    assert forall|r: int, u: int| 0 <= r < 128 && 0 <= u < 128 implies post.vclock[r][u]
        >= pre.vclock[r][u] by {}
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < 128 && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
            post,
            o,
            a,
        )
    } by {
        let o = pre.smem_unpublished_generic[a] as int;
        assert(0 <= o < 128 && pre.smem_last_write.dom().contains(a) && spec_smem_write_observed(
            pre,
            o,
            a,
        ));
        let w = pre.smem_last_write[a].0 as int;
        assert(0 <= w < 128 && post.vclock[o][w] >= pre.vclock[o][w]);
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
            r as int) < 128 && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r] by {
                assert(pre.smem_last_reads[a].dom().contains(r));
                assert(post.vclock[r as int][r as int] >= pre.vclock[r as int][r as int]);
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
        let k0 = ctx.k_slot_addr(si, 0);
        let span = (2 * geo.kv_tile_bytes) as int;
        if si == cs {
            lemma_s2_arr_clock(ctx, pre, g, cs);
            assert(pre.vclock[t].len() == 128);
            assert(post.barrier_phase_vclock.dom().contains(key)
                && post.barrier_phase_vclock[key].len() == 128);
            assert(post.barrier_phase_vclock[key][t] >= pre.vclock[t][t]);
            match g.slots[si as int] {
                TcSlotPhase::Readable { ep: ep0, iter: it0, arrived: arr0 } => {
                    assert(ep0 == ep && arr0 == arrived);
                    assert(tc_slot_readable_reads_ok(ctx, pre, si, ep0, arr0));
                    if arrived.filter(|x: bool| !x).len() == 1 {
                        assert forall|a: int|
                            k0 <= a < k0 + span implies #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            cs,
                            ep + 1,
                            a,
                        ) by {
                            let is_v = a >= ctx.v_slot_addr(cs, 0);
                            let tb = if is_v {
                                ctx.v_slot_addr(cs, 0)
                            } else {
                                k0
                            };
                            let dh: int = if a < tb + 4096 {
                                0
                            } else {
                                1
                            };
                            assert(tc_kv_tile_ok(ctx, pre, si, dh, false, it0, ep0));
                            assert(tc_kv_tile_ok(ctx, pre, si, dh, is_v, it0, ep0));
                            assert(pre.smem.dom().contains(a));
                            if post.smem_last_reads.dom().contains(a) {
                                assert(pre.smem_last_reads.dom().contains(a));
                                assert forall|r: nat| #[trigger]
                                    post.smem_last_reads[a].dom().contains(r) implies (r as int)
                                    < 128 && post.barrier_phase_vclock[key][r as int]
                                    >= post.smem_last_reads[a][r] by {
                                    assert(pre.smem_last_reads[a].dom().contains(r));
                                    if (r as int) == t {
                                        assert(post.barrier_phase_vclock[key][t]
                                            >= pre.vclock[t][t]);
                                    } else {
                                        assert(arrived[r as int]);
                                        assert(pre.barrier_phase_vclock.dom().contains(key)
                                            && pre.barrier_phase_vclock[key].len() == 128);
                                        assert(post.barrier_phase_vclock[key][r as int]
                                            >= pre.barrier_phase_vclock[key][r as int]);
                                    }
                                }
                            }
                        }
                    } else {
                        assert forall|dh: int|
                            #![trigger tc_kv_tile_ok(ctx, post, cs, dh, false, it0, ep)]
                            #![trigger tc_kv_tile_ok(ctx, post, cs, dh, true, it0, ep)]
                            0 <= dh < geo.d_halves as int implies tc_kv_tile_ok(
                            ctx,
                            post,
                            cs,
                            dh,
                            false,
                            it0,
                            ep,
                        ) && tc_kv_tile_ok(ctx, post, cs, dh, true, it0, ep) by {
                            assert(tc_kv_tile_ok(ctx, pre, si, dh, false, it0, ep0));
                            lemma_mma_kv_tile_ok_same(ctx, pre, post, (cs, dh, false, it0, ep));
                            lemma_mma_kv_tile_ok_same(ctx, pre, post, (cs, dh, true, it0, ep));
                        }
                        assert forall|a: int|
                            k0 <= a < k0 + span && #[trigger] post.smem_last_reads.dom().contains(
                                a,
                            ) implies forall|r: nat| #[trigger]
                            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < 128 && (
                            if arrived.update(t, true)[r as int] {
                                post.barrier_phase_vclock.dom().contains(key)
                                    && post.barrier_phase_vclock[key].len() == 128
                                    && post.barrier_phase_vclock[key][r as int]
                                    >= post.smem_last_reads[a][r]
                            } else {
                                post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                            }) by {
                            assert(pre.smem_last_reads.dom().contains(a));
                            assert forall|r: nat| #[trigger]
                                post.smem_last_reads[a].dom().contains(r) implies (r as int) < 128
                                && (if arrived.update(t, true)[r as int] {
                                post.barrier_phase_vclock.dom().contains(key)
                                    && post.barrier_phase_vclock[key].len() == 128
                                    && post.barrier_phase_vclock[key][r as int]
                                    >= post.smem_last_reads[a][r]
                            } else {
                                post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                            }) by {
                                assert(pre.smem_last_reads[a].dom().contains(r));
                                if (r as int) == t {
                                    assert(post.barrier_phase_vclock[key][t] >= pre.vclock[t][t]);
                                } else if arrived[r as int] {
                                    assert(pre.barrier_phase_vclock.dom().contains(key)
                                        && pre.barrier_phase_vclock[key].len() == 128);
                                    assert(post.barrier_phase_vclock[key][r as int]
                                        >= pre.barrier_phase_vclock[key][r as int]);
                                } else {
                                    assert(post.vclock[r as int][r as int]
                                        >= pre.vclock[r as int][r as int]);
                                }
                            }
                        }
                    }
                },
                _ => {},
            }
        } else {
            assert(g2.slots[si as int] == g.slots[si as int]);
            assert(ctx.empty_bar_addr(si) != em);
            match g2.slots[si as int] {
                TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                    assert forall|a: int| k0 <= a < k0 + span implies #[trigger] tc_smem_fresh(
                        post,
                        a,
                    ) by {
                        assert(tc_smem_fresh(pre, a));
                    }
                },
                TcSlotPhase::Empty { ep: ep2 } => {
                    assert forall|a: int|
                        k0 <= a < k0 + span implies #[trigger] tc_slot_empty_byte_ok(
                        ctx,
                        post,
                        si,
                        ep2,
                        a,
                    ) by {
                        assert(tc_slot_empty_byte_ok(ctx, pre, si, ep2, a));
                    }
                },
                TcSlotPhase::Readable { ep: ep2, iter: it2, arrived: arr2 } => {
                    assert forall|dh: int|
                        #![trigger tc_kv_tile_ok(ctx, post, si, dh, false, it2, ep2)]
                        #![trigger tc_kv_tile_ok(ctx, post, si, dh, true, it2, ep2)]
                        0 <= dh < geo.d_halves as int implies tc_kv_tile_ok(
                        ctx,
                        post,
                        si,
                        dh,
                        false,
                        it2,
                        ep2,
                    ) && tc_kv_tile_ok(ctx, post, si, dh, true, it2, ep2) by {
                        assert(tc_kv_tile_ok(ctx, pre, si, dh, false, it2, ep2));
                        lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, false, it2, ep2));
                        lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, true, it2, ep2));
                    }
                    assert(tc_slot_readable_reads_ok(ctx, pre, si, ep2, arr2));
                    let key2 = (ctx.empty_bar_addr(si), ep2);
                    assert forall|a: int|
                        k0 <= a < k0 + span && #[trigger] post.smem_last_reads.dom().contains(
                            a,
                        ) implies forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) ==> (r as int) < 128 && (
                        if arr2[r as int] {
                            post.barrier_phase_vclock.dom().contains(key2)
                                && post.barrier_phase_vclock[key2].len() == 128
                                && post.barrier_phase_vclock[key2][r as int]
                                >= post.smem_last_reads[a][r]
                        } else {
                            post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                        }) by {
                        assert(pre.smem_last_reads.dom().contains(a));
                        assert forall|r: nat| #[trigger]
                            post.smem_last_reads[a].dom().contains(r) implies (r as int) < 128 && (
                        if arr2[r as int] {
                            post.barrier_phase_vclock.dom().contains(key2)
                                && post.barrier_phase_vclock[key2].len() == 128
                                && post.barrier_phase_vclock[key2][r as int]
                                >= post.smem_last_reads[a][r]
                        } else {
                            post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                        }) by {
                            assert(pre.smem_last_reads[a].dom().contains(r));
                            assert(post.vclock[r as int][r as int]
                                >= pre.vclock[r as int][r as int]);
                        }
                    }
                },
                TcSlotPhase::Filling { ep: ep2, iter: it2, issued, .. } => {
                    assert forall|dh: int|
                        #![trigger tc_kv_tile_ok(ctx, post, si, dh, false, it2, ep2)]
                        #![trigger tc_kv_tile_ok(ctx, post, si, dh, true, it2, ep2)]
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
                        ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, it2, ep2))
                        &&& (2 * dh >= issued as int ==> forall|a: int|
                            kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep2,
                                a,
                            ))
                        &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            vb,
                            hb as nat,
                        ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, it2, ep2))
                        &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                            vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep2,
                                a,
                            ))
                    } by {
                        if tc_kv_tile_ok(ctx, pre, si, dh, false, it2, ep2) {
                            lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, false, it2, ep2));
                        }
                        let kb = ctx.k_slot_addr(si, dh);
                        let vb = ctx.v_slot_addr(si, dh);
                        let hb = geo.kv_half_bytes as int;
                        assert(2 * dh < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            kb,
                            hb as nat,
                        ) ==> tc_kv_tile_ok(ctx, pre, si, dh, false, it2, ep2));
                        if 2 * dh >= issued as int {
                            assert forall|a: int|
                                kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep2,
                                a,
                            ) by {
                                assert(tc_slot_empty_byte_ok(ctx, pre, si, ep2, a));
                            }
                        }
                        if 2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            vb,
                            hb as nat,
                        ) {
                            assert(tc_kv_tile_ok(ctx, pre, si, dh, true, it2, ep2));
                            lemma_mma_kv_tile_ok_same(ctx, pre, post, (si, dh, true, it2, ep2));
                        }
                        if 2 * dh + 1 >= issued as int {
                            assert forall|a: int|
                                vb <= a < vb + hb implies #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep2,
                                a,
                            ) by {
                                assert(tc_slot_empty_byte_ok(ctx, pre, si, ep2, a));
                            }
                        }
                    }
                },
            }
        }
    }
}

} // verus!
