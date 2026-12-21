//! Shared-memory frame for completed tile loads.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_tma::*;
use super::cta_ring_tma_copy::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_ring_tma_span::*;
use super::cta_ring_tma_tile::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_issue::*;
use super::cta_tma_kv::*;
use super::cta_tma_tiles::*;
use super::plan_types::*;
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

proof fn lemma_q_expect_tx_smem(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        g.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: true,
        }),
        tc_pending_rem(st.pending_loads, ctx.q_bar_addr()) == 0,
        g2 == (TcCtaGhost { q_phase: TcQPhase::Ready, ..g }),
    ensures
        tc_inv_smem(ctx, st, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    reveal(tc_inv_smem);
    if g2.q_phase is Ready {
        let qb = ctx.q_bar_addr();
        let geo = ctx.geo();
        assert forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh
                < geo.d_halves as int implies #[trigger] tc_q_tile_ok(ctx, st, w, dh) by {
            let base = ctx.q_tile_addr(w, dh);
            lemma_q_tile_geom(ctx, w, dh);
            assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
                #[trigger] st.pending_loads[i].smem_addr,
                st.pending_loads[i].total_bytes,
                base,
                8192,
            ) by {
                reveal(tc_inv_pending);
                let pl = st.pending_loads[i];
                assert(tc_pending_load_ok(ctx, g, pl));
                if pl.mbar_addr == qb {
                    lemma_pending_rem_pos_of_elem(st.pending_loads, i, qb);
                }
                lemma_pending_q_span(ctx, g, pl);
            }
            assert(smem_free_of_pending_loads(st.pending_loads, base, 8192));
        }
    }
}

/// Completed-tile `tc_inv_smem` update (`rem == 0`).
#[verifier::rlimit(30)]
pub(super) proof fn lemma_tma_done_smem(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gs: (TcCtaGhost, TcCtaGhost),
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, gs.0) && tc_inv_shapes(ctx, pre, gs.0) && tc_inv_smem(
            ctx,
            pre,
            gs.0,
        ) && tc_inv_pending(ctx, pre, gs.0) && tc_inv_events(ctx, pre, gs.0),
        0 <= idx < pre.pending_loads.len(),
        gs.1 == tc_tma_done_ghost(ctx, pre, gs.0, idx),
        tc_inv_pending(ctx, post, gs.0),
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
    ensures
        tc_inv_smem(ctx, post, gs.1),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_pending_load_ok);
    hide(inside);
    hide(tma_swizzle_addr);
    hide(tma_global_pos);
    let (g, g2) = gs;
    lemma_prologue_geo_facts(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_pending_load_clean_mem(ctx, pre, g);
    let ld = pre.pending_loads[idx];
    let mb = ld.mbar_addr;
    let geo = ctx.geo();
    assert(tc_pending_load_ok(ctx, g, ld) && pre.pending_loads.len() > 0) by {
        reveal(tc_inv_pending);
    }
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, ld.remaining_bytes as u32, reads);
    lemma_tma_tile_written_ok(ctx, pre, post, g, idx, reads);
    lemma_geo_byte_sizes(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    lemma_load_spans(ctx, g, ld);
    let lo = ld.smem_addr;
    let hi = lo + ld.total_bytes;
    assert(ld.remaining_bytes <= 8192);
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert forall|a: int| !(lo <= a < hi) implies #[trigger] tc_unchanged_byte(pre, post, a) by {
        assert(post.smem.get(a) == pre.smem.get(a));
    }
    assert(tc_load_bytes_frame(pre, post, ld));
    lemma_copy_tiles(ctx, pre, post, ld);
    if geo.backend == TcBackend::Wgmma {
        lemma_copy_vt(ctx, pre, post, g, ld);
    }
    reveal(tc_inv_smem);
    reveal(tc_inv_shapes);
    assert forall|a: int| #[trigger] post.smem.dom().contains(a) implies ctx.arena_base() <= a
        < ctx.arena_base() + geo.arena_bytes by {
        if !(lo <= a < hi) {
            assert(pre.smem.dom().contains(a));
        }
    }
    reveal(spec_smem_write_observed);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
            && spec_smem_write_observed(post, o, a)
    } by {
        assert(tc_unchanged_byte(pre, post, a));
        assert(pre.smem_unpublished_generic.dom().contains(a));
    }
    if g.q_phase is Filling {
        let issued = g.q_phase->Filling_issued;
        assert forall|w: int, dh: int|
            #![trigger ctx.q_tile_addr(w,dh)]
            0 <= w < geo.n_wgs && 0 <= dh < geo.d_halves implies {
            let ord = w * (geo.d_halves as int) + dh;
            let base = ctx.q_tile_addr(w, dh);
            &&& (ord < issued && smem_free_of_pending_loads(post.pending_loads, base, 8192)
                ==> tc_q_tile_ok(ctx, post, w, dh))
            &&& (ord >= issued ==> forall|a: int|
                base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(post, a))
        } by {
            let base = ctx.q_tile_addr(w, dh);
            if !spans_overlap(base, 8192, lo, ld.total_bytes) && smem_free_of_pending_loads(
                post.pending_loads,
                base,
                8192,
            ) {
                lemma_free_before(pre.pending_loads, idx, base, 8192);
            }
            let ord = w * (geo.d_halves as int) + dh;
            if ord >= issued {
                assert(!spans_overlap(base, 8192, lo, ld.total_bytes));
                assert forall|a: int| base <= a < base + 8192 implies #[trigger] tc_smem_fresh(
                    post,
                    a,
                ) by {
                    assert(tc_smem_fresh(pre, a));
                    assert(tc_unchanged_byte(pre, post, a));
                }
            } else if smem_free_of_pending_loads(post.pending_loads, base, 8192) {
                if !spans_overlap(base, 8192, lo, ld.total_bytes) {
                    assert(tc_q_tile_ok(ctx, pre, w, dh));
                } else {
                    assert(lo == base && mb == ctx.q_bar_addr());
                }
                assert(tc_q_tile_ok(ctx, post, w, dh));
            }
        }
    } else if g.q_phase is Ready {
        assert forall|w: int, dh: int|
            0 <= w < geo.n_wgs && 0 <= dh < geo.d_halves implies #[trigger] tc_q_tile_ok(
            ctx,
            post,
            w,
            dh,
        ) by {
            assert(tc_q_tile_ok(ctx, pre, w, dh));
            assert(!spans_overlap(ctx.q_tile_addr(w, dh), 8192, lo, ld.total_bytes));
        }
    } else {
        assert(!(g.q_phase is ReusedForO));
        assert(ctx.arena_base() + geo.q_bytes <= lo);
        assert forall|a: int|
            ctx.arena_base() <= a < ctx.arena_base() + geo.q_bytes implies #[trigger] tc_smem_fresh(
            post,
            a,
        ) by {
            assert(tc_smem_fresh(pre, a));
            assert(tc_unchanged_byte(pre, post, a));
        }
    }
    assert forall|si: nat| si < geo.stages implies match #[trigger] g.slots[si as int] {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(post, a)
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
    } by {
        let slot = g.slots[si as int];
        let k0 = ctx.k_slot_addr(si, 0);
        if slot is Filling {
            let iter = slot->Filling_iter;
            let ep = slot->Filling_ep;
            let issued = slot->Filling_issued;
            assert(tc_bar_slot_ok(ctx, pre, g, si)) by {
                reveal(tc_inv_barriers);
            }
            assert forall|d: int, v: bool| 0 <= d < geo.d_halves implies {
                let base = #[trigger] tc_kv_tile_base(ctx, si, d, v);
                let hb = geo.kv_half_bytes as nat;
                let ord = 2 * d + if v {
                    1int
                } else {
                    0int
                };
                &&& (ord < issued && smem_free_of_pending_loads(post.pending_loads, base, hb)
                    ==> tc_kv_tile_ok(ctx, post, si, d, v, iter, ep) && (forall|a: int|
                    base <= a < base + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                &&& (ord >= issued ==> forall|a: int|
                    base <= a < base + hb ==> #[trigger] tc_slot_empty_byte_ok(
                        ctx,
                        post,
                        si,
                        ep,
                        a,
                    ))
            } by {
                let base = tc_kv_tile_base(ctx, si, d, v);
                let hb = geo.kv_half_bytes as nat;
                let ord = 2 * d + if v {
                    1int
                } else {
                    0int
                };
                assert(ctx.k_slot_addr(si, d) == tc_kv_tile_base(ctx, si, d, false));
                assert(ctx.v_slot_addr(si, d) == tc_kv_tile_base(ctx, si, d, true));
                if ord >= issued {
                    assert(!spans_overlap(base, hb, lo, ld.total_bytes));
                    assert forall|a: int|
                        base <= a < base + hb implies #[trigger] tc_slot_empty_byte_ok(
                        ctx,
                        post,
                        si,
                        ep,
                        a,
                    ) by {
                        assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                        assert(tc_unchanged_byte(pre, post, a));
                    }
                } else if smem_free_of_pending_loads(post.pending_loads, base, hb) {
                    if spans_overlap(base, hb, lo, ld.total_bytes) {
                        assert(lo == base && ld.total_bytes == hb && iter < ctx.num_iters());
                        assert(tc_kv_tile_ok(ctx, post, si, d, v, iter, ep));
                        assert forall|a: int|
                            base <= a < base
                                + hb implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                            assert(post.smem.dom().contains(a));
                        }
                    } else {
                        lemma_free_before(pre.pending_loads, idx, base, hb);
                        assert(tc_kv_tile_ok(ctx, pre, si, d, v, iter, ep));
                        assert(tc_kv_tile_ok(ctx, post, si, d, v, iter, ep));
                        assert forall|a: int|
                            base <= a < base
                                + hb implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                            assert(!pre.smem_last_reads.dom().contains(a));
                            assert(tc_unchanged_byte(pre, post, a));
                        }
                    }
                }
            }
            assert forall|d: int| 0 <= d < geo.d_halves implies {
                &&& #[trigger] ctx.k_slot_addr(si, d) == tc_kv_tile_base(ctx, si, d, false)
                &&& ctx.v_slot_addr(si, d) == tc_kv_tile_base(ctx, si, d, true)
            } by {}
        } else {
            assert(!spans_overlap(k0, (2 * geo.kv_tile_bytes) as nat, lo, ld.total_bytes));
            reveal(tc_slot_readable_reads_ok);
            if slot is Empty {
                let ep = slot->Empty_ep;
                assert forall|a: int|
                    k0 <= a < k0 + 2 * geo.kv_tile_bytes implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                    assert(tc_unchanged_byte(pre, post, a));
                }
            } else if slot is Uninit || slot is HalfInit {
                assert forall|a: int|
                    k0 <= a < k0 + 2 * geo.kv_tile_bytes implies #[trigger] tc_smem_fresh(
                    post,
                    a,
                ) by {
                    assert(tc_smem_fresh(pre, a));
                    assert(tc_unchanged_byte(pre, post, a));
                }
            } else if slot is Readable {
                assert forall|dh: int| 0 <= dh < geo.d_halves implies #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    slot->Readable_iter,
                    slot->Readable_ep,
                ) && tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    true,
                    slot->Readable_iter,
                    slot->Readable_ep,
                ) by {
                    assert(tc_kv_tile_ok(
                        ctx,
                        pre,
                        si,
                        dh,
                        false,
                        slot->Readable_iter,
                        slot->Readable_ep,
                    ));
                    lemma_kv_offsets(ctx, si, dh);
                    assert(!spans_overlap(
                        tc_kv_tile_base(ctx, si, dh, false),
                        geo.kv_half_bytes as nat,
                        lo,
                        ld.total_bytes,
                    ));
                    assert(!spans_overlap(
                        tc_kv_tile_base(ctx, si, dh, true),
                        geo.kv_half_bytes as nat,
                        lo,
                        ld.total_bytes,
                    ));
                }
            }
        }
    }
    assert(tc_inv_smem(ctx, post, g));
    if g2 != g {
        reveal(tc_inv_barriers);
        reveal(tc_inv_shapes);
        if mb == ctx.q_bar_addr() {
            lemma_q_expect_tx_smem(ctx, post, g, g2);
        } else {
            let si = choose|si: nat| si < geo.stages && mb == ctx.full_bar_addr(si);
            assert(tc_bar_slot_ok(ctx, pre, g, si));
            lemma_kv_expect_tx_smem(ctx, post, g, g2, si);
        }
    }
}

} // verus!
