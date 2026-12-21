//! Barrier accounting and shared-memory ownership for KV load issue.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::cta_tma_tiles::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `tc_inv_barriers` update for KV-tile `TmaLoadG2S`.
pub(super) proof fn lemma_kv_tma_load_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    info: TcKvIssue,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g) && tc_inv_pending(ctx, pre, g),
        info.si < ctx.geo().stages && info.iter < ctx.num_iters() && 0 <= info.dh
            < ctx.geo().d_halves as int,
        tc_c_slot(ctx.geo().stages as nat, info.iter) == info.si && info.iter / (
        ctx.geo().stages as nat) == info.ep,
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.threads[0].pc > ctx.pm.bar0_pc as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.slots.len() == ctx.geo().stages as nat && g.th.len() == ctx.n_threads() && g2.th == g.th
            && g2.q_phase == g.q_phase,
        tc_kv_slot_pre(g, info) && tc_kv_reuse_ready(ctx, pre, info),
        g2.slots == g.slots.update(
            info.si as int,
            TcSlotPhase::Filling {
                ep: info.ep,
                iter: info.iter,
                issued: info.issued() + 1,
                expect_done: false,
            },
        ),
        post.pending_loads == pre.pending_loads.push(info.ld(ctx, pre)),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.vclock == pre.vclock
            && post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_unarrived_count);
    hide(tma_has_acquired);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let geo = ctx.geo();
    let ld = info.ld(ctx, pre);
    let fm_s = ctx.full_bar_addr(info.si);
    let iss = info.issued();
    let hb = geo.kv_half_bytes as nat;
    assert((iss + 1) * hb == iss * hb + hb) by (nonlinear_arith);
    lemma_pending_rem_push(pre.pending_loads, ld, ctx.q_bar_addr());
    lemma_pending_rem_push(pre.pending_loads, ld, fm_s);
    if info.issued() == 0 {
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies (
        #[trigger] pre.pending_loads[i]).mbar_addr != fm_s by {
            reveal(tc_inv_pending);
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
            if pre.pending_loads[i].mbar_addr == fm_s {
                let (sj, ..) = choose|sj: nat, ep2: nat, it2: nat, iss2: nat, ed2: bool, dh2: int|
                    sj < geo.stages && 0 <= dh2 < geo.d_halves as int && g.slots[sj as int] == (
                    TcSlotPhase::Filling { ep: ep2, iter: it2, issued: iss2, expect_done: ed2 })
                        && pre.pending_loads[i].mbar_addr == ctx.full_bar_addr(sj)
                        && pre.pending_loads[i].generation == ep2
                        && pre.pending_loads[i].total_bytes == geo.kv_half_bytes as nat
                        && pre.pending_loads[i].coords == seq![
                        64 * dh2,
                        (it2 as int) * (geo.bc as int),
                        ctx.kv_head(),
                        ctx.cta_batch(),
                    ] && ((pre.pending_loads[i].map_id == geo.k_map_id && 2 * dh2 < iss2 as int
                        && pre.pending_loads[i].smem_addr == ctx.k_slot_addr(sj, dh2)) || (
                    pre.pending_loads[i].map_id == geo.v_map_id && 2 * dh2 + 1 < iss2 as int
                        && pre.pending_loads[i].smem_addr == ctx.v_slot_addr(sj, dh2)));
                assert(sj == info.si);
            }
        }
        lemma_pending_rem_zero_no_mb(pre.pending_loads, fm_s);
    }
    assert forall|sj: nat|
        #![trigger ctx.full_bar_addr(sj)]
        sj < geo.stages && sj != info.si implies tc_pending_rem(
        post.pending_loads,
        ctx.full_bar_addr(sj),
    ) == tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(sj)) by {
        lemma_pending_rem_push(pre.pending_loads, ld, ctx.full_bar_addr(sj));
        assert(ctx.full_bar_addr(sj) != fm_s);
    }
    reveal(tc_inv_barriers);
    assert forall|sj: nat|
        #![trigger ctx.full_bar_addr(sj)]
        #![trigger g2.slots[sj as int]]
        sj < geo.stages implies tc_bar_slot_ok(ctx, post, g2, sj) by {
        assert(tc_bar_slot_ok(ctx, pre, g, sj));
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
    }
}

/// Issuing one tile removes its freshness obligation until it completes.
pub(super) proof fn lemma_kv_tma_load_smem(
    ctx: TcCtaCtx,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    info: TcKvIssue,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, post, g),
        info.si < ctx.geo().stages && 0 <= info.dh < ctx.geo().d_halves as int,
        g.slots.len() == ctx.geo().stages as nat,
        tc_kv_slot_pre(g, info),
        g2 == (TcCtaGhost {
            slots: g.slots.update(
                info.si as int,
                TcSlotPhase::Filling {
                    ep: info.ep,
                    iter: info.iter,
                    issued: info.issued() + 1,
                    expect_done: false,
                },
            ),
            ..g
        }),
        !smem_free_of_pending_loads(
            post.pending_loads,
            info.smem_addr(ctx),
            ctx.geo().kv_half_bytes as nat,
        ),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_slot_empty_byte_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let hb = geo.kv_half_bytes as nat;
    reveal(tc_inv_smem);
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
        if si != info.si {
            assert(g2.slots[si as int] == g.slots[si as int]);
        } else {
            assert(g2.slots[si as int] is Filling);
            let ep = g2.slots[si as int]->Filling_ep;
            let iter = g2.slots[si as int]->Filling_iter;
            let issued = g2.slots[si as int]->Filling_issued;
            assert forall|dh: int|
                #![trigger ctx.k_slot_addr(si, dh)]
                0 <= dh < geo.d_halves as int implies {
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
            } by {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = geo.kv_half_bytes as nat;
                lemma_kv_offsets(ctx, si, dh);
                assert(ctx.k_slot_addr(si, 0) <= kb <= vb && vb + hb <= ctx.k_slot_addr(si, 0) + 2
                    * geo.kv_tile_bytes);
                assert(ep == info.ep && iter == info.iter && issued == info.issued() + 1);
                assert forall|a: int|
                    (kb <= a < kb + hb && 2 * dh >= issued) || (vb <= a < vb + hb && 2 * dh + 1
                        >= issued) implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    lemma_unissued_byte(ctx, post, g, info, dh, a);
                }
                if 2 * dh == info.issued() as int {
                    assert(info.smem_addr(ctx) == kb);
                }
                if 2 * dh + 1 == info.issued() as int {
                    assert(info.smem_addr(ctx) == vb);
                }
            }
        }
    }
}

pub(super) proof fn lemma_kv_free(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, info: TcKvIssue)
    requires
        ctx.wf(),
        tc_inv_pending(ctx, st, g),
        info.si < ctx.geo().stages && 0 <= info.dh < ctx.geo().d_halves as int,
        tc_pending_rem(st.pending_loads, ctx.full_bar_addr(info.si)) == 0 || tc_kv_slot_pre(
            g,
            info,
        ),
    ensures
        smem_free_of_pending_loads(
            st.pending_loads,
            info.smem_addr(ctx),
            ctx.geo().kv_half_bytes as nat,
        ),
{
    lemma_geo_byte_sizes(ctx);
    lemma_kv_slot_geom(ctx, info);
    lemma_bar_addrs_disjoint(ctx);
    let geo = ctx.geo();
    lemma_kv_offsets(ctx, info.si, info.dh);
    let fm = ctx.full_bar_addr(info.si);
    reveal(tc_inv_pending);
    assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
        #[trigger] st.pending_loads[i].smem_addr,
        st.pending_loads[i].total_bytes,
        info.smem_addr(ctx),
        geo.kv_half_bytes as nat,
    ) by {
        let pl = st.pending_loads[i];
        assert(tc_pending_load_ok(ctx, g, pl));
        if pl.mbar_addr == ctx.q_bar_addr() {
            lemma_pending_q_span(ctx, g, pl);
        } else {
            let (sj, ep2, it2, iss2, ed2, dh2) = choose|
                sj: nat,
                ep2: nat,
                it2: nat,
                iss2: nat,
                ed2: bool,
                dh2: int,
            |
                sj < geo.stages && 0 <= dh2 < geo.d_halves as int && g.slots[sj as int] == (
                TcSlotPhase::Filling { ep: ep2, iter: it2, issued: iss2, expect_done: ed2 })
                    && pl.mbar_addr == ctx.full_bar_addr(sj) && pl.generation == ep2
                    && pl.total_bytes == geo.kv_half_bytes as nat && pl.coords == seq![
                    64 * dh2,
                    (it2 as int) * (geo.bc as int),
                    ctx.kv_head(),
                    ctx.cta_batch(),
                ] && ((pl.map_id == geo.k_map_id && 2 * dh2 < iss2 as int && pl.smem_addr
                    == ctx.k_slot_addr(sj, dh2)) || (pl.map_id == geo.v_map_id && 2 * dh2 + 1
                    < iss2 as int && pl.smem_addr == ctx.v_slot_addr(sj, dh2)));
            let other = TcKvIssue {
                si: sj,
                ep: ep2,
                iter: it2,
                dh: dh2,
                is_v: pl.smem_addr != ctx.k_slot_addr(sj, dh2),
            };
            lemma_kv_slot_geom(ctx, other);
            lemma_kv_offsets(ctx, sj, dh2);
            assert(pl.smem_addr == other.smem_addr(ctx));
            if sj != info.si {
                lemma_slots_separate(ctx, sj, info.si);
            } else {
                lemma_pending_rem_pos_of_elem(st.pending_loads, i, fm);
                assert(iss2 == info.issued());
                if geo.kv_half_bytes == 4096 {
                } else {
                    assert(geo.kv_half_bytes == 8192);
                }
            }
        }
    }
}

/// When the last credit precedes the arrival, both halves already have no readers.
#[verifier::rlimit(30)]
pub(super) proof fn lemma_kv_expect_tx_smem(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    si: nat,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        si < ctx.geo().stages,
        g.slots.len() == ctx.geo().stages as nat,
        g.slots[si as int] is Filling && g.slots[si as int]->Filling_issued == (2
            * ctx.geo().d_halves) as nat,
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let iter = g.slots[si as int]->Filling_iter;
            let rem = tc_pending_rem(st.pending_loads, ctx.full_bar_addr(si));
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
    ensures
        tc_inv_smem(ctx, st, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let fm = ctx.full_bar_addr(si);
    let ep = g.slots[si as int]->Filling_ep;
    let iter = g.slots[si as int]->Filling_iter;
    let hb = geo.kv_half_bytes as nat;
    reveal(tc_inv_smem);
    assert forall|sj: nat| sj < geo.stages && sj != si implies (#[trigger] g2.slots[sj as int])
        == g.slots[sj as int] by {}
    if tc_pending_rem(st.pending_loads, fm) == 0 {
        assert forall|dh: int|
            #![trigger ctx.k_slot_addr(si, dh)]
            #![trigger tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep)]
            0 <= dh < geo.d_halves as int implies {
            &&& tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep)
            &&& tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep)
            &&& (forall|a: int|
                ctx.k_slot_addr(si, dh) <= a < ctx.k_slot_addr(si, dh) + hb || ctx.v_slot_addr(
                    si,
                    dh,
                ) <= a < ctx.v_slot_addr(si, dh) + hb
                    ==> !#[trigger] st.smem_last_reads.dom().contains(a))
        } by {
            let info = super::cta_tma_kv::TcKvIssue { si, ep, iter, dh, is_v: false };
            super::cta_tma_issue::lemma_kv_free(ctx, st, g, info);
            super::cta_tma_issue::lemma_kv_free(
                ctx,
                st,
                g,
                super::cta_tma_kv::TcKvIssue { is_v: true, ..info },
            );
        }
        let k0 = ctx.k_slot_addr(si, 0);
        assert forall|a: int|
            k0 <= a < k0 + 2
                * geo.kv_tile_bytes implies !#[trigger] st.smem_last_reads.dom().contains(a) by {
            let local = if a < k0 + geo.kv_tile_bytes {
                a - k0
            } else {
                a - k0 - geo.kv_tile_bytes
            };
            let dh = if local < hb {
                0int
            } else {
                1int
            };
            super::cta_tma_tiles::lemma_kv_offsets(ctx, si, 0);
            assert(0 <= dh < geo.d_halves as int);
            super::cta_tma_tiles::lemma_kv_offsets(ctx, si, dh);
            assert(ctx.k_slot_addr(si, dh) <= a < ctx.k_slot_addr(si, dh) + hb || ctx.v_slot_addr(
                si,
                dh,
            ) <= a < ctx.v_slot_addr(si, dh) + hb);
        }
        let arrived = Seq::new(ctx.n_threads(), |_: int| false);
        assert(g2.slots[si as int] == (TcSlotPhase::Readable { ep, iter, arrived }));
        assert(tc_slot_readable_reads_ok(ctx, st, si, ep, arrived)) by {
            reveal(tc_slot_readable_reads_ok);
        }
    }
}

} // verus!
