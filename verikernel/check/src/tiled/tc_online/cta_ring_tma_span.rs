//! A pending transfer overlaps exactly its issued Q, K or V half-tile.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_load_spans(ctx: TcCtaCtx, g: TcCtaGhost, ld: PendingTmaLoad)
    requires
        ctx.wf(),
        tc_pending_load_ok(ctx, g, ld),
    ensures
        ({
            let geo = ctx.geo();
            let lo = ld.smem_addr;
            let len = ld.total_bytes;
            &&& (ld.mbar_addr == ctx.q_bar_addr() ==> g.q_phase is Filling)
            &&& (ld.mbar_addr != ctx.q_bar_addr() ==> ctx.arena_base() + geo.q_bytes <= lo)
            &&& (forall|w: int, d: int|
                0 <= w < geo.n_wgs && 0 <= d < geo.d_halves && spans_overlap(
                    #[trigger] ctx.q_tile_addr(w, d),
                    8192,
                    lo,
                    len,
                ) ==> ld.mbar_addr == ctx.q_bar_addr() && lo == ctx.q_tile_addr(w, d) && w
                    * geo.d_halves + d < g.q_phase->Filling_issued)
            &&& (forall|s: nat|
                s < geo.stages && spans_overlap(
                    #[trigger] ctx.k_slot_addr(s, 0),
                    (2 * geo.kv_tile_bytes) as nat,
                    lo,
                    len,
                ) ==> g.slots[s as int] is Filling && ld.mbar_addr == ctx.full_bar_addr(s))
            &&& (forall|s: nat, d: int, v: bool|
                s < geo.stages && 0 <= d < geo.d_halves && spans_overlap(
                    #[trigger] tc_kv_tile_base(ctx, s, d, v),
                    geo.kv_half_bytes as nat,
                    lo,
                    len,
                ) ==> {
                    let slot = g.slots[s as int];
                    &&& slot is Filling && ld.mbar_addr == ctx.full_bar_addr(s) && ld.generation
                        == slot->Filling_ep
                    &&& 2 * d + (if v {
                        1int
                    } else {
                        0int
                    }) < slot->Filling_issued
                    &&& lo == tc_kv_tile_base(ctx, s, d, v) && ld.map_id == (if v {
                        geo.v_map_id
                    } else {
                        geo.k_map_id
                    })
                    &&& ld.coords == seq![
                        64 * d,
                        (slot->Filling_iter as int) * (geo.bc as int),
                        ctx.kv_head(),
                        ctx.cta_batch(),
                    ]
                })
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_pending_q_span(ctx, g, ld);
    let geo = ctx.geo();
    let lo = ld.smem_addr;
    let len = ld.total_bytes;
    if ld.mbar_addr == ctx.q_bar_addr() {
        let (w0, d0) = choose|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < g.q_phase->Filling_issued as int && ld.smem_addr == ctx.q_tile_addr(w, dh)
                && ld.coords == seq![
                64 * dh,
                ctx.q_cta_row0() + 64 * w,
                ctx.cta_head(),
                ctx.cta_batch(),
            ];
        lemma_q_tile_geom(ctx, w0, d0);
        assert forall|w: int, d: int|
            0 <= w < geo.n_wgs && 0 <= d < geo.d_halves && spans_overlap(
                #[trigger] ctx.q_tile_addr(w, d),
                8192,
                lo,
                len,
            ) implies lo == ctx.q_tile_addr(w, d) && w * geo.d_halves + d
            < g.q_phase->Filling_issued by {
            lemma_q_tile_geom(ctx, w, d);
        }
        assert forall|s: nat| s < geo.stages implies lo + len <= #[trigger] ctx.k_slot_addr(
            s,
            0,
        ) by {
            lemma_kv_slot_geom(ctx, TcKvIssue { si: s, ep: 0, iter: 0, dh: 0, is_v: false });
        }
        assert forall|s: nat, d: int, v: bool| s < geo.stages && 0 <= d < geo.d_halves implies lo
            + len <= #[trigger] tc_kv_tile_base(ctx, s, d, v) by {
            lemma_kv_offsets(ctx, s, d);
        }
    } else {
        assert forall|w: int, d: int|
            0 <= w < geo.n_wgs && 0 <= d < geo.d_halves implies #[trigger] ctx.q_tile_addr(w, d)
            + 8192 <= lo by {
            lemma_q_tile_geom(ctx, w, d);
        }
        let (si, ep, iter, issued, ed, dh) = choose|
            si: nat,
            ep: nat,
            iter: nat,
            issued: nat,
            ed: bool,
            dh: int,
        |
            si < geo.stages && 0 <= dh < geo.d_halves as int && g.slots[si as int] == (
            TcSlotPhase::Filling { ep, iter, issued, expect_done: ed }) && ld.mbar_addr
                == ctx.full_bar_addr(si) && ld.generation == ep && ld.total_bytes
                == geo.kv_half_bytes as nat && ld.coords == seq![
                64 * dh,
                (iter as int) * (geo.bc as int),
                ctx.kv_head(),
                ctx.cta_batch(),
            ] && ((ld.map_id == geo.k_map_id && 2 * dh < issued as int && lo == ctx.k_slot_addr(
                si,
                dh,
            )) || (ld.map_id == geo.v_map_id && 2 * dh + 1 < issued as int && lo == ctx.v_slot_addr(
                si,
                dh,
            )));
        let is_v = lo == ctx.v_slot_addr(si, dh);
        lemma_kv_offsets(ctx, si, dh);
        lemma_kv_slot_geom(ctx, TcKvIssue { si, ep, iter, dh, is_v });
        assert forall|s: nat|
            s < geo.stages && spans_overlap(
                #[trigger] ctx.k_slot_addr(s, 0),
                (2 * geo.kv_tile_bytes) as nat,
                lo,
                len,
            ) implies s == si by {
            if s != si {
                lemma_slots_separate(ctx, s, si);
            }
        }
        assert forall|s: nat, d: int, v: bool|
            s < geo.stages && 0 <= d < geo.d_halves && spans_overlap(
                #[trigger] tc_kv_tile_base(ctx, s, d, v),
                geo.kv_half_bytes as nat,
                lo,
                len,
            ) implies s == si && d == dh && v == is_v by {
            lemma_kv_offsets(ctx, s, d);
            assert(spans_overlap(ctx.k_slot_addr(s, 0), (2 * geo.kv_tile_bytes) as nat, lo, len));
            if geo.kv_half_bytes == 4096 {
                assert(ctx.k_slot_addr(s, d) == ctx.k_slot_addr(s, 0) + d * 4096);
            } else {
                assert(ctx.k_slot_addr(s, d) == ctx.k_slot_addr(s, 0) + d * 8192);
            }
        }
    }
}

pub(super) proof fn lemma_free_before(loads: Seq<PendingTmaLoad>, idx: int, a: int, n: nat)
    requires
        0 <= idx < loads.len(),
        !spans_overlap(a, n, loads[idx].smem_addr, loads[idx].total_bytes),
        smem_free_of_pending_loads(loads.remove(idx), a, n),
    ensures
        smem_free_of_pending_loads(loads, a, n),
{
    assert forall|i: int| 0 <= i < loads.len() implies !spans_overlap(
        #[trigger] loads[i].smem_addr,
        loads[i].total_bytes,
        a,
        n,
    ) by {
        if i != idx {
            let k = if i < idx {
                i
            } else {
                i - 1
            };
            assert(loads.remove(idx)[k].smem_addr == loads[i].smem_addr);
        }
    }
}

} // verus!
