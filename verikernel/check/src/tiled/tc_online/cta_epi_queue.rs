//! A pending store names exactly one issued, unretired output tile.
use super::cta_ctx::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_tma_tiles::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_valid_snapshot(ctx: TcCtaCtx, ps: PendingTmaStore, w: int, d: int) -> bool {
    &&& ps.snapshot_bytes.len() == 4096 && ps.snapshot_ideals.len() == 4096
    &&& forall|k: int|
        0 <= k < 4096 ==> {
            let b = #[trigger] ps.snapshot_bytes[k];
            &&& b.len() == 2 && 0 <= b[0] < 256 && 0 <= b[1] < 256
            &&& ps.snapshot_ideals[k] == epi_ideal(ctx, w, d, k)
            &&& tc_out_bf16_ok(
                ctx,
                ctx.q_cta_row0() + 64 * w + k / 64,
                64 * d + k % 64,
                (b[0] + 256 * b[1]) as u16,
            )
        }
}

pub open spec fn epi_at(ctx: TcCtaCtx, g: TcCtaGhost, ps: PendingTmaStore, w: int, d: int) -> bool {
    let i = epi_index(ctx, w, d);
    &&& epi_tile(ctx, w, d)
    &&& ps.issuer == 0 && ps.map_id == ctx.geo().o_map_id && ps.total_bytes == 8192
    &&& ps.smem_addr == ctx.q_tile_addr(w, d) && ps.coords == epi_coords(ctx, w, d)
    &&& ps.group_id == (if g.epi.stores_committed {
        Some(0nat)
    } else {
        None
    })
    &&& !g.epi.store_retired[i] && i < g.epi.stores_issued && ps.smem_read_done
        == g.epi.store_read[i]
    &&& (ps.smem_read_done ==> epi_valid_snapshot(ctx, ps, w, d))
}

pub proof fn lemma_epi_ledger(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, i: int)
    requires
        epi_queue(ctx, pre, g),
        0 <= i < ctx.geo().n_wgs * ctx.geo().d_halves,
    ensures
        i >= g.epi.stores_issued ==> !g.epi.store_read[i] && !g.epi.store_retired[i],
        epi_has(pre.pending_stores, ctx.arena_base() + 8192 * i) == (i < g.epi.stores_issued
            && !g.epi.store_retired[i]),
{
    assert(epi_ledger(
        ctx,
        pre.pending_stores,
        g.epi.stores_issued,
        g.epi.store_read,
        g.epi.store_retired,
    ));
    assert(epi_item(
        pre.pending_stores,
        ctx.arena_base(),
        g.epi.stores_issued,
        g.epi.store_read,
        g.epi.store_retired,
        i,
    ));
    assert(i >= g.epi.stores_issued ==> !g.epi.store_retired[i] && !g.epi.store_read[i]);

}

pub proof fn lemma_epi_at(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, j: int) -> (wd: (int, int))
    requires
        ctx.wf(),
        tc_inv_pending(ctx, st, g),
        epi_queue(ctx, st, g),
        0 <= j < st.pending_stores.len(),
    ensures
        epi_at(ctx, g, st.pending_stores[j], wd.0, wd.1),
        g.epi.bar1_done,
        g.q_phase is ReusedForO,
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    reveal(tc_inv_pending);
    let ps = st.pending_stores[j];
    let geo = ctx.geo();
    assert(tc_pending_store_ok(ctx, g, ps));
    let (w, dh) = choose|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && ps.smem_addr
            == #[trigger] ctx.q_tile_addr(w, dh) && ps.coords == seq![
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
    lemma_epi_index(ctx, w, dh);
    let i = epi_index(ctx, w, dh);
    lemma_epi_ledger(ctx, st, g, i);
    assert(exists|q: int|
        0 <= q < st.pending_stores.len() && (#[trigger] st.pending_stores[q]).smem_addr
            == ctx.arena_base() + 8192 * i);
    assert(!g.epi.store_retired[i]);
    (w, dh)
}

proof fn lemma_epi_pending_cell(ctx: TcCtaCtx, g: TcCtaGhost, ps: PendingTmaStore, w: int, d: int)
    requires
        g.q_phase is ReusedForO,
        g.epi.bar1_done,
        epi_at(ctx, g, ps, w, d),
    ensures
        tc_pending_store_ok(ctx, g, ps),
        ps.smem_read_done ==> forall|k: int|
            0 <= k < 4096 ==> {
                let b = #[trigger] ps.snapshot_bytes[k];
                0 <= b[0] < 256 && 0 <= b[1] < 256
            },
{
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    assert(ps.smem_addr == ctx.q_tile_addr(w, d));
}

pub open spec fn epi_present(ctx: TcCtaCtx, g: TcCtaGhost, ps: PendingTmaStore) -> bool {
    exists|u: int, v: int| #[trigger] epi_at(ctx, g, ps, u, v)
}

pub proof fn lemma_epi_change(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_pending(ctx, pre, g),
        epi_queue(ctx, pre, g),
        g2.q_phase is ReusedForO,
        g2.epi.bar1_done,
        post.pending_loads.len() == 0,
        post.pending_wgmmas.len() == 0,
        post.next_bulk_group == (if g2.epi.stores_committed {
            Map::empty().insert(0nat, 1nat)
        } else {
            Map::empty()
        }),
        forall|i: int|
            #![trigger post.pending_stores[i]]
            0 <= i < post.pending_stores.len() ==> epi_present(ctx, g2, post.pending_stores[i]),
        forall|i: int, j: int|
            0 <= i < j < post.pending_stores.len() ==> (#[trigger] post.pending_stores[i]).smem_addr
                != (#[trigger] post.pending_stores[j]).smem_addr,
        epi_ledger(
            ctx,
            post.pending_stores,
            g2.epi.stores_issued,
            g2.epi.store_read,
            g2.epi.store_retired,
        ),
    ensures
        tc_inv_pending(ctx, post, g2),
        epi_queue(ctx, post, g2),
{
    hide(tc_out_bf16_ok);
    hide(tc_out_ideal);
    reveal(tc_inv_pending);
    assert forall|i: int| 0 <= i < post.pending_stores.len() implies {
        let ps = #[trigger] post.pending_stores[i];
        &&& tc_pending_store_ok(ctx, g2, ps)
        &&& (ps.smem_read_done ==> forall|k: int|
            0 <= k < 4096 ==> {
                let b = #[trigger] ps.snapshot_bytes[k];
                0 <= b[0] < 256 && 0 <= b[1] < 256
            })
    } by {
        let (w, d) = choose|w: int, d: int| #[trigger]
            epi_at(ctx, g2, post.pending_stores[i], w, d);
        lemma_epi_pending_cell(ctx, g2, post.pending_stores[i], w, d);
    }
}

pub proof fn lemma_epi_same_addresses(a: Seq<PendingTmaStore>, b: Seq<PendingTmaStore>)
    requires
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> (#[trigger] b[i]).smem_addr == a[i].smem_addr,
    ensures
        forall|x: int| #[trigger] epi_has(b, x) == epi_has(a, x),
{
    assert forall|x: int| #[trigger] epi_has(b, x) == epi_has(a, x) by {
        if epi_has(a, x) {
            let i = choose|i: int| 0 <= i < a.len() && (#[trigger] a[i]).smem_addr == x;
            assert(b[i].smem_addr == x);
        }
    }
}

pub proof fn lemma_epi_removed(a: Seq<PendingTmaStore>, i: int)
    requires
        0 <= i < a.len(),
        forall|j: int, k: int|
            0 <= j < k < a.len() ==> (#[trigger] a[j]).smem_addr != (#[trigger] a[k]).smem_addr,
    ensures
        forall|x: int| #[trigger] epi_has(a.remove(i), x) == (epi_has(a, x) && x != a[i].smem_addr),
        forall|j: int, k: int|
            0 <= j < k < a.remove(i).len() ==> (#[trigger] a.remove(i)[j]).smem_addr != (
            #[trigger] a.remove(i)[k]).smem_addr,
{
    let b = a.remove(i);
    assert forall|j: int| 0 <= j < b.len() implies (#[trigger] b[j]) == a[if j < i {
        j
    } else {
        j + 1
    }] && b[j].smem_addr != a[i].smem_addr by {
        if j < i {
            assert(b[j] == a[j]);
        } else {
            assert(b[j] == a[j + 1]);
        }
    }
    assert forall|x: int| #[trigger] epi_has(b, x) == (epi_has(a, x) && x != a[i].smem_addr) by {
        if epi_has(a, x) && x != a[i].smem_addr {
            let j = choose|j: int| 0 <= j < a.len() && (#[trigger] a[j]).smem_addr == x;
            if j < i {
                assert(b[j] == a[j]);
            } else {
                assert(b[j - 1] == a[j]);
            }
        }
        if epi_has(b, x) {
            let j = choose|j: int| 0 <= j < b.len() && (#[trigger] b[j]).smem_addr == x;
            if j < i {
                assert(b[j] == a[j]);
            } else {
                assert(b[j] == a[j + 1]);
            }
        }
    }
}

} // verus!
