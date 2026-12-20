//! Removal of an arbitrary committed block and preservation of all other owners.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_retire_ghost(g: PrefetchGhost, blk: int, base: nat) -> PrefetchGhost {
    PrefetchGhost {
        epi_store_retired: g.epi_store_retired.update(blk, true),
        epi_store_ev_base: g.epi_store_ev_base.update(blk, base),
        ..g
    }
}

proof fn lemma_pf_still_pending(
    rc: PfRingCtx,
    g: PrefetchGhost,
    q: Seq<PendingTmaStore>,
    idx: int,
    blk: int,
    base: nat,
)
    requires
        pf_queue(rc, g, q),
        0 <= idx < q.len(),
        pf_pending_block(rc, g, q[idx], blk),
        rc.lay.epi_blk_bytes == 8192,
        g.epi_stores_issued <= g.epi_store_retired.len(),
        g.epi_store_retired.len() == g.epi_store_ev_base.len(),
    ensures
        ({
            let h = pf_retire_ghost(g, blk, base);
            let r = q.remove(idx);
            forall|k: int|
                0 <= k < h.epi_stores_issued && !(#[trigger] h.epi_store_retired[k]) ==> exists|
                    i: int,
                |
                    0 <= i < r.len() && (#[trigger] r[i]).smem_addr == pf_epi_blk(
                        &rc.l,
                        rc.place,
                        rc.lay,
                        k as nat,
                    )
        }),
{
    let h = pf_retire_ghost(g, blk, base);
    let r = q.remove(idx);
    assert forall|k: int|
        0 <= k < h.epi_stores_issued && !(#[trigger] h.epi_store_retired[k]) implies exists|i: int|
        0 <= i < r.len() && (#[trigger] r[i]).smem_addr == pf_epi_blk(
            &rc.l,
            rc.place,
            rc.lay,
            k as nat,
        ) by {
        let i = choose|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).smem_addr == pf_epi_blk(
                &rc.l,
                rc.place,
                rc.lay,
                k as nat,
            );
        assert(i != idx);
        let j = if i < idx {
            i
        } else {
            i - 1
        };
        assert(r[j] == q[i] && r[j].smem_addr == pf_epi_blk(&rc.l, rc.place, rc.lay, k as nat));
    }
}

/// Retiring one address leaves a different block's snapshot and ownership intact.
proof fn lemma_pf_other_pending(
    rc: PfRingCtx,
    g: PrefetchGhost,
    removed: (PendingTmaStore, int),
    other: (PendingTmaStore, int),
    base: nat,
)
    requires
        pf_pending_block(rc, g, removed.0, removed.1),
        pf_pending_block(rc, g, other.0, other.1),
        removed.0.smem_addr != other.0.smem_addr,
        g.epi_stores_issued <= g.epi_store_retired.len(),
        g.epi_store_retired.len() == g.epi_store_ev_base.len(),
    ensures
        pf_pending_block(rc, pf_retire_ghost(g, removed.1, base), other.0, other.1),
{
    assert(other.1 != removed.1);
}

proof fn lemma_pf_remaining_entries(
    rc: PfRingCtx,
    g: PrefetchGhost,
    q: Seq<PendingTmaStore>,
    idx: int,
    blk: int,
    base: nat,
)
    requires
        pf_queue(rc, g, q),
        0 <= idx < q.len(),
        pf_pending_block(rc, g, q[idx], blk),
        rc.lay.epi_blk_bytes == 8192,
        g.epi_stores_issued <= g.epi_store_retired.len(),
        g.epi_store_retired.len() == g.epi_store_ev_base.len(),
    ensures
        ({
            let r = q.remove(idx);
            let h = pf_retire_ghost(g, blk, base);
            forall|i: int|
                0 <= i < r.len() ==> {
                    let ps = #[trigger] r[i];
                    exists|k: int| #[trigger] pf_pending_block(rc, h, ps, k)
                }
        }),
{
    hide(pf_pending_block);
    let r = q.remove(idx);
    let h = pf_retire_ghost(g, blk, base);
    assert forall|i: int| 0 <= i < r.len() implies {
        let ps = #[trigger] r[i];
        exists|k: int| #[trigger] pf_pending_block(rc, h, ps, k)
    } by {
        let j = if i < idx {
            i
        } else {
            i + 1
        };
        assert(r[i] == q[j]);
        assert(q[j].smem_addr != q[idx].smem_addr);
        let k = choose|k: int| #[trigger] pf_pending_block(rc, g, q[j], k);
        lemma_pf_other_pending(rc, g, (q[idx], blk), (q[j], k), base);
        assert(pf_pending_block(rc, h, r[i], k));
    }
}

pub(super) proof fn lemma_pf_remove(
    rc: PfRingCtx,
    g: PrefetchGhost,
    q: Seq<PendingTmaStore>,
    idx: int,
    blk: int,
    base: nat,
)
    requires
        pf_queue(rc, g, q),
        0 <= idx < q.len(),
        pf_pending_block(rc, g, q[idx], blk),
        rc.lay.epi_blk_bytes == 8192,
        g.epi_stores_issued <= g.epi_store_retired.len(),
        g.epi_store_retired.len() == g.epi_store_ev_base.len(),
    ensures
        pf_queue(rc, pf_retire_ghost(g, blk, base), q.remove(idx)),
{
    let h = pf_retire_ghost(g, blk, base);
    let r = q.remove(idx);
    lemma_pf_remaining_entries(rc, g, q, idx, blk, base);
    assert forall|i: int, j: int| 0 <= i < j < r.len() implies (#[trigger] r[i]).smem_addr != (
    #[trigger] r[j]).smem_addr by {
        let x = if i < idx {
            i
        } else {
            i + 1
        };
        let y = if j < idx {
            j
        } else {
            j + 1
        };
        assert(r[i] == q[x] && r[j] == q[y]);
    }
    lemma_pf_still_pending(rc, g, q, idx, blk, base);
}

/// Every cell has a unique block and linear index.
pub(super) proof fn lemma_pf_block_unique(rc: PfRingCtx, blk: int, k: int, b2: int, j: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.tile_m == 64,
        rc.lay.tile_n == 64 * rc.lay.n_blks,
        0 <= blk < rc.lay.n_blks,
        0 <= b2 < rc.lay.n_blks,
        0 <= k < 4096,
        0 <= j < 4096,
        pf_local_addr(rc, k / 64, 64 * blk + k % 64) == pf_local_addr(rc, j / 64, 64 * b2 + j % 64),
    ensures
        blk == b2 && k == j,
{
    lemma_pf_same_cell(rc, k / 64, 64 * blk + k % 64, j / 64, 64 * b2 + j % 64);
}

pub(super) open spec fn pf_block_addr(rc: PfRingCtx, blk: int, k: int) -> int {
    pf_local_addr(rc, k / 64, 64 * blk + k % 64)
}

pub(super) open spec fn pf_outside_block(rc: PfRingCtx, blk: int, x: int) -> bool {
    forall|k: int| 0 <= k < 4096 ==> x != #[trigger] pf_block_addr(rc, blk, k)
}

/// Memory images are changed only at addresses in the appended events.
pub(super) proof fn lemma_pf_write_bytes(mem: Map<int, int>, evs: Seq<MemoryEvent>, x: int)
    requires
        forall|k: int|
            0 <= k < evs.len() ==> x < (#[trigger] evs[k]).addr || x >= evs[k].addr + evs[k].width,
    ensures
        apply_events_to_mem(mem, evs).get(x) == mem.get(x),
    decreases evs.len(),
{
    if evs.len() > 0 {
        let q = evs.drop_last();
        assert forall|k: int| 0 <= k < q.len() implies x < (#[trigger] q[k]).addr || x >= q[k].addr
            + q[k].width by {
            assert(q[k] == evs[k]);
        }
        lemma_pf_write_bytes(mem, q, x);
        assert(evs.last() == evs[evs.len() - 1]);
    }
}

pub(super) proof fn lemma_pf_retired_append(
    rc: PfRingCtx,
    g: PrefetchGhost,
    sp: PfStepPair,
    blk: int,
)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.tile_m == 64,
        rc.lay.tile_n == 64 * rc.lay.n_blks,
        0 <= blk < g.epi_stores_issued <= rc.lay.n_blks,
        !g.epi_store_retired[blk],
        pf_epi_shapes_inv(rc, g),
        pf_retired(rc, g, sp.pre),
        sp.post.events[0].len() == sp.pre.events[0].len() + 4096,
        forall|i: int|
            0 <= i < sp.pre.events[0].len() ==> (#[trigger] sp.post.events[0][i])
                == sp.pre.events[0][i],
        forall|a: int|
            pf_outside_block(rc, blk, a) ==> (#[trigger] sp.post.global_ideal.get(a))
                == sp.pre.global_ideal.get(a),
        forall|k: int|
            0 <= k < 4096 ==> #[trigger] pf_retired_cell(
                rc,
                sp.post,
                blk,
                k,
                sp.pre.events[0].len(),
            ),
    ensures
        pf_retired(rc, pf_retire_ghost(g, blk, sp.pre.events[0].len()), sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let h = pf_retire_ghost(g, blk, a.events[0].len());
    assert forall|i: int| 0 <= i < rc.lay.n_blks && (#[trigger] h.epi_store_retired[i]) implies {
        let base = h.epi_store_ev_base[i];
        &&& i < h.epi_stores_issued && base + 4096 <= b.events[0].len()
        &&& (forall|j: int|
            0 <= j < rc.lay.n_blks && j != i && h.epi_store_retired[j] ==> base + 4096
                <= h.epi_store_ev_base[j] || h.epi_store_ev_base[j] + 4096 <= base)
        &&& (forall|k: int|
            #![trigger b.events[0][base as int+k]]
            0 <= k < 4096 ==> pf_retired_cell(rc, b, i, k, base))
    } by {
        let base = h.epi_store_ev_base[i];
        assert forall|k: int|
            #![trigger b.events[0][base as int+k]]
            0 <= k < 4096 implies pf_retired_cell(rc, b, i, k, base) by {
            if i == blk {
                assert(pf_retired_cell(rc, b, blk, k, a.events[0].len()));
            } else {
                assert(g.epi_store_retired[i] && base == g.epi_store_ev_base[i]);
                assert(b.events[0][base as int + k] == a.events[0][base as int + k]);
                let ga = pf_block_addr(rc, i, k);
                assert forall|j: int| 0 <= j < 4096 implies ga != #[trigger] pf_block_addr(
                    rc,
                    blk,
                    j,
                ) by {
                    if ga == pf_block_addr(rc, blk, j) {
                        lemma_pf_block_unique(rc, i, k, blk, j);
                    }
                }
                assert(b.global_ideal.get(ga) == a.global_ideal.get(ga));
                assert(pf_retired_cell(rc, a, i, k, base));
            }
        }
    }
}

} // verus!
