//! Readability of swizzled rows in the consumer slot while later loads remain in flight.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_service_tile::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_wgmma_tile::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

impl PfWgTile {
    pub(super) open spec fn readable(self) -> bool {
        let rc = self.x.se.rc;
        let pre = self.x.pre;
        general_wgmma_tile_readable(
            &rc.l,
            rc.place,
            pre.threads.subrange(0, 128),
            vclock_join_range(pre.vclock, 0, 128, 128),
            tma_acq_join_range(pre.tma_acquired, 0, 128),
            pre,
            smem_halves(pre.smem),
            self.reg(),
            self.rows(),
        )
    }

    pub(super) open spec fn contents(self) -> bool {
        let rc = self.x.se.rc;
        &&& spec_current_rd(self.x.pre.threads[0], self.reg()) == Ok(self.word())
        &&& (forall|r: int, k: int|
            descriptor::coordinate(self.rows(), r, k) ==> #[trigger] self.half(r, k))
        &&& (forall|r: int, k: int|
            descriptor::coordinate(self.rows(), r, k) ==> {
                let a = #[trigger] general_wgmma_row(
                    &rc.l,
                    rc.place,
                    self.word(),
                    self.rows(),
                    r,
                    k,
                );
                a is Some && self.base() <= a->Some_0 && a->Some_0 + 16 <= self.base() + 128
                    * self.rows()
            })
    }
}

proof fn lemma_disjoint_loads(q: PfWgTile, a: int)
    requires
        q.valid(),
        q.base() <= a && a + 16 <= q.base() + 128 * q.rows(),
    ensures
        smem_free_of_pending_loads(q.x.pre.pending_loads, a, 16),
{
    let x = q.x;
    let rc = x.se.rc;
    let loads = x.pre.pending_loads;
    assert(rc.lay.a_bytes == 64 * 128 && rc.lay.b_bytes == 128 * rc.lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    assert forall|i: int| 0 <= i < loads.len() implies !spans_overlap(
        (#[trigger] loads[i]).smem_addr,
        loads[i].total_bytes,
        a,
        16,
    ) by {
        let (si, b) = lemma_pf_pending_owner(rc, x.g.ring, x.pre, i);
        assert(si != q.slot());
        lemma_pf_slot_spans_disjoint(rc, si, b, q.slot(), q.b);
    }
}

proof fn lemma_row_byte(q: PfWgTile, r: int, k: int, a: int)
    requires
        q.valid(),
        descriptor::coordinate(q.rows(), r, k),
        q.row(r, k)->Some_0 <= a < q.row(r, k)->Some_0 + 16,
    ensures
        ({
            let pre = q.x.pre;
            smem_byte_readable(
                vclock_join_range(pre.vclock, 0, 128, 128),
                tma_acq_join_range(pre.tma_acquired, 0, 128),
                pre,
                a,
                true,
            )
        }),
{
    let x = q.x;
    let rc = x.se.rc;
    let pre = x.pre;
    let si = q.slot();
    let rs = x.g.ring;
    let lap = rs.cons_k / (rc.lay.stages as nat);
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    let a0 = q.row(r, k)->Some_0;
    let j = 8 * (k / 8) + (a - a0) / 2;
    lemma_tile_half(q, r, k);
    lemma_tile_half(q, r, j);
    assert(q.row(r, j) == q.row(r, k));
    assert(a == q.addr(r, j) || a == q.addr(r, j) + 1);
    assert(pre.smem.dom().contains(a)) by {
        reveal(PfWgTile::half);
        assert(smem_halves(pre.smem).dom().contains(q.addr(r, j)));
    }
    assert(rc.lay.a_bytes == 64 * 128 && rc.lay.b_bytes == 128 * rc.lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    assert(tma_has_acquired(pre.tma_acquired[0], mb, lap));
    lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, 128, 0, mb);
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
    assert(sa <= a < sa + rc.lay.a_bytes || sb <= a < sb + rc.lay.b_bytes);
    reveal(pf_ring_slot_tracking);
    assert(!pre.smem_last_write.dom().contains(a) && !pre.smem_unpublished_generic.dom().contains(
        a,
    ));
    if pre.smem_tma_sync.dom().contains(a) {
        assert(pre.smem_tma_sync[a].0 == mb && pre.smem_tma_sync[a].1 <= lap);
    }
}

pub(super) proof fn lemma_readable(q: PfWgTile)
    requires
        q.valid(),
    ensures
        q.contents(),
        q.readable(),
{
    let x = q.x;
    let pre = x.pre;
    let rc = x.se.rc;
    lemma_descriptor(q);
    assert forall|r: int, k: int| descriptor::coordinate(q.rows(), r, k) implies {
        let ao = #[trigger] general_wgmma_row(&rc.l, rc.place, q.word(), q.rows(), r, k);
        let a = ao->Some_0;
        &&& ao is Some && q.base() <= a && a + 16 <= q.base() + 128 * q.rows()
        &&& q.addr(r, k) == a + 2 * (k % 8)
        &&& smem_free_of_pending_loads(pre.pending_loads, a, 16)
        &&& smem_halves(pre.smem).dom().contains(a + 2 * (k % 8))
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, a + 2 * (k % 8)) is Some
        &&& (forall|j: int|
            a <= j < a + 16 ==> #[trigger] smem_byte_readable(
                vclock_join_range(pre.vclock, 0, 128, 128),
                tma_acq_join_range(pre.tma_acquired, 0, 128),
                pre,
                j,
                true,
            ))
    } by {
        lemma_tile_half(q, r, k);
        let a = q.row(r, k)->Some_0;
        lemma_disjoint_loads(q, a);
        assert forall|j: int| a <= j < a + 16 implies #[trigger] smem_byte_readable(
            vclock_join_range(pre.vclock, 0, 128, 128),
            tma_acq_join_range(pre.tma_acquired, 0, 128),
            pre,
            j,
            true,
        ) by {
            lemma_row_byte(q, r, k, j);
        }
        reveal(PfWgTile::half);
    }
    assert forall|r: int, k: int| descriptor::coordinate(q.rows(), r, k) implies #[trigger] q.half(
        r,
        k,
    ) by {
        lemma_tile_half(q, r, k);
    }
}

} // verus!
