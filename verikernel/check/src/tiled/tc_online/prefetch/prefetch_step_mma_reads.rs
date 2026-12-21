//! Extend the leader's shared-memory read clock without consuming the tile.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_mma_addr::*;
use super::prefetch_step_mma_clock::*;
use super::prefetch_step_mma_frame::*;
use super::prefetch_step_mma_load::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_tiles::*;
use crate::tiled::pipeline::cta_mma_inv::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

spec fn in_slot(rc: PfRingCtx, s: nat, a: int) -> bool {
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, s);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, s);
    sa <= a < sa + rc.lay.a_bytes || sb <= a < sb + rc.lay.b_bytes
}

proof fn lemma_read_bytes(x: PfMmaCtx, plan: &PrefetchPlan, ld: PfLdSite, post: CtaState)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        pf_load_frame(x, post, ld),
    ensures
        ({
            let rc = x.se.rc;
            let reads = post.smem_last_reads;
            let old = x.pre.smem_last_reads;
            &&& (forall|si: nat, a: int|
                si < rc.lay.stages && si != x.slot() && #[trigger] in_slot(rc, si, a) ==> reads.get(
                    a,
                ) == old.get(a))
            &&& (forall|a: int, r: nat|
                reads.dom().contains(a) && #[trigger] reads[a].dom().contains(r) ==> (r == 0
                    && reads[a][r] == post.vclock[0][0]) || (old.dom().contains(a)
                    && old[a].dom().contains(r) && reads[a][r] == old[a][r]))
        }),
{
    let rc = x.se.rc;
    let rows = pf_matrix_rows(x, ld);
    let reads = post.smem_last_reads;
    let old = x.pre.smem_last_reads;
    assert forall|si: nat, a: int|
        si < rc.lay.stages && si != x.slot() && #[trigger] in_slot(rc, si, a) implies reads.get(a)
        == old.get(a) by {
        if byte_in_rows16(int_seq_set(rows), a) {
            let r = choose|r: int| #[trigger] int_seq_set(rows).contains(r) && r <= a < r + 16;
            lemma_int_seq_set_elem(rows, r);
            let t = choose|t: int| 0 <= t < rows.len() && rows[t] == r;
            let base = pf_matrix_base(x, ld.is_b);
            assert(base <= rows[t] && rows[t] + 16 <= base + 4096);
            lemma_pf_slot_spans_disjoint(rc, si, false, x.slot(), ld.is_b);
            lemma_pf_slot_spans_disjoint(rc, si, true, x.slot(), ld.is_b);
            assert(false);
        }
    }
}

proof fn lemma_slot_tracking(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    ld: PfLdSite,
    rs: PfRingState,
)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        pf_load_frame(x, post, ld),
        rs == (PfRingState { cur_reading: true, cur_read_vc: rs.cur_read_vc, ..x.g.ring }),
        rs.cur_read_vc >= post.vclock[0][0],
        x.g.ring.cur_reading ==> x.g.ring.cur_read_vc <= rs.cur_read_vc || leader_reads_ok(x.pre),
    ensures
        pf_ring_slot_tracking(x.se.rc, rs, post),
{
    let rc = x.se.rc;
    let old = x.pre.smem_last_reads;
    let reads = post.smem_last_reads;
    let stages = rc.lay.stages as nat;
    lemma_read_bytes(x, plan, ld, post);
    reveal(pf_ring_slot_tracking);
    assert(post.vclock[0][0] >= x.pre.vclock[0][0]);
    assert forall|si: nat, a: int|
        #![trigger reads.dom().contains(a),pf_slot_a(&rc.l,rc.place,rc.lay,si)]
        si < stages && in_slot(rc, si, a) implies {
        let sl = rs.slots[si as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let done = pf_cons_laps_done(rs.cons_k, stages, si);
        let loaded = sl.active && (if sa <= a < sa + rc.lay.a_bytes {
            sl.a_st == 2
        } else {
            sl.b_st == 2
        });
        &&& (sl.lap == 0 && !loaded ==> !reads.dom().contains(a))
        &&& (loaded && sl.lap == done && si != x.slot() ==> !reads.dom().contains(a))
        &&& (reads.dom().contains(a) ==> forall|r: nat| #[trigger]
            reads[a].dom().contains(r) ==> r < 32 && if si == x.slot() && sl.lap == done && loaded {
                r == 0 && reads[a][r] <= rs.cur_read_vc
            } else {
                done > 0 && reads[a][r] <= post.barrier_phase_vclock[(
                    pf_empty_bar(&rc.l, rc.place, rc.lay, si),
                    (done - 1) as nat,
                )][r as int]
            })
    } by {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        assert(!x.pre.smem_last_write.dom().contains(a));
        if si != x.slot() {
            assert(reads.get(a) == old.get(a));
        } else {
            assert(rs.slots[si as int].lap == pf_cons_laps_done(rs.cons_k, stages, si));
            assert(!x.g.ring.cur_reading ==> !old.dom().contains(a));
            assert forall|r: nat|
                reads.dom().contains(a) && #[trigger] reads[a].dom().contains(r) implies r == 0
                && reads[a][r] <= rs.cur_read_vc by {
                if old.dom().contains(a) && old[a].dom().contains(r) {
                    assert(r == 0 && old[a][r] <= x.g.ring.cur_read_vc);
                    assert(old[a].dom().contains(0nat));
                }
            }
        }
    }
}

proof fn lemma_slot_tiles(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    ld: PfLdSite,
    rs: PfRingState,
)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        pf_load_frame(x, post, ld),
        rs.slots == x.g.ring.slots,
    ensures
        pf_ring_slots_tiles(x.se.rc, rs, post),
{
    let rc = x.se.rc;
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    let mid = CtaState { smem_last_reads: x.pre.smem_last_reads, ..post };
    lemma_pf_ring_frame(rc, x.g.ring, x.pre, mid);
    lemma_read_bytes(x, plan, ld, post);
    reveal(pf_ring_slots_tiles);
    assert forall|k: nat|
        #![trigger pf_tile_a_loaded(&rc.s,&rc.l,&rc.inp,rc.place,rc.ctx0,rc.lay,k,post)]
        #![trigger pf_tile_b_loaded(&rc.s,&rc.l,&rc.inp,rc.place,rc.ctx0,rc.lay,k,post)]
        pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, post)
            == pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, mid)
            && pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, post)
            == pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, mid) by {
        lemma_pf_tiles_eq_smem(tc, k, mid, post);
    }
    assert forall|si: nat| si < rc.lay.stages implies {
        let sl = #[trigger] rs.slots[si as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|a: int|
            sa <= a < sa + rc.lay.a_bytes ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
        &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|a: int|
            sb <= a < sb + rc.lay.b_bytes ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
    } by {
        if si != x.slot() {
            assert forall|a: int|
                in_slot(rc, si, a) && smem_byte_writable(
                    mid.vclock[0],
                    mid.tma_acquired[0],
                    mid,
                    a,
                    true,
                ) implies #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(post.smem_last_reads.get(a) == mid.smem_last_reads.get(a));
            }
        }
    }
}

pub(super) proof fn lemma_load_ring(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    ld: PfLdSite,
) -> (rs: PfRingState)
    requires
        x.ready(plan),
        pf_matrix_ready(x, ld),
        pf_load_frame(x, post, ld),
        x.pc() < pf_comp_bounds(plan).1,
    ensures
        pf_warp_ring(x, plan, post, rs),
        rs.cur_reading,
        (!x.g.ring.cur_reading || x.g.ring.cur_read_vc <= x.pre.vclock[0][0] || leader_reads_ok(
            x.pre,
        )) ==> rs.cur_read_vc == post.vclock[0][0],
{
    let rc = x.se.rc;
    let mid = CtaState { smem_last_reads: x.pre.smem_last_reads, ..post };
    lemma_pf_ring_frame(rc, x.g.ring, x.pre, mid);
    // A reachable state always records the new leader clock. Keep a larger
    // upper bound if the input describes older reads beyond that clock.
    let clock = if x.g.ring.cur_reading && x.g.ring.cur_read_vc > post.vclock[0][0]
        && !leader_reads_ok(x.pre) {
        x.g.ring.cur_read_vc
    } else {
        post.vclock[0][0]
    };
    let rs = PfRingState { cur_reading: true, cur_read_vc: clock, ..x.g.ring };
    lemma_slot_tracking(x, plan, post, ld, rs);
    lemma_slot_tiles(x, plan, post, ld, rs);
    assert(pf_ring_full_bars(rc, rs, post)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, post)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_bar_vis(rc, rs, post)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, si: nat| 0 <= t < 32 && si < rc.lay.stages implies barrier_visible_to(
            post,
            t,
            pf_full_bar(&rc.l, rc.place, rc.lay, si),
        ) && barrier_visible_to(post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)) by {
            assert(barrier_visible_to(mid, t, pf_full_bar(&rc.l, rc.place, rc.lay, si)));
            assert(barrier_visible_to(mid, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)));
        }
    }
    rs
}

} // verus!
