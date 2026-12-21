//! The staging region and epilogue barrier preserve all ring slots.
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_frame::*;
use super::prefetch_tiles::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_slot_byte(rc: PfRingCtx, i: nat, x: int) -> bool {
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, i);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, i);
    i < rc.lay.stages && (sa <= x < sa + rc.lay.a_bytes || sb <= x < sb + rc.lay.b_bytes)
}

pub(super) proof fn lemma_pf_slot_before_box(rc: PfRingCtx, i: nat, x: int, k: int)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        pf_slot_byte(rc, i, x),
        0 <= k < rc.lay.n_blks,
    ensures
        x < pf_epi_blk(&rc.l, rc.place, rc.lay, k as nat),
{
    reveal(PrefetchLayout::valid);
    let s = rc.lay.slot_stride as int;
    assert(i * s + s <= rc.lay.stages * s) by (nonlinear_arith)
        requires
            s >= 0,
            i < rc.lay.stages,
    ;
}

pub(super) open spec fn pf_slot_frame(rc: PfRingCtx, sp: PfStepPair) -> bool {
    forall|i: nat, x: int| #[trigger]
        pf_slot_byte(rc, i, x) ==> pf_kept(sp, x) && sp.post.smem_last_reads.get(x)
            == sp.pre.smem_last_reads.get(x)
}

proof fn lemma_pf_slot_data(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair, i: nat)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, sp.pre),
        pf_slot_frame(rc, sp),
        sp.post.pending_loads == sp.pre.pending_loads,
        sp.post.global_ideal == sp.pre.global_ideal,
        sp.post.barriers.dom() == sp.pre.barriers.dom(),
        sp.post.vclock == sp.pre.vclock,
        sp.post.tma_acquired == sp.pre.tma_acquired,
        i < rc.lay.stages,
    ensures
        ({
            let b = sp.post;
            let n = rc.lay.stages as nat;
            let sl = rs.slots[i as int];
            let k = sl.lap * n + i;
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, i);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, i);
            &&& (sl.active && sl.a_st == 2 ==> pf_tile_a_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k,
                b,
            ))
            &&& (sl.active && sl.b_st == 2 ==> pf_tile_b_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k,
                b,
            ))
            &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|x: int|
                sa <= x < sa + rc.lay.a_bytes ==> #[trigger] smem_byte_writable(
                    b.vclock[0],
                    b.tma_acquired[0],
                    b,
                    x,
                    true,
                ))
            &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|x: int|
                sb <= x < sb + rc.lay.b_bytes ==> #[trigger] smem_byte_writable(
                    b.vclock[0],
                    b.tma_acquired[0],
                    b,
                    x,
                    true,
                ))
        }),
{
    reveal(pf_ring_slots_tiles);
    let a = sp.pre;
    let b = sp.post;
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    let n = rc.lay.stages as nat;
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(n >= 2 && rc.lay.tile_k == 64 && rc.lay.a_bytes == 128 * rc.lay.tile_m && rc.lay.b_bytes
        == 128 * rc.lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    let sl = rs.slots[i as int];
    let k = sl.lap * n + i;
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, i);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, i);
    lemma_fundamental_div_mod_converse(k as int, n as int, sl.lap as int, i as int);
    assert forall|x: int|
        #![trigger b.smem.get(x)]
        #![trigger smem_byte_writable(b.vclock[0],b.tma_acquired[0],b,x,true)]
        sa <= x < sa + rc.lay.a_bytes || sb <= x < sb + rc.lay.b_bytes implies {
        &&& b.smem.get(x) == a.smem.get(x) && b.smem_ideal.get(x) == a.smem_ideal.get(x)
        &&& (smem_byte_writable(a.vclock[0], a.tma_acquired[0], a, x, true) ==> smem_byte_writable(
            b.vclock[0],
            b.tma_acquired[0],
            b,
            x,
            true,
        ))
    } by {
        assert(pf_slot_byte(rc, i, x));
        assert(pf_kept(sp, x) && b.smem_last_reads.get(x) == a.smem_last_reads.get(x));

    }
    lemma_pf_tiles_frame(tc, k, a, b);

}

proof fn lemma_pf_slots_unchanged(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, sp.pre),
        pf_slot_frame(rc, sp),
        sp.post.pending_loads == sp.pre.pending_loads,
        sp.post.global_ideal == sp.pre.global_ideal,
        sp.post.barriers.dom() == sp.pre.barriers.dom(),
        sp.post.vclock == sp.pre.vclock,
        sp.post.tma_acquired == sp.pre.tma_acquired,
    ensures
        pf_ring_slots_tiles(rc, rs, sp.post),
{
    reveal(pf_ring_slots_tiles);
    let a = sp.pre;
    let b = sp.post;
    let n = rc.lay.stages as nat;
    assert forall|i: nat| i < n implies {
        let sl = #[trigger] rs.slots[i as int];
        let k = sl.lap * n + i;
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, i);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, i);
        &&& (sl.active && sl.a_st == 2 ==> pf_tile_a_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            k,
            b,
        ))
        &&& (sl.active && sl.b_st == 2 ==> pf_tile_b_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            k,
            b,
        ))
        &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|x: int|
            sa <= x < sa + rc.lay.a_bytes ==> #[trigger] smem_byte_writable(
                b.vclock[0],
                b.tma_acquired[0],
                b,
                x,
                true,
            ))
        &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|x: int|
            sb <= x < sb + rc.lay.b_bytes ==> #[trigger] smem_byte_writable(
                b.vclock[0],
                b.tma_acquired[0],
                b,
                x,
                true,
            ))
    } by {
        lemma_pf_slot_data(rc, rs, sp, i);
    }
}

proof fn lemma_pf_tracking_unchanged(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair)
    requires
        pf_ring_slot_tracking(rc, rs, sp.pre),
        pf_slot_frame(rc, sp),
        sp.post.barrier_phase_vclock == sp.pre.barrier_phase_vclock,
    ensures
        pf_ring_slot_tracking(rc, rs, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    assert forall|i: nat, x: int|
        #![trigger b.smem_tma_sync.dom().contains(x), pf_slot_a(&rc.l,rc.place,rc.lay,i)]
        #![trigger b.smem_last_reads.dom().contains(x), pf_slot_a(&rc.l,rc.place,rc.lay,i)]
        #![trigger b.smem_last_write.dom().contains(x), pf_slot_a(&rc.l,rc.place,rc.lay,i)]
        #![trigger b.smem_unpublished_generic.dom().contains(x), pf_slot_a(&rc.l,rc.place,rc.lay,i)]
        i < rc.lay.stages && (pf_slot_a(&rc.l, rc.place, rc.lay, i) <= x < pf_slot_a(
            &rc.l,
            rc.place,
            rc.lay,
            i,
        ) + rc.lay.a_bytes || pf_slot_b(&rc.l, rc.place, rc.lay, i) <= x < pf_slot_b(
            &rc.l,
            rc.place,
            rc.lay,
            i,
        ) + rc.lay.b_bytes) implies {
        &&& b.smem_tma_sync.get(x) == a.smem_tma_sync.get(x)
        &&& b.smem_last_reads.get(x) == a.smem_last_reads.get(x)
        &&& b.smem_last_write.get(x) == a.smem_last_write.get(x)
        &&& b.smem_unpublished_generic.get(x) == a.smem_unpublished_generic.get(x)
    } by {
        assert(pf_slot_byte(rc, i, x));
    }
    reveal(pf_ring_slot_tracking);
}

pub(super) open spec fn pf_ring_change(rc: PfRingCtx, sp: PfStepPair) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    &&& cta_state_shapes(a, 128) && cta_state_shapes(b, 128)
    &&& b.barrier_init_owner == a.barrier_init_owner
    &&& ((b.barrier_released == a.barrier_released && b.barrier_release_clock
        == a.barrier_release_clock) || (forall|u: int, x: int|
        0 <= u < 128 && barrier_visible_to(a, u, x) ==> #[trigger] barrier_visible_to(b, u, x)))
    &&& b.barrier_phase_vclock == a.barrier_phase_vclock && b.barrier_phase_tma
        == a.barrier_phase_tma
    &&& b.pending_loads == a.pending_loads && b.global_ideal == a.global_ideal
    &&& b.barriers.dom() == a.barriers.dom()
    &&& (b.barriers == a.barriers || b.barriers == a.barriers.insert(
        eb,
        phase::Phase { observed: true, ..a.barriers[eb] },
    ))
    &&& (forall|u: int, j: int|
        0 <= u < 128 && 0 <= j < 128 ==> (#[trigger] b.vclock[u][j]) >= a.vclock[u][j])
    &&& (forall|u: int, mb: int, k: nat|
        0 <= u < 128 && tma_has_acquired(a.tma_acquired[u], mb, k) ==> tma_has_acquired(
            b.tma_acquired[u],
            mb,
            k,
        ))
    &&& pf_slot_frame(rc, sp)
}

pub(super) proof fn lemma_pf_ring_change(rc: PfRingCtx, rs: PfRingState, sp: PfStepPair)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        rc.lay.num_threads == 128,
        pf_ring_inv(rc, rs, sp.pre),
        pf_ring_change(rc, sp),
    ensures
        pf_ring_inv(rc, rs, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let mid = CtaState { vclock: b.vclock, tma_acquired: b.tma_acquired, ..a };
    lemma_pf_ring_frame(rc, rs, a, mid);
    let tmp = PfStepPair { pre: mid, post: b };
    lemma_pf_slots_unchanged(rc, rs, tmp);
    lemma_pf_tracking_unchanged(rc, rs, tmp);
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert forall|i: nat| i < rc.lay.stages implies pf_full_bar(&rc.l, rc.place, rc.lay, i) != eb
        && pf_empty_bar(&rc.l, rc.place, rc.lay, i) != eb by {}
    assert(pf_ring_bar_vis(rc, rs, b)) by {
        reveal(pf_ring_bar_vis);
        assert forall|u: int, i: nat| 0 <= u < 128 && i < rc.lay.stages implies barrier_visible_to(
            b,
            u,
            pf_full_bar(&rc.l, rc.place, rc.lay, i),
        ) && barrier_visible_to(b, u, pf_empty_bar(&rc.l, rc.place, rc.lay, i)) by {
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, i);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, i);
            assert(barrier_visible_to(a, u, mf) && barrier_visible_to(a, u, me));
            assert(barrier_visible_to(mid, u, mf) && barrier_visible_to(mid, u, me));
        }
        assert forall|u: int| 0 <= u < 128 implies barrier_visible_to(b, u, eb) by {
            assert(barrier_visible_to(a, u, eb) && barrier_visible_to(mid, u, eb));
        }
    }
    assert forall|i: nat| i < rc.lay.stages implies {
        let me = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, i);
        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, i);
        b.barriers[me] == a.barriers[me] && b.barriers[mf] == a.barriers[mf]
    } by {
        reveal(pf_ring_bar_vis);
        assert(barrier_visible_to(a, 0, pf_empty_bar(&rc.l, rc.place, rc.lay, i)));
    }
    assert(pf_ring_full_bars(rc, rs, b)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, b)) by {
        reveal(pf_ring_empty_bars);
    }
}

} // verus!
