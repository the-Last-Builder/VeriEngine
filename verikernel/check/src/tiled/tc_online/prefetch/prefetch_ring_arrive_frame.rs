//! Ring and barrier visibility under monotone vector clocks and TMA acquisitions.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_tiles::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `pf_ring_slots_tiles` preservation when SMEM/loads are unchanged and vclocks/tma only grow.
pub proof fn lemma_pf_slots_tiles_vclock_mono(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
)
    requires
        pf_ring_slots_tiles(rc, rs, pre),
        rs2.slots == rs.slots,
        pre.vclock.len() == rc.lay.num_threads as nat && pre.vclock.len() > 0,
        pre.tma_acquired.len() == rc.lay.num_threads as nat,
        post.vclock.len() == pre.vclock.len() && post.tma_acquired.len() == pre.tma_acquired.len(),
        post.vclock[0].len() == pre.vclock[0].len(),
        forall|u: int| 0 <= u < pre.vclock[0].len() ==> post.vclock[0][u] >= pre.vclock[0][u],
        forall|mb: int, g: nat|
            tma_has_acquired(pre.tma_acquired[0], mb, g) ==> tma_has_acquired(
                post.tma_acquired[0],
                mb,
                g,
            ),
        post.barriers.dom() == pre.barriers.dom(),
        post.global_ideal == pre.global_ideal,
        post.pending_loads == pre.pending_loads,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads,
        post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
    ensures
        pf_ring_slots_tiles(rc, rs2, post),
{
    reveal(pf_ring_slots_tiles);
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    assert forall|si: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, si)]
        #![trigger rs2.slots[si as int]]
        si < rc.lay.stages as nat implies {
        let sl = rs2.slots[si as int];
        let k_tile = sl.lap * (rc.lay.stages as nat) + si;
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        &&& (sl.active && sl.a_st == 2 ==> pf_tile_a_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            k_tile,
            post,
        ))
        &&& (sl.active && sl.b_st == 2 ==> pf_tile_b_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            k_tile,
            post,
        ))
        &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|a: int|
            sa <= a < sa + (rc.lay.a_bytes as int) ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
        &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|a: int|
            sb <= a < sb + (rc.lay.b_bytes as int) ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
    } by {
        let sl = rs.slots[si as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        lemma_pf_tiles_eq_smem(tc, sl.lap * (rc.lay.stages as nat) + si, pre, post);
        if sl.waited_empty && (!sl.active || sl.a_st == 0) {
            assert forall|a: int|
                sa <= a < sa + (rc.lay.a_bytes as int) implies #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
                if post.smem_last_write.dom().contains(a) {
                    let (w, _) = post.smem_last_write[a];
                    assert(post.vclock[0][w as int] >= pre.vclock[0][w as int]);
                }
                if post.smem_tma_sync.dom().contains(a) {
                    let (m, ep) = post.smem_tma_sync[a];
                    assert(tma_has_acquired(post.tma_acquired[0], m, ep));
                }
                assert forall|r: nat|
                    post.smem_last_reads.dom().contains(a)
                        && #[trigger] post.smem_last_reads[a].dom().contains(r) && (r as int)
                        < post.vclock[0].len() implies post.vclock[0][r as int]
                    >= pre.vclock[0][r as int] by {}
            }
        }
        if sl.waited_empty && (!sl.active || sl.b_st == 0) {
            assert forall|a: int|
                sb <= a < sb + (rc.lay.b_bytes as int) implies #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
                if post.smem_last_write.dom().contains(a) {
                    let (w, _) = post.smem_last_write[a];
                    assert(post.vclock[0][w as int] >= pre.vclock[0][w as int]);
                }
                if post.smem_tma_sync.dom().contains(a) {
                    let (m, ep) = post.smem_tma_sync[a];
                    assert(tma_has_acquired(post.tma_acquired[0], m, ep));
                }
                assert forall|r: nat|
                    post.smem_last_reads.dom().contains(a)
                        && #[trigger] post.smem_last_reads[a].dom().contains(r) && (r as int)
                        < post.vclock[0].len() implies post.vclock[0][r as int]
                    >= pre.vclock[0][r as int] by {}
            }
        }
    }
}

/// Frame lemma: pure thread/register/event/wgmma-reg steps preserve `pf_ring_inv`.
pub proof fn lemma_pf_ring_frame(rc: PfRingCtx, rs: PfRingState, pre: CtaState, post: CtaState)
    requires
        pf_ring_inv(rc, rs, pre),
        pre.vclock.len() == rc.lay.num_threads as nat && pre.vclock.len() > 0,
        pre.tma_acquired.len() == rc.lay.num_threads as nat,
        post.barriers == pre.barriers,
        post.global_ideal == pre.global_ideal,
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        post.barriers.dom() == pre.barriers.dom(),
        post.global_ideal == pre.global_ideal,
        post.pending_loads == pre.pending_loads,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads,
        post.smem_last_write == pre.smem_last_write,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.vclock.len() == pre.vclock.len() && post.tma_acquired.len() == pre.tma_acquired.len(),
        forall|t: int|
            0 <= t < pre.vclock.len() ==> (#[trigger] post.vclock[t]).len() == pre.vclock[t].len()
                && (forall|u: int|
                0 <= u < pre.vclock[t].len() ==> post.vclock[t][u] >= pre.vclock[t][u]),
        forall|t: int, mb: int, g: nat|
            0 <= t < pre.tma_acquired.len() && tma_has_acquired(pre.tma_acquired[t], mb, g)
                ==> tma_has_acquired(post.tma_acquired[t], mb, g),
    ensures
        pf_ring_inv(rc, rs, post),
{
    let n = rc.lay.num_threads as nat;
    assert(pf_ring_bar_vis(rc, rs, post)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, si: nat|
            0 <= t < n && si < rc.lay.stages as nat implies barrier_visible_to(
            post,
            t,
            pf_full_bar(&rc.l, rc.place, rc.lay, si),
        ) && barrier_visible_to(post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)) by {
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            assert(barrier_visible_to(pre, t, mf) && barrier_visible_to(pre, t, me));
            let of = pre.barrier_init_owner[mf] as int;
            let oe = pre.barrier_init_owner[me] as int;
            assert(post.vclock[t][of] >= pre.vclock[t][of] && post.vclock[t][oe]
                >= pre.vclock[t][oe]);
        }
        if rc.lay.is_tma_epi() {
            let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
            assert forall|t: int| 0 <= t < n implies #[trigger] barrier_visible_to(post, t, eb) by {
                assert(barrier_visible_to(pre, t, eb));
                let oe = pre.barrier_init_owner[eb] as int;
                assert(post.vclock[t][oe] >= pre.vclock[t][oe]);
            }
        }
    }
    assert(pf_ring_full_bars(rc, rs, post)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, post)) by {
        reveal(pf_ring_empty_bars);
    }
    lemma_pf_slots_tiles_vclock_mono(rc, rs, rs, pre, post);
    assert(pf_ring_slot_tracking(rc, rs, post)) by {
        reveal(pf_ring_slot_tracking);
    }
}

/// Isolated `pf_ring_bar_vis` preservation when vclocks only grow and non-epi barriers keep their domain.
pub proof fn lemma_pf_bar_vis_tick(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    mb: int,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_bar_vis(rc, rs, pre),
        rs2.slots.len() == rs.slots.len() && rs2.prev_end_vc == rs.prev_end_vc && rs2.epi_arrived
            == rs.epi_arrived,
        rc.lay.is_tma_epi() ==> mb != pf_epi_bar(&rc.l, rc.place, rc.lay),
        post.barriers.dom() == pre.barriers.dom(),
        forall|k: int|
            k != mb && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k],
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
                == rc.lay.num_threads as nat,
        forall|k: (int, nat)| #[trigger]
            pre.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock.dom().contains(
                k,
            ),
        post.vclock.len() == pre.vclock.len(),
        forall|u: int|
            0 <= u < pre.vclock.len() ==> (#[trigger] post.vclock[u]).len() == pre.vclock[u].len(),
        forall|u: int, j: int|
            0 <= u < pre.vclock.len() && 0 <= j < pre.vclock.len() ==> (
            #[trigger] post.vclock[u][j]) >= pre.vclock[u][j],
    ensures
        pf_ring_bar_vis(rc, rs2, post),
{
    reveal(pf_ring_bar_vis);
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    assert forall|u: int, sj: nat| 0 <= u < n && sj < stgs implies barrier_visible_to(
        post,
        u,
        pf_full_bar(&rc.l, rc.place, rc.lay, sj),
    ) && barrier_visible_to(post, u, pf_empty_bar(&rc.l, rc.place, rc.lay, sj)) by {
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, sj);
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
        assert(barrier_visible_to(pre, u, mf) && barrier_visible_to(pre, u, me));
        let of = pre.barrier_init_owner[mf] as int;
        let oe = pre.barrier_init_owner[me] as int;
        assert(post.vclock[u][of] >= pre.vclock[u][of] && post.vclock[u][oe] >= pre.vclock[u][oe]);
    }
    if rc.lay.is_tma_epi() {
        let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
        assert forall|u: int| 0 <= u < n implies #[trigger] barrier_visible_to(post, u, eb) by {
            assert(barrier_visible_to(pre, u, eb));
            let oe = pre.barrier_init_owner[eb] as int;
            assert(post.vclock[u][oe] >= pre.vclock[u][oe]);
        }
    }
}

} // verus!
