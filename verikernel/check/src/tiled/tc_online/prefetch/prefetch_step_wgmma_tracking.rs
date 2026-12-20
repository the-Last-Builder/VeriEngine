//! Project the read log to entries that survive the warpgroup wait.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_retire::*;
use super::prefetch_tiles::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn slot_byte(self, a: int) -> bool {
        let rc = self.se.rc;
        let si = self.g.ring.cons_k % (rc.lay.stages as nat);
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        sa <= a < sa + rc.lay.a_bytes || sb <= a < sb + rc.lay.b_bytes
    }

    pub(super) open spec fn reads_retired(self, post: CtaState) -> bool {
        forall|a: int| #[trigger]
            post.smem_last_reads.dom().contains(a) && self.slot_byte(a)
                && post.smem_last_reads[a].dom().contains(0nat) ==> post.smem_last_reads[a][0nat]
                <= post.vclock[0][0]
    }

    /// Only the entry for reader zero is replaced by record_smem_reads_rows.
    spec fn retained(self) -> CtaState {
        let reads = self.pre.smem_last_reads;
        CtaState {
            smem_last_reads: Map::new(
                reads.dom(),
                |a: int|
                    if byte_in_rows16(self.rows(), a) {
                        reads[a].remove(0nat)
                    } else {
                        reads[a]
                    },
            ),
            ..self.pre
        }
    }
}

proof fn lemma_retained_reads(x: PfWg, post: CtaState)
    requires
        x.wait(),
        x.frame(post),
    ensures
        post.smem_last_reads == record_smem_reads_rows(
            x.retained().smem_last_reads,
            x.rows(),
            0,
            post.vclock[0][0],
        ),
        forall|a: int| #[trigger]
            x.retained().smem_last_reads.dom().contains(a)
                && x.retained().smem_last_reads[a].dom().contains(0nat)
                ==> post.smem_last_reads.dom().contains(a)
                && post.smem_last_reads[a].dom().contains(0nat) && post.smem_last_reads[a][0nat]
                == x.retained().smem_last_reads[a][0nat],
{
    let kept = x.retained().smem_last_reads;
    let reads = x.pre.smem_last_reads;
    let clk = post.vclock[0][0];
    let applied = record_smem_reads_rows(kept, x.rows(), 0, clk);
    assert(post.smem_last_reads =~= applied) by {
        assert forall|a: int| #[trigger] applied.dom().contains(a) implies post.smem_last_reads[a]
            == applied[a] by {
            if byte_in_rows16(x.rows(), a) && reads.dom().contains(a) {
                assert(kept[a].insert(0nat, clk) =~= reads[a].insert(0nat, clk));
            }
        }
    }
}

/// Deleting obsolete reader entries preserves every producer's write permission.
proof fn lemma_retained_tiles(x: PfWg, rs: PfRingState)
    requires
        x.input(),
        rs.slots == x.g.ring.slots,
    ensures
        pf_ring_slots_tiles(x.se.rc, rs, x.retained()),
{
    let st = x.retained();
    let pre = x.pre;
    let rc = x.se.rc;
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    assert forall|a: int|
        smem_byte_writable(
            pre.vclock[0],
            pre.tma_acquired[0],
            pre,
            a,
            true,
        ) implies #[trigger] smem_byte_writable(st.vclock[0], st.tma_acquired[0], st, a, true) by {
        assert forall|r: nat|
            st.smem_last_reads.dom().contains(a) && #[trigger] st.smem_last_reads[a].dom().contains(
                r,
            ) implies (r as int) < st.vclock[0].len() && st.vclock[0][r as int]
            >= st.smem_last_reads[a][r] by {
            assert(pre.smem_last_reads[a].dom().contains(r));
        }
    }
    assert forall|k: nat| #[trigger]
        pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, st)
            == pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, pre) by {
        lemma_pf_tiles_eq_smem(tc, k, pre, st);
    }
    assert forall|k: nat| #[trigger]
        pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, st)
            == pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, k, pre) by {
        lemma_pf_tiles_eq_smem(tc, k, pre, st);
    }
    reveal(pf_ring_slots_tiles);
}

/// Use the physical post clock to bound only surviving current-slot reads.
/// Neither the earlier ghost clock nor reads of other slots need a global bound.
pub(super) proof fn lemma_wait_ring(x: PfWg, post: CtaState) -> (rs2: PfRingState)
    requires
        x.input(),
        x.wait(),
        x.frame(post),
        x.wait_frame(post),
        x.reads_retired(post),
    ensures
        pf_ring_inv(x.se.rc, rs2, post),
        rs2 == (PfRingState {
            cons_k: x.g.ring.cons_k + 1,
            cur_waited_full: false,
            cur_reading: false,
            cur_read_vc: 0,
            rem_arrive: 128,
            prev_end_vc: Seq::new(128, |u: int| post.vclock[u][u]),
            ..x.g.ring
        }),
{
    let rs = PfRingState { cur_read_vc: post.vclock[0][0], ..x.g.ring };
    let rc = x.se.rc;
    let st = x.retained();
    lemma_retained_reads(x, post);
    lemma_retained_tiles(x, rs);
    assert(pf_ring_bar_vis(rc, rs, st)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, mb: int| #[trigger]
            barrier_visible_to(st, t, mb) == barrier_visible_to(x.pre, t, mb) by {}
    }
    assert(pf_ring_full_bars(rc, rs, st)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, st)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slot_tracking(rc, rs, st)) by {
        reveal(pf_ring_slot_tracking);
        assert forall|a: int| #[trigger]
            st.smem_last_reads.dom().contains(a) && x.slot_byte(a)
                && st.smem_last_reads[a].dom().contains(0nat) implies st.smem_last_reads[a][0nat]
            <= rs.cur_read_vc by {
            assert(post.smem_last_reads.dom().contains(a));
        }
    }
    lemma_pf_ring_advance_cons(rc, rs, PfStepPair { pre: st, post }, x.rows(), true)
}

} // verus!
