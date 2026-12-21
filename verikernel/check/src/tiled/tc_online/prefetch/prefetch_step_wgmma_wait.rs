//! Retire the warpgroup and hand the consumed slot to the empty-barrier protocol.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring::*;
use super::prefetch_step_wgmma_clock::*;
use super::prefetch_step_wgmma_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_retire::*;
use super::prefetch_step_wgmma_tracking::*;
use super::prefetch_step_wgmma_wait_regs::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// The wait instruction witnesses that the loop branch controls the warpgroup.
proof fn lemma_wait_history(x: PfWg)
    requires
        x.input(),
        x.wait(),
        pf_loop_ctrl_valid(&x.plan, &x.se.rc.l, x.se.lines),
    ensures
        branch_controls_scope(x.se.lines, x.plan.loop_br_pc as int, CollectiveScope::Warpgroup),
{
    let plan = &x.plan;
    let lines = x.se.lines;
    let bpc = plan.loop_br_pc as int;
    let jpc = plan.loop_exit_pc as int;
    assert(guards::join(lines, bpc) == jpc && lines[bpc] is BranchIf) by {
        reveal(pf_loop_ctrl_valid);
        let lbl = lines[bpc]->BranchIf_target_label;
        let hlbl = lines[plan.loop_hdr_pc as int]->Label_id;
        assert(spec_find_label(lines, lbl) == Some(jpc as nat));
        assert(lines[jpc - 1] == (FlatPtxLine::Branch { target_label: hlbl }));
        assert(spec_find_label(lines, hlbl) == Some(plan.loop_hdr_pc as nat));
    }
    assert(line_in_scope(lines[x.pc() as int], CollectiveScope::Warpgroup)) by {
        reveal(pf_compute_valid);
    }
}

/// The loop history fixes the consumed tile for any possible post-state ghost.
/// All threads still owe the empty-barrier arrival, bounding the previous reads.
proof fn lemma_wait_requires_clock(x: PfWg, post: CtaState, other: PrefetchGhost)
    requires
        x.input(),
        x.wait(),
        x.frame(post),
        x.wait_frame(post),
        branch_controls_scope(x.se.lines, x.plan.loop_br_pc as int, CollectiveScope::Warpgroup),
        pf_cta_inv(x.se, &x.plan, other, post),
    ensures
        x.reads_retired(post),
{
    let plan = &x.plan;
    let rc = x.se.rc;
    let rs = other.ring;
    let k = x.g.ring.cons_k;
    let si = k % (rc.lay.stages as nat);
    assert(rs.cons_k == k + 1 && rs.rem_arrive == 128 && rs.prev_end_vc[0] <= post.vclock[0][0]
        && pf_ring_inv(rc, rs, post)) by {
        reveal(pf_ctrl_inv);
        assert(x.pre.wg_branch_history[0].len() == k + 1);
        assert(post.threads[0].pc == x.pc() + 1);
        assert(post.wg_branch_history[0].len() == other.th_iter[0] + 1);
        assert(rs.cons_k == k + 1);
        let arrivals = Seq::new(128, |u: int| !pf_th_needs_arrive(plan, other, post, u));
        assert forall|u: int| 0 <= u < 128 implies !(#[trigger] arrivals[u]) by {
            assert(post.threads[u].pc == x.pc() + 1);
        }
        lemma_count_unarrived_all_false(arrivals, 128);
        assert(pf_th_needs_arrive(plan, other, post, 0));
    }
    reveal(pf_ring_slot_tracking);
    assert forall|a: int| #[trigger]
        post.smem_last_reads.dom().contains(a) && x.slot_byte(a)
            && post.smem_last_reads[a].dom().contains(0nat) implies post.smem_last_reads[a][0nat]
        <= post.vclock[0][0] by {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        assert(sa <= a < sa + rc.lay.a_bytes || sb <= a < sb + rc.lay.b_bytes);
        assert(post.smem_last_reads[a][0nat] <= rs.prev_end_vc[0]);
    }
}

/// A clock failure requires an old read that was not replaced by any retired row.
proof fn lemma_retired_clock(x: PfWg, post: CtaState)
    requires
        x.input(),
        x.wait(),
        x.frame(post),
        !x.reads_retired(post),
    ensures
        x.g.ring.cur_reading,
        x.g.ring.cur_read_vc > post.vclock[0][0],
        !leader_reads_bounded(x.pre),
{
    let a = choose|a: int| #[trigger]
        post.smem_last_reads.dom().contains(a) && x.slot_byte(a)
            && post.smem_last_reads[a].dom().contains(0nat) && post.smem_last_reads[a][0nat]
            > post.vclock[0][0];
    let pre = x.pre;
    assert(!byte_in_rows16(x.rows(), a));
    assert(pre.smem_last_reads.dom().contains(a) && post.smem_last_reads[a]
        == pre.smem_last_reads[a]);
    assert(post.vclock[0][0] >= pre.vclock[0][0]);
    let rc = x.se.rc;
    let rs = x.g.ring;
    let si = rs.cons_k % (rc.lay.stages as nat);
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
    assert(sa <= a < sa + rc.lay.a_bytes || sb <= a < sb + rc.lay.b_bytes);
    reveal(pf_ring_slot_tracking);
    assert(rs.slots[si as int].lap == pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si));
    assert(pre.smem_last_reads[a][0nat] <= rs.cur_read_vc);
}

pub(super) proof fn lemma_wg_wait(x: PfWg) -> (g2: PrefetchGhost)
    requires
        x.input(),
        x.wait(),
        pf_loop_ctrl_valid(&x.plan, &x.se.rc.l, x.se.lines),
    ensures
        x.step(x.sync_post()),
        x.cta(x.sync_post()),
        pf_cta_inv(x.se, &x.plan, g2, x.sync_post()) || (x.g.ring.cur_reading
            && x.g.ring.cur_read_vc > x.sync_post().vclock[0][0] && !leader_reads_bounded(x.pre)
            && !(exists|other: PrefetchGhost| pf_cta_inv(x.se, &x.plan, other, x.sync_post()))),
        forall|p2: CtaState| #[trigger] x.step(p2) ==> p2 == x.sync_post(),
{
    lemma_wg_sync(x);
    lemma_wait_frame(x);
    let post = x.sync_post();
    let rs = PfRingState {
        cons_k: x.g.ring.cons_k + 1,
        cur_waited_full: false,
        cur_reading: false,
        cur_read_vc: 0,
        rem_arrive: 128,
        prev_end_vc: Seq::new(128, |u: int| post.vclock[u][u]),
        ..x.g.ring
    };
    let g2 = x.retired(rs);
    lemma_wait_regs(x, post, rs);
    if x.reads_retired(post) {
        lemma_wait_ring(x, post);
        lemma_wg_finish(x, post, g2);
    } else {
        lemma_wg_wf(x, post);
        lemma_retired_clock(x, post);
        lemma_wait_history(x);
        assert forall|other: PrefetchGhost|
            !(#[trigger] pf_cta_inv(x.se, &x.plan, other, post)) by {
            if pf_cta_inv(x.se, &x.plan, other, post) {
                lemma_wait_requires_clock(x, post, other);
            }
        }
    }
    g2
}

} // verus!
