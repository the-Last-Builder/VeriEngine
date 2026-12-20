//! Control, epilogue and event preservation across a collective advance.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    /// A wait publishes all four slices at once. Earlier steps leave the cursors unchanged.
    pub(super) open spec fn advance(self, post: CtaState, g2: PrefetchGhost) -> bool {
        let g = self.g;
        &&& self.frame(post)
        &&& self.step(post)
        &&& (forall|t: int|
            0 <= t < 128 ==> {
                &&& (#[trigger] post.threads[t]).pc == self.pc() + 1
                &&& post.threads[t].mem == self.pre.threads[t].mem
            })
        &&& if self.wait() {
            &&& g2 == (PrefetchGhost {
                ring: g2.ring,
                acc_words: g2.acc_words,
                acc_ideals: g2.acc_ideals,
                acc_steps: g2.acc_steps,
                ..g
            })
            &&& g2.ring == (PfRingState {
                cons_k: g.ring.cons_k + 1,
                cur_waited_full: false,
                cur_reading: false,
                cur_read_vc: 0,
                rem_arrive: 128,
                prev_end_vc: Seq::new(128, |u: int| post.vclock[u][u]),
                ..g.ring
            })
            &&& pf_ring_inv(self.se.rc, g2.ring, post)
        } else {
            g2 == g
        }
    }
}

proof fn lemma_ctrl(x: PfWg, post: CtaState, g2: PrefetchGhost)
    requires
        x.input(),
        x.advance(post, g2),
        cta_threads_well_formed(post),
        pf_ring_inv(x.se.rc, g2.ring, post),
    ensures
        pf_ctrl_inv(x.se, &x.plan, g2, post),
{
    let se = x.se;
    let rc = se.rc;
    let plan = &x.plan;
    let g = x.g;
    let pre = x.pre;
    let stages = rc.lay.stages as nat;
    let pc = x.pc();
    let ck = g.ring.cons_k;
    let hi = pf_comp_bounds(plan).1;
    reveal(pf_ctrl_inv);
    assert(g2.th_iter == g.th_iter && g2.ring.slots == g.ring.slots);
    assert(pf_prod_k_next(plan, g2, post) == pf_prod_k_next(plan, g, pre));
    assert(pf_slots_match_pc0(plan, g2, post));
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]).pc == pc + 1
        && g2.th_iter[u] == ck && (pf_th_needs_arrive(plan, g2, post, u) == x.wait())
        && tma_has_acquired(
        post.tma_acquired[u],
        pf_full_bar(&rc.l, rc.place, rc.lay, ck % stages),
        ck / stages,
    ) by {
        assert(pre.threads[u].pc == pc);
    }
    let arrivals = Seq::new(128, |u: int| !pf_th_needs_arrive(plan, g2, post, u));
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] arrivals[u]) == !x.wait() by {
        assert(post.threads[u].pc == pc + 1);
    }
    if x.wait() {
        lemma_count_unarrived_all_false(arrivals, 128);
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] g2.th_iter[u]) != g2.ring.cons_k by {
            assert(pre.threads[u].pc == pc);
        }
    } else {
        lemma_count_unarrived_all_true(arrivals, 128);
        assert(g2.th_iter[0] == g2.ring.cons_k);
        assert(pf_same_comp_segment(plan, pc + 1, pc + 1));
        if ck > 0 {
            let k = (ck - 1) as nat;
            let key = (pf_empty_bar(&rc.l, rc.place, rc.lay, k % stages), k / stages);
            assert forall|u: int| 0 <= u < 128 implies post.barrier_phase_vclock.dom().contains(key)
                && post.barrier_phase_vclock[key][u] >= (#[trigger] g2.ring.prev_end_vc[u]) by {
                assert(!pf_th_needs_arrive(plan, g, pre, u));
                assert(tma_has_acquired(
                    pre.tma_acquired[u],
                    pf_full_bar(&rc.l, rc.place, rc.lay, ck % stages),
                    ck / stages,
                ));
            }
        }
    }
    assert(g2.ring.rem_arrive == if g2.ring.cons_k > 0 {
        count_unarrived(arrivals, 128)
    } else {
        0nat
    });
    assert(g2.ring.cur_waited_full <==> exists|u: int|
        0 <= u < 128 && (#[trigger] g2.th_iter[u]) == g2.ring.cons_k && ((post.threads[u].pc
            == plan.wait_full_pc + 1 && g2.th_wf_passed[u]) || plan.wait_full_pc + 1
            < post.threads[u].pc));
    if g2.ring.cons_k > 0 {
        let prev = (g2.ring.cons_k - 1) as nat;
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, prev % stages);
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, prev % stages);
        let lap = prev / stages;
        assert forall|u: int| 0 <= u < 128 implies if pf_th_needs_arrive(plan, g2, post, u) {
            tma_has_acquired(#[trigger] post.tma_acquired[u], mf, lap) && post.vclock[u][u]
                >= g2.ring.prev_end_vc[u]
        } else {
            post.barrier_phase_vclock.dom().contains((me, lap)) && post.barrier_phase_vclock[(
                me,
                lap,
            )][u] >= g2.ring.prev_end_vc[u]
        } by {
            assert(post.threads[u].pc == pc + 1);
        }
    }
    assert forall|t: int, si: nat| 0 <= t < 128 && si < stages implies {
        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let c = #[trigger] post.consumer_cursor[t];
        (if c.dom().contains(mf) {
            c[mf]
        } else {
            0nat
        }) == pf_cons_laps_done(ck, stages, si) + if si == ck % stages {
            1nat
        } else {
            0nat
        }
    } by {
        assert(pre.threads[t].pc == pc && g.th_iter[t] == ck);
    }
    assert forall|t: int, a: int| 0 <= t < 128 implies (#[trigger] post.threads[t].mem.get(a))
        == pre.threads[t].mem.get(a) by {}
}

proof fn lemma_epi(x: PfWg, post: CtaState, g2: PrefetchGhost)
    requires
        x.input(),
        x.advance(post, g2),
    ensures
        pf_epi_inv(x.se, &x.plan, g2, post),
{
    let se = x.se;
    let plan = &x.plan;
    let g = x.g;
    let pre = x.pre;
    let gp = PfGhostPair { g, g2 };
    let sp = PfStepPair { pre, post };
    lemma_pf_tma_stores_before_exit(se, plan, gp, sp);
    assert(pf_epi_scalar_inv(se, plan, g2, post)) by {
        reveal(pf_epi_scalar_inv);
    }
    assert(pf_epi_tma_smem_inv(se, plan, g2, post)) by {
        reveal(pf_epi_tma_smem_inv);
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_arrive_pc,
            epi_fence_pc,
            epi_wait_pc,
            epi_br_pc,
            epi_cvt_sites,
            epi_st_sites,
            ..
        } = plan.flavor {
            let exit = plan.loop_exit_pc;
            let nb = se.rc.lay.n_blks as int;
            assert(exit < epi_fence_pc < epi_arrive_pc < epi_wait_pc < epi_br_pc
                && epi_st_sites@.len() == 4 * nb && (forall|sc: int|
                0 <= sc < 4 * nb ==> (#[trigger] epi_st_sites@[sc]).pc > exit) && (forall|
                sc: int,
                ri: int,
            |
                0 <= sc < 4 * nb && 0 <= ri < 4 ==> (#[trigger] epi_cvt_sites@[4 * sc + ri]).pc
                    > exit)) by {
                reveal(pf_epi_valid);
                assert forall|sc: int, ri: int| 0 <= sc < 4 * nb && 0 <= ri < 4 implies (
                #[trigger] epi_cvt_sites@[4 * sc + ri]).pc > exit by {
                    assert(epi_st_sites@[sc].pc > exit);
                }
            }
            assert(Seq::new(128, |u: int| post.threads[u].pc > epi_arrive_pc) =~= Seq::new(
                128,
                |u: int| pre.threads[u].pc > epi_arrive_pc,
            ));
            assert forall|w: int| 0 <= w < 4 implies (#[trigger] g2.epi_st_done[w]) == 0 by {
                if g.epi_st_done[w] > 0 {
                    assert(pre.threads[32 * w + 0].pc > epi_st_sites@[0].pc);
                }
            }
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t]).pc < exit
                && pre.threads[t].pc < exit by {}
        }
    }
}

pub(super) proof fn lemma_wg_finish(x: PfWg, post: CtaState, g2: PrefetchGhost)
    requires
        x.input(),
        x.advance(post, g2),
        pf_acc_inv(x.se, &x.plan, g2, post),
        pf_sym_inv(x.se, &x.plan, g2, post),
    ensures
        x.cta(post),
        pf_cta_inv(x.se, &x.plan, g2, post),
{
    lemma_wg_wf(x, post);
    if !x.wait() {
        lemma_pf_ring_frame(x.se.rc, x.g.ring, x.pre, post);
    }
    lemma_ctrl(x, post, g2);
    lemma_epi(x, post, g2);
    assert(pf_events_inv(x.se, &x.plan, g2, post)) by {
        reveal(pf_events_inv);
    }
}

/// All operations before retirement leave the architectural accumulators untouched.
pub(super) proof fn lemma_wg_before_wait(x: PfWg, post: CtaState)
    requires
        x.input(),
        x.step(post),
        x.frame(post),
        !x.wait(),
        pf_acc_wgmma_inv(x.se, &x.plan, x.g, post),
    ensures
        x.cta(post),
        pf_cta_inv(x.se, &x.plan, x.g, post),
{
    let g = x.g;
    let se = x.se;
    let plan = &x.plan;
    assert(pf_acc_mma_inv(se, plan, g, post)) by {
        reveal(pf_acc_mma_inv);
    }
    assert(pf_acc_regs_inv(se, plan, g, post)) by {
        reveal(pf_acc_regs_inv);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t]).f
            == x.pre.threads[t].f && x.pre.threads[t].pc >= plan.loop_hdr_pc by {}
    }
    lemma_pf_sym_frame_subsumes(
        se,
        plan,
        PfGhostPair { g, g2: g },
        PfStepPair { pre: x.pre, post },
    );
    lemma_wg_finish(x, post, g);
}

} // verus!
