//! Pending load and store bounds and CTA invariant preservation during TMA service.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_service::*;
use super::prefetch_step_frame::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Prove `st.pending_loads.len() == 0` once `g.phase == 1 && g.ring.cons_k == pf_num_iters(lay)`.
pub proof fn lemma_pf_no_pending_loads_at_exit(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_pro_valid(plan, &se.rc.l, se.lines),
        pf_ctrl_inv(se, plan, g, st),
        g.phase == 1 && g.ring.cons_k == pf_num_iters(se.rc.lay),
    ensures
        st.pending_loads.len() == 0,
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(Storage::decode);
    hide(Cut::point);
    let rc = se.rc;
    let stgs = rc.lay.stages as nat;
    let num_iters = pf_num_iters(rc.lay);
    assert(stgs >= 2 && rc.lay.num_threads > 0 && num_iters >= (stgs - 1) as nat) by {
        reveal(PrefetchLayout::valid);
        lemma_div_is_ordered(((stgs - 1) as int) * 64, rc.lay.k_val as int, 64);
    }
    assert(plan.pro_slots@.len() == (stgs - 1) as nat) by {
        reveal(pf_pro_valid);
    }
    if st.pending_loads.len() > 0 {
        reveal(pf_ctrl_inv);
        let (si, is_b) = lemma_pf_pending_owner(rc, g.ring, st, 0);
        assert(g.ring.slots.len() == stgs) by {
            reveal(pf_ring_full_bars);
        }
        let sl = g.ring.slots[si as int];
        assert(sl.active && (if !is_b {
            sl.a_st == 1
        } else {
            sl.b_st == 1
        }));
        assert(!pf_slot_done(sl));
        let done_c = pf_cons_laps_done(num_iters, stgs, si);
        assert(sl.lap == done_c) by {
            reveal(pf_ring_full_bars);
        }
        let k_next = pf_prod_k_next(plan, g, st);
        assert(k_next <= num_iters) by {
            if st.threads[0].pc < plan.loop_hdr_pc {
                lemma_pf_pro_done_le(plan.pro_slots@, st.threads[0].pc);
            }
        }
        let pc0 = st.threads[0].pc;
        let pr = plan.prod;
        let p_done = pf_cons_laps_done(k_next, stgs, si);
        lemma_fundamental_div_mod(num_iters as int, stgs as int);
        if pc0 < plan.loop_hdr_pc && si < (stgs - 1) as nat && si == k_next {
            assert(sl.lap == 0);
            assert(done_c >= 1) by {
                if num_iters / stgs == 0 {
                    assert(num_iters % stgs == num_iters);
                    assert(num_iters >= (stgs - 1) as nat);
                    assert(si < num_iters % stgs);
                }
            }
        } else if plan.loop_hdr_pc <= pc0 < plan.loop_exit_pc && k_next < num_iters && si == k_next
            % stgs && pr.wait_empty_lbl_pc <= pc0 <= pr.expect_pc {
            let plap = k_next / stgs;
            assert(sl.lap <= plap);
            lemma_fundamental_div_mod(k_next as int, stgs as int);
            lemma_div_is_ordered(k_next as int, num_iters as int, stgs as int);
            assert(plap < done_c) by {
                if num_iters / stgs <= plap {
                    assert(num_iters / stgs == plap && si < num_iters % stgs);
                }
            }
        } else {
            assert(p_done > 0 && sl.lap == (p_done - 1) as nat);
            assert(p_done <= done_c) by {
                lemma_fundamental_div_mod(k_next as int, stgs as int);
                lemma_div_is_ordered(k_next as int, num_iters as int, stgs as int);
            }
        }
        assert(false);
    }
}

/// Helper: `pf_pro_done_before(slots, pc0) <= slots.len()`.
proof fn lemma_pf_pro_done_le(slots: Seq<PfProSlot>, pc0: nat)
    ensures
        pf_pro_done_before(slots, pc0) <= slots.len(),
    decreases slots.len(),
{
    if slots.len() > 0 {
        lemma_pf_pro_done_le(slots.drop_last(), pc0);
    }
}

/// Pending loads keep every thread before the first epilogue write.
proof fn lemma_pf_tma_service_smem(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        se.rc.lay == plan.lay,
        se.rc.lay.n_blks > 0 ==> se.rc.lay.num_threads == 128,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        gp.g2 == (PrefetchGhost { ring: gp.g2.ring, ..gp.g }),
        gp.g2.ring.epi_arrived == gp.g.ring.epi_arrived,
        sp.post.threads == sp.pre.threads,
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.packed_regs == sp.pre.packed_regs,
        forall|t: int|
            0 <= t < se.rc.lay.num_threads ==> (#[trigger] sp.pre.threads[t]).pc
                < plan.loop_exit_pc,
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_epi_tma_smem_inv);
    if let PrefetchFlavor::WgmmaTmaEpi { epi_st_sites, epi_arrive_pc, .. } = plan.flavor {
        assert(Seq::new(128, |u: int| sp.post.threads[u].pc > epi_arrive_pc) =~= Seq::new(
            128,
            |u: int| sp.pre.threads[u].pc > epi_arrive_pc,
        ));
        assert forall|w: int| 0 <= w < 4 implies (#[trigger] gp.g2.epi_st_done[w]) == 0 by {
            if gp.g.epi_st_done[w] > 0 {
                assert(se.rc.lay.n_blks > 0);
                assert(epi_st_sites@.len() == 4 * (se.rc.lay.n_blks as int) && epi_st_sites@[0].pc
                    > plan.loop_exit_pc) by {
                    reveal(pf_epi_valid);
                }
                assert(sp.pre.threads[32 * w + 0].pc > epi_st_sites@[0].pc);
                assert(sp.pre.threads[32 * w].pc < plan.loop_exit_pc);
            }
        }
    }
}

/// Full `pf_cta_inv` preservation across any async `cta_step_tma_service` step.
pub proof fn lemma_pf_step_tma_service_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    idx: int,
    chunk: u32,
) -> (g2: PrefetchGhost)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_pro_valid(plan, &se.rc.l, se.lines),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_cta_inv(se, plan, g, sp.pre),
        exists|reads: Seq<MemoryEvent>|
            cta_step_tma_service(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.contexts,
                sp.pre,
                sp.post,
                idx,
                chunk,
                reads,
            ),
    ensures
        pf_cta_inv(se, plan, g2, sp.post),
        g2.phase == g.phase && g2.th_iter == g.th_iter && g2.ring.cons_k == g.ring.cons_k,
        g2.epi_st_done == g.epi_st_done && g2.epi_stores_issued == g.epi_stores_issued
            && g2.epi_store_retired == g.epi_store_retired && g2.scalar_stored == g.scalar_stored,
{
    hide(pf_same_comp_segment);
    assert(0 <= idx < sp.pre.pending_loads.len()) by {
        reveal(cta_step_tma_service);
    }
    assert(se.rc.lay.num_threads > 0 && se.rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    assert(g.phase == 1 && cta_state_shapes(sp.pre, se.contexts.len()) && cta_threads_well_formed(
        sp.pre,
    ) && pf_ring_inv(se.rc, g.ring, sp.pre)) by {
        reveal(pf_ctrl_inv);
    }
    assert(g.epi_store_retired.len() == se.rc.lay.n_blks as nat && g.scalar_stored.len()
        == se.rc.lay.num_threads as nat);
    assert(sp.pre.global_ideal == Map::<int, Cut>::empty() && sp.pre.threads[0].mem == se.rc.mem
        && (forall|blk: int| 0 <= blk < se.rc.lay.n_blks ==> !g.epi_store_retired[blk]) && (forall|
        t: int,
    |
        0 <= t < se.rc.lay.num_threads ==> g.scalar_stored[t] == 0)) by {
        reveal(pf_events_inv);
    }
    assert(spec_mem_well_formed(sp.pre.threads[0].mem)) by {
        assert(spec_state_well_formed(sp.pre.threads[0]));
    }
    let (si, is_b) = lemma_pf_pending_owner(se.rc, g.ring, sp.pre, idx);
    assert({
        let mid = sp.pre.pending_loads[idx].map_id;
        let b = se.rc.l.tensor_maps@[mid as int].buf_id;
        (mid as int) < se.rc.l.tensor_maps@.len() && b != se.rc.lay.out_buf && readable_buffer(
            &se.rc.s,
            b as int,
        ) && buffer_dtype_at(&se.rc.s, b as int) == Storage::Bf16
    }) by {
        reveal(PrefetchLayout::valid);
    }
    let reads = choose|r: Seq<MemoryEvent>|
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            idx,
            chunk,
            r,
        );
    lemma_pf_tma_service_reads_ok(se, sp, idx, chunk, reads);
    let rs2 = lemma_pf_tma_service_preserve(se, g.ring, sp.pre, sp.post, idx, chunk);
    let g2 = PrefetchGhost { ring: rs2, ..g };
    let gp = PfGhostPair { g, g2 };
    assert(cta_threads_well_formed(sp.post)) by {
        assert(sp.post.threads == sp.pre.threads && sp.post.pending_wgmmas
            == sp.pre.pending_wgmmas);
    }
    assert(se.rc.lay.n_blks > 0 ==> se.rc.lay.num_threads == 128) by {
        reveal(PrefetchLayout::valid);
    }
    assert(g.ring.slots.len() == se.rc.lay.stages as nat) by {
        reveal(pf_ring_full_bars);
    }
    assert(g.ring.cons_k != pf_num_iters(se.rc.lay)) by {
        if g.ring.cons_k == pf_num_iters(se.rc.lay) {
            lemma_pf_no_pending_loads_at_exit(se, plan, g, sp.pre);
        }
    }
    assert forall|t: int| 0 <= t < se.rc.lay.num_threads implies (#[trigger] sp.pre.threads[t]).pc
        < plan.loop_exit_pc by {
        reveal(pf_ctrl_inv);
    }
    assert(pf_ctrl_inv(se, plan, g2, sp.post)) by {
        reveal(pf_ctrl_inv);
        let n = se.rc.lay.num_threads as nat;
        let stgs = se.rc.lay.stages as nat;
        assert(g2.th_iter == g.th_iter && g2.th_wf_passed == g.th_wf_passed);
        if g2.ring.cons_k > 0 {
            let prev = (g2.ring.cons_k - 1) as nat;
            let lap = prev / stgs;
            let mf = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, prev % stgs);
            let me = pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, prev % stgs);
            assert forall|u: int|
                #![trigger pf_th_needs_arrive(plan, g2, sp.post, u)]
                #![trigger sp.post.tma_acquired[u]]
                0 <= u < n implies if pf_th_needs_arrive(plan, g2, sp.post, u) {
                tma_has_acquired(sp.post.tma_acquired[u], mf, lap) && sp.post.vclock[u][u]
                    >= g2.ring.prev_end_vc[u]
            } else {
                sp.post.barrier_phase_vclock.dom().contains((me, lap))
                    && sp.post.barrier_phase_vclock[(me, lap)][u] >= g2.ring.prev_end_vc[u]
            } by {
                assert(sp.post.tma_acquired[u] == sp.pre.tma_acquired[u]);
                assert(pf_th_needs_arrive(plan, g2, sp.post, u) == pf_th_needs_arrive(
                    plan,
                    g,
                    sp.pre,
                    u,
                ));
            }
        }
        // A collective compute segment includes thread zero whenever any thread is in it.

        let (lo, hi) = pf_comp_bounds(plan);
        let pc0 = sp.post.threads[0].pc;
        if lo < pc0 <= hi {
            assert forall|u: int|
                #![trigger g2.th_iter[u]]
                #![trigger sp.post.threads[u]]
                0 <= u < n implies g2.th_iter[u] == g2.ring.cons_k && lo < sp.post.threads[u].pc
                <= hi && pf_same_comp_segment(plan, sp.post.threads[u].pc, pc0) by {
                assert(lo < sp.pre.threads[u].pc <= hi);
            }
        } else {
            assert forall|t: int| 0 <= t < n implies !(lo < (#[trigger] sp.post.threads[t]).pc
                <= hi) by {
                if lo < sp.pre.threads[t].pc <= hi {
                    assert(lo < sp.pre.threads[0].pc <= hi);
                }
            }
        }
        assert(Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g2, sp.post, u)) =~= Seq::new(
            n,
            |u: int| !pf_th_needs_arrive(plan, g, sp.pre, u),
        ));
        assert(g2.ring.cur_waited_full <==> exists|u: int|
            0 <= u < n && (#[trigger] g2.th_iter[u]) == g2.ring.cons_k && ((sp.post.threads[u].pc
                == plan.wait_full_pc + 1 && g2.th_wf_passed[u]) || plan.wait_full_pc + 1
                < sp.post.threads[u].pc));
        assert(pf_prod_k_next(plan, g2, sp.post) == pf_prod_k_next(plan, g, sp.pre));
        lemma_mod_bound(pf_prod_k_next(plan, g2, sp.post) as int, stgs as int);
        assert forall|si: nat| si < stgs implies {
            let sl1 = g.ring.slots[si as int];
            let sl2 = #[trigger] g2.ring.slots[si as int];
            sl2.lap == sl1.lap && sl2.active == sl1.active && sl2.waited_empty == sl1.waited_empty
                && sl2.expect_done == sl1.expect_done && (sl2.a_st >= 1 <==> sl1.a_st >= 1) && (
            sl2.b_st >= 1 <==> sl1.b_st >= 1) && (sl2.a_st == 0 <==> sl1.a_st == 0) && (sl2.b_st
                == 0 <==> sl1.b_st == 0)
        } by {
            assert(rs2.slots[si as int] == g2.ring.slots[si as int]);
        }
        assert(pf_slots_match_pc0(plan, g2, sp.post));
        assert forall|si: nat| si < stgs implies {
            let me = #[trigger] pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
            let cur0 = if sp.post.consumer_cursor[0].dom().contains(me) {
                sp.post.consumer_cursor[0][me]
            } else {
                0nat
            };
            cur0 == g2.ring.slots[si as int].lap
        } by {
            assert(g2.ring.slots[si as int].lap == g.ring.slots[si as int].lap);
        }
    }
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    assert(pf_acc_regs_inv(se, plan, g2, sp.post)) by {
        reveal(pf_acc_regs_inv);
        assert(g2.acc_words == g.acc_words && g2.acc_ideals == g.acc_ideals && g2.acc_steps
            == g.acc_steps);
        assert(sp.post.threads == sp.pre.threads && sp.post.ideal_regs == sp.pre.ideal_regs
            && sp.post.global_ideal == sp.pre.global_ideal);
    }
    assert(pf_acc_wgmma_inv(se, plan, g2, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_mma_inv(se, plan, g2, sp.post)) by {
        reveal(pf_acc_mma_inv);
    }
    lemma_pf_tma_service_smem(se, plan, gp, sp);
    lemma_pf_tma_stores_before_exit(se, plan, gp, sp);
    assert(pf_epi_scalar_inv(se, plan, g2, sp.post)) by {
        reveal(pf_epi_scalar_inv);
        assert forall|t: int| 0 <= t < se.rc.lay.num_threads implies #[trigger] g2.scalar_stored[t]
            == 0nat by {}
    }
    lemma_pf_tma_service_events(se, plan, gp, sp, reads);
    g2
}

} // verus!
