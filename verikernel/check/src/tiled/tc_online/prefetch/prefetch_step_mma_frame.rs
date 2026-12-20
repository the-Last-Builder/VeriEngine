//! Shared control, history, epilogue and event obligations for warp collectives.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma_clock::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_step_ring_aux::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_warp_frame(x: PfMmaCtx, post: CtaState) -> bool {
    let pre = x.pre;
    &&& cta_state_shapes(post, 32)
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
        == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
        == pre.barrier_phase_tma
    &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
    &&& post.pending_wgmmas == pre.pending_wgmmas && post.global_ideal == pre.global_ideal
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_write == pre.smem_last_write
    &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.events == pre.events && post.consumer_cursor == pre.consumer_cursor
    &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
        == pre.wg_branch_history
    &&& post.block_branch_history == pre.block_branch_history
    &&& (forall|u: int|
        0 <= u < 32 ==> (#[trigger] post.threads[u]).pc == x.pc() + 1 && post.threads[u].mem
            == pre.threads[u].mem)
    &&& (forall|u: int, r: int|
        0 <= u < 32 && 0 <= r < 32 ==> post.vclock[u][r] >= pre.vclock[u][r])
    &&& (forall|u: int, mb: int, ep: nat|
        0 <= u < 32 && tma_has_acquired(pre.tma_acquired[u], mb, ep) ==> tma_has_acquired(
            post.tma_acquired[u],
            mb,
            ep,
        ))
}

pub(super) open spec fn pf_warp_ghost(x: PfMmaCtx, g2: PrefetchGhost) -> bool {
    g2 == (PrefetchGhost {
        ring: g2.ring,
        acc_steps: g2.acc_steps,
        acc_words: g2.acc_words,
        acc_ideals: g2.acc_ideals,
        ..x.g
    })
}

pub(super) open spec fn pf_warp_ring(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    post: CtaState,
    rs: PfRingState,
) -> bool {
    let last = x.pc() == pf_comp_bounds(plan).1;
    &&& pf_ring_inv(x.se.rc, rs, post)
    &&& rs.slots == x.g.ring.slots
    &&& rs.cons_k == x.g.ring.cons_k + if last {
        1nat
    } else {
        0nat
    }
    &&& rs.cur_waited_full == !last
    &&& rs.rem_arrive == if last {
        32nat
    } else {
        0nat
    }
    &&& rs.prev_end_vc == if last {
        Seq::new(32, |u: int| post.vclock[u][u])
    } else {
        x.g.ring.prev_end_vc
    }
}

pub(super) proof fn lemma_sync_ring(x: PfMmaCtx, plan: &PrefetchPlan, post: CtaState) -> (rs:
    PfRingState)
    requires
        x.ready(plan),
        pf_warp_frame(x, post),
        post.smem_last_reads == x.pre.smem_last_reads,
        x.pc() == pf_comp_bounds(plan).1 && x.g.ring.cur_reading ==> x.g.ring.cur_read_vc
            <= x.pre.vclock[0][0] || leader_reads_ok(x.pre),
    ensures
        pf_warp_ring(x, plan, post, rs),
{
    if x.pc() == pf_comp_bounds(plan).1 {
        let rs = lemma_bound_ring(x.se.rc, x.g.ring, x.pre);
        lemma_pf_ring_advance_cons(
            x.se.rc,
            rs,
            PfStepPair { pre: x.pre, post },
            Set::empty(),
            false,
        )
    } else {
        lemma_pf_ring_frame(x.se.rc, x.g.ring, x.pre, post);
        x.g.ring
    }
}

proof fn lemma_warp_arrivals(x: PfMmaCtx, plan: &PrefetchPlan, post: CtaState, g2: PrefetchGhost)
    requires
        x.ready(plan),
        pf_warp_frame(x, post),
        pf_warp_ghost(x, g2),
        pf_warp_ring(x, plan, post, g2.ring),
    ensures
        g2.ring.rem_arrive == if g2.ring.cons_k > 0 {
            count_unarrived(Seq::new(32, |u: int| !pf_th_needs_arrive(plan, g2, post, u)), 32)
        } else {
            0nat
        },
        g2.ring.cons_k > 0 ==> {
            let rc = x.se.rc;
            let k = (g2.ring.cons_k - 1) as nat;
            let si = k % (rc.lay.stages as nat);
            let lap = k / (rc.lay.stages as nat);
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            forall|u: int|
                #![trigger pf_th_needs_arrive(plan,g2,post,u)]
                #![trigger post.tma_acquired[u]]
                #![trigger g2.ring.prev_end_vc[u]]
                0 <= u < 32 ==> if pf_th_needs_arrive(plan, g2, post, u) {
                    tma_has_acquired(post.tma_acquired[u], mf, lap) && post.vclock[u][u]
                        >= g2.ring.prev_end_vc[u]
                } else {
                    post.barrier_phase_vclock.dom().contains((me, lap))
                        && post.barrier_phase_vclock[(me, lap)][u] >= g2.ring.prev_end_vc[u]
                }
        },
{
    let last = x.pc() == pf_comp_bounds(plan).1;
    let arrived = Seq::new(32, |u: int| !pf_th_needs_arrive(plan, g2, post, u));
    assert forall|u: int| 0 <= u < 32 implies (#[trigger] arrived[u]) == !last by {
        assert(x.pre.threads[u].pc == x.pc());
        assert(post.threads[u].pc == x.pc() + 1);
    }
    if last {
        lemma_count_unarrived_all_false(arrived, 32);
    } else {
        lemma_count_unarrived_all_true(arrived, 32);
    }
    if g2.ring.cons_k > 0 {
        let rc = x.se.rc;
        let k = (g2.ring.cons_k - 1) as nat;
        let si = k % (rc.lay.stages as nat);
        let lap = k / (rc.lay.stages as nat);
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        assert forall|u: int|
            #![trigger pf_th_needs_arrive(plan,g2,post,u)]
            0 <= u < 32 implies if pf_th_needs_arrive(plan, g2, post, u) {
            tma_has_acquired(post.tma_acquired[u], mf, lap) && post.vclock[u][u]
                >= g2.ring.prev_end_vc[u]
        } else {
            post.barrier_phase_vclock.dom().contains((me, lap)) && post.barrier_phase_vclock[(
                me,
                lap,
            )][u] >= g2.ring.prev_end_vc[u]
        } by {
            assert(arrived[u] == !last);
            assert(x.pre.threads[u].pc == x.pc());
            if last {
                assert(tma_has_acquired(x.pre.tma_acquired[u], mf, lap));
                assert(g2.ring.prev_end_vc[u] == post.vclock[u][u]);
            } else {
                reveal(pf_ctrl_inv);
                assert(!pf_th_needs_arrive(plan, x.g, x.pre, u));
                assert(x.pre.barrier_phase_vclock.dom().contains((me, lap)));
                assert(x.pre.barrier_phase_vclock[(me, lap)][u] >= x.g.ring.prev_end_vc[u]);
            }
        }
    }
}

proof fn lemma_warp_segment(x: PfMmaCtx, plan: &PrefetchPlan, post: CtaState, g2: PrefetchGhost)
    requires
        x.ready(plan),
        pf_warp_frame(x, post),
        pf_warp_ghost(x, g2),
        pf_warp_ring(x, plan, post, g2.ring),
    ensures
        ({
            let (lo, hi) = pf_comp_bounds(plan);
            let n = x.se.rc.lay.num_threads as nat;
            forall|t: int, u: int|
                #![trigger post.threads[t],post.threads[u]]
                #![trigger post.threads[t],g2.th_iter[u]]
                0 <= t < n && lo < post.threads[t].pc <= hi && 0 <= u < n ==> g2.th_iter[u]
                    == g2.ring.cons_k && lo < post.threads[u].pc <= hi && pf_same_comp_segment(
                    plan,
                    post.threads[u].pc,
                    post.threads[0].pc,
                )
        }),
{
    let (lo, hi) = pf_comp_bounds(plan);
    let n = x.se.rc.lay.num_threads as nat;
    assert(post.threads[0].pc == x.pc() + 1);
    assert(g2.th_iter.len() == n) by {
        reveal(pf_ctrl_inv);
    }
    assert forall|t: int, u: int|
        #![trigger post.threads[t],post.threads[u]]
        #![trigger post.threads[t],g2.th_iter[u]]
        0 <= t < n && lo < post.threads[t].pc <= hi && 0 <= u < n implies {
        &&& g2.th_iter[u] == g2.ring.cons_k
        &&& lo < post.threads[u].pc <= hi
        &&& pf_same_comp_segment(plan, post.threads[u].pc, post.threads[0].pc)
    } by {
        assert(post.threads[t].pc == x.pc() + 1);
        assert(x.pc() < hi);
        assert(x.pre.threads[u].pc == x.pc());
        assert(g2.th_iter[u] == x.g.ring.cons_k);
        assert(post.threads[u].pc == post.threads[0].pc);
    }
}

proof fn lemma_warp_control(
    x: PfMmaCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    post: CtaState,
    g2: PrefetchGhost,
)
    requires
        x.ready(plan),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        pf_warp_frame(x, post),
        pf_warp_ghost(x, g2),
        pf_warp_ring(x, plan, post, g2.ring),
        cta_threads_well_formed(post),
    ensures
        pf_ctrl_inv(x.se, plan, g2, post),
{
    let se = x.se;
    let rc = se.rc;
    let pre = x.pre;
    let g = x.g;
    let (lo, hi) = pf_comp_bounds(plan);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    assert(plan.wait_full_pc + 1 < lo) by {
        reveal(pf_compute_valid);
    }
    lemma_warp_arrivals(x, plan, post, g2);
    reveal(pf_ctrl_inv);
    assert(post.threads[0].pc == x.pc() + 1);
    assert(pf_prod_k_next(plan, g2, post) == pf_prod_k_next(plan, g, pre));
    assert(pf_slots_match_pc0(plan, g2, post));
    assert forall|t: int, a: int|
        0 <= t < 32 && (forall|r: int, c: int|
            0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n ==> {
                let ga = #[trigger] pf_out_cell_addr(
                    rc,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
                );
                a != ga && a != ga + 1
            }) implies (#[trigger] post.threads[t].mem.get(a)) == rc.mem.get(a) by {
        assert(pre.threads[t].mem.get(a) == rc.mem.get(a));
    }
    assert forall|u: int| 0 <= u < 32 implies (#[trigger] post.threads[u]).pc == x.pc() + 1
        && g2.th_iter[u] == g.ring.cons_k && pf_same_comp_segment(
        plan,
        post.threads[u].pc,
        post.threads[0].pc,
    ) && tma_has_acquired(
        post.tma_acquired[u],
        pf_full_bar(&rc.l, rc.place, rc.lay, x.slot()),
        g.ring.cons_k / (rc.lay.stages as nat),
    ) by {
        assert(pre.threads[u].pc == x.pc());
    }
    assert(g2.ring.cur_waited_full <==> exists|u: int|
        0 <= u < 32 && (#[trigger] g2.th_iter[u]) == g2.ring.cons_k && ((post.threads[u].pc
            == plan.wait_full_pc + 1 && g2.th_wf_passed[u]) || plan.wait_full_pc + 1
            < post.threads[u].pc)) by {
        assert(g2.th_iter[0] == g.ring.cons_k);
    }
    assert forall|u: int, si: nat| 0 <= u < 32 && si < rc.lay.stages implies {
        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let cur = #[trigger] post.consumer_cursor[u];
        (if cur.dom().contains(mf) {
            cur[mf]
        } else {
            0nat
        }) == pf_cons_laps_done(g2.th_iter[u], rc.lay.stages as nat, si) + if si == x.slot() {
            1nat
        } else {
            0nat
        }
    } by {
        assert(pre.threads[u].pc == x.pc());
    }
    assert forall|u: int| 0 <= u < 32 implies {
        let pc = (#[trigger] post.threads[u]).pc;
        &&& post.block_branch_history[u] == Seq::<(nat, bool)>::empty()
        &&& post.warp_branch_history[u] == if branch_controls_scope(
            se.lines,
            plan.loop_br_pc as int,
            CollectiveScope::Warp,
        ) {
            pf_loop_hist(plan.loop_br_pc as nat, g2.th_iter[u], true, false)
        } else {
            Seq::<(nat, bool)>::empty()
        }
        &&& post.wg_branch_history[u] == if branch_controls_scope(
            se.lines,
            plan.loop_br_pc as int,
            CollectiveScope::Warpgroup,
        ) {
            pf_loop_hist(plan.loop_br_pc as nat, g2.th_iter[u], true, false)
        } else {
            Seq::<(nat, bool)>::empty()
        }
        &&& pc <= plan.loop_back_pc
    } by {
        assert(pre.threads[u].pc == x.pc());
    }
    assert(g2.ring.rem_arrive == if g2.ring.cons_k > 0 {
        count_unarrived(
            Seq::new(rc.lay.num_threads as nat, |u: int| !pf_th_needs_arrive(plan, g2, post, u)),
            rc.lay.num_threads as nat,
        )
    } else {
        0nat
    });
    let stages = rc.lay.stages as nat;
    assert forall|u: int| 0 <= u < 32 implies {
        let pc = (#[trigger] post.threads[u]).pc;
        &&& g2.th_iter[u] == g.ring.cons_k
        &&& lo < pc <= plan.arrive_empty_pc
        &&& (pc <= hi ==> tma_has_acquired(
            post.tma_acquired[u],
            pf_full_bar(&rc.l, rc.place, rc.lay, g2.ring.cons_k % stages),
            g2.ring.cons_k / stages,
        ))
        &&& (forall|si: nat|
            si < stages ==> {
                let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
                let cur = post.consumer_cursor[u];
                (if cur.dom().contains(mf) {
                    cur[mf]
                } else {
                    0nat
                }) == pf_cons_laps_done(g2.th_iter[u], stages, si) + if si == g2.th_iter[u]
                    % stages {
                    1nat
                } else {
                    0nat
                }
            })
    } by {
        assert(pre.threads[u].pc == x.pc());
        assert(g.th_iter[u] == g.ring.cons_k);
        assert(post.consumer_cursor[u] == pre.consumer_cursor[u]);
    }
    lemma_warp_segment(x, plan, post, g2);
    assert forall|u: int|
        #![trigger post.threads[u]]
        #![trigger g2.th_iter[u]]
        0 <= u < 32 && x.pc() < hi implies g2.th_iter[u] == g2.ring.cons_k && lo
        < post.threads[u].pc <= hi && pf_same_comp_segment(
        plan,
        post.threads[u].pc,
        post.threads[0].pc,
    ) by {
        assert(post.threads[u].pc == post.threads[0].pc);
    }
    let stgs = stages;
    assert forall|si: nat| si < stgs implies {
        let me = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        let cur = post.consumer_cursor[0];
        (if cur.dom().contains(me) {
            cur[me]
        } else {
            0nat
        }) == g2.ring.slots[si as int].lap
    } by {}
}

/// Finish a warp step after proving the register and ring updates.
pub(super) proof fn lemma_warp_frame(
    x: PfMmaCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    post: CtaState,
    g2: PrefetchGhost,
)
    requires
        x.ready(plan),
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
        pf_warp_frame(x, post),
        pf_warp_ghost(x, g2),
        pf_warp_ring(x, plan, post, g2.ring),
        x.step(post),
    ensures
        cta_step(
            &x.se.rc.s,
            &x.se.rc.l,
            &x.se.rc.inp,
            x.se.svc,
            x.se.c,
            x.se.rc.place,
            x.se.lines,
            x.se.contexts,
            x.pre,
            post,
        ),
        pf_ctrl_inv(x.se, plan, g2, post),
        pf_epi_inv(x.se, plan, g2, post),
        pf_events_inv(x.se, plan, g2, post),
        pf_acc_wgmma_inv(x.se, plan, g2, post),
{
    let se = x.se;
    let rc = se.rc;
    let g = x.g;
    assert(cta_step(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        x.pre,
        post,
    )) by {
        reveal(cta_step);
    }
    lemma_cta_step_preserves_well_formed(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        x.pre,
        post,
    );
    lemma_warp_control(x, p, plan, post, g2);
    assert(pf_epi_tma_smem_inv(se, plan, g2, post)) by {
        reveal(pf_epi_tma_smem_inv);
    }
    assert(pf_epi_tma_stores_inv(se, plan, g2, post)) by {
        reveal(pf_epi_tma_stores_inv);
    }
    assert(pf_acc_wgmma_inv(se, plan, g2, post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    let stores = plan.flavor->MmaScalarEpi_store_sites@;
    assert(forall|k: int| 0 <= k < stores.len() ==> (#[trigger] stores[k]).pc > x.pc()) by {
        reveal(pf_epi_valid);
    }
    lemma_pf_scalar_step(stores, x.pc());
    assert(pf_epi_scalar_inv(se, plan, g2, post)) by {
        reveal(pf_epi_scalar_inv);
        assert forall|t: int| 0 <= t < 32 implies #[trigger] g2.scalar_stored[t]
            == pf_scalar_before(stores, post.threads[t].pc) by {
            assert(x.pre.threads[t].pc == x.pc());
        }
    }
    assert(pf_events_inv(se, plan, g2, post)) by {
        reveal(pf_events_inv);
    }
}

} // verus!
