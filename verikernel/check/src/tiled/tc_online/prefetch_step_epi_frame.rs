//! Control, accumulator and memory frames shared by epilogue transitions.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_ring_control::*;
use super::tma_epi_cvt::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_epi_ctx(se: PfStepEnv) -> TmaEpiCtx {
    TmaEpiCtx {
        s: se.rc.s,
        l: se.rc.l,
        inp: se.rc.inp,
        svc: se.svc,
        c: se.c,
        place: se.rc.place,
        lines: se.lines,
        contexts: se.contexts,
    }
}

pub(super) open spec fn pf_epi_entry(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
) -> bool {
    &&& pf_step_env_ok(se)
    &&& pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines)
    &&& se.rc.lay == plan.lay && se.rc.cs == plan.cs
    &&& pf_cta_inv(se, plan, g, st)
    &&& g.phase == 1 && 0 <= t < se.contexts.len() && plan.loop_exit_pc <= st.threads[t].pc
}

/// A single exiting thread excludes the collective compute interval for the whole CTA.
pub(super) proof fn lemma_pf_epi_entry(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, g, st, t),
    ensures
        cta_state_shapes(st, se.contexts.len()),
        cta_threads_well_formed(st),
        st.pending_loads.len() == 0,
        st.pending_wgmmas.len() == 0,
        pf_ring_inv(se.rc, g.ring, st),
        g.ring.cons_k == pf_num_iters(se.rc.lay),
        g.th_iter.len() == se.contexts.len(),
        g.th_iter[t] == g.ring.cons_k,
        g.acc_steps.len() == se.rc.lay.num_acc(),
        (forall|i: int|
            0 <= i < se.rc.lay.num_acc() ==> #[trigger] g.acc_steps[i] == 4 * g.ring.cons_k),
        (plan.flavor is WgmmaTmaEpi) == plan.lay.is_tma_epi(),
        st.threads[t].pc <= plan.ret_pc < se.lines.len(),
        !(pf_comp_bounds(plan).0 < st.threads[0].pc <= pf_comp_bounds(plan).1),
        se.contexts.len() == if plan.lay.is_tma_epi() {
            128nat
        } else {
            32nat
        },
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_output_layout(se.rc);
    assert((plan.flavor is WgmmaTmaEpi) == plan.lay.is_tma_epi()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    let (lo, hi) = pf_comp_bounds(plan);
    assert(cta_state_shapes(st, se.contexts.len()) && cta_threads_well_formed(st) && pf_ring_inv(
        se.rc,
        g.ring,
        st,
    ) && g.ring.cons_k == pf_num_iters(se.rc.lay) && g.th_iter.len() == se.contexts.len()
        && g.th_iter[t] == g.ring.cons_k && st.threads[t].pc <= plan.ret_pc && !(lo
        < st.threads[0].pc <= hi)) by {
        reveal(pf_ctrl_inv);
        if lo < st.threads[0].pc <= hi {
            assert(lo < st.threads[t].pc <= hi);
        }
    }
    lemma_pf_no_pending_loads_at_exit(se, plan, g, st);
    assert(g.acc_steps.len() == se.rc.lay.num_acc()) by {
        reveal(pf_acc_regs_inv);
    }
    if plan.flavor is WgmmaTmaEpi {
        reveal(pf_acc_wgmma_inv);
    } else {
        reveal(pf_acc_mma_inv);
    }
}

pub(super) proof fn lemma_pf_acc_read(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
    i: int,
)
    requires
        pf_acc_regs_inv(se, plan, g, st),
        0 <= t < se.rc.lay.num_threads,
        0 <= i < se.rc.lay.num_acc(),
        plan.loop_hdr_pc <= st.threads[t].pc,
    ensures
        pf_acc_elem_ok(se.rc, plan, g, t, i),
        spec_current_f(st.threads[t], plan.acc_regs()[i]) == Ok(g.acc_words[t][i]),
        ideal_reg(
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
            plan.acc_regs()[i],
        ) == Some(g.acc_ideals[t][i]),
{
    reveal(pf_acc_regs_inv);
    assert(g.acc_words[t].len() == se.rc.lay.num_acc());
}

/// The only permitted changes to memory lie inside this CTA's output tile.
pub(super) open spec fn pf_epi_mem_frame(rc: PfRingCtx, sp: PfStepPair) -> bool {
    forall|u: int, a: int|
        0 <= u < rc.lay.num_threads && (forall|r: int, c: int|
            pf_in_tile(rc, r, c) ==> {
                let ga = #[trigger] pf_local_addr(rc, r, c);
                a != ga && a != ga + 1
            }) ==> (#[trigger] sp.post.threads[u].mem.get(a)) == sp.pre.threads[u].mem.get(a)
}

pub(super) open spec fn pf_epi_progress(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
) -> bool {
    let rc = se.rc;
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    let key = pf_prev_key(rc, gp.g.ring);
    &&& gp.g2.ring == (PfRingState { epi_arrived: gp.g2.ring.epi_arrived, ..gp.g.ring })
    &&& gp.g2.phase == gp.g.phase && gp.g2.th_iter == gp.g.th_iter && gp.g2.th_wf_passed
        == gp.g.th_wf_passed
    &&& gp.g2.th_ew_passed.len() == se.contexts.len()
    &&& gp.g2.acc_steps == gp.g.acc_steps && gp.g2.acc_words == gp.g.acc_words && gp.g2.acc_ideals
        == gp.g.acc_ideals
    &&& cta_state_shapes(sp.post, se.contexts.len()) && cta_threads_well_formed(sp.post)
    &&& pf_ring_inv(rc, gp.g2.ring, sp.post)
    &&& sp.post.pending_wgmmas.len() == 0 && sp.post.ideal_regs == sp.pre.ideal_regs
    &&& pf_ring_history(sp) && pf_epi_mem_frame(rc, sp)
    &&& sp.post.barrier_phase_vclock.get(key) == sp.pre.barrier_phase_vclock.get(key)
    &&& (forall|t: int|
        0 <= t < se.contexts.len() ==> {
            let old = sp.pre.threads[t];
            let new = #[trigger] sp.post.threads[t];
            &&& new.f == old.f
            &&& (new.pc == old.pc || plan.loop_exit_pc <= old.pc < new.pc <= plan.ret_pc)
            &&& (old.pc < plan.loop_exit_pc ==> new.p == old.p && sp.post.tma_acquired[t]
                == sp.pre.tma_acquired[t] && sp.post.vclock[t] == sp.pre.vclock[t])
            &&& (forall|mb: int|
                (!rc.lay.is_tma_epi() || mb != eb) ==> (#[trigger] sp.post.consumer_cursor[t].get(
                    mb,
                )) == sp.pre.consumer_cursor[t].get(mb))
        })
}

/// Some threads may still owe an arrival for the preceding ring slot.
proof fn lemma_pf_last_arrivals(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        pf_epi_progress(se, plan, gp, sp),
    ensures
        ({
            let rc = se.rc;
            let h = gp.g2;
            let b = sp.post;
            let prev = (h.ring.cons_k - 1) as nat;
            let lap = prev / (rc.lay.stages as nat);
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, prev % (rc.lay.stages as nat));
            let key = pf_prev_key(rc, h.ring);
            h.ring.cons_k > 0 ==> forall|u: int|
                #![trigger b.tma_acquired[u]]
                #![trigger pf_th_needs_arrive(plan,h,b,u)]
                0 <= u < se.contexts.len() ==> if pf_th_needs_arrive(plan, h, b, u) {
                    tma_has_acquired(b.tma_acquired[u], mf, lap) && b.vclock[u][u]
                        >= h.ring.prev_end_vc[u]
                } else {
                    b.barrier_phase_vclock.dom().contains(key) && b.barrier_phase_vclock[key][u]
                        >= h.ring.prev_end_vc[u]
                }
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    let (g, h) = (gp.g, gp.g2);
    let (a, b) = (sp.pre, sp.post);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    reveal(pf_ctrl_inv);
    if g.ring.cons_k > 0 {
        let prev = (g.ring.cons_k - 1) as nat;
        let lap = prev / (rc.lay.stages as nat);
        let si = prev % (rc.lay.stages as nat);
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let key = pf_prev_key(rc, g.ring);
        assert forall|u: int|
            #![trigger b.tma_acquired[u]]
            #![trigger pf_th_needs_arrive(plan,h,b,u)]
            0 <= u < n implies if pf_th_needs_arrive(plan, h, b, u) {
            tma_has_acquired(b.tma_acquired[u], mf, lap) && b.vclock[u][u] >= h.ring.prev_end_vc[u]
        } else {
            b.barrier_phase_vclock.dom().contains(key) && b.barrier_phase_vclock[key][u]
                >= h.ring.prev_end_vc[u]
        } by {
            assert(pf_th_needs_arrive(plan, g, a, u) == pf_th_needs_arrive(plan, h, b, u));
            if pf_th_needs_arrive(plan, g, a, u) {
                assert(a.threads[u].pc < plan.loop_exit_pc);
                assert(b.tma_acquired[u] == a.tma_acquired[u]);
                assert(tma_has_acquired(a.tma_acquired[u], mf, lap));
            } else {
                assert(a.barrier_phase_vclock.dom().contains(key) && a.barrier_phase_vclock[key][u]
                    >= g.ring.prev_end_vc[u]);
            }
        }
    }
}

/// Lift the PC, register and ring frame to the opaque control invariant.
proof fn lemma_pf_epi_ctrl(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        pf_epi_progress(se, plan, gp, sp),
    ensures
        pf_ctrl_inv(se, plan, gp.g2, sp.post),
{
    hide(pf_same_comp_segment);
    hide(pf_cons_laps_done);
    lemma_pf_last_arrivals(se, p, plan, gp, sp, t);
    let rc = se.rc;
    let n = se.contexts.len();
    let (g, h) = (gp.g, gp.g2);
    let (a, b) = (sp.pre, sp.post);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let (lo, hi) = pf_comp_bounds(plan);
    reveal(pf_ctrl_inv);
    assert forall|u: int| 0 <= u < n implies !(lo < (#[trigger] b.threads[u]).pc <= hi) by {
        if lo < a.threads[u].pc <= hi {
            assert(lo < a.threads[0].pc <= hi && pf_same_comp_segment(
                plan,
                a.threads[u].pc,
                a.threads[0].pc,
            ));
        }
    }
    assert(Seq::new(n, |u: int| !pf_th_needs_arrive(plan, h, b, u)) =~= Seq::new(
        n,
        |u: int| !pf_th_needs_arrive(plan, g, a, u),
    )) by {
        assert forall|u: int| 0 <= u < n implies #[trigger] pf_th_needs_arrive(plan, h, b, u)
            == pf_th_needs_arrive(plan, g, a, u) by {
            assert(b.threads[u].pc == a.threads[u].pc || a.threads[u].pc >= plan.loop_exit_pc);
        }
    }
    assert(pf_prod_k_next(plan, h, b) == pf_prod_k_next(plan, g, a));
    assert(pf_slots_match_pc0(plan, h, b));
    assert(g.ring.cur_waited_full) by {
        assert(g.th_iter[t] == g.ring.cons_k && plan.wait_full_pc + 1 < a.threads[t].pc);
    }
    assert(h.th_iter[t] == h.ring.cons_k && plan.wait_full_pc + 1 < b.threads[t].pc);
    assert(h.ring.cur_waited_full <==> exists|u: int|
        0 <= u < n && (#[trigger] h.th_iter[u]) == h.ring.cons_k && ((b.threads[u].pc
            == plan.wait_full_pc + 1 && h.th_wf_passed[u]) || plan.wait_full_pc + 1
            < b.threads[u].pc));
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    assert forall|i: nat| i < rc.lay.stages implies {
        let e = pf_empty_bar(&rc.l, rc.place, rc.lay, i);
        let f = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, i);
        !rc.lay.is_tma_epi() || (e != eb && f != eb)
    } by {}
    assert forall|si: nat| si < rc.lay.stages implies {
        let e = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        let curs = b.consumer_cursor[0];
        (if curs.dom().contains(e) {
            curs[e]
        } else {
            0nat
        }) == h.ring.slots[si as int].lap
    } by {
        let e = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        assert(!rc.lay.is_tma_epi() || e != eb);
        assert(b.consumer_cursor[0].get(e) == a.consumer_cursor[0].get(e));
    }
    assert forall|u: int, si: nat| 0 <= u < n && si < rc.lay.stages implies {
        let f = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
        (#[trigger] b.consumer_cursor[u]).get(f) == a.consumer_cursor[u].get(f)
    } by {
        let f = pf_full_bar(&rc.l, rc.place, rc.lay, si);
        if b.threads[u].pc >= plan.loop_exit_pc {
            assert(a.threads[u].pc >= plan.loop_exit_pc);
            let cursor = b.consumer_cursor[u];
            assert((if cursor.dom().contains(f) {
                cursor[f]
            } else {
                0nat
            }) == pf_cons_laps_done(h.th_iter[u], rc.lay.stages as nat, si));
        }
    }
    assert forall|u: int, a0: int|
        0 <= u < n && (forall|r: int, c: int|
            0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n ==> {
                let ga = #[trigger] pf_out_cell_addr(
                    rc,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
                );
                a0 != ga && a0 != ga + 1
            }) implies (#[trigger] b.threads[u].mem.get(a0)) == rc.mem.get(a0) by {
        assert forall|r: int, c: int| pf_in_tile(rc, r, c) implies {
            let ga = #[trigger] pf_local_addr(rc, r, c);
            a0 != ga && a0 != ga + 1
        } by {
            assert(pf_local_addr(rc, r, c) == pf_out_cell_addr(
                rc,
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
            ));
        }
        assert(b.threads[u].mem.get(a0) == a.threads[u].mem.get(a0));
        assert(a.threads[u].mem.get(a0) == rc.mem.get(a0));
    }
}

pub(super) proof fn lemma_pf_epi_frame(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        pf_epi_progress(se, plan, gp, sp),
    ensures
        pf_ctrl_inv(se, plan, gp.g2, sp.post),
        pf_acc_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_epi_ctrl(se, p, plan, gp, sp, t);
    lemma_pf_epi_entry(se, p, plan, gp.g, sp.pre, t);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    let na = se.rc.lay.num_acc();
    assert(pf_acc_regs_inv(se, plan, h, b)) by {
        reveal(pf_acc_regs_inv);
        assert forall|u: int| 0 <= u < se.contexts.len() implies {
            &&& (#[trigger] h.acc_words[u]).len() == na && h.acc_ideals[u].len() == na
            &&& forall|i: int|
                0 <= i < na && b.threads[u].pc >= plan.loop_hdr_pc ==> {
                    let r = #[trigger] plan.acc_regs()[i];
                    &&& spec_current_f(b.threads[u], r) == Ok(h.acc_words[u][i])
                    &&& ideal_reg(
                        b.threads[u],
                        IdealValues { regs: b.ideal_regs[u], words: b.global_ideal },
                        r,
                    ) == Some(h.acc_ideals[u][i])
                }
        } by {
            assert(g.acc_words[u].len() == na);
            assert(b.threads[u].f == a.threads[u].f);
            assert forall|i: int| 0 <= i < na && b.threads[u].pc >= plan.loop_hdr_pc implies {
                let r = #[trigger] plan.acc_regs()[i];
                &&& spec_current_f(b.threads[u], r) == Ok(h.acc_words[u][i])
                &&& ideal_reg(
                    b.threads[u],
                    IdealValues { regs: b.ideal_regs[u], words: b.global_ideal },
                    r,
                ) == Some(h.acc_ideals[u][i])
            } by {
                lemma_pf_acc_read(se, plan, g, a, u, i);
            }
        }
    }
    assert(pf_acc_wgmma_inv(se, plan, h, b)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_mma_inv(se, plan, h, b)) by {
        reveal(pf_acc_mma_inv);
    }
}

} // verus!
