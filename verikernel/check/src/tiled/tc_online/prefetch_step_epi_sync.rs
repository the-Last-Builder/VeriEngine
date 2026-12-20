//! Shared control facts for the proxy fence, barrier arrival and both poll outcomes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_bulk::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_ring_control::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_pf_epi_target(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    target: MbarTarget,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay.is_tma_epi(),
        plan.lay == se.rc.lay,
        0 <= t < se.contexts.len(),
        g.th_iter.len() == se.contexts.len(),
        pf_sym_inv(se, plan, g, a),
        pf_mbar_matches(
            plan.sym_at@[a.threads[t].pc as int],
            target,
            plan.lay.epi_bar_region->Some_0,
            0,
            0,
            0,
        ),
    ensures
        resolve_mbar_target(&se.rc.l, se.rc.place, a.threads[t], target) == Some(
            pf_epi_bar(&se.rc.l, se.rc.place, plan.lay),
        ),
{
    let rc = se.rc;
    lemma_pf_sym_extract(se, plan, g, a, t);
    lemma_pf_resolve_mbar(
        se,
        plan.sym_at@[a.threads[t].pc as int],
        g,
        a.threads[t],
        IdealValues { regs: a.ideal_regs[t], words: a.global_ideal },
        t,
    );
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
}

pub(super) open spec fn pf_sync_changes(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let g = gp.g;
    let h = gp.g2;
    let pc = a.threads[t].pc;
    let f = plan.flavor;
    let wp = f->WgmmaTmaEpi_epi_wait_pc;
    let fp = f->WgmmaTmaEpi_epi_fence_pc;
    let ap = f->WgmmaTmaEpi_epi_arrive_pc;
    let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
    &&& (pc == fp || pc == ap || pc == wp)
    &&& h == (PrefetchGhost {
        epi_fenced: if pc == fp {
            g.epi_fenced.update(t, true)
        } else {
            g.epi_fenced
        },
        ring: PfRingState {
            epi_arrived: g.ring.epi_arrived + if pc == ap {
                1nat
            } else {
                0nat
            },
            ..g.ring
        },
        th_ew_passed: if pc == wp {
            g.th_ew_passed.update(t, h.th_ew_passed[t])
        } else {
            g.th_ew_passed
        },
        ..g
    })
    &&& b.threads == a.threads.update(
        t,
        ThreadState { p: b.threads[t].p, ..spec_with_pc(a.threads[t], pc + 1) },
    )
    &&& (if pc == wp {
        &&& spec_current_p(b.threads[t], f->WgmmaTmaEpi_epi_wait_pred) == Ok(h.th_ew_passed[t])
        &&& b.consumer_cursor == if h.th_ew_passed[t] {
            a.consumer_cursor.update(t, a.consumer_cursor[t].insert(eb, 1nat))
        } else {
            a.consumer_cursor
        }
    } else {
        b.consumer_cursor == a.consumer_cursor
    })
    &&& b.packed_regs == a.packed_regs && b.ideal_regs == a.ideal_regs
    &&& b.events == a.events && b.global_ideal == a.global_ideal
    &&& b.next_bulk_group == a.next_bulk_group && b.pending_stores == a.pending_stores
    &&& b.pending_loads == a.pending_loads && b.pending_wgmmas == a.pending_wgmmas
    &&& pf_ring_history(sp)
    &&& (forall|u: int|
        0 <= u < 128 && u != t ==> (#[trigger] b.vclock[u]) == a.vclock[u] && b.tma_acquired[u]
            == a.tma_acquired[u])
    &&& (forall|x: int, k: nat|
        x != eb ==> (#[trigger] b.barrier_phase_vclock.get((x, k))) == a.barrier_phase_vclock.get(
            (x, k),
        ))
}

pub(super) proof fn lemma_pf_sync_finish(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, t),
        plan.flavor is WgmmaTmaEpi,
        pf_sync_changes(se, plan, gp, sp, t),
        pf_publish_clocks(se.rc, plan, gp, sp),
        forall|w: int, x: int| #[trigger] pf_published(plan, gp, sp, w, x),
        pf_ring_inv(se.rc, gp.g2.ring, sp.post),
        pf_sym_inv(se, plan, gp.g2, sp.post),
    ensures
        pf_cta_inv(se, plan, gp.g2, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let rc = se.rc;
    let g = gp.g;
    let h = gp.g2;
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_after_pack(se, plan);
    assert(g.th_ew_passed.len() == 128) by {
        reveal(pf_ctrl_inv);
    }
    assert forall|u: int| 0 <= u < 128 implies #[trigger] spec_state_well_formed(b.threads[u]) by {
        assert(spec_state_well_formed(a.threads[u]));
    }
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    let key = pf_prev_key(rc, g.ring);
    assert(key.0 != eb) by {
        reveal(PrefetchLayout::valid);
        lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
        let si = ((g.ring.cons_k - 1) as nat) % (rc.lay.stages as nat);
        assert(si < rc.lay.stages && pf_empty_bar(&rc.l, rc.place, rc.lay, si) != eb);
    }
    assert(b.barrier_phase_vclock.get((key.0, key.1)) == a.barrier_phase_vclock.get(
        (key.0, key.1),
    ));
    assert(h.th_ew_passed.len() == 128);
    assert(cta_threads_well_formed(b));
    assert(pf_epi_mem_frame(rc, sp));
    assert forall|u: int| 0 <= u < 128 implies {
        let old = a.threads[u];
        let new = #[trigger] b.threads[u];
        &&& new.f == old.f
        &&& (new.pc == old.pc || plan.loop_exit_pc <= old.pc < new.pc <= plan.ret_pc)
        &&& (old.pc < plan.loop_exit_pc ==> new.p == old.p && b.tma_acquired[u] == a.tma_acquired[u]
            && b.vclock[u] == a.vclock[u])
        &&& forall|mb: int|
            mb != eb ==> (#[trigger] b.consumer_cursor[u].get(mb)) == a.consumer_cursor[u].get(mb)
    } by {
        if u != t {
            assert(b.vclock[u] == a.vclock[u]);
        }
    }
    assert(pf_epi_progress(se, plan, gp, sp));
    if a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc {
        assert((if a.consumer_cursor[t].dom().contains(eb) {
            a.consumer_cursor[t][eb]
        } else {
            0nat
        }) == 0) by {
            reveal(pf_epi_tma_smem_inv);
        }
    }
    assert(pf_one_stage(se, plan, gp, sp, t));
    lemma_pf_no_issue(se, plan, gp, sp);
    lemma_pf_tma_finish(se, p, plan, gp, sp, t);
}

} // verus!
