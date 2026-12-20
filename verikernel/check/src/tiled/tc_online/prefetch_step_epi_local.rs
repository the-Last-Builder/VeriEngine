//! Frame for register conversions and leader bulk operations.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_local_post(sp: PfStepPair, t: int) -> bool {
    let a = sp.pre;
    let b = sp.post;
    let th = a.threads[t];
    let next = b.threads[t];
    &&& next.pc == th.pc + 1 && next.rd == th.rd && next.p == th.p && next.f == th.f && next.mem
        == th.mem
    &&& b == (CtaState {
        threads: a.threads.update(t, next),
        packed_regs: a.packed_regs.update(t, b.packed_regs[t]),
        wgmma_unfenced_f: b.wgmma_unfenced_f,
        wgmma_unfenced_r: b.wgmma_unfenced_r,
        vclock: b.vclock,
        pending_stores: b.pending_stores,
        next_bulk_group: b.next_bulk_group,
        ..a
    })
    &&& (b.vclock == a.vclock || b.vclock == a.vclock.update(t, vclock_tick(a.vclock[t], t)))
    &&& b.wgmma_unfenced_f.len() == 1 && b.wgmma_unfenced_r.len() == 1
    &&& spec_state_well_formed(next)
}

pub(super) open spec fn pf_local_ghost(gp: PfGhostPair) -> bool {
    let h = gp.g2;
    h == (PrefetchGhost {
        epi_stores_issued: h.epi_stores_issued,
        epi_committed: h.epi_committed,
        epi_waited: h.epi_waited,
        ..gp.g
    })
}

pub(super) proof fn lemma_pf_sym_pc(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_sym_inv(se, plan, gp.g, sp.pre),
        gp.g2.th_iter == gp.g.th_iter,
        gp.g2.acc_steps == gp.g.acc_steps,
        gp.g2.acc_words == gp.g.acc_words,
        gp.g2.acc_ideals == gp.g.acc_ideals,
        sp.post.ideal_regs == sp.pre.ideal_regs,
        sp.post.threads == sp.pre.threads.update(
            t,
            spec_with_pc(sp.pre.threads[t], sp.pre.threads[t].pc + 1),
        ),
        0 <= t < sp.pre.threads.len() == se.rc.lay.num_threads,
        pf_sym_subsumes(
            plan.sym_at@[sp.pre.threads[t].pc as int],
            plan.sym_at@[sp.pre.threads[t].pc as int + 1],
        ),
    ensures
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
}

pub(super) proof fn lemma_pf_local_frame(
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
        sp.pre.threads[t].pc < plan.ret_pc,
        pf_local_post(sp, t),
        pf_local_ghost(gp),
    ensures
        pf_no_write(gp, sp),
        pf_epi_progress(se, plan, gp, sp),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pf_epi_entry(se, p, plan, gp.g, a, t);
    assert(gp.g.th_ew_passed.len() == 128) by {
        reveal(pf_ctrl_inv);
    }
    assert(cta_state_shapes(b, 128));
    assert forall|u: int| 0 <= u < 128 implies #[trigger] spec_state_well_formed(b.threads[u]) by {
        assert(spec_state_well_formed(a.threads[u]));
    }
    lemma_pf_ring_frame(se.rc, gp.g.ring, a, b);
}

pub(super) proof fn lemma_pf_local_step(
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
        sp.pre.threads[t].pc < plan.ret_pc,
        sp.pre.threads[t].pc < plan.flavor->WgmmaTmaEpi_epi_fence_pc || sp.pre.threads[t].pc
            > plan.flavor->WgmmaTmaEpi_epi_br_pc,
        pf_local_post(sp, t),
        pf_local_ghost(gp),
        pf_sym_inv(se, plan, gp.g2, sp.post),
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
        pf_unwritten_regs(se, sp, t),
        forall|sc: int|
            0 <= sc < pf_st_sites(plan).len() ==> (#[trigger] pf_st_sites(plan)[sc]).pc
                != sp.pre.threads[t].pc,
        forall|i: int|
            0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc
                == sp.pre.threads[t].pc ==> pf_packed_pair(
                se,
                gp.g2,
                sp.post,
                t,
                pf_cv_sites(plan)[i],
                i,
            ),
    ensures
        pf_cta_inv(se, plan, gp.g2, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pf_epi_entry(se, p, plan, gp.g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_local_frame(se, p, plan, gp, sp, t);
    assert(pf_publish_clocks(se.rc, plan, gp, sp));
    lemma_pf_kept_causal(plan, gp, sp);
    assert(pf_one_stage(se, plan, gp, sp, t));
    lemma_pf_tma_finish(se, p, plan, gp, sp, t);
}

} // verus!
