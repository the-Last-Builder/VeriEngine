//! Leader progress through issue, commit and the zero-pending bulk wait.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_counts::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_local::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use super::prefetch_sym_file::*;
use super::tma_epi_store::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_pf_after_pack(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_valid(plan, &se.rc.l, se.lines),
    ensures
        forall|i: int|
            0 <= i < pf_cv_sites(plan).len() ==> (#[trigger] pf_cv_sites(plan)[i]).pc
                < plan.flavor->WgmmaTmaEpi_epi_fence_pc,
{
    lemma_pf_stage_order(se, plan);
    assert forall|i: int| 0 <= i < pf_cv_sites(plan).len() implies (#[trigger] pf_cv_sites(
        plan,
    )[i]).pc < plan.flavor->WgmmaTmaEpi_epi_fence_pc by {
        assert(pf_cv_sites(plan)[4 * (i / 4) + i % 4].pc < pf_st_sites(plan)[i / 4].pc);
    }
}

pub(super) proof fn lemma_pf_leader(
    plan: &PrefetchPlan,
    se: PfStepEnv,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_tma_smem_inv(se, plan, g, a),
        0 <= t < 128,
        plan.flavor->WgmmaTmaEpi_epi_br_pc < a.threads[t].pc < plan.flavor->WgmmaTmaEpi_epi_join_pc,
    ensures
        t == 0,
{
    reveal(pf_epi_tma_smem_inv);
}

pub(super) proof fn lemma_pf_bulk_finish(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_epi_entry(se, p, plan, gp.g, sp.pre, 0),
        plan.flavor is WgmmaTmaEpi,
        plan.flavor->WgmmaTmaEpi_epi_br_pc < sp.pre.threads[0].pc < plan.ret_pc,
        pf_single_step(se, sp.pre, sp.post, 0),
        pf_local_post(sp, 0),
        pf_local_ghost(gp),
        sp.post.threads == sp.pre.threads.update(
            0,
            spec_with_pc(sp.pre.threads[0], sp.pre.threads[0].pc + 1),
        ),
        sp.post.packed_regs == sp.pre.packed_regs,
        pf_sym_subsumes(
            plan.sym_at@[sp.pre.threads[0].pc as int],
            plan.sym_at@[sp.pre.threads[0].pc as int + 1],
        ),
        pf_bulk_state(plan, gp.g2, sp.post),
        pf_queue(se.rc, gp.g2, sp.post.pending_stores),
        gp.g.epi_stores_issued <= gp.g2.epi_stores_issued,
    ensures
        pf_ring_successor(se, plan, sp.pre, 0, sp.post, gp.g2),
{
    lemma_pf_epi_entry(se, p, plan, gp.g, sp.pre, 0);
    lemma_pf_stage_order(se, plan);
    lemma_pf_after_pack(se, plan);
    lemma_pf_sym_pc(se, plan, gp, sp, 0);
    lemma_pf_stores(se, plan, gp.g, sp.pre);
    lemma_pf_stores(se, plan, gp.g2, sp.post);
    assert(pf_retired(se.rc, gp.g2, sp.post));
    lemma_pf_local_step(se, p, plan, gp, sp, 0);
    assert(exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, sp.post));
}

proof fn lemma_pf_group_raw(se: PfStepEnv, a: CtaState, commit: bool) -> (b: CtaState)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(a, 128),
        cta_threads_well_formed(a),
        a.threads[0].pc < se.lines.len(),
        se.lines[a.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: if commit {
                KernelInst::BulkCommitGroup
            } else {
                KernelInst::BulkWaitGroup { max_pending: 0, read_only: false }
            },
        }),
        !commit ==> a.pending_stores.len() == 0,
        commit ==> spec_thread_bulk_group(a.next_bulk_group, 0) == 0,
    ensures
        pf_single_step(se, a, b, 0),
        pf_local_post(PfStepPair { pre: a, post: b }, 0),
        b.threads == a.threads.update(0, spec_with_pc(a.threads[0], a.threads[0].pc + 1)),
        b.packed_regs == a.packed_regs,
        b.pending_stores.len() == a.pending_stores.len(),
        if commit {
            &&& spec_thread_bulk_group(b.next_bulk_group, 0) == 1
            &&& forall|i: int|
                0 <= i < a.pending_stores.len() ==> (#[trigger] b.pending_stores[i])
                    == if a.pending_stores[i].issuer == 0 && a.pending_stores[i].group_id is None {
                    PendingTmaStore { group_id: Some(0nat), ..a.pending_stores[i] }
                } else {
                    a.pending_stores[i]
                }
        } else {
            b.next_bulk_group == a.next_bulk_group
        },
{
    let b = if commit {
        lemma_cta_step_bulk_commit(pf_epi_ctx(se), a, 0)
    } else {
        lemma_cta_step_bulk_wait_zero_exists(pf_epi_ctx(se), a, 0)
    };
    reveal(cta_step_single_thread);
    assert(!(spec_step(se.lines, se.contexts[0], a.threads[0]) is Next));
    assert(spec_state_well_formed(a.threads[0]));
    assert(b.packed_regs == a.packed_regs.update(0, b.packed_regs[0]));
    b
}

pub(super) proof fn lemma_pf_group_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_commit_pc || a.threads[t].pc
            == plan.flavor->WgmmaTmaEpi_epi_bulk_wait_pc,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_bulk_wait_pc ==> a.pending_stores.len()
            == 0,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_leader(plan, se, g, a, t);
    let pc = a.threads[0].pc;
    let commit = pc == plan.flavor->WgmmaTmaEpi_epi_commit_pc;
    let sites = plan.flavor->WgmmaTmaEpi_epi_store_sites@;
    lemma_pf_tma_all(sites, pc);
    lemma_pf_tma_all(sites, pc + 1);
    lemma_pf_stores(se, plan, g, a);
    assert(se.lines[pc as int] == (FlatPtxLine::Inst {
        inst: if commit {
            KernelInst::BulkCommitGroup
        } else {
            KernelInst::BulkWaitGroup { max_pending: 0, read_only: false }
        },
    }) && pf_sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[pc as int + 1])) by {
        reveal(pf_epi_valid);
    }
    let b = lemma_pf_group_raw(se, a, commit);
    let h = PrefetchGhost { epi_committed: true, epi_waited: !commit, ..g };
    let gp = PfGhostPair { g, g2: h };
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_queue_update(se.rc, gp, sp);
    if !commit {
        assert forall|k: int|
            0 <= k < plan.lay.n_blks implies #[trigger] g.epi_store_retired[k] by {
            if !g.epi_store_retired[k] {
                assert(exists|i: int|
                    0 <= i < a.pending_stores.len() && (#[trigger] a.pending_stores[i]).smem_addr
                        == pf_epi_blk(&se.rc.l, se.rc.place, se.rc.lay, k as nat));
            }
        }
    }
    lemma_pf_bulk_finish(se, p, plan, gp, sp);
    (b, h)
}

} // verus!
