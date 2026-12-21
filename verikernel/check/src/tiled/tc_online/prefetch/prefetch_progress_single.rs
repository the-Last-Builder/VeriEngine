//! Single-thread dispatch and the correspondence between sites and collective scopes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_progress_regs::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_epi_scalar::*;
use super::prefetch_step_epi_st::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_tma::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_step_ring::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_collective(plan: &PrefetchPlan, pc: nat) -> bool {
    pc == plan.barsync_pc || pf_is_mma_pc(plan, pc) || pf_is_wgmma_pc(plan, pc) || pf_is_epi_st_pc(
        plan,
        pc,
    )
}

pub(super) open spec fn pf_local(plan: &PrefetchPlan, pc: nat) -> bool {
    pc < plan.ret_pc && !pf_collective(plan, pc)
}

pub(super) proof fn lemma_local_pc(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        pf_local(plan, pc),
        pc > plan.barsync_pc,
    ensures
        pf_is_phase1_pure_pc(plan, pc) || pf_is_phase1_ctrl_pc(plan, pc) || pf_is_phase1_ring_pc(
            plan,
            pc,
        ) || pf_is_epi_tma_single_pc(plan, pc) || pf_is_epi_scalar_pc(plan, pc),
{
    lemma_pf_compute_bounds(se, plan);
}

pub(super) proof fn lemma_single(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_reached(se, p, plan, g, a),
        0 <= t < se.contexts.len(),
        pf_local(plan, a.threads[t].pc),
        pf_at_bulk(plan, a.threads[t].pc) ==> a.pending_stores.len() == 0,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    lemma_pc_bounds(se, p, plan, g, a);
    let pc = a.threads[t].pc;
    if g.phase == 0 {
        let b = lemma_pf_phase0_thread_step(se, p, plan, g, a, t);
        assert(pf_single_step(se, a, b, t));
        (b, g)
    } else {
        lemma_local_pc(se, plan, pc);
        if pf_is_phase1_pure_pc(plan, pc) {
            (lemma_pf_phase1_pure_step(se, p, plan, g, a, t), g)
        } else if pf_is_phase1_ctrl_pc(plan, pc) {
            lemma_pf_phase1_ctrl_step(se, p, plan, g, a, t)
        } else if pf_is_phase1_ring_pc(plan, pc) {
            lemma_memory_regs(se, p, pc);
            assert(pf_load_input(se, p, g, a, t)) by {
                reveal(pf_epi_scalar_inv);
            }
            lemma_pf_phase1_ring_step(se, p, plan, g, a, t)
        } else {
            lemma_store_step(se, p, plan, g, a, t)
        }
    }
}

pub(super) open spec fn pf_unscoped(line: FlatPtxLine) -> bool {
    &&& !line_in_scope(line, CollectiveScope::Warp)
    &&& !line_in_scope(line, CollectiveScope::Warpgroup)
    &&& !line_in_scope(line, CollectiveScope::Block)
    &&& !(line is Ret)
}

proof fn lemma_ordinary_scope(lines: Seq<FlatPtxLine>, ctx: ThreadContext, th: ThreadState)
    requires
        spec_step(lines, ctx, th) is Next,
    ensures
        pf_unscoped(lines[th.pc as int]),
{
}

pub(super) proof fn lemma_single_scope(se: PfStepEnv, sp: PfStepPair, t: int)
    requires
        pf_thread(se, sp.pre, sp.post, t),
    ensures
        0 <= t < se.contexts.len(),
        pf_unscoped(se.lines[sp.pre.threads[t].pc as int]),
{
    reveal(cta_step_single_thread);
    if spec_step(se.lines, se.contexts[t], sp.pre.threads[t]) is Next {
        lemma_ordinary_scope(se.lines, se.contexts[t], sp.pre.threads[t]);
    }
}

pub(super) proof fn lemma_compute_site(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        pf_is_mma_pc(plan, pc) || pf_is_wgmma_pc(plan, pc),
    ensures
        plan.wait_full_pc + 1 < pc < plan.arrive_empty_pc,
        if plan.flavor is WgmmaTmaEpi {
            line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup)
        } else {
            se.lines[pc as int] matches FlatPtxLine::Inst { inst } && (inst is LdMatrixX4B16
                || inst is MmaSyncBf16M16N8K16)
        },
{
    reveal(pf_compute_valid);
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            issue_pcs,
            wgmma_fence_pc,
            wgmma_commit_pc,
            wgmma_wait_pc,
            ..
        } => {
            if pc != wgmma_fence_pc && pc != wgmma_commit_pc && pc != wgmma_wait_pc {
                let k = choose|k: int| 0 <= k < 4 && #[trigger] issue_pcs@[k] == pc;
                assert(wgmma_fence_pc < issue_pcs@[k] < wgmma_commit_pc);
            }
        },
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            if exists|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc {
                let i = choose|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc;
                assert(plan.wait_full_pc + 1 < ld_sites@[i].pc < plan.arrive_empty_pc);
            } else {
                let i = choose|i: int| 0 <= i < 32 && (#[trigger] mma_sites@[i]).pc == pc;
                assert(plan.wait_full_pc + 1 < mma_sites@[i].pc < plan.arrive_empty_pc);
            }
        },
    }
}

pub(super) proof fn lemma_scope(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= t < se.contexts.len(),
    ensures
        ({
            let pc = a.threads[t].pc;
            let line = se.lines[pc as int];
            &&& pc <= plan.ret_pc < se.lines.len()
            &&& (pf_local(plan, pc) <==> pf_unscoped(line))
            &&& (line_in_scope(line, CollectiveScope::Block) <==> pc == plan.barsync_pc)
            &&& (line_in_scope(line, CollectiveScope::Warp) <==> pf_is_mma_pc(plan, pc)
                || pf_is_epi_st_pc(plan, pc))
            &&& (line_in_scope(line, CollectiveScope::Warpgroup) <==> pf_is_wgmma_pc(plan, pc))
        }),
{
    let pc = a.threads[t].pc;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if pf_is_mma_pc(plan, pc) || pf_is_wgmma_pc(plan, pc) {
        lemma_compute_site(se, plan, pc);
    }
    if pf_is_epi_st_pc(plan, pc) {
        lemma_pf_stage_order(se, plan);
        let sts = pf_st_sites(plan);
        let i = choose|i: int| 0 <= i < sts.len() && (#[trigger] sts[i]).pc == pc;
        assert(plan.loop_exit_pc < sts[i].pc < plan.ret_pc);
    }
    if pc == plan.barsync_pc {
        reveal(pf_init_valid);
    } else if pf_local(plan, pc) {
        if pf_at_bulk(plan, pc) {
            lemma_bulk_site(se, p, plan, g, a, t);
        } else {
            let (b, h) = lemma_single(se, p, plan, g, a, t);
            lemma_single_scope(se, PfStepPair { pre: a, post: b }, t);
        }
    }
}

pub(super) proof fn lemma_thread_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_thread(se, sp.pre, sp.post, t),
    ensures
        exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, sp.post),
{
    let a = sp.pre;
    lemma_single_scope(se, sp, t);
    lemma_scope(se, p, plan, g, a, t);
    if pf_at_bulk(plan, a.threads[t].pc) {
        lemma_bulk_empty(se, p, plan, g, sp, t);
    }
    lemma_single(se, p, plan, g, a, t);
}

} // verus!
