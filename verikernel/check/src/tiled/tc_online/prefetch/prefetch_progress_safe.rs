//! Fault freedom for every poised thread and every converged collective.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_wgmma::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_compute_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        pf_is_mma_pc(plan, a.threads[0].pc) || pf_is_wgmma_pc(plan, a.threads[0].pc),
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] a.threads[t]).pc == a.threads[0].pc,
    ensures
        pf_step(se, a, b),
        plan.flavor is MmaScalarEpi ==> pf_warp(se, a, b, 0, a.threads[0].pc),
        plan.flavor is WgmmaTmaEpi ==> pf_group(se, a, b, 0, a.threads[0].pc),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_compute_site(se, plan, a.threads[0].pc);
    if plan.flavor is MmaScalarEpi {
        lemma_pf_phase1_mma_step(se, p, plan, g, a).0
    } else {
        lemma_pf_phase1_wgmma_step(se, p, plan, g, a).0
    }
}

proof fn lemma_warp_safe(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= w,
        32 * w + 32 <= se.contexts.len(),
        line_in_scope(se.lines[a.threads[32 * w].pc as int], CollectiveScope::Warp),
        pf_converged(a, w, a.threads[32 * w].pc),
    ensures
        pf_warp(se, a, b, w, a.threads[32 * w].pc),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_scope(se, p, plan, g, a, 32 * w);
    if plan.flavor is MmaScalarEpi {
        assert(w == 0);
        assert forall|t: int| 0 <= t < 32 implies (#[trigger] a.threads[t]).pc
            == a.threads[0].pc by {
            assert(a.threads[32 * w + t].pc == a.threads[0].pc);
        }
        lemma_compute_step(se, p, plan, g, a)
    } else {
        lemma_matrix_step(se, p, plan, g, a, w)
    }
}

proof fn lemma_bulk_limit(se: PfStepEnv, p: &KernelProgram, pc: nat)
    requires
        program_valid(p, &se.rc.l),
        se.lines == kernel_lines(p),
        pc < se.lines.len(),
    ensures
        se.lines[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { max_pending, .. },
        } ==> max_pending <= 7,
{
    assert(se.lines[pc as int] == kernel_lines(p)[pc as int]);
}

proof fn lemma_threads_safe(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_reached(se, p, plan, g, a),
    ensures
        ({
            let rc = se.rc;
            let n = se.contexts.len();
            forall|t: int|
                0 <= t < n ==> {
                    let th = #[trigger] a.threads[t];
                    &&& th.pc < se.lines.len() && spec_state_well_formed(th)
                    &&& match se.lines[th.pc as int] {
                        FlatPtxLine::Ret => true,
                        line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                            line,
                            CollectiveScope::Warp,
                        ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                        FlatPtxLine::Inst {
                            inst: KernelInst::BulkWaitGroup { max_pending, .. },
                        } => max_pending <= 7,
                        _ => exists|b: CtaState| #[trigger]
                            cta_step_single_thread(
                                &rc.s,
                                &rc.l,
                                &rc.inp,
                                rc.place,
                                se.lines,
                                se.contexts,
                                a,
                                b,
                                t,
                            ),
                    }
                }
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] a.threads[t];
        &&& th.pc < se.lines.len() && spec_state_well_formed(th)
        &&& match se.lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => max_pending
                <= 7,
            _ => exists|b: CtaState| #[trigger]
                cta_step_single_thread(
                    &rc.s,
                    &rc.l,
                    &rc.inp,
                    rc.place,
                    se.lines,
                    se.contexts,
                    a,
                    b,
                    t,
                ),
        }
    } by {
        lemma_scope(se, p, plan, g, a, t);
        assert(spec_state_well_formed(a.threads[t]));
        let pc = a.threads[t].pc;
        if pf_at_bulk(plan, pc) {
            lemma_bulk_site(se, p, plan, g, a, t);
        } else if pf_local(plan, pc) {
            let (b, h) = lemma_single(se, p, plan, g, a, t);
            assert(cta_step_single_thread(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                se.lines,
                se.contexts,
                a,
                b,
                t,
            ));
            if let FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } =
                se.lines[pc as int] {
                lemma_bulk_limit(se, p, pc);
            }
        }
    }
}

proof fn lemma_warps_safe(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_reached(se, p, plan, g, a),
    ensures
        ({
            let rc = se.rc;
            let n = se.contexts.len();
            forall|w: int|
                0 <= w && 32 * w + 32 <= n ==> {
                    let pc = (#[trigger] a.threads[32 * w]).pc;
                    (pc < se.lines.len() && line_in_scope(
                        se.lines[pc as int],
                        CollectiveScope::Warp,
                    ) && (forall|lane: int|
                        0 <= lane < 32 ==> (#[trigger] a.threads[32 * w + lane]).pc == pc))
                        ==> exists|b: CtaState| #[trigger]
                        cta_step_warp(
                            &rc.l,
                            se.svc,
                            se.c,
                            rc.place,
                            se.lines,
                            se.contexts,
                            a,
                            b,
                            w,
                            pc,
                        )
                }
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    assert forall|w: int| 0 <= w && 32 * w + 32 <= n implies {
        let pc = (#[trigger] a.threads[32 * w]).pc;
        (pc < se.lines.len() && line_in_scope(se.lines[pc as int], CollectiveScope::Warp) && (
        forall|lane: int| 0 <= lane < 32 ==> (#[trigger] a.threads[32 * w + lane]).pc == pc))
            ==> exists|b: CtaState| #[trigger]
            cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, a, b, w, pc)
    } by {
        let pc = a.threads[32 * w].pc;
        if line_in_scope(se.lines[pc as int], CollectiveScope::Warp) && pf_converged(a, w, pc) {
            let b = lemma_warp_safe(se, p, plan, g, a, w);
            assert(cta_step_warp(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                a,
                b,
                w,
                pc,
            ));
        }
    }
}

proof fn lemma_groups_safe(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_reached(se, p, plan, g, a),
    ensures
        ({
            let rc = se.rc;
            let n = se.contexts.len();
            forall|w: int|
                0 <= w && 128 * w + 128 <= n ==> {
                    let pc = (#[trigger] a.threads[128 * w]).pc;
                    (pc < se.lines.len() && line_in_scope(
                        se.lines[pc as int],
                        CollectiveScope::Warpgroup,
                    ) && (forall|t: int|
                        0 <= t < 128 ==> (#[trigger] a.threads[128 * w + t]).pc == pc)) ==> exists|
                        b: CtaState,
                    | #[trigger]
                        cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, a, b, w, pc)
                }
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    assert forall|w: int| 0 <= w && 128 * w + 128 <= n implies {
        let pc = (#[trigger] a.threads[128 * w]).pc;
        (pc < se.lines.len() && line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup) && (
        forall|t: int| 0 <= t < 128 ==> (#[trigger] a.threads[128 * w + t]).pc == pc)) ==> exists|
            b: CtaState,
        | #[trigger]
            cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, a, b, w, pc)
    } by {
        assert(w == 0 && n == 128);
        let pc = a.threads[0].pc;
        lemma_scope(se, p, plan, g, a, 0);
        if line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup) && (forall|t: int|
            0 <= t < 128 ==> (#[trigger] a.threads[128 * w + t]).pc == pc) {
            assert forall|t: int| 0 <= t < n implies (#[trigger] a.threads[t]).pc == pc by {
                assert(a.threads[128 * w + t].pc == pc);
            }
            let b = lemma_compute_step(se, p, plan, g, a);
            assert(cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, a, b, 0, pc));
        }
    }
}

pub(super) proof fn lemma_safe(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_reached(se, p, plan, g, a),
    ensures
        cta_state_safe(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            a,
        ),
{
    let rc = se.rc;
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_threads_safe(se, p, plan, g, a);
    lemma_warps_safe(se, p, plan, g, a);
    lemma_groups_safe(se, p, plan, g, a);
    let pc = a.threads[0].pc;
    lemma_scope(se, p, plan, g, a, 0);
    if forall|t: int| 0 <= t < n ==> (#[trigger] a.threads[t]).pc == pc {
        if pc == plan.barsync_pc {
            assert forall|t: int| 0 <= t < n implies (#[trigger] a.bar_epoch[t]) == a.bar_epoch[0]
                && a.block_branch_history[t] == a.block_branch_history[0] by {
                assert(a.threads[t].pc == pc);
            }
        }
    }
    reveal(cta_state_safe);
}

} // verus!
