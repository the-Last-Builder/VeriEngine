//! Phase 0 single-thread dispatch and the branch that selects the barrier initializer.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
pub use super::prefetch_step_phase0_frame::*;
pub use super::prefetch_step_phase0_mbar::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated proof that `init_br_pc` does not control any collective sync scope.
proof fn lemma_pf_init_br_non_collective(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
    ensures
        !branch_controls_scope(se.lines, plan.init_br_pc as int, CollectiveScope::Block),
        !branch_controls_scope(se.lines, plan.init_br_pc as int, CollectiveScope::Warp),
        !branch_controls_scope(se.lines, plan.init_br_pc as int, CollectiveScope::Warpgroup),
{
    hide(pf_sym_subsumes);
    hide(pf_mbar_matches);
    hide(pf_init_slot_present);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let pc = plan.init_br_pc as int;
    reveal(pf_init_valid);
    let jpc = verikernel_model::satisfaction::guards::join(se.lines, pc);
    assert(jpc == plan.init_join_pc as int) by {
        let lbl = choose|lbl: u32|
            se.lines[pc] == (FlatPtxLine::BranchIf {
                pred: plan.init_br_pred,
                negated: true,
                target_label: lbl,
            }) && spec_find_label(se.lines, lbl) == Some(plan.init_join_pc as nat);
        assert(se.lines[pc] == (FlatPtxLine::BranchIf {
            pred: plan.init_br_pred,
            negated: true,
            target_label: lbl,
        }));
        let prev_pc = plan.init_join_pc as int - 1;
        assert(!(se.lines[prev_pc] is Branch)) by {
            if prev_pc > plan.init_fence_pc as int {
                assert(pf_pure_line_ok(
                    &se.rc.l,
                    plan.env,
                    se.lines[prev_pc],
                    plan.sym_at@[prev_pc],
                    plan.sym_at@[prev_pc + 1],
                ));
                reveal(pf_pure_line_ok);
            }
        }
    }
    assert forall|k: int| pc < k < plan.init_join_pc implies !line_in_scope(
        #[trigger] se.lines[k],
        CollectiveScope::Block,
    ) && !line_in_scope(se.lines[k], CollectiveScope::Warp) && !line_in_scope(
        se.lines[k],
        CollectiveScope::Warpgroup,
    ) by {
        if k == plan.init_fence_pc as int {
        } else if k > plan.init_fence_pc as int {
            assert(pf_pure_line_ok(
                &se.rc.l,
                plan.env,
                se.lines[k],
                plan.sym_at@[k],
                plan.sym_at@[k + 1],
            ));
            lemma_pf_pure_not_collective(
                &se.rc.l,
                plan.env,
                se.lines[k],
                plan.sym_at@[k],
                plan.sym_at@[k + 1],
            );
        } else if exists|i: int|
            0 <= i < plan.init_sites@.len() && #[trigger] plan.init_sites@[i].pc == k {
            let i = choose|i: int|
                0 <= i < plan.init_sites@.len() && #[trigger] plan.init_sites@[i].pc == k;
            assert(se.lines[k] matches FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { .. } });
        } else {
            assert(pf_pure_line_ok(
                &se.rc.l,
                plan.env,
                se.lines[k],
                plan.sym_at@[k],
                plan.sym_at@[k + 1],
            ));
            lemma_pf_pure_not_collective(
                &se.rc.l,
                plan.env,
                se.lines[k],
                plan.sym_at@[k],
                plan.sym_at@[k + 1],
            );
        }
    }
}

/// Phase 0 branch at `init_br_pc`.
proof fn lemma_pf_phase0_branch(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 0 && 0 <= t < se.contexts.len() && t < pre.threads.len(),
        pre.threads[t].pc == plan.init_br_pc,
    ensures
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            t,
        ),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p2,
                t,
            ) ==> p2 == post,
        pf_cta_inv(se, plan, g, post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let pc = plan.init_br_pc as int;
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre)
        && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
        == 0 && g.th_iter.len() == se.contexts.len() && g.th_iter[0] == 0 && g.th_iter[t] == 0) by {
        reveal(pf_ctrl_inv);
    }
    assert((plan.init_br_pred.id as int) < plan.sym_at@[pc].p@.len()
        && plan.sym_at@[pc].p@[plan.init_br_pred.id as int] == PfSymPred::IsLeader
        && pf_branch_if_neg(se.lines, pc, plan.init_br_pred, plan.init_join_pc as int)
        && pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1]) && pf_sym_subsumes(
        plan.sym_at@[pc],
        plan.sym_at@[plan.init_join_pc as int],
    ) && (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc > plan.init_br_pc))
        by {
        reveal(pf_init_valid);
    }
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let ac = PfAgreeCtx {
        l: se.rc.l,
        place: se.rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(se.rc, g, t),
    };
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    lemma_pf_agrees_p(&plan.sym_at@[pc], ac, pre.threads[t], iv, plan.init_br_pred);
    let next_pc: nat = if t == 0 {
        (pc + 1) as nat
    } else {
        plan.init_join_pc as nat
    };
    lemma_pf_init_br_non_collective(se, p, plan);
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(pre.threads[t], next_pc)),
        ..pre
    };
    assert(cta_state_shapes(post, se.contexts.len()));
    assert(cta_step_single_thread(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
        t,
    ) && cta_step(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
    ) && forall|p2: CtaState| #[trigger]
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            p2,
            t,
        ) ==> p2 == post) by {
        reveal(cta_step_single_thread);
        reveal(cta_step);
        assert(spec_state_well_formed(pre.threads[t]));
        let lbl = choose|lbl: u32|
            se.lines[pc] == (FlatPtxLine::BranchIf {
                pred: plan.init_br_pred,
                negated: true,
                target_label: lbl,
            }) && spec_find_label(se.lines, lbl) == Some(plan.init_join_pc as nat);
        assert(se.lines[pc] == (FlatPtxLine::BranchIf {
            pred: plan.init_br_pred,
            negated: true,
            target_label: lbl,
        }));
        assert(spec_step(se.lines, se.contexts[t], pre.threads[t]) == StepOutcome::Next(
            spec_with_pc(pre.threads[t], next_pc),
        ));
        assert(spec_step_mem_event(
            se.lines,
            se.contexts[t],
            pre.threads[t],
            pre.events[t].len(),
        ) is None);
        assert(pre.events.update(t, pre.events[t]) =~= pre.events);
        assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
        assert(record_branch_history(
            se.lines,
            pre.block_branch_history,
            t,
            pc as nat,
            t != 0,
            CollectiveScope::Block,
        ) =~= pre.block_branch_history);
        assert(record_branch_history(
            se.lines,
            pre.warp_branch_history,
            t,
            pc as nat,
            t != 0,
            CollectiveScope::Warp,
        ) =~= pre.warp_branch_history);
        assert(record_branch_history(
            se.lines,
            pre.wg_branch_history,
            t,
            pc as nat,
            t != 0,
            CollectiveScope::Warpgroup,
        ) =~= pre.wg_branch_history);
    }
    lemma_cta_step_preserves_well_formed(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
    );
    let gp = PfGhostPair { g, g2: g };
    let sp = PfStepPair { pre, post };
    assert(pf_ctrl_inv(se, plan, g, post)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    assert((se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128 && 1 <= se.rc.lay.n_blks <= 4)
        && (!se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 32) && ((
    plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi())) by {
        reveal(PrefetchLayout::valid);
        reveal(PrefetchPlan::geo_valid);
    }
    assert(forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> (#[trigger] pre.threads[u]).pc <= plan.barsync_pc) by {
        reveal(pf_ctrl_inv);
    }
    assert(forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> (#[trigger] post.threads[u]).pc <= plan.barsync_pc) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_phase0_acc_epi_frame(se, plan, g, sp);
    lemma_pf_events_frame(se, plan, gp, sp);
    post
}

/// Unified Phase 0 single-thread dispatcher (`pc < barsync_pc`).
pub proof fn lemma_pf_phase0_thread_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 0 && 0 <= t < se.contexts.len() && pre.threads[t].pc < plan.barsync_pc,
    ensures
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            t,
        ),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p2,
                t,
            ) ==> p2 == post,
        pf_cta_inv(se, plan, g, post),
{
    assert(cta_state_shapes(pre, se.contexts.len()) && (t > 0 ==> pre.threads[t].pc
        <= plan.init_br_pc || pre.threads[t].pc >= plan.init_join_pc)) by {
        reveal(pf_ctrl_inv);
    }
    let pc = pre.threads[t].pc;
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if pc == plan.init_br_pc {
        lemma_pf_phase0_branch(se, p, plan, g, pre, t)
    } else if pc == plan.init_fence_pc {
        assert(t == 0);
        lemma_pf_phase0_fence(se, p, plan, g, pre)
    } else if exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pc {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pc;
        assert(plan.init_br_pc < pc < plan.init_fence_pc) by {
            reveal(pf_init_valid);
        }
        assert(t == 0);
        lemma_pf_phase0_mbar_init(se, p, plan, g, pre, i)
    } else {
        lemma_pf_phase0_pure(se, p, plan, g, pre, t)
    }
}

} // verus!
