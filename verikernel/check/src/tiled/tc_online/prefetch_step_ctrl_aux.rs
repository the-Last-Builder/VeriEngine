//! Control-flow core primitives for Phase-1 branches and jumps:
//! `pf_cons_laps_done` step identity, `BranchIf` / `Branch` single-thread step
//! extraction & existence, and static `branch_controls_scope` classification.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The selected thread can take this CTA step and has a unique successor.
pub open spec fn pf_single_step(se: PfStepEnv, pre: CtaState, post: CtaState, t: int) -> bool {
    let rc = se.rc;
    &&& cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, post, t)
    &&& cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post)
    &&& (forall|p2: CtaState| #[trigger]
        cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, p2, t)
            ==> p2 == post)
}

/// Pure instructions and branches leave pending stores untouched.
pub(super) proof fn lemma_pf_step_wf(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    next: PfSymFile,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        0 <= t < se.contexts.len(),
        cta_state_shapes(sp.pre, se.contexts.len()),
        cta_threads_well_formed(sp.pre),
        sp.pre.threads[t].pc < se.lines.len(),
        ({
            let pc = sp.pre.threads[t].pc as int;
            se.lines[pc] is Branch || se.lines[pc] is BranchIf || pf_pure_line_ok(
                &se.rc.l,
                plan.env,
                se.lines[pc],
                plan.sym_at@[pc],
                next,
            )
        }),
        pf_single_step(se, sp.pre, sp.post, t),
    ensures
        cta_threads_well_formed(sp.post),
{
    let pre0 = CtaState { pending_stores: Seq::empty(), ..sp.pre };
    let post0 = CtaState { pending_stores: Seq::empty(), ..sp.post };
    assert(cta_threads_well_formed(pre0)) by {
        assert(pre0.threads == sp.pre.threads && pre0.pending_wgmmas == sp.pre.pending_wgmmas);
    }
    let rc = se.rc;
    let (ls, ctx) = (se.lines, se.contexts);
    assert(cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, ls, ctx, pre0, post0)) by {
        reveal(pf_pure_line_ok);
        reveal(cta_step_single_thread);
        reveal(cta_step);
        assert(cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, ls, ctx, pre0, post0, t));
    }
    let (s, l, inp, place) = (&rc.s, &rc.l, &rc.inp, rc.place);
    lemma_cta_step_preserves_well_formed(s, l, inp, se.svc, se.c, place, ls, ctx, pre0, post0);
    assert(post0.threads == sp.post.threads && post0.pending_wgmmas == sp.post.pending_wgmmas);
}

/// Arithmetic identity: `pf_cons_laps_done(k + 1, stgs, si)` increments by `1` iff `si == k % stgs`.
pub proof fn lemma_pf_cons_laps_done_step(k: nat, stgs: nat, si: nat)
    requires
        stgs > 0 && si < stgs,
    ensures
        pf_cons_laps_done(k + 1, stgs, si) == pf_cons_laps_done(k, stgs, si) + (if si == k % stgs {
            1nat
        } else {
            0nat
        }),
{
    let q = k / stgs;
    let r = k % stgs;
    lemma_fundamental_div_mod(k as int, stgs as int);
    if r + 1 < stgs {
        lemma_fundamental_div_mod_converse((k + 1) as int, stgs as int, q as int, (r + 1) as int);
    } else {
        assert(r + 1 == stgs);
        assert((k + 1) as int == (stgs as int) * ((q + 1) as int) + 0) by (nonlinear_arith)
            requires
                k as int == (stgs as int) * (q as int) + (r as int),
                r + 1 == stgs,
        ;
        lemma_fundamental_div_mod_converse((k + 1) as int, stgs as int, (q + 1) as int, 0);
    }
}

/// Parameters of a conditional branch.
pub ghost struct PfBrIfSite {
    pub t: int,
    pub pred: Pred,
    pub target_pc: nat,
    pub val: bool,
}

/// At loop exit, the exiting thread is past the wait for the terminal consumer index.
pub open spec fn pf_branch_ghost(
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pc: nat,
    next: nat,
) -> PrefetchGhost {
    if pc == plan.loop_br_pc && next == plan.loop_exit_pc {
        PrefetchGhost { ring: PfRingState { cur_waited_full: true, ..g.ring }, ..g }
    } else {
        g
    }
}

/// Conditional branches record their outcome at each affected scope.
pub open spec fn pf_branch_if_post(se: PfStepEnv, pre: CtaState, br: PfBrIfSite) -> CtaState {
    let th = pre.threads[br.t];
    let pc = th.pc;
    let taken = !br.val;
    let next_pc = if taken {
        br.target_pc
    } else {
        pc + 1
    };
    let next_warp = if branch_controls_scope(se.lines, pc as int, CollectiveScope::Warp) {
        pre.warp_branch_history.update(br.t, pre.warp_branch_history[br.t].push((pc, taken)))
    } else {
        pre.warp_branch_history
    };
    let next_wg = if branch_controls_scope(se.lines, pc as int, CollectiveScope::Warpgroup) {
        pre.wg_branch_history.update(br.t, pre.wg_branch_history[br.t].push((pc, taken)))
    } else {
        pre.wg_branch_history
    };
    CtaState {
        threads: pre.threads.update(br.t, spec_with_pc(th, next_pc)),
        warp_branch_history: next_warp,
        wg_branch_history: next_wg,
        ..pre
    }
}

/// Core single-thread `BranchIf { pred, negated: true, target_label }` step extraction & existence.
pub proof fn lemma_pf_branch_if_core(se: PfStepEnv, pre: CtaState, br: PfBrIfSite) -> (post:
    CtaState)
    requires
        pf_step_env_ok(se),
        0 <= br.t < se.contexts.len(),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads[br.t].pc < se.lines.len(),
        pf_branch_if_neg(se.lines, pre.threads[br.t].pc as int, br.pred, br.target_pc as int),
        spec_current_p(pre.threads[br.t], br.pred) == Ok(br.val),
        !branch_controls_scope(se.lines, pre.threads[br.t].pc as int, CollectiveScope::Block),
    ensures
        post == pf_branch_if_post(se, pre, br),
        cta_state_shapes(post, se.contexts.len()),
        pf_single_step(se, pre, post, br.t),
{
    let th = pre.threads[br.t];
    let pc = th.pc;
    let next_pc = if !br.val {
        br.target_pc
    } else {
        pc + 1
    };
    let post = pf_branch_if_post(se, pre, br);
    assert(pre.events.update(br.t, pre.events[br.t]) =~= pre.events);
    assert(pre.ideal_regs.update(br.t, pre.ideal_regs[br.t]) =~= pre.ideal_regs);
    assert(cta_state_shapes(post, se.contexts.len()));
    assert(pf_single_step(se, pre, post, br.t)) by {
        reveal(cta_step);
        reveal(cta_step_single_thread);
        let lbl = se.lines[pc as int]->BranchIf_target_label;
        assert(se.lines[pc as int] == (FlatPtxLine::BranchIf {
            pred: br.pred,
            negated: true,
            target_label: lbl,
        }));
        assert(spec_step(se.lines, se.contexts[br.t], th) == StepOutcome::Next(
            spec_with_pc(th, next_pc),
        ));
        assert(spec_step_mem_event(
            se.lines,
            se.contexts[br.t],
            th,
            pre.events[br.t].len(),
        ) is None);
    }
    post
}

/// Core single-thread unconditional `Branch { target_label }` step extraction & existence.
pub proof fn lemma_pf_branch_core(
    se: PfStepEnv,
    pre: CtaState,
    t: int,
    lbl: u32,
    target_pc: nat,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        0 <= t < se.contexts.len(),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads[t].pc < se.lines.len(),
        se.lines[pre.threads[t].pc as int] == (FlatPtxLine::Branch { target_label: lbl }),
        spec_find_label(se.lines, lbl) == Some(target_pc),
    ensures
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], target_pc)),
            ..pre
        }),
        cta_state_shapes(post, se.contexts.len()),
        pf_single_step(se, pre, post, t),
{
    let th = pre.threads[t];
    let post = CtaState { threads: pre.threads.update(t, spec_with_pc(th, target_pc)), ..pre };
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(cta_state_shapes(post, se.contexts.len()));
    assert(pf_single_step(se, pre, post, t)) by {
        reveal(cta_step);
        reveal(cta_step_single_thread);
        assert(spec_step(se.lines, se.contexts[t], th) == StepOutcome::Next(
            spec_with_pc(th, target_pc),
        ));
        assert(spec_step_mem_event(se.lines, se.contexts[t], th, pre.events[t].len()) is None);
    }
    post
}

pub open spec fn pf_local_branch(lines: Seq<FlatPtxLine>, pc: int) -> bool {
    &&& !branch_controls_scope(lines, pc, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, pc, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, pc, CollectiveScope::Warpgroup)
}

/// Any backward `BranchIf` (`target <= bpc`) trivially controls no collective scope.
pub proof fn lemma_pf_retry_non_coll(lines: Seq<FlatPtxLine>, bpc: int, lbl: u32, target: nat)
    requires
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf && lines[bpc]->BranchIf_target_label == lbl,
        spec_find_label(lines, lbl) == Some(target),
        target <= bpc,
    ensures
        pf_local_branch(lines, bpc),
{
    assert(guards::join(lines, bpc) == bpc);
}

/// No unconditional jump or collective instruction occurs in a leader-only region.
spec fn pf_local_line(line: FlatPtxLine) -> bool {
    &&& !(line is Branch)
    &&& !line_in_scope(line, CollectiveScope::Block)
    &&& !line_in_scope(line, CollectiveScope::Warp)
    &&& !line_in_scope(line, CollectiveScope::Warpgroup)
}

proof fn lemma_pf_local_pure(se: PfStepEnv, plan: &PrefetchPlan, k: int)
    requires
        pf_pure_line_ok(&se.rc.l, plan.env, se.lines[k], plan.sym_at@[k], plan.sym_at@[k + 1]),
    ensures
        pf_local_line(se.lines[k]),
{
    reveal(pf_pure_line_ok);
    lemma_pf_pure_not_collective(
        &se.rc.l,
        plan.env,
        se.lines[k],
        plan.sym_at@[k],
        plan.sym_at@[k + 1],
    );
}

proof fn lemma_pf_local_branch(lines: Seq<FlatPtxLine>, bpc: int, pred: Pred, jpc: int)
    requires
        0 <= bpc < jpc < lines.len(),
        pf_branch_if_neg(lines, bpc, pred, jpc),
        forall|k: int| bpc < k < jpc ==> pf_local_line(#[trigger] lines[k]),
    ensures
        pf_local_branch(lines, bpc),
{
    let lbl = choose|lbl: u32|
        lines[bpc] == (FlatPtxLine::BranchIf { pred, negated: true, target_label: lbl })
            && spec_find_label(lines, lbl) == Some(jpc as nat);
    assert(lines[bpc] == (FlatPtxLine::BranchIf { pred, negated: true, target_label: lbl }));
    assert(!(lines[jpc - 1] is Branch));
    assert(guards::join(lines, bpc) == jpc);
}

/// The prologue contains only loads, transaction arrivals and pure instructions.
proof fn lemma_pf_pro_br_non_coll(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
    ensures
        pf_local_branch(se.lines, plan.pro_br_pc as int),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let bpc = plan.pro_br_pc as int;
    let jpc = plan.pro_join_pc as int;
    assert(pf_branch_if_neg(se.lines, bpc, plan.pro_br_pred, jpc)) by {
        reveal(pf_pro_valid);
    }
    assert forall|k: int| bpc < k < jpc implies pf_local_line(#[trigger] se.lines[k]) by {
        assert((se.lines[k] matches FlatPtxLine::Inst { inst: KernelInst::TmaLoadG2S { .. } }) || (
        se.lines[k] matches FlatPtxLine::Inst { inst: KernelInst::MbarrierArriveExpectTx { .. } })
            || pf_pure_line_ok(
            &se.rc.l,
            plan.env,
            se.lines[k],
            plan.sym_at@[k],
            plan.sym_at@[k + 1],
        )) by {
            reveal(pf_pro_valid);
            if exists|i: int|
                0 <= i < plan.pro_slots@.len() && (plan.pro_slots@[i].a_pc == k
                    || plan.pro_slots@[i].b_pc == k || plan.pro_slots@[i].expect_pc == k) {
                let i = choose|i: int|
                    0 <= i < plan.pro_slots@.len() && (plan.pro_slots@[i].a_pc == k
                        || plan.pro_slots@[i].b_pc == k || plan.pro_slots@[i].expect_pc == k);
                assert(plan.pro_slots@[i].slot == i as u32);
            }
        }
        if pf_pure_line_ok(&se.rc.l, plan.env, se.lines[k], plan.sym_at@[k], plan.sym_at@[k + 1]) {
            lemma_pf_local_pure(se, plan, k);
        }
    }
    lemma_pf_local_branch(se.lines, bpc, plan.pro_br_pred, jpc);
}

/// `prod.outer_br_pc` and `prod.inner_br_pc` control no collective scope.
proof fn lemma_pf_prod_br_non_coll(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, bpc: int)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        bpc == plan.prod.outer_br_pc as int || bpc == plan.prod.inner_br_pc as int,
    ensures
        pf_local_branch(se.lines, bpc),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let lines = se.lines;
    let pr = plan.prod;
    reveal(pf_loop_ctrl_valid);
    let (pred, jpc) = if bpc == pr.outer_br_pc as int {
        (pr.outer_pred, pr.outer_join_pc as int)
    } else {
        (pr.inner_pred, pr.inner_join_pc as int)
    };
    assert forall|k: int| bpc < k < jpc implies pf_local_line(#[trigger] lines[k]) by {
        if k != pr.inner_br_pc && k != pr.wait_empty_lbl_pc && k != pr.wait_empty_pc && k
            != pr.wait_empty_pc + 1 && k != pr.a_pc && k != pr.b_pc && k != pr.expect_pc {
            lemma_pf_local_pure(se, plan, k);
        }
    }
    lemma_pf_local_branch(lines, bpc, pred, jpc);
}

/// Hopper `epi_br_pc` controls no collective scope.
proof fn lemma_pf_epi_br_non_coll(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, bpc: int)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi { epi_br_pc, .. } => bpc == epi_br_pc as int,
            _ => false,
        },
    ensures
        pf_local_branch(se.lines, bpc),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let lines = se.lines;
    if let PrefetchFlavor::WgmmaTmaEpi {
        epi_br_pred,
        epi_store_sites,
        epi_commit_pc,
        epi_bulk_wait_pc,
        epi_join_pc,
        ..
    } = plan.flavor {
        reveal(pf_epi_valid);
        let jpc = epi_join_pc as int;
        assert forall|k: int| bpc < k < jpc implies pf_local_line(#[trigger] lines[k]) by {
            if k != epi_commit_pc && k != epi_bulk_wait_pc && !(exists|blk: int|
                0 <= blk < epi_store_sites@.len() && #[trigger] epi_store_sites@[blk].pc == k) {
                lemma_pf_local_pure(se, plan, k);
            }
        }
        lemma_pf_local_branch(lines, bpc, epi_br_pred, jpc);
    }
}

/// All 4 Phase-1 forward leader/has-more branches control NO collective scope.
pub proof fn lemma_pf_fwd_branch_non_coll(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    bpc: int,
)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        bpc == plan.pro_br_pc as int || bpc == plan.prod.outer_br_pc as int || bpc
            == plan.prod.inner_br_pc as int || match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi { epi_br_pc, .. } => bpc == epi_br_pc as int,
            _ => false,
        },
    ensures
        pf_local_branch(se.lines, bpc),
{
    if bpc == plan.pro_br_pc as int {
        lemma_pf_pro_br_non_coll(se, p, plan);
    } else if bpc == plan.prod.outer_br_pc as int || bpc == plan.prod.inner_br_pc as int {
        lemma_pf_prod_br_non_coll(se, p, plan, bpc);
    } else {
        lemma_pf_epi_br_non_coll(se, p, plan, bpc);
    }
}

/// `loop_br_pc` never controls `CollectiveScope::Block` (no `BarSync` inside the K-loop).
pub proof fn lemma_pf_loop_br_not_block(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
    ensures
        !branch_controls_scope(se.lines, plan.loop_br_pc as int, CollectiveScope::Block),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let lines = se.lines;
    let bpc = plan.loop_br_pc as int;
    let jpc = plan.loop_exit_pc as int;
    assert(guards::join(lines, bpc) == jpc) by {
        reveal(pf_loop_ctrl_valid);
        let lbl = lines[bpc]->BranchIf_target_label;
        let hlbl = lines[plan.loop_hdr_pc as int]->Label_id;
        assert(spec_find_label(lines, lbl) == Some(jpc as nat));
        assert(lines[jpc - 1] == (FlatPtxLine::Branch { target_label: hlbl }));
        assert(spec_find_label(lines, hlbl) == Some(plan.loop_hdr_pc as nat));
    }
    assert forall|k: int| bpc < k < jpc implies !line_in_scope(
        #[trigger] lines[k],
        CollectiveScope::Block,
    ) by {
        let pr = plan.prod;
        if k < plan.wait_full_pc as int + 2 || k >= plan.arrive_empty_pc as int {
            reveal(pf_loop_ctrl_valid);
            if k == pr.outer_br_pc as int || k == pr.inner_br_pc as int || k
                == pr.wait_empty_lbl_pc as int || k == pr.wait_empty_pc as int || k
                == pr.wait_empty_pc as int + 1 || k == pr.a_pc as int || k == pr.b_pc as int || k
                == pr.expect_pc as int || k == plan.wait_full_lbl_pc as int || k
                == plan.wait_full_pc as int || k == plan.wait_full_pc as int + 1 || k
                == plan.arrive_empty_pc as int || k == plan.loop_back_pc as int {
            } else {
                lemma_pf_local_pure(se, plan, k);
            }
        } else {
            reveal(pf_compute_valid);
            match plan.flavor {
                PrefetchFlavor::WgmmaTmaEpi {
                    wgmma_fence_pc,
                    issue_pcs,
                    wgmma_commit_pc,
                    wgmma_wait_pc,
                    ..
                } => {
                    if k == wgmma_fence_pc as int || k == wgmma_commit_pc as int || k
                        == wgmma_wait_pc as int || exists|ks: int|
                        0 <= ks < 4 && #[trigger] issue_pcs@[ks] == k {
                    } else {
                        lemma_pf_local_pure(se, plan, k);
                    }
                },
                PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
                    if (exists|i: int| 0 <= i < 16 && #[trigger] ld_sites@[i].pc == k) || (exists|
                        i: int,
                    |
                        0 <= i < 32 && #[trigger] mma_sites@[i].pc == k) {
                    } else {
                        lemma_pf_local_pure(se, plan, k);
                    }
                },
            }
        }
    }
}

} // verus!
