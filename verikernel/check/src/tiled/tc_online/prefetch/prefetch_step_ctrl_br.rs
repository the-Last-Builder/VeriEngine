//! Resolve and prove the eight conditional control steps in phase one.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Both control instructions update only the PC and possibly the branch histories.
/// The loop backedge advances a thread, and the first loop exit changes the wait flag.
pub(super) open spec fn pf_ctrl_update(
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
) -> bool {
    let pc1 = sp.pre.threads[t].pc;
    let pc2 = sp.post.threads[t].pc;
    &&& sp.post == (CtaState {
        threads: sp.pre.threads.update(t, spec_with_pc(sp.pre.threads[t], pc2)),
        warp_branch_history: sp.post.warp_branch_history,
        wg_branch_history: sp.post.wg_branch_history,
        ..sp.pre
    })
    &&& gp.g2 == (PrefetchGhost {
        ring: PfRingState { cur_waited_full: gp.g2.ring.cur_waited_full, ..gp.g.ring },
        th_iter: gp.g2.th_iter,
        th_wf_passed: gp.g2.th_wf_passed,
        ..gp.g
    })
    &&& ((pc1 <= plan.loop_back_pc && pc2 <= plan.loop_exit_pc) || match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            epi_wait_lbl_pc,
            epi_wait_pc,
            epi_br_pc,
            epi_join_pc,
            ..
        } => {
            ||| pc1 == epi_wait_pc + 1 && pc2 == if gp.g.th_ew_passed[t] {
                epi_wait_pc + 2
            } else {
                epi_wait_lbl_pc as int
            }
            ||| pc1 == epi_br_pc && pc2 == if t == 0 {
                epi_br_pc + 1
            } else {
                epi_join_pc as int
            }
        },
        _ => false,
    })
}

spec fn pf_branch_edges(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pc: nat,
    pred: Pred,
    target: usize,
) -> bool {
    let sym = plan.sym_at@[pc as int];
    &&& pf_branch_if_neg(se.lines, pc as int, pred, target as int)
    &&& pf_sym_subsumes(sym, plan.sym_at@[pc as int + 1])
    &&& pf_sym_subsumes(sym, plan.sym_at@[target as int])
}

spec fn pf_branch_sites(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pc: nat,
    pred: Pred,
    target: usize,
    value: PfSymPred,
) -> bool {
    let sym = plan.sym_at@[pc as int];
    &&& (pred.id as int) < sym.p@.len()
    &&& sym.p@[pred.id as int] == value
    &&& pf_branch_edges(se, plan, pc, pred, target)
}

/// The epilogue controls are strictly after the loop and before the return.
proof fn lemma_pf_epi_br_order(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
    ensures
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_wait_lbl_pc,
                epi_wait_pc,
                epi_br_pc,
                epi_join_pc,
                ..
            } => plan.loop_exit_pc < epi_wait_lbl_pc < epi_wait_pc && epi_wait_pc + 1 < epi_br_pc
                < epi_join_pc < plan.ret_pc,
            _ => true,
        },
{
    reveal(pf_epi_valid);
}

spec fn pf_branch_choice(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
    br: PfBrIfSite,
) -> bool {
    let pc = pre.threads[t].pc;
    let next_pc = if !br.val {
        br.target_pc
    } else {
        pc + 1
    };
    let stgs = se.rc.lay.stages as nat;
    let num_iters = pf_num_iters(se.rc.lay);
    let pr = plan.prod;
    &&& br.t == t
    &&& pf_branch_if_neg(se.lines, pc as int, br.pred, br.target_pc as int)
    &&& spec_current_p(pre.threads[t], br.pred) == Ok(br.val)
    &&& !branch_controls_scope(se.lines, pc as int, CollectiveScope::Block)
    &&& (pc != plan.loop_br_pc ==> pf_local_branch(se.lines, pc as int))
    &&& (pc == plan.pro_br_pc ==> (t == 0 && next_pc == pc + 1) || (t > 0 && next_pc
        == plan.pro_join_pc))
    &&& (pc == plan.loop_br_pc ==> br.val == (g.th_iter[t] < num_iters) && br.target_pc
        == plan.loop_exit_pc)
    &&& (pc == pr.outer_br_pc ==> (t == 0 && next_pc == pr.inner_br_pc) || (t > 0 && next_pc
        == pr.outer_join_pc))
    &&& (pc == pr.inner_br_pc ==> t == 0 && br.val == (((stgs - 1) as nat + g.th_iter[0])
        < num_iters) && br.target_pc == pr.inner_join_pc)
    &&& (pc == pr.wait_empty_pc + 1 ==> {
        let k_next = pf_prod_k_next(plan, g, pre);
        let sl = g.ring.slots[(k_next % stgs) as int];
        t == 0 && br.val == (if k_next / stgs == 0 {
            sl.waited_empty
        } else {
            !sl.active
        }) && br.target_pc == pr.wait_empty_lbl_pc
    })
    &&& (pc == plan.wait_full_pc + 1 ==> br.val == g.th_wf_passed[t] && br.target_pc
        == plan.wait_full_lbl_pc)
    &&& (match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            epi_wait_lbl_pc,
            epi_wait_pc,
            epi_br_pc,
            epi_join_pc,
            ..
        } => {
            &&& (pc == epi_wait_pc + 1 ==> br.val == g.th_ew_passed[t] && br.target_pc
                == epi_wait_lbl_pc)
            &&& (pc == epi_br_pc ==> (t == 0 && next_pc == epi_br_pc + 1) || (t > 0 && next_pc
                == epi_join_pc))
        },
        _ => true,
    })
}

/// Resolve `PfBrIfSite` + non-collective scope & symbolic subsumption facts for all 8 `BranchIf` PCs.
#[verifier::rlimit(60)]
proof fn lemma_pf_resolve_branch_if(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (br: PfBrIfSite)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_ctrl_pc(plan, pre.threads[t].pc),
        pre.threads[t].pc != plan.loop_back_pc,
    ensures
        pf_branch_choice(se, plan, g, pre, t, br),
        pf_sym_subsumes(
            plan.sym_at@[pre.threads[t].pc as int],
            plan.sym_at@[if br.val {
                pre.threads[t].pc as int + 1
            } else {
                br.target_pc as int
            }],
        ),
{
    hide(pf_sym_subsumes);
    hide(branch_controls_scope);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_epi_br_order(se, plan);
    let rc = se.rc;
    let stgs = rc.lay.stages as nat;
    let num_iters = pf_num_iters(rc.lay);
    let pc = pre.threads[t].pc;
    let pr = plan.prod;
    assert(stgs >= 2 && rc.lay.tile_k == 64 && rc.lay.k_val % 64 == 0 && num_iters >= (stgs
        - 1) as nat) by {
        reveal(PrefetchLayout::valid);
        lemma_div_is_ordered(((stgs - 1) as int) * 64, rc.lay.k_val as int, 64);
    }
    assert(g.th_iter.len() == se.contexts.len() && g.th_wf_passed.len() == se.contexts.len()
        && g.th_ew_passed.len() == se.contexts.len()) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let ac = PfAgreeCtx {
        l: rc.l,
        place: rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(rc, g, t),
    };
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let sym = plan.sym_at@[pc as int];
    let (pred, target, val) = if pc == plan.pro_br_pc {
        let (pred, target) = (plan.pro_br_pred, plan.pro_join_pc);
        assert(pf_branch_sites(se, plan, pc, pred, target, PfSymPred::IsLeader)) by {
            reveal(pf_pro_valid);
        }
        lemma_pf_agrees_p(&sym, ac, pre.threads[t], iv, pred);
        lemma_pf_fwd_branch_non_coll(se, p, plan, pc as int);
        (pred, target, t == 0)
    } else if pc == plan.loop_br_pc {
        let (pred, target) = (plan.loop_br_pred, plan.loop_exit_pc);
        reveal(pf_loop_ctrl_valid);
        lemma_pf_agrees_p(&sym, ac, pre.threads[t], iv, pred);
        lemma_pf_loop_br_not_block(se, p, plan);
        lemma_fundamental_div_mod(rc.lay.k_val as int, 64);
        (pred, target, g.th_iter[t] < num_iters)
    } else if pc == pr.outer_br_pc {
        let (pred, target) = (pr.outer_pred, pr.outer_join_pc);
        reveal(pf_loop_ctrl_valid);
        lemma_pf_agrees_p(&sym, ac, pre.threads[t], iv, pred);
        lemma_pf_fwd_branch_non_coll(se, p, plan, pc as int);
        (pred, target, t == 0)
    } else if pc == pr.inner_br_pc {
        assert(t == 0) by {
            reveal(pf_ctrl_inv);
        }
        let (pred, target) = (pr.inner_pred, pr.inner_join_pc);
        reveal(pf_loop_ctrl_valid);
        lemma_pf_agrees_p(&sym, ac, pre.threads[t], iv, pred);
        lemma_pf_fwd_branch_non_coll(se, p, plan, pc as int);
        lemma_fundamental_div_mod(rc.lay.k_val as int, 64);
        (pred, target, ((stgs - 1) as nat + g.th_iter[0]) < num_iters)
    } else if pc == pr.wait_empty_pc + 1 {
        assert(t == 0 && (stgs - 1) as nat + g.th_iter[0] < num_iters) by {
            reveal(pf_ctrl_inv);
        }
        let k_next = pf_prod_k_next(plan, g, pre);
        let sl = g.ring.slots[(k_next % stgs) as int];
        let passed = if k_next / stgs == 0 {
            sl.waited_empty
        } else {
            !sl.active
        };
        assert(spec_current_p(pre.threads[0], pr.wait_empty_pred) == Ok(passed)) by {
            reveal(pf_ctrl_inv);
        }
        let (pred, target) = (pr.wait_empty_pred, pr.wait_empty_lbl_pc);
        reveal(pf_loop_ctrl_valid);
        let lbl = se.lines[pc as int]->BranchIf_target_label;
        lemma_pf_retry_non_coll(se.lines, pc as int, lbl, target as nat);
        (pred, target, passed)
    } else if pc == plan.wait_full_pc + 1 {
        assert(spec_current_p(pre.threads[t], plan.wait_full_pred) == Ok(g.th_wf_passed[t])) by {
            reveal(pf_ctrl_inv);
        }
        let (pred, target) = (plan.wait_full_pred, plan.wait_full_lbl_pc);
        reveal(pf_loop_ctrl_valid);
        let lbl = se.lines[pc as int]->BranchIf_target_label;
        lemma_pf_retry_non_coll(se.lines, pc as int, lbl, target as nat);
        (pred, target, g.th_wf_passed[t])
    } else {
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_wait_lbl_pc,
                epi_wait_pc,
                epi_wait_pred,
                epi_br_pc,
                epi_br_pred,
                epi_join_pc,
                ..
            } => {
                if pc == epi_wait_pc + 1 {
                    assert(spec_current_p(pre.threads[t], epi_wait_pred) == Ok(g.th_ew_passed[t]))
                        by {
                        reveal(PrefetchPlan::geo_valid);
                        reveal(PrefetchLayout::valid);
                        assert(se.contexts.len() == 128);
                        reveal(pf_epi_tma_smem_inv);
                    }
                    let (pred, target) = (epi_wait_pred, epi_wait_lbl_pc);
                    reveal(pf_epi_valid);
                    let lbl = se.lines[pc as int]->BranchIf_target_label;
                    lemma_pf_retry_non_coll(se.lines, pc as int, lbl, target as nat);
                    (pred, target, g.th_ew_passed[t])
                } else {
                    assert(pc == epi_br_pc);
                    let (pred, target) = (epi_br_pred, epi_join_pc);
                    assert(pf_branch_sites(se, plan, pc, pred, target, PfSymPred::IsLeader)) by {
                        reveal(pf_epi_valid);
                    }
                    lemma_pf_agrees_p(&sym, ac, pre.threads[t], iv, pred);
                    lemma_pf_fwd_branch_non_coll(se, p, plan, pc as int);
                    (pred, target, t == 0)
                }
            },
            _ => arbitrary(),
        }
    };
    assert(pf_branch_edges(se, plan, pc, pred, target));
    PfBrIfSite { t, pred, target_pc: target as nat, val }
}

proof fn lemma_pf_exit_ring(rc: PfRingCtx, rs: PfRingState, st: CtaState)
    requires
        pf_ring_inv(rc, rs, st),
        rs.cons_k == pf_num_iters(rc.lay),
    ensures
        pf_ring_inv(rc, PfRingState { cur_waited_full: true, ..rs }, st),
{
    reveal(pf_ring_bar_vis);
    reveal(pf_ring_full_bars);
    reveal(pf_ring_empty_bars);
    reveal(pf_ring_slots_tiles);
    reveal(pf_ring_slot_tracking);
}

proof fn lemma_pf_branch_control(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    br: PfBrIfSite,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && g.phase == 1 && 0 <= br.t < se.contexts.len(),
        pf_ctrl_inv(se, plan, g, sp.pre),
        pf_is_phase1_ctrl_pc(plan, sp.pre.threads[br.t].pc),
        sp.pre.threads[br.t].pc != plan.loop_back_pc,
        pf_branch_choice(se, plan, g, sp.pre, br.t, br),
        sp.post == pf_branch_if_post(se, sp.pre, br),
        cta_state_shapes(sp.post, se.contexts.len()),
        cta_threads_well_formed(sp.post),
        ({
            let g2 = pf_branch_ghost(plan, g, sp.pre.threads[br.t].pc, sp.post.threads[br.t].pc);
            pf_ring_inv(se.rc, g2.ring, sp.post) && pf_slots_match_pc0(plan, g2, sp.post)
        }),
    ensures
        pf_ctrl_inv(
            se,
            plan,
            pf_branch_ghost(plan, g, sp.pre.threads[br.t].pc, sp.post.threads[br.t].pc),
            sp.post,
        ),
{
    hide(pf_full_bar);
    hide(pf_cons_laps_done);
    hide(pf_slots_match_pc0);
    hide(pf_loop_hist);
    hide(branch_controls_scope);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_epi_br_order(se, plan);
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let (pre, post, t) = (sp.pre, sp.post, br.t);
    let pc = pre.threads[t].pc;
    let g2 = pf_branch_ghost(plan, g, pc, post.threads[t].pc);
    let gp = PfGhostPair { g, g2 };
    assert(stgs >= 2 && (n == 128 || n == 32) && pf_num_iters(rc.lay) >= (stgs - 1) as nat) by {
        reveal(PrefetchLayout::valid);
        lemma_div_is_ordered(((stgs - 1) as int) * 64, rc.lay.k_val as int, 64);
    }
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    lemma_pf_compute_bounds(se, plan);
    assert(!branch_controls_scope(se.lines, pc as int, CollectiveScope::Block));
    assert(pf_slots_match_pc0(plan, g2, post));
    reveal(pf_ctrl_inv);
    assert(!(comp_lo < pc <= comp_hi) && !(comp_lo < post.threads[t].pc <= comp_hi));
    if pc == plan.loop_br_pc {
        let it = g.th_iter[t];
        assert(pf_loop_hist(pc, it, br.val, !br.val) == pf_loop_hist(pc, it, false, false).push(
            (pc, !br.val),
        )) by {
            reveal(pf_loop_hist);
        }
    }
    let pc2 = post.threads[t].pc;
    let w = plan.wait_full_pc + 1;
    let passed = (pc2 == w && g.th_wf_passed[t]) || w < pc2 <= plan.loop_back_pc;
    assert(passed == ((pc == w && g.th_wf_passed[t]) || w < pc <= plan.loop_back_pc));
    if passed && g.th_iter[t] < pf_num_iters(rc.lay) {
        let it = g.th_iter[t];
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, it % stgs);
        assert(post.consumer_cursor[t][mf] == pf_cons_laps_done(it, stgs, it % stgs) + 1);
    }
    lemma_pf_waited_frame(se, plan, gp, sp, n, t);
}

/// All eight conditional control steps.
pub proof fn lemma_pf_step_branch_if(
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
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_ctrl_pc(plan, pre.threads[t].pc),
        pre.threads[t].pc != plan.loop_back_pc,
    ensures
        pf_single_step(se, pre, post, t),
        pf_cta_inv(se, plan, pf_branch_ghost(plan, g, pre.threads[t].pc, post.threads[t].pc), post),
        forall|u: int| 0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u],
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_epi_br_order(se, plan);
    let (rc, n, pc) = (se.rc, se.rc.lay.num_threads as nat, pre.threads[t].pc);
    let stgs = rc.lay.stages as nat;
    assert((n == 32 || n == 128) && stgs >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    assert(cta_state_shapes(pre, n) && cta_threads_well_formed(pre) && pc <= plan.ret_pc) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_compute_bounds(se, plan);
    let br = lemma_pf_resolve_branch_if(se, p, plan, g, pre, t);
    let post = lemma_pf_branch_if_core(se, pre, br);
    let sp = PfStepPair { pre, post };
    let g2 = pf_branch_ghost(plan, g, pc, post.threads[t].pc);
    let gp = PfGhostPair { g, g2 };
    assert(pf_ring_inv(rc, g2.ring, post)) by {
        reveal(pf_ctrl_inv);
        lemma_pf_ring_frame(rc, g.ring, pre, post);
        if pc == plan.loop_br_pc && post.threads[t].pc == plan.loop_exit_pc {
            assert(g.th_iter[t] == g.ring.cons_k && g.ring.cons_k == pf_num_iters(rc.lay));
            lemma_pf_exit_ring(rc, g.ring, post);
        }
    }
    lemma_pf_step_wf(se, plan, plan.sym_at@[pc as int], sp, t);
    assert(pf_slots_match_pc0(plan, g2, post)) by {
        let pr = plan.prod;
        reveal(pf_ctrl_inv);
        assert(g.ring.slots.len() == stgs) by {
            reveal(pf_ring_full_bars);
        }
        if t == 0 {
            if pc == plan.pro_br_pc {
                assert(plan.pro_slots@.len() == (stgs - 1) as nat && forall|s: int|
                    0 <= s < plan.pro_slots@.len() ==> plan.pro_br_pc < (
                    #[trigger] plan.pro_slots@[s]).a_pc < plan.pro_slots@[s].b_pc
                        < plan.pro_slots@[s].expect_pc) by {
                    reveal(pf_pro_valid);
                }
                lemma_pf_pro_done_before_step(plan.pro_slots@, pc);
            } else if pc == pr.inner_br_pc && post.threads[0].pc == pr.wait_empty_lbl_pc {
                lemma_pf_slots_enter_wait_empty(plan, g, pre, post);
            }
            assert(pf_prod_k_next(plan, g, post) == pf_prod_k_next(plan, g, pre));
        }
    }
    lemma_pf_branch_control(se, p, plan, g, sp, br);
    assert(pf_ctrl_update(plan, gp, sp, t));
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    lemma_pf_ctrl_frame_acc_epi_ev(se, p, plan, gp, sp, t);
    post
}

} // verus!
