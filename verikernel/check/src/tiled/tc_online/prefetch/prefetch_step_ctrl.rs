//! Control-flow steps, shared invariant proofs and loop backedge handling.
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
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_ctrl_br::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_loop::*;
use super::tma_epi_fence::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether `pc` is one of the 9 Phase-1 branch/jump control-flow PCs.
pub open spec fn pf_is_phase1_ctrl_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    let pr = plan.prod;
    ||| pc == plan.pro_br_pc
    ||| pc == plan.loop_br_pc
    ||| pc == pr.outer_br_pc
    ||| pc == pr.inner_br_pc
    ||| pc == pr.wait_empty_pc + 1
    ||| pc == plan.wait_full_pc + 1
    ||| pc == plan.loop_back_pc
    ||| match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_wait_pc, epi_br_pc, .. } => {
            pc == epi_wait_pc + 1 || pc == epi_br_pc
        },
        _ => false,
    }
}

/// Isolated Hopper TMA epilogue SMEM framing for Phase-1 branches/jumps.
proof fn lemma_pf_ctrl_frame_epi_tma_smem(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        se.rc.lay == plan.lay && gp.g.phase == 1 && 0 <= t < se.contexts.len(),
        cta_state_shapes(sp.pre, se.contexts.len()),
        se.rc.lay.num_threads == se.contexts.len(),
        (plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi(),
        se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128,
        plan.loop_back_pc < plan.loop_exit_pc,
        pf_ctrl_update(plan, gp, sp, t),
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    if let PrefetchFlavor::WgmmaTmaEpi {
        epi_cvt_sites,
        epi_st_sites,
        epi_fence_pc,
        epi_arrive_pc,
        epi_wait_lbl_pc,
        epi_wait_pc,
        epi_br_pc,
        epi_join_pc,
        ..
    } = plan.flavor {
        let nb = se.rc.lay.n_blks as int;
        assert(plan.loop_exit_pc < epi_fence_pc < epi_arrive_pc < epi_wait_lbl_pc && epi_wait_pc
            == epi_wait_lbl_pc + 1 && epi_wait_pc + 1 < epi_br_pc < epi_join_pc
            && epi_st_sites@.len() == 4 * nb && epi_cvt_sites@.len() == 16 * nb && (forall|sc: int|
            0 <= sc < 4 * nb ==> plan.loop_exit_pc < (#[trigger] epi_st_sites@[sc]).pc
                < epi_fence_pc && (forall|ri: int|
                0 <= ri < 4 ==> plan.loop_exit_pc < (#[trigger] epi_cvt_sites@[4 * sc + ri]).pc
                    < epi_st_sites@[sc].pc))) by {
            reveal(pf_epi_valid);
        }
        assert(se.contexts.len() == 128);
        assert((sp.post.threads[t].pc > epi_arrive_pc) == (sp.pre.threads[t].pc > epi_arrive_pc));
        assert forall|u: int| 0 <= u < 128 implies ((#[trigger] sp.post.threads[u]).pc
            > epi_arrive_pc) == (sp.pre.threads[u].pc > epi_arrive_pc) by {}
        reveal(pf_epi_tma_smem_inv);
        assert(Seq::new(128, |u: int| sp.post.threads[u].pc > epi_arrive_pc) =~= Seq::new(
            128,
            |u: int| sp.pre.threads[u].pc > epi_arrive_pc,
        ));
        assert forall|g_w: int, sc: int|
            0 <= g_w < 4 && 0 <= sc < gp.g2.epi_st_done[g_w] implies #[trigger] pf_epi_st_chunk_ok(
            se.rc,
            gp.g2,
            sp.post,
            epi_arrive_pc,
            epi_wait_pc,
            g_w,
            sc,
        ) by {
            assert(pf_epi_st_chunk_ok(se.rc, gp.g, sp.pre, epi_arrive_pc, epi_wait_pc, g_w, sc));
            reveal(pf_epi_st_chunk_ok);
            reveal(tma_epi_byte_causal_ok);
        }
    } else {
        reveal(pf_epi_tma_smem_inv);
    }
}

/// Shared `pf_acc_inv` + `pf_epi_inv` + `pf_events_inv` framing for all 9 Phase-1 branches/jumps.
pub(super) proof fn lemma_pf_ctrl_frame_acc_epi_ev(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_acc_inv(se, plan, gp.g, sp.pre),
        pf_epi_inv(se, plan, gp.g, sp.pre),
        pf_events_inv(se, plan, gp.g, sp.pre),
        gp.g.phase == 1 && 0 <= t < se.contexts.len(),
        cta_state_shapes(sp.pre, se.contexts.len()),
        pf_ctrl_update(plan, gp, sp, t),
        sp.pre.threads[t].pc < plan.loop_hdr_pc ==> sp.post.threads[t].pc < plan.loop_hdr_pc,
        !(pf_comp_bounds(plan).0 < sp.pre.threads[t].pc <= pf_comp_bounds(plan).1),
        !(pf_comp_bounds(plan).0 < sp.post.threads[t].pc <= pf_comp_bounds(plan).1),
    ensures
        pf_acc_inv(se, plan, gp.g2, sp.post),
        pf_epi_inv(se, plan, gp.g2, sp.post),
        pf_events_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let pc1 = sp.pre.threads[t].pc;
    let pc2 = sp.post.threads[t].pc;
    assert((plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi() && (se.rc.lay.is_tma_epi()
        ==> se.rc.lay.num_threads == 128) && se.rc.lay.num_threads >= 32) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    assert(pf_acc_regs_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_regs_inv);
    }
    assert(pf_acc_wgmma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_mma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_mma_inv);
    }
    lemma_pf_ctrl_frame_epi_tma_smem(se, plan, gp, sp, t);
    assert(pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post)) by {
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_store_sites,
            epi_wait_lbl_pc,
            epi_wait_pc,
            epi_br_pc,
            epi_commit_pc,
            epi_bulk_wait_pc,
            ..
        } = plan.flavor {
            assert(plan.loop_exit_pc < epi_wait_lbl_pc < epi_wait_pc && epi_wait_pc + 1 < epi_br_pc
                && epi_br_pc < epi_commit_pc < epi_bulk_wait_pc && (forall|blk: int|
                0 <= blk < epi_store_sites@.len() ==> epi_br_pc < (
                #[trigger] epi_store_sites@[blk]).pc < epi_commit_pc)) by {
                reveal(pf_epi_valid);
            }
            if t == 0 {
                if pc1 == epi_br_pc {
                    lemma_pf_tma_stores_step(epi_store_sites@, pc1);
                } else {
                    lemma_pf_tma_before_zero_le(epi_store_sites@, pc1, epi_br_pc as nat);
                    lemma_pf_tma_before_zero_le(epi_store_sites@, pc2, epi_br_pc as nat);
                }
            }
        }
        lemma_pf_stores_frame(se, plan, gp, sp);
    }
    assert(pf_epi_scalar_inv(se, plan, gp.g2, sp.post)) by {
        if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
            assert(forall|k: int|
                0 <= k < store_sites@.len() ==> (#[trigger] store_sites@[k]).pc > plan.loop_exit_pc)
                by {
                reveal(pf_epi_valid);
            }
            lemma_pf_scalar_before_zero_le(store_sites@, pc1, plan.loop_exit_pc as nat);
            lemma_pf_scalar_before_zero_le(store_sites@, pc2, plan.loop_exit_pc as nat);
        }
        reveal(pf_epi_scalar_inv);
    }
    assert(sp.post.pending_loads.len() > 0 ==> (forall|blk: int|
        0 <= blk < se.rc.lay.n_blks ==> !gp.g2.epi_store_retired[blk]) && (forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> gp.g2.scalar_stored[u] == 0)) by {
        reveal(pf_events_inv);
    }
    lemma_pf_events_frame(se, plan, gp, sp);
}

/// A witness for the current consumer's full-barrier wait.
pub(super) open spec fn pf_passed_full(
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    u: int,
) -> bool {
    let pc = st.threads[u].pc;
    g.th_iter[u] == g.ring.cons_k && ((pc == plan.wait_full_pc + 1 && g.th_wf_passed[u])
        || plan.wait_full_pc + 1 < pc)
}

/// The previous lap is visible either through the full barrier or the arrival clock.
pub(super) open spec fn pf_previous_visible(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    u: int,
) -> bool {
    let k = (gp.g.ring.cons_k - 1) as nat;
    let stages = rc.lay.stages as nat;
    let lap = k / stages;
    if pf_th_needs_arrive(plan, gp.g2, sp.post, u) {
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, k % stages);
        tma_has_acquired(sp.post.tma_acquired[u], mf, lap) && sp.pre.vclock[u][u]
            >= gp.g.ring.prev_end_vc[u]
    } else {
        let key = (pf_empty_bar(&rc.l, rc.place, rc.lay, k % stages), lap);
        let clock = sp.pre.barrier_phase_vclock;
        clock.dom().contains(key) && clock[key][u] >= gp.g.ring.prev_end_vc[u]
    }
}

/// Transfer the existential wait condition. Only the first exit can add a witness.
pub(super) proof fn lemma_pf_waited_frame(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    n: nat,
    t: int,
)
    requires
        0 <= t < n,
        n == se.rc.lay.num_threads && gp.g.phase == 1,
        pf_ctrl_inv(se, plan, gp.g, sp.pre),
        gp.g2.ring.cons_k == gp.g.ring.cons_k,
        sp.pre.tma_acquired == sp.post.tma_acquired,
        forall|u: int|
            0 <= u < n ==> #[trigger] pf_th_needs_arrive(plan, gp.g2, sp.post, u)
                == pf_th_needs_arrive(plan, gp.g, sp.pre, u),
        !(gp.g2.ring.cur_waited_full && pf_passed_full(plan, gp.g2, sp.post, t)) ==> {
            gp.g2.ring.cur_waited_full == gp.g.ring.cur_waited_full && forall|u: int|
                0 <= u < n ==> (#[trigger] pf_passed_full(plan, gp.g2, sp.post, u)
                    == pf_passed_full(plan, gp.g, sp.pre, u))
        },
    ensures
        Seq::new(n, |u: int| !pf_th_needs_arrive(plan, gp.g2, sp.post, u)) == Seq::new(
            n,
            |u: int| !pf_th_needs_arrive(plan, gp.g, sp.pre, u),
        ),
        forall|u: int|
            #![trigger pf_th_needs_arrive(plan, gp.g2, sp.post, u)]
            #![trigger sp.post.tma_acquired[u]]
            gp.g.ring.cons_k > 0 && 0 <= u < n ==> pf_previous_visible(se.rc, plan, gp, sp, u),
        gp.g2.ring.cur_waited_full <==> exists|u: int|
            0 <= u < n && gp.g2.th_iter[u] == gp.g2.ring.cons_k && ((sp.post.threads[u].pc
                == plan.wait_full_pc + 1 && gp.g2.th_wf_passed[u]) || plan.wait_full_pc + 1
                < sp.post.threads[u].pc),
{
    reveal(pf_ctrl_inv);
    assert(Seq::new(n, |u: int| !pf_th_needs_arrive(plan, gp.g2, sp.post, u)) =~= Seq::new(
        n,
        |u: int| !pf_th_needs_arrive(plan, gp.g, sp.pre, u),
    ));
    let k = gp.g.ring.cons_k;
    assert forall|u: int| k > 0 && 0 <= u < n implies #[trigger] pf_previous_visible(
        se.rc,
        plan,
        gp,
        sp,
        u,
    ) by {
        assert(sp.post.tma_acquired[u] == sp.pre.tma_acquired[u]);
    }
    if gp.g.ring.cur_waited_full && !pf_passed_full(plan, gp.g2, sp.post, t) {
        let u = choose|u: int|
            0 <= u < n && gp.g.th_iter[u] == gp.g.ring.cons_k && ((sp.pre.threads[u].pc
                == plan.wait_full_pc + 1 && gp.g.th_wf_passed[u]) || plan.wait_full_pc + 1
                < sp.pre.threads[u].pc);
        assert(pf_passed_full(plan, gp.g2, sp.post, u));
    }
    if !gp.g2.ring.cur_waited_full {
        assert forall|u: int| 0 <= u < n implies !((#[trigger] gp.g2.th_iter[u])
            == gp.g2.ring.cons_k && ((sp.post.threads[u].pc == plan.wait_full_pc + 1
            && gp.g2.th_wf_passed[u]) || plan.wait_full_pc + 1 < sp.post.threads[u].pc)) by {
            assert(!pf_passed_full(plan, gp.g, sp.pre, u));
            assert(!pf_passed_full(plan, gp.g2, sp.post, u));
        }
    }
}

/// Isolated `pf_ctrl_inv` preservation for `loop_back_pc` (`iter -> iter + 1`).
proof fn lemma_pf_loop_back_ctrl(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_ctrl_inv(se, plan, gp.g, sp.pre),
        gp.g.phase == 1 && 0 <= t < se.contexts.len(),
        sp.pre.threads[t].pc == plan.loop_back_pc,
        cta_threads_well_formed(sp.post),
        sp.post == (CtaState {
            threads: sp.pre.threads.update(
                t,
                spec_with_pc(sp.pre.threads[t], plan.loop_hdr_pc as nat),
            ),
            ..sp.pre
        }),
        gp.g2 == (PrefetchGhost {
            th_iter: gp.g.th_iter.update(t, gp.g.th_iter[t] + 1),
            th_wf_passed: gp.g.th_wf_passed.update(t, false),
            ..gp.g
        }),
    ensures
        pf_ctrl_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    assert(2 <= stgs <= 16 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_compute_bounds(se, plan);
    reveal(pf_ctrl_inv);
    lemma_pf_ring_frame(rc, gp.g.ring, sp.pre, sp.post);
    assert(pf_loop_hist(plan.loop_br_pc as nat, gp.g.th_iter[t], true, false) =~= pf_loop_hist(
        plan.loop_br_pc as nat,
        gp.g.th_iter[t] + 1,
        false,
        false,
    ));
    assert forall|u: int| 0 <= u < n implies !(comp_lo < (#[trigger] sp.post.threads[u]).pc
        <= comp_hi) by {
        if comp_lo < sp.pre.threads[u].pc <= comp_hi {
            assert(comp_lo < sp.pre.threads[t].pc <= comp_hi);
        }
    }
    if t == 0 {
        assert(pf_prod_k_next(plan, gp.g2, sp.post) == pf_prod_k_next(plan, gp.g, sp.pre));
    }
    assert(gp.g.th_iter[t] + 1 == gp.g.ring.cons_k);
    assert(pf_slots_match_pc0(plan, gp.g2, sp.post));
    lemma_pf_waited_frame(se, plan, gp, sp, n, t);
    assert forall|si: nat| si < stgs implies {
        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let cur = if sp.post.consumer_cursor[t].dom().contains(mf) {
            sp.post.consumer_cursor[t][mf]
        } else {
            0nat
        };
        cur == pf_cons_laps_done(gp.g2.th_iter[t], stgs, si)
    } by {
        lemma_pf_cons_laps_done_step(gp.g.th_iter[t], stgs, si);
    }
}

/// Phase-1 `loop_back_pc` (`Branch { target_label: hlbl }` -> `loop_hdr_pc`, `iter -> iter + 1`).
proof fn lemma_pf_step_loop_back(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pre.threads[t].pc == plan.loop_back_pc,
    ensures
        ({
            let (post, g2) = res;
            &&& pf_single_step(se, pre, post, t)
            &&& pf_cta_inv(se, plan, g2, post)
            &&& post.threads[t].pc == plan.loop_hdr_pc
            &&& (forall|u: int|
                0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u])
        }),
{
    hide(pf_sym_loop_back_ok);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    assert(2 <= rc.lay.stages <= 16 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    let end = plan.sym_at@[plan.loop_back_pc as int];
    let hdr = plan.sym_at@[plan.loop_hdr_pc as int];
    let hlbl = se.lines[plan.loop_hdr_pc as int]->Label_id;
    assert(se.lines[plan.loop_back_pc as int] == (FlatPtxLine::Branch { target_label: hlbl })
        && spec_find_label(se.lines, hlbl) == Some(plan.loop_hdr_pc as nat) && pf_sym_loop_back_ok(
        plan.acc_regs(),
        end,
        hdr,
    )) by {
        reveal(pf_loop_ctrl_valid);
    }
    assert(cta_state_shapes(pre, n) && cta_threads_well_formed(pre) && g.th_iter.len() == n
        && g.th_wf_passed.len() == n) by {
        reveal(pf_ctrl_inv);
    }
    let post = lemma_pf_branch_core(se, pre, t, hlbl, plan.loop_hdr_pc as nat);
    let g2 = PrefetchGhost {
        th_iter: g.th_iter.update(t, g.th_iter[t] + 1),
        th_wf_passed: g.th_wf_passed.update(t, false),
        ..g
    };
    let sp = PfStepPair { pre, post };
    let gp = PfGhostPair { g, g2 };
    lemma_pf_step_wf(se, plan, hdr, sp, t);
    lemma_pf_loop_back_ctrl(se, p, plan, gp, sp, t);
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let ac1 = PfAgreeCtx {
        l: rc.l,
        place: rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(rc, g, t),
    };
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    lemma_pf_agrees_frame_misc(end, ac1, pre.threads[t], post.threads[t], iv, iv);
    lemma_pf_loop_back_agrees(end, hdr, ac1, post.threads[t], iv, plan.acc_regs());
    lemma_pf_sym_frame_single(se, plan, gp, sp, t);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_ctrl_frame_acc_epi_ev(se, p, plan, gp, sp, t);
    (post, g2)
}

/// Unified dispatcher for all 9 Phase-1 branch & jump control-flow PCs.
pub proof fn lemma_pf_phase1_ctrl_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_ctrl_pc(plan, pre.threads[t].pc),
    ensures
        ({
            let (post, g2) = res;
            &&& pf_single_step(se, pre, post, t)
            &&& pf_cta_inv(se, plan, g2, post)
            &&& (forall|u: int|
                0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u])
        }),
{
    if pre.threads[t].pc == plan.loop_back_pc {
        lemma_pf_step_loop_back(se, p, plan, g, pre, t)
    } else {
        let post = lemma_pf_step_branch_if(se, p, plan, g, pre, t);
        (post, pf_branch_ghost(plan, g, pre.threads[t].pc, post.threads[t].pc))
    }
}

} // verus!
