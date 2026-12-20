//! Warp instruction classification, staging readiness, and preservation on every warp choice.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_footprint::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_st::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_converged(a: CtaState, w: int, pc: nat) -> bool {
    forall|lane: int| 0 <= lane < 32 ==> (#[trigger] a.threads[32 * w + lane]).pc == pc
}

pub(super) open spec fn pf_moves(sp: PfStepPair, lo: int, hi: int) -> bool {
    &&& sp.post.warp_branch_history == sp.pre.warp_branch_history
    &&& sp.post.wg_branch_history == sp.pre.wg_branch_history
    &&& forall|t: int|
        0 <= t < sp.pre.threads.len() ==> {
            let th = #[trigger] sp.post.threads[t];
            if lo <= t < hi {
                th.pc == sp.pre.threads[t].pc + 1
            } else {
                th == sp.pre.threads[t]
            }
        }
}

proof fn lemma_warp_info(se: PfStepEnv, sp: PfStepPair, w: int, pc: nat)
    requires
        pf_warp(se, sp.pre, sp.post, w, pc),
        sp.pre.threads.len() == se.contexts.len(),
    ensures
        0 <= w,
        32 * w + 32 <= se.contexts.len(),
        line_in_scope(se.lines[pc as int], CollectiveScope::Warp),
        sp.pre.threads[32 * w].pc == pc,
        pf_converged(sp.pre, w, pc),
{
    reveal(cta_step_warp);
    assert forall|i: int| 0 <= i < 32 implies (#[trigger] sp.pre.threads[32 * w + i]).pc == pc by {
        assert(sp.pre.threads.subrange(32 * w, 32 * w + 32)[i].pc == pc);
    }
    assert(sp.pre.threads[32 * w + 0].pc == pc);
}

proof fn lemma_matrix_entry(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= w < 4,
        pf_is_epi_st_pc(plan, a.threads[32 * w].pc),
        pf_converged(a, w, a.threads[32 * w].pc),
    ensures
        pf_warp_entry(se, p, plan, g, a, w),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_stage_order(se, plan);
    let sts = pf_st_sites(plan);
    let i = choose|i: int| 0 <= i < sts.len() && (#[trigger] sts[i]).pc == a.threads[32 * w].pc;
    assert(g.epi_st_done[w] == i) by {
        reveal(pf_epi_tma_smem_inv);
        assert(a.threads[32 * w + 0].pc > sts[i].pc <==> i < g.epi_st_done[w]);
        if i > 0 {
            assert(a.threads[32 * w + 0].pc > sts[i - 1].pc <==> i - 1 < g.epi_st_done[w]);
        }
    }
    if pf_leader_ready(plan.flavor->WgmmaTmaEpi_epi_wait_pc, g, a) {
        lemma_published(se, p, plan, g, a);
    }
}

pub(super) proof fn lemma_matrix_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= w < 4,
        pf_is_epi_st_pc(plan, a.threads[32 * w].pc),
        pf_converged(a, w, a.threads[32 * w].pc),
    ensures
        pf_step(se, a, b),
        pf_warp(se, a, b, w, a.threads[32 * w].pc),
        forall|other: CtaState| #[trigger]
            pf_warp(se, a, other, w, a.threads[32 * w].pc) && other.threads.len()
                == se.contexts.len() ==> exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, other),
{
    lemma_matrix_entry(se, p, plan, g, a, w);
    assert(a.threads[32 * w + 0].pc == pf_st_sites(plan)[g.epi_st_done[w] as int].pc);
    lemma_rows_fresh(se, p, plan, g, a, w);
    let (b, h) = lemma_pf_epi_st_step(se, p, plan, g, a, w);
    b
}

pub(super) proof fn lemma_matrix_frame(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    w: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        0 <= w < 4,
        pf_is_epi_st_pc(plan, sp.pre.threads[32 * w].pc),
        pf_converged(sp.pre, w, sp.pre.threads[32 * w].pc),
        pf_warp(se, sp.pre, sp.post, w, sp.pre.threads[32 * w].pc),
        sp.post.threads.len() == se.contexts.len(),
    ensures
        pf_side(se, p, plan, sp.post),
        pf_moves(sp, 32 * w, 32 * w + 32),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_matrix_entry(se, p, plan, g, a, w);
    lemma_pf_warp_site(se, p, plan, g, a, w);
    let i = g.epi_st_done[w] as int;
    let d = pf_st_arg(se.rc, plan, w, i);
    assert(a.threads[32 * w + 0].pc == d.pc);
    lemma_pf_matrix_move(se, sp, d);
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] b.threads[t];
        if 32 * w <= t < 32 * w + 32 {
            th.pc == a.threads[t].pc + 1
        } else {
            th == a.threads[t]
        }
    } by {
        if 32 * w <= t < 32 * w + 32 {
            assert(a.threads[32 * w + (t - 32 * w)].pc == d.pc);
        }
    }
    assert forall|u: int, sc: int, x: int| #[trigger]
        pf_future(se.rc, plan, b, u, sc, x) implies pf_fresh(b, x) by {
        assert(a.threads[32 * u].pc <= b.threads[32 * u].pc);
        assert(pf_future(se.rc, plan, a, u, sc, x));
        if pf_written(d).contains(x) {
            lemma_distinct_stores(se.rc, plan, (w, i), (u, sc), x);
            assert(b.threads[32 * w].pc == d.pc + 1);
        }
        assert(pf_kept(sp, x));
    }
}

pub(super) proof fn lemma_mma_frame(se: PfStepEnv, sp: PfStepPair, pc: nat)
    requires
        pf_warp(se, sp.pre, sp.post, 0, pc),
        se.contexts.len() == 32,
        sp.pre.threads.len() == 32,
        sp.post.threads.len() == 32,
        se.lines[pc as int] matches FlatPtxLine::Inst { inst } && (inst is LdMatrixX4B16
            || inst is MmaSyncBf16M16N8K16),
    ensures
        pf_moves(sp, 0, 32),
        forall|t: int| 0 <= t < 32 ==> (#[trigger] sp.post.threads[t]).h == sp.pre.threads[t].h,
{
    reveal(cta_step_warp);
    assert(sp.pre.threads.subrange(0, 32) =~= sp.pre.threads);
    assert(sp.post.threads.subrange(0, 32) =~= sp.post.threads);
    assert forall|t: int| 0 <= t < 32 implies {
        let th = #[trigger] sp.post.threads[t];
        th.h == sp.pre.threads[t].h && th.pc == sp.pre.threads[t].pc + 1
    } by {
        assert(sp.post.threads.subrange(0, 32)[t] == sp.post.threads[t]);
    }
}

pub(super) proof fn lemma_warp_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    run: Seq<CtaState>,
    b: CtaState,
)
    requires
        pf_reached(se, p, plan, g, run.last()),
        pf_prefix(se, p, run),
        run.len() > 0,
        cta_state_shapes(b, se.contexts.len()),
        exists|w: int, pc: nat| #[trigger] pf_warp(se, run.last(), b, w, pc),
    ensures
        pf_side(se, p, plan, b),
        exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b),
{
    let a = run.last();
    let sp = PfStepPair { pre: a, post: b };
    let (w, pc) = choose|w: int, pc: nat| #[trigger] pf_warp(se, a, b, w, pc);
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_warp_info(se, sp, w, pc);
    lemma_scope(se, p, plan, g, a, 32 * w);
    if plan.flavor is MmaScalarEpi {
        lemma_pf_warp_step_classify(se, p, plan, g, sp, (w, pc));
        lemma_compute_site(se, plan, pc);
        lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
        let (c, h) = lemma_pf_phase1_mma_step(se, p, plan, g, a);
        assert(run[run.len() - 1] == a);
        assert(pf_mma_cta_successor(se, plan, a, pc, c, h));
        lemma_mma_frame(se, sp, pc);
        assert forall|t: int| 0 <= t < 32 implies (#[trigger] b.threads[t]).h.len()
            == p.reg_h_count by {
            assert(a.threads[t].h.len() == p.reg_h_count);
        }
    } else {
        lemma_matrix_step(se, p, plan, g, a, w);
        lemma_matrix_frame(se, p, plan, g, sp, w);
    }
}

} // verus!
