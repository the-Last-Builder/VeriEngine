//! Execution facts used by prefix induction, safety and progress.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_warp::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_program(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan) -> bool {
    &&& pf_step_env_ok(se)
    &&& pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines)
    &&& program_valid(p, &se.rc.l)
    &&& se.rc.lay == plan.lay && se.rc.cs == plan.cs
    &&& se.lines == kernel_lines(p)
    &&& se.rc.place == (se.svc.placements)(se.c)
}

pub(super) open spec fn pf_prefix(se: PfStepEnv, p: &KernelProgram, run: Seq<CtaState>) -> bool {
    cta_prefix(&se.rc.s, p, &se.rc.l, &se.rc.inp, se.svc, se.c, se.contexts, se.rc.mem, run)
}

pub(super) open spec fn pf_step(se: PfStepEnv, a: CtaState, b: CtaState) -> bool {
    cta_step(&se.rc.s, &se.rc.l, &se.rc.inp, se.svc, se.c, se.rc.place, se.lines, se.contexts, a, b)
}

pub(super) open spec fn pf_thread(se: PfStepEnv, a: CtaState, b: CtaState, t: int) -> bool {
    cta_step_single_thread(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.rc.place,
        se.lines,
        se.contexts,
        a,
        b,
        t,
    )
}

pub(super) open spec fn pf_warp(se: PfStepEnv, a: CtaState, b: CtaState, w: int, pc: nat) -> bool {
    cta_step_warp(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, se.contexts, a, b, w, pc)
}

pub(super) open spec fn pf_group(se: PfStepEnv, a: CtaState, b: CtaState, w: int, pc: nat) -> bool {
    cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, a, b, w, pc)
}

pub(super) open spec fn pf_fresh(a: CtaState, x: int) -> bool {
    &&& !a.smem_last_reads.dom().contains(x)
    &&& !a.smem_last_write.dom().contains(x)
    &&& !a.smem_tma_sync.dom().contains(x)
    &&& !a.smem_unpublished_generic.dom().contains(x)
}

/// A matrix store is still ahead of its warp until the leader passes its site.
pub(super) open spec fn pf_future(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    a: CtaState,
    w: int,
    sc: int,
    x: int,
) -> bool {
    &&& 0 <= w < 4 && 0 <= sc < 4 * rc.lay.n_blks
    &&& a.threads[32 * w].pc <= pf_st_sites(plan)[sc].pc
    &&& pf_written(pf_st_arg(rc, plan, w, sc)).contains(x)
}

pub(super) open spec fn pf_cursor_bound(a: CtaState, eb: int) -> bool {
    a.consumer_cursor[0].dom().contains(eb) ==> a.barriers.dom().contains(eb)
        && a.consumer_cursor[0][eb] <= a.barriers[eb].generation
}

pub(super) open spec fn pf_side(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    a: CtaState,
) -> bool {
    if plan.flavor is WgmmaTmaEpi {
        &&& pf_cursor_bound(a, pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay))
        &&& forall|w: int, sc: int, x: int| #[trigger]
            pf_future(se.rc, plan, a, w, sc, x) ==> pf_fresh(a, x)
    } else {
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] a.threads[t]).h.len() == p.reg_h_count
    }
}

pub(super) open spec fn pf_reached(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
) -> bool {
    &&& pf_program(se, p, plan)
    &&& pf_cta_inv(se, plan, g, a)
    &&& pf_side(se, p, plan, a)
}

pub(super) proof fn lemma_pc_bounds(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_program(se, p, plan),
        pf_cta_inv(se, plan, g, a),
    ensures
        plan.ret_pc < se.lines.len(),
        se.lines[plan.ret_pc as int] == FlatPtxLine::Ret,
        (plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi(),
        se.contexts.len() == if plan.flavor is WgmmaTmaEpi {
            128nat
        } else {
            32nat
        },
        se.rc.lay.stages >= 2,
        cta_state_shapes(a, se.contexts.len()),
        cta_threads_well_formed(a),
        g.phase <= 1,
        g.phase == 1 ==> pf_ring_inv(se.rc, g.ring, a),
        g.phase == 0 ==> a.pending_loads.len() == 0 && a.pending_stores.len() == 0,
        forall|t: int|
            0 <= t < se.contexts.len() ==> {
                let pc = (#[trigger] a.threads[t]).pc;
                &&& pc <= plan.ret_pc
                &&& (pc <= plan.barsync_pc <==> g.phase == 0)
                &&& g.th_iter[t] <= pf_num_iters(plan.lay)
                &&& (pc <= plan.barsync_pc ==> a.bar_epoch[t] == 0)
                &&& a.block_branch_history[t] == Seq::<(nat, bool)>::empty()
            },
{
    assert((plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi() && plan.ret_pc < se.lines.len()
        && se.lines[plan.ret_pc as int] == FlatPtxLine::Ret) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(se.rc.lay.stages >= 2 && se.contexts.len() == if plan.flavor is WgmmaTmaEpi {
        128nat
    } else {
        32nat
    }) by {
        reveal(PrefetchLayout::valid);
    }
    reveal(pf_ctrl_inv);
}

} // verus!
