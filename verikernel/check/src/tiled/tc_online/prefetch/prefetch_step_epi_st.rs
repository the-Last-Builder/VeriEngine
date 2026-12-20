//! Warp store existence and preservation for every correctly sized warp successor.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_advance::*;
use super::prefetch_step_epi_chunk::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::tma_epi_stmatrix::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn pf_is_epi_st_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_st_sites, .. } => exists|i: int|
            0 <= i < epi_st_sites@.len() && (#[trigger] epi_st_sites@[i]).pc == pc,
        _ => false,
    }
}

proof fn lemma_pf_st_index(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
)
    requires
        plan.lay == se.rc.lay,
        pf_epi_tma_smem_inv(se, plan, g, a),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= w < 4,
        pf_is_epi_st_pc(plan, a.threads[32 * w].pc),
    ensures
        ({
            let sc = g.epi_st_done[w] as int;
            &&& plan.flavor is WgmmaTmaEpi
            &&& 0 <= sc < 4 * plan.lay.n_blks
            &&& plan.loop_exit_pc < a.threads[32 * w].pc == pf_st_sites(plan)[sc].pc
        }),
{
    lemma_pf_stage_order(se, plan);
    let sts = pf_st_sites(plan);
    let i = choose|i: int| 0 <= i < sts.len() && (#[trigger] sts[i]).pc == a.threads[32 * w].pc;
    reveal(pf_epi_tma_smem_inv);
    assert(a.threads[32 * w + 0].pc > sts[i].pc <==> i < g.epi_st_done[w]);
    if i > 0 {
        assert(a.threads[32 * w + 0].pc > sts[i - 1].pc <==> i - 1 < g.epi_st_done[w]);
    }
}

spec fn pf_rows_writable(a: CtaState, d: EpiStMatrixArgs) -> bool {
    let l = 32 * d.g;
    let vc = vclock_join_range(a.vclock, l, l + 32, 128);
    let acq = tma_acq_join_range(a.tma_acquired, l, l + 32);
    forall|lane: int|
        0 <= lane < 32 ==> {
            let addr = #[trigger] d.box_b.st_row_addr(d.row0, d.chunk, lane);
            forall|x: int|
                addr <= x < addr + 16 ==> #[trigger] smem_byte_writable(vc, acq, a, x, false)
        }
}

proof fn lemma_pf_st_exists(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    w: int,
) -> (b: CtaState)
    requires
        pf_warp_entry(se, p, plan, g, a, w),
        pf_rows_writable(a, pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int)),
    ensures
        pf_matrix_step(
            se,
            PfStepPair { pre: a, post: b },
            pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int),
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
            a,
            b,
        ),
        b.threads.len() == 128,
{
    lemma_pf_epi_entry(se, p, plan, g, a, 32 * w);
    lemma_pf_warp_site(se, p, plan, g, a, w);
    let d = pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int);
    let b = lemma_tma_epi_stmatrix_exists(pf_epi_ctx(se), a, d);
    assert(b.threads.len() == 128) by {
        reveal(cta_step);
    }
    b
}

/// The enclosing CTA relation supplies the thread count. The raw warp relation
/// constrains individual lanes and permits a longer thread sequence.
pub proof fn lemma_pf_epi_st_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    gw: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1,
        0 <= gw < 4,
        pf_is_epi_st_pc(plan, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        ({
            let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
            pre.threads[0].pc < wp + 1 || (pre.threads[0].pc == wp + 1 && !g.th_ew_passed[0])
        }),
        ({
            let sc = g.epi_st_done[gw] as int;
            let bx = pf_epi_box(&se.rc.l, se.rc.place, se.rc.lay, se.rc.ctx0, (sc / 4) as nat);
            let l = 32 * gw;
            let vc = vclock_join_range(pre.vclock, l, l + 32, 128);
            let acq = tma_acq_join_range(pre.tma_acquired, l, l + 32);
            forall|lane: int|
                0 <= lane < 32 ==> {
                    let addr = #[trigger] bx.st_row_addr(16 * gw, sc % 4, lane);
                    forall|x: int|
                        addr <= x < addr + 16 ==> #[trigger] smem_byte_writable(
                            vc,
                            acq,
                            pre,
                            x,
                            false,
                        )
                }
        }),
    ensures
        ({
            let rc = se.rc;
            let pc = pre.threads[32 * gw].pc;
            &&& cta_step_warp(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                res.0,
                gw,
                pc,
            )
            &&& cta_step(
                &rc.s,
                &rc.l,
                &rc.inp,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                res.0,
            )
            &&& pf_cta_inv(se, plan, res.1, res.0)
            &&& forall|b: CtaState| #[trigger]
                cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, pre, b, gw, pc)
                    && b.threads.len() == se.contexts.len() ==> exists|h: PrefetchGhost|
                    pf_cta_inv(se, plan, h, b)
        }),
{
    let rc = se.rc;
    let pc = pre.threads[32 * gw].pc;
    lemma_pf_st_index(se, plan, g, pre, gw);
    assert(se.contexts.len() == 128) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    let b = lemma_pf_st_exists(se, p, plan, g, pre, gw);
    let h = pf_st_ghost(g, gw);
    lemma_pf_warp_preserve(se, p, plan, g, PfStepPair { pre, post: b }, gw);
    assert forall|post: CtaState| #[trigger]
        cta_step_warp(&rc.l, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post, gw, pc)
            && post.threads.len() == se.contexts.len() implies exists|h2: PrefetchGhost|
        pf_cta_inv(se, plan, h2, post) by {
        lemma_pf_warp_preserve(se, p, plan, g, PfStepPair { pre, post }, gw);
        assert(pf_cta_inv(se, plan, h, post));
    }
    (b, h)
}

} // verus!
