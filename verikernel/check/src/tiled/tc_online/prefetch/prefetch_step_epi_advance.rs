//! Warp PC movement and invariant preservation for each legal matrix store.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_chunk::*;
use super::prefetch_step_epi_cvt::*;
use super::prefetch_step_epi_footprint::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pf_st_order(sts: Seq<PfStSite>, i: int, j: int)
    requires
        0 <= i < j < sts.len(),
        forall|k: int| 0 < k < sts.len() ==> sts[k - 1].pc < (#[trigger] sts[k]).pc,
    ensures
        sts[i].pc < sts[j].pc,
    decreases j,
{
    if i + 1 < j {
        lemma_pf_st_order(sts, i, j - 1);
    }
}

proof fn lemma_pf_stage_pcs(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    w: int,
)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        plan.lay == se.rc.lay,
        pf_epi_tma_smem_inv(se, plan, g, sp.pre),
        pf_epi_shapes_inv(se.rc, g),
        0 <= w < 4,
        g.epi_st_done[w] < 4 * plan.lay.n_blks,
        ({
            let d = pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int);
            &&& pf_warp_site(se, sp.pre, d) && pf_matrix_move(sp, d)
        }),
    ensures
        ({
            let h = pf_st_ghost(g, w);
            &&& forall|u: int|
                0 <= u < 4 ==> {
                    &&& (#[trigger] h.epi_st_done[u]) <= 4 * plan.lay.n_blks
                    &&& forall|l: int, j: int|
                        0 <= l < 32 && 0 <= j < 4 * plan.lay.n_blks ==> ((
                        #[trigger] sp.post.threads[32 * u + l]).pc > (#[trigger] pf_st_sites(
                            plan,
                        )[j]).pc <==> j < h.epi_st_done[u])
                }
        }),
{
    let sc = g.epi_st_done[w] as int;
    let h = pf_st_ghost(g, w);
    let sts = pf_st_sites(plan);
    lemma_pf_stage_order(se, plan);
    reveal(pf_epi_tma_smem_inv);
    assert forall|u: int, l: int, j: int|
        0 <= u < 4 && 0 <= l < 32 && 0 <= j < 4 * plan.lay.n_blks implies ((
    #[trigger] sp.post.threads[32 * u + l]).pc > (#[trigger] sts[j]).pc <==> j
        < h.epi_st_done[u]) by {
        assert(sp.pre.threads[32 * u + l].pc > sts[j].pc <==> j < g.epi_st_done[u]);
        if w == u && sc < j {
            lemma_pf_st_order(sts, sc, j);
        }
    }
}

proof fn lemma_pf_advance_smem(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    w: int,
)
    requires
        pf_warp_entry(se, p, plan, g, sp.pre, w),
        ({
            let d = pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int);
            &&& pf_warp_site(se, sp.pre, d) && pf_matrix_move(sp, d)
        }),
    ensures
        pf_epi_tma_smem_inv(se, plan, pf_st_ghost(g, w), sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let h = pf_st_ghost(g, w);
    let gp = PfGhostPair { g, g2: h };
    let f = plan.flavor;
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(se.rc, plan, w, sc);
    let ap = f->WgmmaTmaEpi_epi_arrive_pc;
    let wp = f->WgmmaTmaEpi_epi_wait_pc;
    lemma_pf_epi_entry(se, p, plan, g, a, 32 * w);
    lemma_pf_stage_order(se, plan);
    lemma_pf_stage_pcs(se, plan, g, sp, w);
    assert(d.pc < f->WgmmaTmaEpi_epi_fence_pc);
    assert forall|u: int| 32 * w <= u < 32 * w + 32 implies (#[trigger] a.threads[u]).pc
        == d.pc by {
        assert(a.threads[32 * w + (u - 32 * w)].pc == d.pc);
    }
    assert(pf_publish_clocks(se.rc, plan, gp, sp));
    assert forall|u: int| 0 <= u < 4 implies (#[trigger] g.epi_st_done[u]) <= 4
        * se.rc.lay.n_blks by {
        reveal(pf_epi_tma_smem_inv);
    }
    assert forall|u: int, j: int| 0 <= u < 4 && 0 <= j < g.epi_st_done[u] implies {
        &&& j < 4 * se.rc.lay.n_blks && (u != w || j != 4 * (sc / 4) + sc % 4)
        &&& #[trigger] pf_epi_st_chunk_ok(se.rc, g, a, ap, wp, u, j)
    } by {
        reveal(pf_epi_tma_smem_inv);
    }
    lemma_pf_warp_old(se, plan, gp, sp, d, sc / 4);
    lemma_pf_new_chunk(se, p, plan, g, sp, w);
    assert forall|u: int, j: int|
        0 <= u < 4 && 0 <= j < h.epi_st_done[u] implies #[trigger] pf_epi_st_chunk_ok(
        se.rc,
        h,
        b,
        ap,
        wp,
        u,
        j,
    ) by {
        if j < g.epi_st_done[u] {
            assert(pf_epi_st_chunk_ok(se.rc, h, b, ap, wp, u, j));
        }
    }
    assert(pf_arrived(b, ap) =~= pf_arrived(a, ap));
    assert forall|i: int| 0 <= i < pf_cv_sites(plan).len() implies (#[trigger] pf_cv_sites(
        plan,
    )[i]).pc != d.pc by {
        if pf_cv_sites(plan)[i].pc == d.pc {
            lemma_pf_cv_site(se, plan, i / 4, i % 4);
            assert(4 * (i / 4) + i % 4 == i);
        }
    }
    assert(pf_stage_move(se, plan, gp, sp)) by {
        reveal(pf_epi_tma_smem_inv);
        assert forall|u: int| 32 * w <= u < 32 * w + 32 implies #[trigger] pf_unwritten_regs(
            se,
            sp,
            u,
        ) by {
            assert(b.threads[u].r == a.threads[u].r);
        }
    }
    lemma_pf_stage_finish(se, plan, gp, sp);
}

pub(super) proof fn lemma_pf_warp_preserve(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    w: int,
)
    requires
        pf_warp_entry(se, p, plan, g, sp.pre, w),
        sp.post.threads.len() == 128,
        pf_matrix_step(se, sp, pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int)),
    ensures
        pf_cta_inv(se, plan, pf_st_ghost(g, w), sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    let h = pf_st_ghost(g, w);
    let gp = PfGhostPair { g, g2: h };
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(se.rc, plan, w, sc);
    lemma_pf_epi_entry(se, p, plan, g, a, 32 * w);
    lemma_pf_stage_order(se, plan);
    lemma_pf_warp_site(se, p, plan, g, a, w);
    lemma_pf_matrix_move(se, sp, d);
    lemma_pf_warp_ring(se, g.ring, sp, d, sc / 4);
    lemma_pf_st_site(se, plan, sc);
    assert(plan.loop_exit_pc < d.pc < plan.flavor->WgmmaTmaEpi_epi_fence_pc);
    assert forall|u: int| 32 * w <= u < 32 * w + 32 implies (#[trigger] a.threads[u]).pc
        == d.pc by {
        assert(a.threads[32 * w + (u - 32 * w)].pc == d.pc);
    }
    assert forall|u: int| 0 <= u < 128 implies #[trigger] spec_state_well_formed(b.threads[u]) by {
        assert(spec_state_well_formed(a.threads[u]));
    }
    assert(g.th_ew_passed.len() == 128) by {
        reveal(pf_ctrl_inv);
    }
    assert(pf_epi_progress(se, plan, gp, sp));
    lemma_pf_epi_frame(se, p, plan, gp, sp, 32 * w);
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    lemma_pf_events_frame(se, plan, gp, sp);
    lemma_pf_no_issue(se, plan, gp, sp);
    lemma_pf_advance_smem(se, p, plan, g, sp, w);
    reveal(pf_epi_scalar_inv);
}

} // verus!
