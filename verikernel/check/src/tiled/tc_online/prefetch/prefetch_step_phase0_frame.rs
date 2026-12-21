//! Phase 0 invariant framing, pure instructions, and the barrier initialization fence.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Helper: `pf_scalar_before(sites, pc) == 0` whenever `pc <= lim` and all sites have `pc > lim`.
pub proof fn lemma_pf_scalar_before_zero_le(sites: Seq<PfScalarStoreSite>, pc: nat, lim: nat)
    requires
        pc <= lim,
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc > lim,
    ensures
        pf_scalar_before(sites, pc) == 0nat,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let prev = sites.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).pc > lim by {
            assert(prev[k] == sites[k]);
        }
        lemma_pf_scalar_before_zero_le(prev, pc, lim);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

/// Helper: preserve `pf_acc_inv` and `pf_epi_inv` during Phase 0 (`pc <= barsync_pc`).
pub(super) proof fn lemma_pf_phase0_acc_epi_frame(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_acc_inv(se, plan, g, sp.pre),
        pf_epi_inv(se, plan, g, sp.pre),
        g.phase == 0 && se.rc.lay == plan.lay,
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_exit_pc,
        sp.pre.threads.len() == se.rc.lay.num_threads as nat,
        sp.post.threads.len() == se.rc.lay.num_threads as nat,
        sp.post.pending_stores == sp.pre.pending_stores && sp.post.pending_wgmmas
            == sp.pre.pending_wgmmas && sp.post.next_bulk_group == sp.pre.next_bulk_group
            && sp.post.events == sp.pre.events && sp.post.global_ideal == sp.pre.global_ideal,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] sp.pre.threads[u]).pc <= plan.barsync_pc,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] sp.post.threads[u]).pc
                <= plan.barsync_pc,
        se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128 && 1 <= se.rc.lay.n_blks <= 4,
        !se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 32,
        (plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi(),
    ensures
        pf_acc_inv(se, plan, g, sp.post),
        pf_epi_inv(se, plan, g, sp.post),
{
    assert(pf_acc_regs_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_regs_inv);
        let n = se.rc.lay.num_threads as nat;
        let na = se.rc.lay.num_acc();
        assert forall|t: int| 0 <= t < n implies sp.post.threads[t].pc < plan.loop_hdr_pc by {
            assert(sp.post.threads[t].pc <= plan.barsync_pc);
        }
    }
    assert(pf_acc_wgmma_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_mma_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_mma_inv);
    }
    assert(pf_epi_scalar_inv(se, plan, g, sp.post)) by {
        reveal(pf_epi_scalar_inv);
        if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
            assert(forall|k: int|
                0 <= k < store_sites@.len() ==> (#[trigger] store_sites@[k]).pc > plan.barsync_pc)
                by {
                reveal(pf_epi_valid);
            }
            assert forall|u: int| 0 <= u < 32 implies #[trigger] g.scalar_stored[u] == 0nat
                && pf_scalar_before(store_sites@, sp.pre.threads[u].pc) == 0nat && pf_scalar_before(
                store_sites@,
                sp.post.threads[u].pc,
            ) == 0nat by {
                lemma_pf_scalar_before_zero_le(
                    store_sites@,
                    sp.pre.threads[u].pc,
                    plan.barsync_pc as nat,
                );
                lemma_pf_scalar_before_zero_le(
                    store_sites@,
                    sp.post.threads[u].pc,
                    plan.barsync_pc as nat,
                );
                assert(g.scalar_stored[u] == pf_scalar_before(store_sites@, sp.pre.threads[u].pc));
            }
        }
    }
    assert(pf_epi_tma_smem_inv(se, plan, g, sp.post)) by {
        reveal(pf_epi_tma_smem_inv);
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_wait_pc,
            epi_br_pc,
            ..
        } = plan.flavor {
            assert(epi_fence_pc > plan.barsync_pc && epi_wait_pc > plan.barsync_pc && epi_br_pc
                > plan.barsync_pc && epi_st_sites@.len() == 4 * (se.rc.lay.n_blks as int) && (
            forall|sc: int|
                0 <= sc < epi_st_sites@.len() ==> (#[trigger] epi_st_sites@[sc]).pc
                    > plan.barsync_pc)) by {
                reveal(pf_epi_valid);
            }
            assert forall|t: int| 0 <= t < 128 implies !g.epi_fenced[t] by {
                assert(sp.pre.threads[t].pc <= plan.barsync_pc);
            }
            assert forall|g_w: int| 0 <= g_w < 4 implies g.epi_st_done[g_w] == 0nat by {
                if g.epi_st_done[g_w] > 0 {
                    assert(sp.pre.threads[32 * g_w + 0].pc > epi_st_sites@[0].pc);
                }
            }
            assert forall|g_w: int, lane: int, sc: int|
                0 <= g_w < 4 && 0 <= lane < 32 && 0 <= sc < 4 * (se.rc.lay.n_blks as int) implies ((
            #[trigger] sp.post.threads[32 * g_w + lane]).pc > (#[trigger] epi_st_sites@[sc]).pc
                <==> sc < g.epi_st_done[g_w]) by {
                assert(sp.post.threads[32 * g_w + lane].pc <= plan.barsync_pc);
            }
            assert forall|sc: int, ri: int|
                0 <= sc < 4 * (se.rc.lay.n_blks as int) && 0 <= ri < 4 implies (
            #[trigger] epi_cvt_sites@[4 * sc + ri]).pc > plan.barsync_pc by {
                reveal(pf_epi_valid);
                assert(epi_st_sites@[sc].pc > plan.barsync_pc);
            }
        }
    }
    lemma_pf_tma_stores_before_exit(se, plan, PfGhostPair { g, g2: g }, sp);
}

/// Phase 0 pure single-thread step on thread `t`.
pub(super) proof fn lemma_pf_phase0_pure(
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
        g.phase == 0 && 0 <= t < se.contexts.len(),
        ({
            let pc = pre.threads[t].pc;
            pc < plan.barsync_pc && pc != plan.init_br_pc && pc != plan.init_fence_pc && !(exists|
                i: int,
            |
                0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc == pc)
        }),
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
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre)
        && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
        == 0 && g.th_iter.len() == se.contexts.len() && g.th_iter[t] == 0 && (t > 0
        ==> pre.threads[t].pc < plan.init_br_pc || pre.threads[t].pc >= plan.init_join_pc)) by {
        reveal(pf_ctrl_inv);
    }
    let pc = pre.threads[t].pc as int;
    assert(pf_pure_line_ok(
        &se.rc.l,
        plan.env,
        se.lines[pc],
        plan.sym_at@[pc],
        plan.sym_at@[pc + 1],
    )) by {
        reveal(pf_init_valid);
    }
    lemma_pf_env_valid_at(se, p, plan, g, t);
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let sc = PfPureStepCtx {
        s: se.rc.s,
        l: se.rc.l,
        inp: se.rc.inp,
        svc: se.svc,
        c: se.c,
        place: se.rc.place,
        lines: se.lines,
        contexts: se.contexts,
        env: plan.env,
        t,
        ec: pf_eval_ctx(se.rc, g, t),
    };
    let post = lemma_pf_pure_cta_step(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1]);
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
        assert forall|i: int| 0 <= i < plan.init_sites@.len() implies (plan.init_sites@[i].pc
            < post.threads[0].pc) == (plan.init_sites@[i].pc < pre.threads[0].pc) by {}
    }
    lemma_pf_sym_frame_single(se, plan, gp, sp, t);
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

/// Phase 0 `FenceMbarrierInitReleaseCluster` step on thread 0 at `init_fence_pc`.
pub(super) proof fn lemma_pf_phase0_fence(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 0 && pre.threads.len() > 0 && pre.threads[0].pc == plan.init_fence_pc,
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
            0,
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
                0,
            ) ==> p2 == post,
        pf_cta_inv(se, plan, g, post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    assert(se.contexts.len() > 0) by {
        reveal(PrefetchLayout::valid);
    }
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre)
        && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
        == 0) by {
        reveal(pf_ctrl_inv);
    }
    assert(se.lines[plan.init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    }) && pf_sym_subsumes(
        plan.sym_at@[plan.init_fence_pc as int],
        plan.sym_at@[plan.init_fence_pc as int + 1],
    ) && (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc
            < plan.init_fence_pc)) by {
        reveal(pf_init_valid);
    }
    let post = lemma_pf_step_init_fence(se, pre);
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
        assert forall|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc < post.threads[0].pc implies {
            let it = #[trigger] plan.init_sites@[i];
            let mb = pf_init_site_addr(se.rc, it);
            post.barrier_released.dom().contains(mb) && post.barrier_released[mb]
                && post.barrier_release_clock.dom().contains(mb) && post.barrier_release_clock[mb]
                <= post.vclock[0][0]
        } by {
            let it = plan.init_sites@[i];
            let mb = pf_init_site_addr(se.rc, it);
            assert(it.pc < pre.threads[0].pc);
            assert(pre.barriers.dom().contains(mb));
        }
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

} // verus!
