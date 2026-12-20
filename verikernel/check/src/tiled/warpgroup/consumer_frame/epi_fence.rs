//! Apply the epilogue publication fence to one thread.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_fence_memory::*;
use super::epi_geom::WgCvtCtx;
use super::matrix_inputs::*;
use super::mbar_model::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Helper: no consumer thread at `pc > cons_exit_label_pc` has pending WGMMAs in its warpgroup.
pub proof fn lemma_epi_no_pending_wgmma(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    t: int,
    inst: KernelInst,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        st.threads[t].pc > plan.pcs.cons_exit_label_pc,
    ensures
        wgmma_reg_hazard_free(st.pending_wgmmas, t, inst),
        st.pending_wgmmas.filter(
            |pw: PendingWgmma| pw.warpgroup == (1 + (t - 128) / 128) as nat,
        ).len() == 0,
        forall|i: int|
            0 <= i < st.pending_wgmmas.len() ==> (#[trigger] st.pending_wgmmas[i]).warpgroup != (1
                + (t - 128) / 128) as nat,
{
    lemma_cons_wg_pc_order(ctx, plan);
    let ct = t - 128;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    assert(st.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
        let _ = st.threads[128 + ct];
        let _ = g.wgmma_k[cwg];
        if plan.pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg)].pc && st.threads[128 * (1
            + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
            assert(st.threads[128 * (1 + cwg) + (ct % 128)].pc <= plan.pcs.cons_wgmma_wait_pc);
        }
    }
    lemma_wg_filter_empty_implies_none(st.pending_wgmmas, wg);
    assert((t / 128) as nat == wg);
}

/// Existence, determinism, and `wg_cta_inv` preservation for `FenceProxyAsyncSharedCta` at `fence_pc`.
#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_fence_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { fence_pc, .. } && pre.threads[t].pc
            == fence_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members,
                    pre,
                    p2,
                    t,
                ) ==> p2 == post)
            &&& wg_cta_inv(ctx, plan, post, g2)
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        epi_swizzle,
        stmatrix_sites,
        fence_pc,
        arr_pc,
        wait_pc,
        wait_bra_pc,
        s2g_pc,
        commit_pc,
        bulk_wait_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites@,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
        ),
        _ => (
            0u32,
            0u32,
            0u32,
            verikernel_model::launch::SwizzleKind::Linear,
            Seq::empty(),
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
        ),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(ctx.lines()[fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceProxyAsyncSharedCta,
    }) && plan.sym_at@[arr_pc as int] == plan.sym_at@[fence_pc as int] && fence_pc + 1 == arr_pc)
        by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let (post, clk) = lemma_epi_fence_step(cc, pre, t);
    assert forall|a: int|
        pre.barriers.dom().contains(a) implies #[trigger] post.barrier_released.get(a)
        == pre.barrier_released.get(a) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        assert(barrier_visible_to(pre, t, a));
    }
    assert forall|a: int|
        pre.barriers.dom().contains(a) implies #[trigger] post.barrier_release_clock.get(a)
        == pre.barrier_release_clock.get(a) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        assert(barrier_visible_to(pre, t, a));
    }
    let g2 = WgGhost { epi: EpiGhost { fenced: g.epi.fenced.update(ct0, true), ..g.epi }, ..g };
    assert(cta_threads_well_formed(post)) by {
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(wg_slots_inv);
        reveal(WgSymFile::matches_thread);
        reveal(spec_fence_next_unpub);
        reveal(spec_fence_next_last_write);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        assert forall|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l,ctx.place(),si)]
            si < lay.stages as nat implies forall|a: int|
            #![trigger post.smem.get(a)]
            (lay.slot_a_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_a_addr(
                &ctx.l,
                ctx.place(),
                si,
            ) + (lay.a_bytes as int) || lay.slot_b_addr(&ctx.l, ctx.place(), si) <= a
                < lay.slot_b_addr(&ctx.l, ctx.place(), si) + (lay.b_bytes as int))
                ==> post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a) by {
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            assert forall|a: int|
                #![trigger post.smem.get(a)]
                (lay.slot_a_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_a_addr(
                    &ctx.l,
                    ctx.place(),
                    si,
                ) + lay.a_bytes || lay.slot_b_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_b_addr(
                    &ctx.l,
                    ctx.place(),
                    si,
                ) + lay.b_bytes) implies post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a) by {
                assert(!pre.smem_unpublished_generic.dom().contains(a)
                    && !pre.smem_last_write.dom().contains(a));
            }
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    lemma_fence_memory(ctx, plan, pre, post, g, t);
    reveal(wg_cta_inv);
    (post, g2)
}

} // verus!
