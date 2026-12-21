//! The successful poll acquires the completed barrier phase.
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
use super::epi_control::*;
use super::epi_cvt_fence::*;
use super::epi_fence::*;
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

#[verifier::rlimit(80)]
pub proof fn lemma_ready_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc as nat,
        wg_count_false(g.epi.epi_arrived) == 0,
    ensures
        cons_epi_frame_ok(ctx, plan, pre, post, g, g),
        ({
            let ep = plan.epilogue;
            let pc = ep->TmaStoreS2g_wait_pc;
            let addr = region_base_addr(
                &ctx.l,
                ctx.place(),
                ep->TmaStoreS2g_epi_bar_region,
            )->Some_0;
            let pred = wg_wait_pred(ctx.lines(), pc);
            post == mbar_wait_post(
                pre,
                t,
                pre.threads[t],
                pred,
                addr,
                pre.barriers[addr],
                0nat,
                false,
                ctx.lines()[pc as int]->Inst_inst,
                true,
            )
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (epi_bar_region, epi_off, epi_bytes, wait_pc, wait_bra_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            wait_pc,
            wait_bra_pc,
            ..
        } => (epi_bar_region, epi_off, epi_bytes, wait_pc, wait_bra_pc),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    let pred = wg_wait_pred(ctx.lines(), wait_pc);
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let a = super::epi_poll::lemma_poll_args(ctx, plan, pre, g, t);
    let ready = a.ready_allowed;
    let (ps, pr) = lemma_wg_mbar_wait_model(cc, pre, a);
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
    reveal(WgSymFile::matches_thread);
    assert(pre.threads[128 + ct0].pc == wait_pc);
    assert(pr.barriers.dom() =~= pre.barriers.dom());
    assert(pr.threads[t].pc == wait_bra_pc && pr.threads[t].p[pred.id as int] == Some(true));
    assert(plan.sym_at@[wait_bra_pc as int].matches_thread(
        wg_eval_env(ctx, plan, t, lay.trips()),
        pr.threads[t],
    ));
    assert(cons_epi_frame_ok(ctx, plan, pre, pr, g, g)) by {
        assert forall|si: nat| si < lay.stages as nat implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            forall|ct: int|
                0 <= ct < lay.cons_threads() ==> (#[trigger] pr.consumer_cursor[128 + ct]).get(fm)
                    == pre.consumer_cursor[128 + ct].get(fm)
        } by {
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            assert(fm != eb && pr.consumer_cursor[t].get(fm) == pre.consumer_cursor[t].get(fm));
            assert forall|ct: int| 0 <= ct < lay.cons_threads() implies (
            #[trigger] pr.consumer_cursor[128 + ct]).get(fm) == pre.consumer_cursor[128 + ct].get(
                fm,
            ) by {
                if t != 128 + ct {
                    assert(pr.consumer_cursor[128 + ct] == pre.consumer_cursor[128 + ct]);
                }
            }
        }
        assert forall|si: nat| si < lay.stages as nat implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            pr.barriers[fm] == pre.barriers[fm] && pr.barriers[em] == pre.barriers[em]
                && pr.consumer_cursor[t].get(fm) == pre.consumer_cursor[t].get(fm)
        } by {
            let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    pr
}

#[verifier::rlimit(80)]
pub proof fn lemma_ready_epi(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
    pr: CtaState,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc as nat,
        wg_count_false(g.epi.epi_arrived) == 0,
        cta_state_shapes(pr, ctx.n_threads()),
        pr.smem == pre.smem,
        pr.smem_ideal == pre.smem_ideal,
        pr.packed_regs == pre.packed_regs,
        pr.smem_last_write == pre.smem_last_write,
        pr.smem_last_reads == pre.smem_last_reads,
        pr.smem_unpublished_generic == pre.smem_unpublished_generic,
        pr.smem_tma_sync == pre.smem_tma_sync,
        pr.barrier_phase_vclock == pre.barrier_phase_vclock,
        pr.next_bulk_group == pre.next_bulk_group,
        pr.pending_stores == pre.pending_stores,
        pr.events == pre.events,
        pr.global_ideal == pre.global_ideal,
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> pr.vclock[u][r]
                >= pre.vclock[u][r],
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] pr.threads[u] == pre.threads[u]
                && pr.consumer_cursor[u] == pre.consumer_cursor[u],
        ({
            let ep = plan.epilogue;
            let pc = ep->TmaStoreS2g_wait_pc;
            let br = ep->TmaStoreS2g_wait_bra_pc;
            let addr = region_base_addr(
                &ctx.l,
                ctx.place(),
                ep->TmaStoreS2g_epi_bar_region,
            )->Some_0;
            let pred = wg_wait_pred(ctx.lines(), pc);
            &&& pr.barriers[addr] == phase::Phase { observed: true, ..pre.barriers[addr] }
            &&& wg_cursor_val(pr.consumer_cursor[t], addr) == 1
            &&& (pre.barrier_phase_vclock.dom().contains((addr, 0nat)) ==> forall|u: int|
                0 <= u < ctx.n_threads() ==> #[trigger] pr.vclock[t][u]
                    >= pre.barrier_phase_vclock[(addr, 0nat)][u])
            &&& pr.threads[t].pc == br && pr.threads[t].r == pre.threads[t].r
            &&& pred.id < pr.threads[t].p.len() && pr.threads[t].p[pred.id as int] == Some(true)
            &&& plan.sym_at@[br as int].r == plan.sym_at@[pc as int].r
        }),
    ensures
        wg_epi_inv(ctx, plan, pr, g),
{
    hide(wg_out_bytes_ok);
    hide(wg_epi_queue_ok);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let ep = plan.epilogue;
    let wait_pc = ep->TmaStoreS2g_wait_pc;
    let wait_bra_pc = ep->TmaStoreS2g_wait_bra_pc;
    let eb = region_base_addr(&ctx.l, ctx.place(), ep->TmaStoreS2g_epi_bar_region)->Some_0;
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    assert(pre.barrier_phase_vclock.dom().contains((eb, 0nat)));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies pr.vclock[128][u]
        >= pre.barrier_phase_vclock[(eb, 0nat)][u] || !wg_passed_wait(
        ctx.lines(),
        wait_pc,
        wait_bra_pc,
        plan.pcs.ret_pc,
        pr.threads[128],
    ) by {
        if t == 128 {
            assert(pr.vclock[t][u] >= pre.barrier_phase_vclock[(eb, 0nat)][u]);
        }
    }
    assert forall|ct: int|
        #![trigger pr.threads[128 + ct]]
        0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, pr, g, ct) by {
        assert(wg_epi_tma_thread_ok(ctx, plan, pre, g, ct));
        if 128 + ct == t {
            assert(wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                pr.threads[128 + ct],
            ));
        } else {
            assert(pr.threads[128 + ct] == pre.threads[128 + ct]);
        }
    }
    lemma_epi_memory_frame(ctx, plan, pre, pr, g, g);
    lemma_epi_matrix_frame(ctx, plan, pre, pr, g, t);
    super::epi_memory::lemma_epi_queue_frame(ctx, plan, pre, pr, g);
    lemma_wg_epi_tma_intro(ctx, plan, pr, g);
}

} // verus!
