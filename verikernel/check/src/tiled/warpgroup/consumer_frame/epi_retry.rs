//! State preservation for an unsuccessful epilogue parity poll.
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
pub proof fn lemma_wait_retry(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc as nat,
    ensures
        wg_cta_inv(ctx, plan, post, g),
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
                false,
            )
        }),
{
    hide(wg_out_bytes_ok);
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
    assert(wg_cta_inv(ctx, plan, ps, g)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(wg_epi_inv);
        reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
        assert(ps.threads[t].pc == wait_bra_pc && ps.threads[t].p[pred.id as int] == Some(false));
        assert(plan.sym_at@[wait_bra_pc as int].matches_thread(
            wg_eval_env(ctx, plan, t, lay.trips()),
            ps.threads[t],
        ));
        assert(cons_epi_frame_ok(ctx, plan, pre, ps, g, g)) by {
            assert forall|si: nat| si < lay.stages as nat implies {
                let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                ps.barriers[fm] == pre.barriers[fm] && ps.barriers[em] == pre.barriers[em]
                    && ps.consumer_cursor[t].get(fm) == pre.consumer_cursor[t].get(fm)
            } by {
                let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            }
        }
        lemma_cons_epi_frame_base(ctx, plan, pre, ps, g, g);
        assert forall|ct: int|
            #![trigger ps.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, ps, g, ct) by {
            let _ = pre.threads[128 + ct];
        }
        assert forall|a2: int|
            eaddr <= a2 < eaddr + (epi_bytes as int)
                && #[trigger] ps.smem_unpublished_generic.dom().contains(
                a2,
            ) implies spec_smem_write_observed(ps, ps.smem_unpublished_generic[a2] as int, a2) by {
            reveal(spec_smem_write_observed);
            assert(!pre.smem_tma_sync.dom().contains(a2));
            let o = pre.smem_unpublished_generic[a2];
            let (w, _) = pre.smem_last_write[a2];
            assert(ps.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        lemma_epi_memory_frame(ctx, plan, pre, ps, g, g);
        lemma_epi_matrix_frame(ctx, plan, pre, ps, g, t);
        super::epi_memory::lemma_epi_queue_frame(ctx, plan, pre, ps, g);
        lemma_wg_epi_tma_intro(ctx, plan, ps, g);
    }
    ps
}

} // verus!
