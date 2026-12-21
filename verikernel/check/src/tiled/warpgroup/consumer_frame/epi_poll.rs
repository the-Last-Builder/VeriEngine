//! Binding of the epilogue parity poll to its barrier and predicate.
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

use verikernel_model::satisfaction::grouped::barrier::transaction;
verus! {

#[verifier::rlimit(40)]
pub proof fn lemma_poll_args(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (a:
    WgMbarWaitArgs)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc as nat,
    ensures
        ({
            let ep = plan.epilogue;
            let wait_pc = ep->TmaStoreS2g_wait_pc;
            let wait_bra_pc = ep->TmaStoreS2g_wait_bra_pc;
            let pred = wg_wait_pred(ctx.lines(), wait_pc);
            let epi_bar_region = ep->TmaStoreS2g_epi_bar_region;
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let inst = KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            };
            &&& a.t == t && a.addr == eb && a.pred == pred && a.cur == 0 && !a.init_empty_poll
            &&& a.ready_allowed == (wg_count_false(g.epi.epi_arrived) == 0)
            &&& ctx.lines()[wait_pc as int] == (FlatPtxLine::Inst { inst }) && wait_pc + 1
                == wait_bra_pc
            &&& (pred.id as int) < plan.sym_at@[wait_pc as int].p.len()
            &&& plan.sym_at@[wait_bra_pc as int] == WgSymFile {
                p: plan.sym_at@[wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
                ..plan.sym_at@[wait_pc as int]
            }
        }),
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        cta_threads_well_formed(pre),
        pre.threads[a.t].pc < ctx.lines().len(),
        ctx.lines()[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            },
        }),
        a.pred.id < pre.threads[a.t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::MbarrierWaitParity { target: a.target, parity: a.parity, pred: a.pred },
        ),
        resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[a.t], a.target) == Some(a.addr),
        transaction::resolve_parity(pre.threads[a.t], a.parity) == Some(a.bit),
        barrier_visible_to(pre, a.t, a.addr),
        a.cur == (if pre.consumer_cursor[a.t].dom().contains(a.addr) {
            pre.consumer_cursor[a.t][a.addr]
        } else {
            0nat
        }),
        a.init_empty_poll == (a.cur == 0 && pre.barriers[a.addr].generation == 0 && a.bit == 1),
        a.init_empty_poll || phase::waiting_for(pre.barriers[a.addr], a.cur, a.bit),
        phase::parity_passes(pre.barriers[a.addr], a.bit) == a.ready_allowed,
        pre.barrier_phase_vclock.dom().contains((a.addr, a.cur)) ==> pre.barrier_phase_vclock[(
            a.addr,
            a.cur,
        )].len() == ctx.members.len(),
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
    let target = MbarTarget::StaticRegion { region_id: epi_bar_region };
    let parity = ParityOperand::Imm { val: 0 };
    let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
    assert(ctx.lines()[wait_pc as int] == (FlatPtxLine::Inst { inst }) && wait_pc + 1 == wait_bra_pc
        && (pred.id as int) < plan.sym_at@[wait_pc as int].p.len()
        && plan.sym_at@[wait_bra_pc as int] == WgSymFile {
        p: plan.sym_at@[wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
        ..plan.sym_at@[wait_pc as int]
    }) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, t, inst);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, eb) && pre.barriers.dom().contains(eb) && (pred.id as int)
        < pre.threads[t].p.len() && (pre.barrier_phase_vclock.dom().contains((eb, 0nat))
        ==> pre.barrier_phase_vclock[(eb, 0nat)].len() == ctx.n_threads())) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
    }
    let ready = wg_count_false(g.epi.epi_arrived) == 0;
    assert(wg_cursor_val(pre.consumer_cursor[t], eb) == 0nat && phase::waiting_for(
        pre.barriers[eb],
        0nat,
        0,
    ) && phase::parity_passes(pre.barriers[eb], 0) == ready) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert(128 + ct0 == t);
        let _ = pre.threads[128 + ct0];
    }
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let a = WgMbarWaitArgs {
        t,
        target,
        parity,
        pred,
        addr: eb,
        bit: 0,
        cur: 0nat,
        init_empty_poll: false,
        ready_allowed: ready,
    };
    a
}

} // verus!
