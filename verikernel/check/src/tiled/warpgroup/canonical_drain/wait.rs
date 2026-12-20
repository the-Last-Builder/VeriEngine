//! A least-iteration waiter can observe a completed phase once pending loads are serviced.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::super::consumer_frame::cons_epi_frame::*;
use super::super::consumer_frame::epi_geom::*;
use super::super::consumer_frame::matrix_inputs::*;
use super::super::consumer_frame::mbar_model::*;
use super::super::consumer_frame::*;
use super::super::plan_geo::*;
use super::super::sym::*;
use super::rank::*;
use super::selection::*;
use verikernel_model::satisfaction::grouped::barrier::transaction;
verus! {

proof fn lemma_laps(lo: nat, hi: nat, n: nat, s: nat)
    requires
        lo <= hi,
        2 <= n,
        s < n,
    ensures
        slot_laps_done(lo, n, s) <= slot_laps_done(hi, n, s),
    decreases hi - lo,
{
    hide(slot_laps_done);
    if lo < hi {
        lemma_slot_laps_step(lo, n, s);
        lemma_laps(lo + 1, hi, n, s);
    }
}

pub open spec fn passed(ctx: WgCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let pc = pre.threads[t].pc;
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
    &&& post.threads[t].p[wg_wait_pred(ctx.lines(), pc as usize).id as int] == Some(true)
}

#[verifier::rlimit(40)]
pub proof fn lemma_full(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        g.bar_done,
        128 <= t,
        pre.pending_loads.len() == 0,
        pre.threads[t].pc == plan.pcs.cons_wait_pc,
    ensures
        passed(ctx, pre, post, t),
{
    hide(slot_laps_done);
    lemma_order(ctx, plan);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_thread(ctx, plan, pre, g, t);
    lemma_thread(ctx, plan, pre, g, 0);
    let a = cons_loop_wait::lemma_cons_wait_full_args(ctx, plan, pre, g, t);
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let n = plan.layout.stages as nat;
    let s = k % n;
    lemma_mod_bound(k as int, n as int);
    lemma_slot_laps_step(k, n, s);
    let p = plan.pcs;
    assert(earlier(plan, pre, g, t, 0));
    assert(k < g.prod_iter[0]);
    lemma_laps(k + 1, wg_prod_issued_k(p, g, pre, 0), n, s);
    assert(a.ready_allowed) by {
        reveal(wg_cta_inv);
        reveal(wg_slots_inv);
        assert(pre.barriers[plan.layout.full_bar_addr(&ctx.l, ctx.place(), s)].expected == 1);
        assert(pre.threads[128 + ct] == pre.threads[t]);
        assert(slot_laps_done(wg_cons_done_k(p, g, pre, ct), n, s) == k / n);
        match g.slots[s as int] {
            SlotPhase::Readable { epoch, arrived } => {
                assert(epoch == k / n && !arrived[ct]);
            },
            _ => {
                assert(false);
            },
        }
    }
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let (_, pr) = lemma_wg_mbar_wait_model(cc, pre, a);
    pr
}

proof fn lemma_empty_generation(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, 0),
        g.bar_done,
        pre.pending_loads.len() == 0,
        pre.threads[0].pc == plan.pcs.prod_wait_pc,
    ensures
        ({
            let n = plan.layout.stages as nat;
            let k = g.prod_iter[0];
            pre.barriers[plan.layout.empty_bar_addr(&ctx.l, ctx.place(), k % n)].generation == k / n
        }),
{
    hide(slot_laps_done);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, pre, g, 0);
    let p = plan.pcs;
    let k = g.prod_iter[0];
    let n = plan.layout.stages as nat;
    let s = k % n;
    lemma_mod_bound(k as int, n as int);
    lemma_slot_laps_step(k, n, s);
    reveal(wg_cta_inv);
    reveal(wg_slots_inv);
    assert(pre.barriers[plan.layout.full_bar_addr(&ctx.l, ctx.place(), s)].expected == 1);
    assert(wg_prod_issued_k(p, g, pre, 0) == k);
    if let SlotPhase::Readable { epoch, arrived } = g.slots[s as int] {
        assert(epoch + 1 == k / n);
        assert forall|ct: int| 0 <= ct < arrived.len() implies #[trigger] arrived[ct] by {
            lemma_thread(ctx, plan, pre, g, 128 + ct);
            assert(earlier(plan, pre, g, 0, 128 + ct));
            assert(k <= g.cons_iter[ct]);
            lemma_laps(k, wg_cons_done_k(p, g, pre, ct), n, s);
        }
        lemma_all_set(arrived);
    }
}

proof fn lemma_pass(ctx: WgCtx, pre: CtaState, any: CtaState, t: int) -> (post: CtaState)
    requires
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        pre.threads[t].pc <= usize::MAX,
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            any,
            t,
        ),
        ctx.lines()[pre.threads[t].pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { target, parity, .. },
        } && match (
            resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], target),
            transaction::resolve_parity(pre.threads[t], parity),
        ) {
            (Some(a), Some(bit)) => phase::parity_passes(pre.barriers[a], bit),
            _ => false,
        },
    ensures
        passed(ctx, pre, post, t),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let pred = inst->MbarrierWaitParity_pred;
    let a = resolve_mbar_target(&ctx.l, ctx.place(), th, inst->MbarrierWaitParity_target)->Some_0;
    let bit = transaction::resolve_parity(th, inst->MbarrierWaitParity_parity)->Some_0;
    let cur = wg_cursor_val(pre.consumer_cursor[t], a);
    let b = pre.barriers[a];
    let init = cur == 0 && b.generation == 0 && bit == 1;
    let pr = mbar_wait_post(pre, t, th, pred, a, b, cur, init, inst, true);
    assert(pred == wg_wait_pred(ctx.lines(), th.pc as usize));
    assert(pred.id < th.p.len());
    assert(pr.threads[t].p[pred.id as int] == Some(true));
    pr
}

#[verifier::rlimit(40)]
pub proof fn lemma_empty(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    any: CtaState,
) -> (post: CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, 0),
        g.bar_done,
        pre.pending_loads.len() == 0,
        pre.threads[0].pc == plan.pcs.prod_wait_pc,
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            any,
            0,
        ),
    ensures
        passed(ctx, pre, post, 0),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, pre, g, 0);
    lemma_empty_generation(ctx, plan, pre, g);
    let k = g.prod_iter[0];
    let n = plan.layout.stages as nat;
    let s = k % n;
    lemma_mod_bound(k as int, n as int);
    let pc = plan.pcs.prod_wait_pc as int;
    let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), s);
    let ep = k / n;
    let bit = ((1 + ep) % 2) as int;
    let th = pre.threads[0];
    lemma_wg_plan_env_valid(ctx, plan, 0, k);
    lemma_wg_ring_bar_bound(ctx, plan, s, false);
    let env = wg_eval_env(ctx, plan, 0, k);
    assert(cta_state_shapes(pre, ctx.n_threads()) && plan.sym_at@[pc].matches_thread(env, th)) by {
        reveal(wg_cta_inv);
        reveal(wg_prod_inv);
        reveal(wg_prologue_inv);
    }
    assert(ctx.lines()[pc] matches FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity { target, parity, .. },
    } && resolve_mbar_target(&ctx.l, ctx.place(), th, target) == Some(em)
        && transaction::resolve_parity(th, parity) == Some(bit)) by {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        reveal(WgSymFile::matches_thread);
        let inst = ctx.lines()[pc]->Inst_inst;
        let addr = inst->MbarrierWaitParity_target->AddrReg_addr;
        let pr = inst->MbarrierWaitParity_parity->Reg_reg;
        assert(plan.sym_at@[pc].r[addr.id as int].eval(env) == Some(em));
        assert(plan.sym_at@[pc].r[pr.id as int].eval(env) == Some(bit));
        assert(spec_current_r(th, addr) == Ok(em) && spec_current_r(th, pr) == Ok(bit));
    }
    assert(phase::parity_passes(pre.barriers[em], bit));
    lemma_pass(ctx, pre, any, 0)
}

pub proof fn lemma_epi(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        g.bar_done,
        128 <= t,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc
            == wait_pc,
    ensures
        passed(ctx, pre, post, t),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_thread(ctx, plan, pre, g, t);
    let (_, pr, ready) = cons_epi_tma_sync::lemma_cons_epi_wait_step(ctx, plan, pre, g, t);
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    assert forall|ct: int|
        0 <= ct < g.epi.epi_arrived.len() implies #[trigger] g.epi.epi_arrived[ct] by {
        lemma_thread(ctx, plan, pre, g, 128 + ct);
        assert(earlier(plan, pre, g, t, 128 + ct));
        assert(pre.threads[128 + ct].pc >= pre.threads[t].pc);
    }
    lemma_all_set(g.epi.epi_arrived);
    pr
}

} // verus!
