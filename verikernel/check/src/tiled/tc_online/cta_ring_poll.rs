//! Parity, visibility and consumer cursors for successful and retrying polls.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_arrive::*;
use super::cta_ring_cons::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(45)]
pub(super) proof fn lemma_cons_poll(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    want: Option<CtaState>,
) -> (out: (CtaState, bool))
    requires
        tc_ring_lane(ctx, pre, g, t),
        pre.threads[t].pc == (ctx.plan.pcs.wait_full_pc + 4) as nat,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, t),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, t),
        want is Some ==> out.0 == want->Some_0,
        ({
            let n = ctx.geo().stages as nat;
            let it = g.th[t].iter;
            let cs = tc_c_slot(n, it);
            let ce = it / n;
            let fm = ctx.full_bar_addr(cs);
            &&& g.th[t].slot_laps[cs as int] == ce
            &&& (want is None && phase::parity_passes(pre.barriers[fm], (ce % 2) as int) ==> out.1)
            &&& (out.1 ==> phase::parity_passes(pre.barriers[fm], (ce % 2) as int)
                && pre.barriers[ctx.empty_bar_addr(cs)].generation == ce)
            &&& out.0 == mbar_wait_post(
                pre,
                t,
                pre.threads[t],
                ctx.plan.lp.loop_p,
                fm,
                pre.barriers[fm],
                ce,
                false,
                ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
                out.1,
            )
        }),
{
    hide(mbar_wait_post);
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_ring_cons_plan(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_bar_addrs_disjoint(ctx);
    let n = ctx.geo().stages as nat;
    let it = g.th[t].iter;
    let cs = tc_c_slot(n, it);
    let ce = it / n;
    let fm = ctx.full_bar_addr(cs);
    let bit = (ce % 2) as int;
    lemma_laps_next(n, it, cs);
    assert(tc_consumer_slot(ctx, pre, g, t, cs)) by {
        reveal(tc_ring_local_inv);
    }
    assert(tc_bar_slot_ok(ctx, pre, g, cs) && tc_bar_thread_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_barriers);
    }
    assert(barrier_visible_to(pre, t, ctx.empty_bar_addr(cs)));
    assert(g.th[t].slot_laps[cs as int] == ce);
    assert(ce <= pre.barriers[fm].generation <= ce + 1);
    lemma_ring_registers(ctx, pre, g, t);
    assert(fm % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), fm, 8));
    let (p0, p1) = lemma_exec_mbar_wait(tc_step_env(ctx), pre, t, fm, bit);
    let passed = phase::parity_passes(pre.barriers[fm], bit);
    let ready = passed && (want is None || want->Some_0 == p1);
    let post = if ready {
        p1
    } else {
        p0
    };
    (post, ready)
}

/// A first use has no predecessor. Reuse polls the previous empty generation.
proof fn lemma_empty_cursor(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        tc_ring_lane(ctx, pre, g, 0),
        pre.threads[0].pc == ctx.plan.pcs.loop_body_pc + 7,
    ensures
        ({
            let n = ctx.geo().stages as nat;
            let k = (g.th[0].iter + n - 1) as nat;
            let ps = tc_c_slot(n, k);
            let ep = k / n;
            let em = ctx.empty_bar_addr(ps);
            let bit = ((ep + 1) % 2) as int;
            let cursor = if ep == 0 {
                0nat
            } else {
                (ep - 1) as nat
            };
            &&& 2 <= n && ps < g.slots.len() && 0 < g.th.len()
            &&& barrier_visible_to(pre, 0, em)
            &&& g.th[0].empty_laps[ps as int] == cursor
            &&& (if pre.consumer_cursor[0].dom().contains(em) {
                pre.consumer_cursor[0][em]
            } else {
                0nat
            }) == cursor
            &&& ((cursor == 0 && pre.barriers[em].generation == 0 && bit == 1) == (ep == 0))
            &&& ((cursor == 0 && pre.barriers[em].generation == 0 && bit == 1)
                || phase::waiting_for(pre.barriers[em], cursor, bit))
            &&& ((ep == 0 || phase::parity_passes(pre.barriers[em], bit)) ==> g.slots[ps as int]
                == (TcSlotPhase::Empty { ep }))
        }),
{
    hide(tma_has_acquired);
    hide(tc_th_persist_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_inputs(ctx, pre, g, 0);
    let n = ctx.geo().stages as nat;
    let k = (g.th[0].iter + n - 1) as nat;
    let ps = tc_c_slot(n, k);
    let ep = k / n;
    let em = ctx.empty_bar_addr(ps);
    let bit = ((ep + 1) % 2) as int;
    assert(k < ctx.num_iters());
    lemma_laps_next(n, k, ps);
    assert(tc_producer_slot(ctx, pre, g, ps)) by {
        reveal(tc_ring_local_inv);
    }
    assert(tc_bar_slot_ok(ctx, pre, g, ps) && tc_bar_thread_ok(ctx, pre, g, 0)) by {
        reveal(tc_inv_barriers);
    }
    assert(tc_leader_issued_count(ctx, pre, g) == k);
    assert(barrier_visible_to(pre, 0, ctx.full_bar_addr(ps)));
    assert(barrier_visible_to(pre, 0, em));
    let cursor = if ep == 0 {
        0nat
    } else {
        (ep - 1) as nat
    };
    assert(g.th[0].empty_laps[ps as int] == cursor);
    assert(cursor <= pre.barriers[em].generation <= ep);
    assert((ep == 0 || phase::parity_passes(pre.barriers[em], bit)) ==> g.slots[ps as int] == (
    TcSlotPhase::Empty { ep }));
    assert((cursor == 0 && pre.barriers[em].generation == 0 && bit == 1) == (ep == 0));
    assert(ep > 0 ==> phase::waiting_for(pre.barriers[em], cursor, bit));
}

#[verifier::rlimit(60)]
proof fn lemma_empty_inst(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        tc_ring_lane(ctx, pre, g, 0),
        pre.threads[0].pc == ctx.plan.pcs.loop_body_pc + 7,
    ensures
        ({
            let n = ctx.geo().stages as nat;
            let k = (g.th[0].iter + n - 1) as nat;
            let ps = tc_c_slot(n, k);
            let th = pre.threads[0];
            let line = ctx.lines()[th.pc as int];
            &&& 0 < ctx.members().len() && cta_state_shapes(pre, ctx.members().len())
            &&& th.pc < ctx.lines().len() && line is Inst
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, 0, line->Inst_inst)
            &&& match line->Inst_inst {
                KernelInst::MbarrierWaitParity { target, parity, pred } => {
                    &&& pred == ctx.plan.lp.loop_p && pred.id < th.p.len()
                    &&& resolve_mbar_target(&ctx.l, ctx.place(), th, target) == Some(
                        ctx.empty_bar_addr(ps),
                    )
                    &&& transaction::resolve_parity(th, parity) == Some(((k / n + 1) % 2) as int)
                },
                _ => false,
            }
        }),
{
    hide(tc_th_persist_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_pref_addr_plan(ctx);
    lemma_ring_inputs(ctx, pre, g, 0);
    let n = ctx.geo().stages as nat;
    let it = g.th[0].iter;
    let k = (it + n - 1) as nat;
    let ps = tc_c_slot(n, k);
    let ep = k / n;
    let em = ctx.empty_bar_addr(ps);
    let bit = ((ep + 1) % 2) as int;
    lemma_ring_registers(ctx, pre, g, 0);
    assert(spec_current_r(pre.threads[0], ctx.plan.regs.p_par) == Ok(bit));
    assert(em % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), em, 8));
    assert(spec_current_r(pre.threads[0], ctx.plan.lp.lsc@[1]) == Ok(em));
    assert(resolve_mbar_target(
        &ctx.l,
        ctx.place(),
        pre.threads[0],
        MbarTarget::AddrReg { addr: ctx.plan.lp.lsc@[1] },
    ) == Some(em));
    assert(bit == 0 || bit == 1);
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_pref_poll(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    want: Option<CtaState>,
) -> (out: (CtaState, bool))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        pre.threads[0].pc == ctx.plan.pcs.loop_body_pc + 7,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, 0),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, 0),
        want is Some ==> out.0 == want->Some_0,
        ({
            let n = ctx.geo().stages as nat;
            let it = (g.th[0].iter + n - 1) as nat;
            let ps = tc_c_slot(n, it);
            let ep = it / n;
            let em = ctx.empty_bar_addr(ps);
            let cursor = if ep == 0 {
                0nat
            } else {
                (ep - 1) as nat
            };
            &&& g.th[0].empty_laps[ps as int] == cursor
            &&& (ep == 0 || out.1 ==> g.slots[ps as int] == (TcSlotPhase::Empty { ep }))
            &&& (want is None && phase::parity_passes(pre.barriers[em], ((ep + 1) % 2) as int)
                ==> out.1)
            &&& (out.1 ==> phase::parity_passes(pre.barriers[em], ((ep + 1) % 2) as int))
            &&& out.0 == mbar_wait_post(
                pre,
                0,
                pre.threads[0],
                ctx.plan.lp.loop_p,
                em,
                pre.barriers[em],
                cursor,
                ep == 0,
                ctx.lines()[pre.threads[0].pc as int]->Inst_inst,
                out.1,
            )
        }),
{
    hide(mbar_wait_post);
    hide(resolve_mbar_target);
    hide(transaction::resolve_parity);
    hide(phase::waiting_for);
    lemma_empty_cursor(ctx, pre, g);
    let n = ctx.geo().stages as nat;
    let it = g.th[0].iter;
    let k = (it + n - 1) as nat;
    let ps = tc_c_slot(n, k);
    let ep = k / n;
    let em = ctx.empty_bar_addr(ps);
    let bit = ((ep + 1) % 2) as int;
    lemma_empty_inst(ctx, pre, g);
    let cursor = if pre.consumer_cursor[0].dom().contains(em) {
        pre.consumer_cursor[0][em]
    } else {
        0nat
    };
    assert(cursor == if ep == 0 {
        0nat
    } else {
        (ep - 1) as nat
    });
    assert((cursor == 0 && pre.barriers[em].generation == 0 && bit == 1) || phase::waiting_for(
        pre.barriers[em],
        cursor,
        bit,
    ));
    let (p0, p1) = lemma_exec_mbar_wait(tc_step_env(ctx), pre, 0, em, bit);
    let ready = phase::parity_passes(pre.barriers[em], bit) && (want is None || want->Some_0 == p1);
    assert(ready ==> g.slots[ps as int] == (TcSlotPhase::Empty { ep }));
    let post = if ready {
        p1
    } else {
        p0
    };
    (post, ready)
}

} // verus!
