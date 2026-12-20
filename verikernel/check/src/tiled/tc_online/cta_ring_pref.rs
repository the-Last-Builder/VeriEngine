//! Loop header (`loop_hdr_pc .. loop_body_pc`) and leader-guarded KV ring
//! producer prefetch (`loop_body_pc .. wait_full_pc`) step preservation proofs.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_poll::*;
use super::cta_ring_pref_exec::*;
use super::cta_ring_pref_local::*;
use super::cta_ring_pref_tma::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_wait_kv::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Prefetch block body `loop_body_pc + 1 .. pref_if_end` has no collective ops or non-local branches.
#[verifier::rlimit(15)]
pub(super) proof fn lemma_ring_pref_non_collective(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        forall|i: int|
            (ctx.plan.pcs.loop_body_pc as int) < i < (ctx.plan.lp.pref_if_end as int)
                ==> !line_in_scope(#[trigger] ctx.lines()[i], CollectiveScope::Block)
                && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
                ctx.lines()[i],
                CollectiveScope::Warpgroup,
            ),
        !(ctx.lines()[ctx.plan.lp.pref_if_end as int - 1] is Branch),
        !(ctx.lines()[ctx.plan.lp.pref_inner_end as int - 1] is Branch),
{
    hide(persist_r_ids);
    lemma_ring_pref_plan(ctx);
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    let b = ctx.plan.pcs.loop_body_pc as int;
    assert forall|i: int| b < i < ctx.plan.lp.pref_if_end as int implies !line_in_scope(
        #[trigger] ctx.lines()[i],
        CollectiveScope::Block,
    ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
        ctx.lines()[i],
        CollectiveScope::Warpgroup,
    ) by {
        if i < b + 9 {
            assert(i == b + 1 || i == b + 2 || i == b + 3 || i == b + 4 || i == b + 5 || i == b + 6
                || i == b + 7 || i == b + 8);
        } else if i < b + 14 {
            assert(i == b + 9 || i == b + 10 || i == b + 11 || i == b + 12 || i == b + 13);
        } else if ctx.geo().d_halves == 2 {
            assert(i == b + 14 || i == b + 15 || i == b + 16 || i == b + 17 || i == b + 18 || i == b
                + 19);
        } else {
            assert(i == b + 14 || i == b + 15);
        }
    }
}

#[verifier::rlimit(20)]
proof fn lemma_pref_wait(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    want: Option<CtaState>,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_ring_lane(ctx, pre, g, 0),
        pre.threads[0].pc == ctx.plan.pcs.loop_body_pc + 7,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, 0),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, 0),
        want is Some ==> out.0 == want->Some_0,
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        out.1.th[0].iter == g.th[0].iter && out.1.th[0].o_acc == g.th[0].o_acc,
        out.0.threads[0].pc == pre.threads[0].pc + 1,
        want is None ==> ({
            let n = ctx.geo().stages as nat;
            let k = (g.th[0].iter + n - 1) as nat;
            let s = tc_c_slot(n, k);
            phase::parity_passes(pre.barriers[ctx.empty_bar_addr(s)], ((k / n + 1) % 2) as int)
                ==> spec_current_p(out.0.threads[0], ctx.plan.lp.loop_p) == Ok(true)
        }),
        out.1.slots == g.slots && out.1.q_phase == g.q_phase && out.1.vt == g.vt && out.1.epi
            == g.epi && out.1.row_scores == g.row_scores,
        forall|u: int| 0 < u < ctx.n_threads() ==> out.1.th[u] == #[trigger] g.th[u],
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    hide(tma_has_acquired);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_pref_plan(ctx);
    lemma_ring_inputs(ctx, pre, g, 0);
    let n = ctx.geo().stages as nat;
    let it = g.th[0].iter;
    let k = (it + n - 1) as nat;
    let ps = tc_c_slot(n, k);
    let ep = k / n;
    lemma_ring_registers(ctx, pre, g, 0);
    let (post, ready) = lemma_pref_poll(ctx, pre, g, want);
    let g2 = lemma_kv_wait_empty_preserves(ctx, pre, post, g, ready);
    lemma_ring_persist(ctx, pre, post, g, g2, 0);
    lemma_ring_threads(ctx, pre, post, g, g2, 0);
    if ready && ep == 0 {
        assert(g.th[0].empty_laps.len() == n) by {
            reveal(tc_inv_shapes);
        }
        assert(g.th[0].empty_laps.update(ps as int, ep) =~= g.th[0].empty_laps);
    }
    lemma_pref_local(ctx, pre, post, g, g2, 0);
    (post, g2)
}

#[verifier::rlimit(25)]
pub(super) proof fn lemma_pref_canonical(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    want: Option<CtaState>,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.loop_body_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.wait_full_pc as nat,
        want is Some ==> tc_step_env(ctx).step_single(pre, want->Some_0, t),
    ensures
        tc_step_env(ctx).step_single(pre, out.0, t),
        want is Some ==> out.0 == want->Some_0,
        tc_cta_inv(ctx, out.0, out.1),
        tc_ring_local_inv(ctx, out.0, out.1),
        out.1.th[t].iter == g.th[t].iter && out.1.th[t].o_acc == g.th[t].o_acc,
        ctx.plan.pcs.loop_body_pc <= out.0.threads[t].pc <= ctx.plan.pcs.wait_full_pc,
        out.0.threads[t].pc > pre.threads[t].pc || (pre.threads[t].pc == ctx.plan.pcs.loop_body_pc
            + 8 && out.0.threads[t].pc + 2 == pre.threads[t].pc && spec_current_p(
            pre.threads[t],
            ctx.plan.lp.loop_p,
        ) == Ok(false)),
        out.0.threads[t].pc == ctx.plan.pcs.loop_body_pc + 8 ==> pre.threads[t].pc
            == ctx.plan.pcs.loop_body_pc + 7,
        want is None && out.0.threads[t].pc == ctx.plan.pcs.loop_body_pc + 8 ==> ({
            let n = ctx.geo().stages as nat;
            let k = (g.th[t].iter + n - 1) as nat;
            let s = tc_c_slot(n, k);
            phase::parity_passes(pre.barriers[ctx.empty_bar_addr(s)], ((k / n + 1) % 2) as int)
                ==> spec_current_p(out.0.threads[t], ctx.plan.lp.loop_p) == Ok(true)
        }),
        out.1.q_phase == g.q_phase && out.1.vt == g.vt && out.1.epi == g.epi && out.1.row_scores
            == g.row_scores,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> out.1.th[u] == #[trigger] g.th[u],
        if t == 0 && ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[t].pc
            < ctx.plan.lp.pref_inner_end {
            tc_pref_issue_effect(ctx, pre, out.0, g, out.1)
        } else {
            out.1.slots == g.slots && !(ctx.plan.pcs.loop_body_pc + 12 < pre.threads[t].pc
                < ctx.plan.lp.pref_inner_end)
        },
{
    hide(tc_th_persist_ok);
    hide(persist_r_ids);
    lemma_ring_inputs(ctx, pre, g, t);
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    let geo = ctx.geo();
    let bpc = ctx.plan.pcs.loop_body_pc as int;
    let p_tx = if geo.d_halves == 1 {
        bpc + 14
    } else {
        bpc + 18
    };
    let pc = pre.threads[t].pc as int;
    if bpc + 12 <= pc && pc <= p_tx {
        let out = lemma_pref_issue(ctx, pre, g);
        if want is Some {
            assert(out.0 == want->Some_0);
        }
        return out;
    }
    if pc == bpc + 7 {
        return lemma_pref_wait(ctx, pre, g, want);
    }
    let post = if pc < bpc + 3 {
        lemma_pref_guard(ctx, pre, g, t)
    } else if pc < bpc + 6 {
        lemma_pref_bar_addresses(ctx, pre, g, t)
    } else if bpc + 9 <= pc < bpc + 12 {
        lemma_pref_tile_addresses(ctx, pre, g, t)
    } else {
        lemma_pref_retry(ctx, pre, g, t)
    };
    assert(tc_ring_unique(ctx, pre, post, t));
    lemma_finish_reg(ctx, pre, post, g, t);
    lemma_pref_local(ctx, pre, post, g, g, t);
    (post, g)
}

pub proof fn lemma_ring_pref_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads(),
        ctx.plan.pcs.loop_body_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.wait_full_pc as nat,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2) && tc_ring_local_inv(ctx, post, g2),
{
    lemma_ring_layout(ctx);
    let out = lemma_pref_canonical(ctx, pre, g, t, Some(post));
    out.1
}

} // verus!
