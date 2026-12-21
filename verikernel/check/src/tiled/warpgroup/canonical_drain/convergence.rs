//! The least iteration and PC force all participating lanes to meet at a collective.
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
use super::super::consumer_frame::matrix_inputs::*;
use super::super::consumer_frame::*;
use super::rank::*;
use super::safety::*;
use super::selection::*;
verus! {

#[verifier::rlimit(40)]
proof fn lemma_wgmma_convergence(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        first(ctx, plan, st, g, t),
        g.bar_done,
        t >= 128,
        plan.pcs.cons_wgmma_fence_pc <= st.threads[t].pc <= plan.pcs.cons_wgmma_wait_pc,
        line_in_scope(ctx.lines()[st.threads[t].pc as int], CollectiveScope::Warpgroup),
    ensures
        forall|i: int|
            0 <= i < 128 ==> (#[trigger] st.threads[128 * (t / 128) + i]).pc == st.threads[t].pc,
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_thread(ctx, plan, st, g, t);
    lemma_consumer_pc(ctx, plan, st, g, t);
    let wg = t / 128;
    let c = wg - 1;
    let p = plan.pcs;
    let pc = st.threads[t].pc;
    let k = g.wgmma_k[c] as int;
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
    assert(0 <= c < plan.layout.cons_wgs && 0 <= t - 128 * wg < 128);
    assert(st.threads[128 * (1 + c) + (t - 128 * wg)].pc == pc);
    assert(k <= plan.layout.k_steps);
    assert(wg_cons_wgmma_iter(p, g, st, 128 * c + (t - 128 * wg)) == wg_cons_wgmma_iter(
        p,
        g,
        st,
        128 * c,
    ));
    assert(st.threads[128 + (t - 128)].pc == pc);
    let in_block = p.cons_wgmma_fence_pc < st.threads[128 * wg].pc <= p.cons_wgmma_wait_pc;
    if pc > p.cons_wgmma_fence_pc {
        assert(in_block);
        if issue_pc(plan, pc) {
            let i = choose|i: int|
                0 <= i < p.cons_wgmma_pcs@.len() && (#[trigger] p.cons_wgmma_pcs@[i]) == pc;
            assert(forall|j: int|
                0 < j < p.cons_wgmma_pcs@.len() ==> p.cons_wgmma_pcs@[j - 1]
                    < #[trigger] p.cons_wgmma_pcs@[j]) by {
                reveal(wg_plan_valid);
                reveal(wg_cons_epi_valid);
            }
            if i < k - 1 {
                lemma_issue_strict(plan, i, k - 1);
            }
            if k < i {
                lemma_issue_strict(plan, k, i);
            }
            assert(i == k);
        }
    } else if in_block {
        if k > 0 {
            assert(p.cons_wgmma_pcs@[k - 1] > p.cons_wgmma_fence_pc);
        }
        assert(false);
    }
    assert forall|i: int| 0 <= i < 128 implies (#[trigger] st.threads[128 * wg + i]).pc == pc by {
        let u = 128 * wg + i;
        lemma_thread(ctx, plan, st, g, u);
        assert(earlier(plan, st, g, t, u));
        assert(wg_cons_wgmma_iter(p, g, st, 128 * c + i) == wg_cons_wgmma_iter(p, g, st, 128 * c));
        assert(st.threads[128 + (128 * c + i)] == st.threads[u]);
        assert(cycle(plan, st, g, t) == cycle(plan, st, g, u));
        if !in_block {
            assert(st.threads[u].pc <= p.cons_wgmma_wait_pc);
        }
    }
}

pub proof fn lemma_collect(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        first(ctx, plan, st, g, t),
        g.bar_done,
        line_in_scope(ctx.lines()[st.threads[t].pc as int], CollectiveScope::Warpgroup),
        t < 128 ==> st.threads[t].pc == plan.pcs.prod_dec_pc,
    ensures
        (forall|i: int|
            0 <= i < 128 ==> (#[trigger] st.threads[128 * (t / 128) + i]).pc == st.threads[t].pc),
        exists|post: CtaState| #[trigger]
            cta_step_warpgroup(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                st,
                post,
                t / 128,
                st.threads[t].pc,
            ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, st, g, t);
    let wg = t / 128;
    let p = plan.pcs;
    let pc = st.threads[t].pc;
    if t >= 128 {
        lemma_consumer_pc(ctx, plan, st, g, t);
    }
    if t < 128 || pc == p.cons_inc_pc {
        assert forall|i: int| 0 <= i < 128 implies (#[trigger] st.threads[128 * wg + i]).pc
            == pc by {
            lemma_thread(ctx, plan, st, g, 128 * wg + i);
            assert(earlier(plan, st, g, t, 128 * wg + i));
        }
    } else {
        if issue_pc(plan, pc) {
            let j = choose|j: int|
                0 <= j < p.cons_wgmma_pcs@.len() && (#[trigger] p.cons_wgmma_pcs@[j]) == pc;
            assert(p.cons_wgmma_fence_pc < p.cons_wgmma_pcs@[j] < p.cons_commit_pc);
        }
        lemma_wgmma_convergence(ctx, plan, st, g, t);
    }
    assert(st.threads[128 * wg + 0].pc == pc);
    if t < 128 {
        lemma_producer_or_prologue_safe(ctx, plan, st, g);
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] st.threads[u]).pc
            == st.threads[0].pc by {
            assert(st.threads[128 * wg + u].pc == pc);
        }
        assert(exists|post: CtaState| #[trigger]
            cta_step_warpgroup(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                st,
                post,
                0,
                st.threads[0].pc,
            ));
    } else {
        lemma_thread(ctx, plan, st, g, 0);
        assert(earlier(plan, st, g, t, 0));
        assert(g.wg_reg_done[0]);
        lemma_wg_ready(ctx, plan, st, g, wg);
    }
}

pub proof fn lemma_matrix_convergence(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    t: int,
    ch: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        first(ctx, plan, st, g, t),
        g.bar_done,
        t >= 128,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && st.threads[t].pc == stmatrix_sites@[ch].pc,
    ensures
        plan.pcs.cons_exit_label_pc < st.threads[t].pc < plan.pcs.done_label_pc,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * (t / 32) + lane]).pc == st.threads[t].pc,
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_thread(ctx, plan, st, g, t);
    let cw = t / 32 - 4;
    let sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    assert(plan.pcs.cons_exit_label_pc < sites[ch].pc < plan.pcs.done_label_pc) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    assert(0 <= cw < 4 * (plan.layout.cons_wgs as int));
    assert(g.epi.warps_done[cw] <= sites.len());
    assert(st.threads[128 + 32 * cw + (t - 32 * (t / 32))].pc == sites[ch].pc);
    assert(ch >= g.epi.warps_done[cw]);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] st.threads[32 * (t / 32) + lane]).pc
        == st.threads[t].pc by {
        let u = 32 * (t / 32) + lane;
        lemma_thread(ctx, plan, st, g, u);
        assert(earlier(plan, st, g, t, u));
        assert(st.threads[128 + 32 * cw + lane].pc <= sites[ch].pc);
    }
}

} // verus!
