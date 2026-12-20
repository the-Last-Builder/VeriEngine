//! $O(|PC_P|)$ step preservation and local safety for prologue (all CTA threads
//! before `BarSync` and `warpgroup_specialize` split) and Producer WG 0 (`t in 0..128`),
//! framing consumer and epilogue invariants untouched.
mod active;
mod advance;
pub mod bar_sync;
mod barriers;
mod frame;
mod fund;
mod hazards;
mod issue;
pub mod pcs_facts;
mod prologue;
pub mod reg_arith;
pub mod reg_step;
mod regular;
mod ring;
pub mod step;
mod transfer;
mod wait;

use super::plan_valid::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether a single-thread step belongs to the prologue or Producer WG 0.
pub open spec fn is_prologue_or_producer_thread(plan: WgPlan, g: WgGhost, t: int) -> bool {
    !g.bar_done || t < 128
}

/// Local safety obligations for prologue threads, Producer WG 0, CTA `BarSync`, and WG 0 `SetMaxNReg(dec)`.
pub proof fn lemma_producer_or_prologue_safe(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
    ensures
        cta_state_shapes(st, ctx.n_threads()),
        forall|t: int|
            0 <= t < ctx.n_threads() && is_prologue_or_producer_thread(plan, g, t) ==> {
                let th = #[trigger] st.threads[t];
                &&& th.pc < ctx.lines().len()
                &&& match ctx.lines()[th.pc as int] {
                    FlatPtxLine::Ret => true,
                    line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                        line,
                        CollectiveScope::Warp,
                    ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                    FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                        max_pending <= 7
                    },
                    _ => exists|next: CtaState| #[trigger]
                        cta_step_single_thread(
                            &ctx.s,
                            &ctx.l,
                            &ctx.inp,
                            ctx.place(),
                            ctx.lines(),
                            ctx.members,
                            st,
                            next,
                            t,
                        ),
                }
            },
        ({
            let pc = st.threads[0].pc;
            (pc < ctx.lines().len() && line_in_scope(
                ctx.lines()[pc as int],
                CollectiveScope::Warpgroup,
            ) && (forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[t]).pc == pc)) ==> exists|
                next: CtaState,
            | #[trigger]
                cta_step_warpgroup(
                    &ctx.l,
                    ctx.svc,
                    ctx.c,
                    ctx.place(),
                    ctx.lines(),
                    st,
                    next,
                    0,
                    pc,
                )
        }),
        ({
            let pc = st.threads[0].pc;
            (ctx.n_threads() > 0 && pc < ctx.lines().len() && ctx.lines()[pc as int] == (
            FlatPtxLine::Inst { inst: KernelInst::BarSync }) && (forall|t: int|
                0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc == pc)) ==> forall|
                t: int,
            |
                0 <= t < ctx.n_threads() ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                    && st.block_branch_history[t] == st.block_branch_history[0]
        }),
        forall|w: int|
            0 <= w && 32 * w + 32 <= ctx.n_threads() && (!g.bar_done || w < 4) ==> {
                let pc = (#[trigger] st.threads[32 * w]).pc;
                pc < ctx.lines().len() && !line_in_scope(
                    ctx.lines()[pc as int],
                    CollectiveScope::Warp,
                )
            },
        forall|wg: int|
            1 <= wg < plan.layout.n_wgs() && !g.bar_done ==> {
                let pc = (#[trigger] st.threads[128 * wg]).pc;
                pc < ctx.lines().len() && !line_in_scope(
                    ctx.lines()[pc as int],
                    CollectiveScope::Warpgroup,
                )
            },
{
    super::slot_ownership::tma_helpers::lemma_wg_n_threads(ctx, plan);
    pcs_facts::lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    let pc = st.threads[0].pc;
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] st.bar_epoch[t])
        == st.bar_epoch[0] && st.block_branch_history[t] == st.block_branch_history[0] by {
        assert(st.threads[t].pc < ctx.lines().len());
    };
    if pc < ctx.lines().len() && line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup)
        && (forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[t]).pc == pc) {
        reg_step::lemma_producer_wg_step_exists(ctx, plan, st, g, pc);
    }
    assert forall|t: int|
        0 <= t < ctx.n_threads() && is_prologue_or_producer_thread(plan, g, t) implies {
        let th = #[trigger] st.threads[t];
        let line = ctx.lines()[th.pc as int];
        &&& th.pc < ctx.lines().len()
        &&& !line_in_scope(line, CollectiveScope::Warp)
        &&& (!g.bar_done ==> !line_in_scope(line, CollectiveScope::Warpgroup))
        &&& !(line is Inst && line->Inst_inst is BulkWaitGroup)
        &&& (!(line is Ret) && !line_in_scope(line, CollectiveScope::Block) && !line_in_scope(
            line,
            CollectiveScope::Warpgroup,
        ) ==> exists|next: CtaState| #[trigger]
            cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                next,
                t,
            ))
    } by {
        let s = step::Step { ctx, plan, pre: st, g, t };
        step::lemma_thread(s);
        pcs_facts::lemma_wg_prod_pc_scope_facts(&ctx.s, &ctx.p, &ctx.l, plan, st.threads[t].pc);
        if s.local() {
            let (next, _) = step::lemma_single(s, None);
            assert(cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                next,
                t,
            ));
        }
    };
}

/// Prologue or Producer WG 0 single-thread step preserves `wg_cta_inv`.
pub proof fn lemma_producer_or_prologue_single_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        is_prologue_or_producer_thread(plan, g, t),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    let s = step::Step { ctx, plan, pre, g, t };
    step::lemma_local(s, post);
    step::lemma_single(s, Some(post)).1
}

/// CTA-wide prologue `BarSync` step preserves `wg_cta_inv` and flips `g.bar_done`.
pub proof fn lemma_prologue_bar_sync_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2.bar_done,
{
    bar_sync::lemma_prologue_bar_sync_step_impl(ctx, plan, pre, post, g, pc)
}

/// Producer WG 0 `SetMaxNReg { is_inc: false }` warpgroup step preserves `wg_cta_inv`.
pub proof fn lemma_producer_wg_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, 0, pc),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    reg_step::lemma_producer_wg_step_impl(ctx, plan, pre, post, g, pc)
}

} // verus!
