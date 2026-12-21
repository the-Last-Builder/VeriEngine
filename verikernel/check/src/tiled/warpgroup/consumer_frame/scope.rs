//! Scope of warp, warpgroup and scalar transitions.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::sym::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_wgmma_sync::*;
use super::pure_step_uniq::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_warp_scope(ctx: WgCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        pre.threads.len() == ctx.n_threads(),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            w,
            pc,
        ),
    ensures
        0 <= w && 32 * w + 32 <= ctx.n_threads(),
        pc == pre.threads[32 * w].pc,
        pc < ctx.lines().len(),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
{
    reveal(cta_step_warp);
    assert(pre.threads.subrange(32 * w, 32 * w + 32)[0] == pre.threads[32 * w]);
}

/// For a matrix store only the thread vector needs a separate length check.
pub(super) proof fn lemma_matrix_shape(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    w: int,
    ch: int,
)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        post.threads.len() == ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            w,
            stmatrix_sites@[ch].pc as nat,
        ),
    ensures
        cta_state_shapes(post, ctx.n_threads()),
{
    let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
    assert(ctx.lines()[sm.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { .. },
    }) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    reveal(cta_step_warp);
    let leader = 32 * w;
    crate::tiled::pipeline::cta_wf::lemma_vclock_join_ge_wf(
        pre.vclock,
        leader,
        leader + 32,
        ctx.n_threads(),
        leader,
        leader,
    );
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] post.vclock[t]).len()
        == ctx.n_threads() by {
        if t < leader || leader + 32 <= t {
            assert(post.vclock[t] == pre.vclock[t]);
        }
    }
}

/// The raw matrix relation constrains only the participating CTA indices.
/// A caller needs the post-state shape supplied by the enclosing CTA step.
pub proof fn lemma_matrix_extra_thread(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    w: int,
    pc: nat,
)
    requires
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            w,
            pc,
        ),
        post.threads.len() == ctx.n_threads(),
        ctx.lines()[pc as int] matches FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } },
    ensures
        ({
            let extra = CtaState { threads: post.threads.push(post.threads[0]), ..post };
            &&& cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                extra,
                w,
                pc,
            )
            &&& forall|g: WgGhost| !#[trigger] wg_cta_inv(ctx, plan, extra, g)
        }),
{
    let extra = CtaState { threads: post.threads.push(post.threads[0]), ..post };
    assert forall|g: WgGhost| !#[trigger] wg_cta_inv(ctx, plan, extra, g) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    reveal(cta_step_warp);
    assert(extra.threads.subrange(32 * w, 32 * w + 32) =~= post.threads.subrange(
        32 * w,
        32 * w + 32,
    ));
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] extra.threads[t]
        == post.threads[t] by {}
}

pub proof fn lemma_wg_scope(ctx: WgCtx, pre: CtaState, post: CtaState, wg: int, pc: nat)
    requires
        pre.threads.len() == ctx.n_threads(),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc),
    ensures
        0 <= wg && 128 * wg + 128 <= ctx.n_threads(),
        pc == pre.threads[128 * wg].pc,
        pc < ctx.lines().len(),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
{
    reveal(cta_step_warpgroup);
    assert(pre.threads.subrange(128 * wg, 128 * wg + 128)[0] == pre.threads[128 * wg]);
}

pub(super) proof fn lemma_single_scope(ctx: WgCtx, pre: CtaState, post: CtaState, t: int)
    requires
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
        ({
            let line = ctx.lines()[pre.threads[t].pc as int];
            &&& !(line is Ret)
            &&& !line_in_scope(line, CollectiveScope::Warp)
            &&& !line_in_scope(line, CollectiveScope::Warpgroup)
            &&& (line == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            }) ==> bulk_wait_ready(
                pre.pending_stores,
                t as nat,
                spec_thread_bulk_group(pre.next_bulk_group, t as nat),
                0,
                false,
            ))
        }),
{
    reveal(cta_step_single_thread);
}

} // verus!
