//! Hopper CTA soundness.
//! `hopper_cta_step`, `lemma_hopper_step_preserves`, `lemma_hopper_state_safe`,
//! `lemma_hopper_canonical_step`, and public invariant/frame re-exports.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_dispatch::*;
use super::cta_wgmma_frame::*;
pub use super::cta_wgmma_inv::*;
pub use super::cta_wgmma_pc::*;
use super::cta_wgmma_progress::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s1_tile::*;
use super::cta_wgmma_vt_ld::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether a single CTA step occurs at a Hopper-exclusive PC (`hopper_pc`).
pub open spec fn hopper_cta_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState) -> bool {
    let n = ctx.n_threads();
    cta_state_shapes(pre, n) && cta_state_shapes(post, n) && ((exists|t: int|
        0 <= t < n && hopper_pc(ctx, pre.threads[t].pc) && #[trigger] hopper_step_env(
            ctx,
        ).step_single(pre, post, t)) || (exists|gw: int, pc: nat|
        0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
            ctx,
        ).step_warp(pre, post, gw, pc)) || (exists|wg: int, pc: nat|
        0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
            ctx,
        ).step_wg(pre, post, wg, pc)) || (exists|pc: nat| #[trigger]
        hopper_bar_step(ctx, pre, post, pc)))
}

/// Preservation of `tc_cta_inv && tc_wgmma_local_inv` across any `hopper_cta_step`.
pub proof fn lemma_hopper_step_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_cta_step(ctx, pre, post),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    if exists|t: int|
        0 <= t < n && hopper_pc(ctx, pre.threads[t].pc) && #[trigger] hopper_step_env(
            ctx,
        ).step_single(pre, post, t) {
        let t = choose|t: int|
            0 <= t < n && hopper_pc(ctx, pre.threads[t].pc) && #[trigger] hopper_step_env(
                ctx,
            ).step_single(pre, post, t);
        lemma_hopper_single_scope(ctx, pre, post, t);
        let (next, g2) = lemma_dispatch_single(ctx, pre, g, t);
        assert(next == post);
        g2
    } else if exists|gw: int, pc: nat|
        0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
            ctx,
        ).step_warp(pre, post, gw, pc) {
        let (gw, pc) = choose|gw: int, pc: nat|
            0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
                ctx,
            ).step_warp(pre, post, gw, pc);
        lemma_dispatch_warp_preserves(ctx, pre, post, g, gw, pc)
    } else if exists|wg: int, pc: nat|
        0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
            ctx,
        ).step_wg(pre, post, wg, pc) {
        let (wg, pc) = choose|wg: int, pc: nat|
            0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
                ctx,
            ).step_wg(pre, post, wg, pc);
        lemma_dispatch_wg_preserves(ctx, pre, post, g, wg, pc)
    } else {
        let pc = choose|pc: nat| #[trigger] hopper_bar_step(ctx, pre, post, pc);
        let (next, g2) = lemma_dispatch_bar(ctx, pre, g, pc);
        assert(next == post);
        g2
    }
}

/// Discharges all `cta_state_safe` obligations at every Hopper-exclusive PC (`hopper_pc`).
pub proof fn lemma_hopper_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
    ensures
        ({
            let n = ctx.n_threads();
            let lines = ctx.lines();
            &&& (forall|t: int|
                0 <= t < n && hopper_pc(ctx, (#[trigger] st.threads[t]).pc) ==> {
                    let pc = st.threads[t].pc;
                    (!line_in_scope(lines[pc as int], CollectiveScope::Block) && !line_in_scope(
                        lines[pc as int],
                        CollectiveScope::Warp,
                    ) && !line_in_scope(lines[pc as int], CollectiveScope::Warpgroup)) ==> exists|
                        next: CtaState,
                    | #[trigger]
                        hopper_step_env(ctx).step_single(st, next, t)
                })
            &&& (forall|gw: int|
                0 <= gw && 32 * gw + 32 <= n ==> {
                    let pc = (#[trigger] st.threads[32 * gw]).pc;
                    (hopper_pc(ctx, pc) && line_in_scope(lines[pc as int], CollectiveScope::Warp)
                        && (forall|l: int|
                        0 <= l < 32 ==> (#[trigger] st.threads[32 * gw + l]).pc == pc)) ==> exists|
                        next: CtaState,
                    | #[trigger]
                        hopper_vt_env(ctx).step_warp(st, next, gw, pc)
                })
            &&& (forall|wg: int|
                0 <= wg && 128 * wg + 128 <= n ==> {
                    let pc = (#[trigger] st.threads[128 * wg]).pc;
                    (hopper_pc(ctx, pc) && line_in_scope(
                        lines[pc as int],
                        CollectiveScope::Warpgroup,
                    ) && (forall|lt: int|
                        0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == pc))
                        ==> exists|next: CtaState| #[trigger]
                        hopper_wg_env(ctx).step_wg(st, next, wg, pc)
                })
            &&& (hopper_pc(ctx, st.threads[0].pc) && lines[st.threads[0].pc as int] == (
            FlatPtxLine::Inst { inst: KernelInst::BarSync }) && (forall|t: int|
                0 <= t < n ==> (#[trigger] st.threads[t]).pc == st.threads[0].pc) ==> forall|t: int|

                0 <= t < n ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                    && st.block_branch_history[t] == st.block_branch_history[0])
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    let lines = ctx.lines();
    assert forall|t: int|
        0 <= t < n && hopper_pc(ctx, (#[trigger] st.threads[t]).pc) && !line_in_scope(
            lines[st.threads[t].pc as int],
            CollectiveScope::Block,
        ) && !line_in_scope(lines[st.threads[t].pc as int], CollectiveScope::Warp)
            && !line_in_scope(
            lines[st.threads[t].pc as int],
            CollectiveScope::Warpgroup,
        ) implies exists|next: CtaState| #[trigger]
        hopper_step_env(ctx).step_single(st, next, t) by {
        lemma_dispatch_single(ctx, st, g, t);
    }
    assert forall|gw: int|
        0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, (#[trigger] st.threads[32 * gw]).pc)
            && line_in_scope(lines[st.threads[32 * gw].pc as int], CollectiveScope::Warp) && (
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * gw + l]).pc == st.threads[32
                * gw].pc) implies exists|next: CtaState| #[trigger]
        hopper_vt_env(ctx).step_warp(st, next, gw, st.threads[32 * gw].pc) by {
        lemma_dispatch_warp_safe(ctx, st, g, gw, st.threads[32 * gw].pc);
    }
    assert forall|wg: int|
        0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, (#[trigger] st.threads[128 * wg]).pc)
            && line_in_scope(lines[st.threads[128 * wg].pc as int], CollectiveScope::Warpgroup) && (
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == st.threads[128
                * wg].pc) implies exists|next: CtaState| #[trigger]
        hopper_wg_env(ctx).step_wg(st, next, wg, st.threads[128 * wg].pc) by {
        lemma_dispatch_wg_safe(ctx, st, g, wg, st.threads[128 * wg].pc);
    }
    if hopper_pc(ctx, st.threads[0].pc) && lines[st.threads[0].pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BarSync,
    }) && (forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc == st.threads[0].pc) {
        lemma_dispatch_bar(ctx, st, g, st.threads[0].pc);
        assert forall|t: int| 0 <= t < n implies (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
            && st.block_branch_history[t] == st.block_branch_history[0] by {
            touch(st.threads[t]);
        }
    }
}

/// Canonical deterministic progress step when a lexicographic-minimum thread is at a `hopper_pc`.
pub proof fn lemma_hopper_canonical_step(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        exists|t: int| #[trigger]
            tc_is_min_thread(ctx, st, g, t) && hopper_pc(ctx, st.threads[t].pc),
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
            res.0,
        ),
        hopper_cta_step(ctx, st, res.0),
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
        res.0.pending_loads == st.pending_loads && res.0.pending_stores == st.pending_stores,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> res.1.th[u].iter == g.th[u].iter && (
            #[trigger] res.0.threads[u]).pc >= st.threads[u].pc,
        exists|u: int|
            0 <= u < ctx.n_threads() && (#[trigger] res.0.threads[u]).pc > st.threads[u].pc,
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    let t = choose|t: int| #[trigger]
        tc_is_min_thread(ctx, st, g, t) && hopper_pc(ctx, st.threads[t].pc);
    let pc = st.threads[t].pc;
    let p = pc as int;
    lemma_hopper_pc_classify(ctx, pc);
    assert(cta_state_shapes(st, n)) by {
        reveal(tc_inv_shapes);
    }
    let (post, g2) = if hopper_single(ctx, pc) {
        let res = lemma_dispatch_single(ctx, st, g, t);
        assert(cta_state_shapes(res.0, n)) by {
            reveal(tc_inv_shapes);
        }
        assert(hopper_cta_step(ctx, st, res.0));
        res
    } else if line_in_scope(ctx.lines()[p], CollectiveScope::Warp) {
        let gw = t / 32;
        lemma_min_warp(ctx, st, g, t);
        let post = lemma_dispatch_warp_safe(ctx, st, g, gw, pc);
        let g2 = lemma_dispatch_warp_preserves(ctx, st, post, g, gw, pc);
        assert(hopper_cta_step(ctx, st, post));
        (post, g2)
    } else if line_in_scope(ctx.lines()[p], CollectiveScope::Warpgroup) {
        let wg = t / 128;
        lemma_min_wg(ctx, st, g, t);
        let post = lemma_dispatch_wg_safe(ctx, st, g, wg, pc);
        let g2 = lemma_dispatch_wg_preserves(ctx, st, post, g, wg, pc);
        assert(cta_state_shapes(post, n)) by {
            reveal(tc_inv_shapes);
        }
        assert(hopper_cta_step(ctx, st, post));
        (post, g2)
    } else {
        lemma_min_block(ctx, st, g, t);
        let res = lemma_dispatch_bar(ctx, st, g, pc);
        assert(cta_state_shapes(res.0, n)) by {
            reveal(tc_inv_shapes);
        }
        assert(hopper_cta_step(ctx, st, res.0));
        res
    };
    assert(post.threads[t].pc == pc + 1);
    lemma_hopper_step_refines(ctx, st, post);
    (post, g2)
}

/// Every dispatched step has the operational CTA semantics.
proof fn lemma_hopper_step_refines(ctx: TcCtaCtx, pre: CtaState, post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_cta_step(ctx, pre, post),
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
        ),
{
    lemma_hopper_ctx_basics(ctx);
    reveal(cta_step);
    let n = ctx.n_threads();
    if exists|t: int|
        0 <= t < n && hopper_pc(ctx, pre.threads[t].pc) && #[trigger] hopper_step_env(
            ctx,
        ).step_single(pre, post, t) {
        let t = choose|t: int|
            0 <= t < n && hopper_pc(ctx, pre.threads[t].pc) && #[trigger] hopper_step_env(
                ctx,
            ).step_single(pre, post, t);
    } else if exists|gw: int, pc: nat|
        0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
            ctx,
        ).step_warp(pre, post, gw, pc) {
        let (gw, pc) = choose|gw: int, pc: nat|
            0 <= gw && 32 * gw + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
                ctx,
            ).step_warp(pre, post, gw, pc);
    } else if exists|wg: int, pc: nat|
        0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
            ctx,
        ).step_wg(pre, post, wg, pc) {
        let (wg, pc) = choose|wg: int, pc: nat|
            0 <= wg && 128 * wg + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
                ctx,
            ).step_wg(pre, post, wg, pc);
    } else {
        let pc = choose|pc: nat| #[trigger] hopper_bar_step(ctx, pre, post, pc);
        touch(ctx.lines()[pc as int]);
    }
}

} // verus!
