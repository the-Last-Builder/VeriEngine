//! Instruction dispatch for individual threads, warps, warpgroups and CTA barriers.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_wgmma_dispatch_bar::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_pc::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s1_issue::*;
use super::cta_wgmma_s1_tile::*;
use super::cta_wgmma_s1_wait::*;
use super::cta_wgmma_s2_ctrl::*;
use super::cta_wgmma_s2_issue::*;
use super::cta_wgmma_s2_wait::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_ld::*;
use super::cta_wgmma_vt_st::*;
use super::cta_wgmma_vt_sync::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn hopper_single(ctx: TcCtaCtx, pc: nat) -> bool {
    let line = ctx.lines()[pc as int];
    !line_in_scope(line, CollectiveScope::Block) && !line_in_scope(line, CollectiveScope::Warp)
        && !line_in_scope(line, CollectiveScope::Warpgroup)
}

pub(super) proof fn lemma_hopper_single_scope(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        hopper_step_env(ctx).step_single(pre, post, t),
    ensures
        hopper_single(ctx, pre.threads[t].pc),
{
    hide(spec_step_mem_event);
    hide(verikernel_model::ideal::ideal_transfer);
    reveal(cta_step_single_thread);
}

pub(super) proof fn lemma_dispatch_single(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        hopper_pc(ctx, pre.threads[t].pc),
        hopper_single(ctx, pre.threads[t].pc),
    ensures
        tc_matrix_effect(ctx, g, res.1, (t, 1), pre.threads[t].pc),
        hopper_step_env(ctx).step_single(pre, res.0, t),
        forall|p: CtaState| #[trigger] hopper_step_env(ctx).step_single(pre, p, t) ==> p == res.0,
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
        hopper_advance(pre, res.0, t, 1),
        res.1.th == g.th,
{
    let pc = pre.threads[t].pc;
    let p = pc as int;
    let lp = &ctx.plan.lp;
    let pcs = ctx.plan.pcs;
    let s2 = pcs.stage2_pc as int;
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    if hopper_s1_desc_pc(ctx, pc) {
        (lemma_hopper_s1_desc_step(ctx, pre, g, t), g)
    } else if hopper_vt_alu_pc(ctx, pc) {
        (lemma_hopper_vt_alu_step(ctx, pre, g, t), g)
    } else if pc == lp.vt_fence_pc as nat {
        lemma_hopper_step_vt_fence(ctx, pre, g, t)
    } else if pc == pcs.arrive_ce_pc as nat {
        lemma_hopper_step_arrive_ce(ctx, pre, g, t)
    } else {
        let kb: int = if p == s2 + 2 {
            1
        } else if p == s2 + 4 {
            2
        } else {
            3
        };
        (lemma_hopper_s2_step_add_u64(ctx, pre, g, t, kb), g)
    }
}

pub(super) proof fn lemma_dispatch_warp_safe(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= gw && 32 * gw + 32 <= ctx.n_threads(),
        hopper_pc(ctx, pc),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == pc,
    ensures
        hopper_vt_env(ctx).step_warp(pre, post, gw, pc),
        cta_state_shapes(post, ctx.n_threads()),
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    let spw = tc_vt_spw(ctx.geo());
    let (sl, j) = choose|sl: int, j: int|
        #![trigger vt_ld_pc(ctx, sl, j)]
        #![trigger vt_st_pc(ctx, sl, j)]
        0 <= sl < spw && 0 <= j < 4 && (pc as int == vt_ld_pc(ctx, sl, j) || pc as int == vt_st_pc(
            ctx,
            sl,
            j,
        ));
    if pc as int == vt_ld_pc(ctx, sl, j) {
        lemma_hopper_step_vt_ld_safe(ctx, pre, g, gw, (sl, j))
    } else {
        lemma_hopper_step_vt_st_safe(ctx, pre, g, gw, (sl, j))
    }
}

pub(super) proof fn lemma_dispatch_warp_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= gw && 32 * gw + 32 <= ctx.n_threads(),
        hopper_pc(ctx, pc),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, gw, pc),
    ensures
        tc_matrix_effect(ctx, g, g2, (32 * gw, 32), pc),
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
        hopper_advance(pre, post, 32 * gw, 32),
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter,
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    assert(line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) && forall|l: int|
        0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw + l]).pc == pc) by {
        reveal(cta_step_warp);
        assert forall|l: int| 0 <= l < 32 implies (#[trigger] pre.threads[32 * gw + l]).pc
            == pc by {
            assert(pre.threads.subrange(32 * gw, 32 * gw + 32)[l] == pre.threads[32 * gw + l]);
        }
    }
    let spw = tc_vt_spw(ctx.geo());
    let (sl, j) = choose|sl: int, j: int|
        #![trigger vt_ld_pc(ctx, sl, j)]
        #![trigger vt_st_pc(ctx, sl, j)]
        0 <= sl < spw && 0 <= j < 4 && (pc as int == vt_ld_pc(ctx, sl, j) || pc as int == vt_st_pc(
            ctx,
            sl,
            j,
        ));
    if pc as int == vt_ld_pc(ctx, sl, j) {
        lemma_hopper_step_vt_ld_preserves(ctx, pre, post, g, gw, (sl, j));
        g
    } else {
        lemma_hopper_step_vt_st_preserves(ctx, pre, post, g, gw, (sl, j))
    }
}

pub(super) proof fn lemma_dispatch_wg_safe(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    pc: nat,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= wg && 128 * wg + 128 <= ctx.n_threads(),
        hopper_pc(ctx, pc),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, pc),
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    let lp = &ctx.plan.lp;
    let s2 = ctx.plan.pcs.stage2_pc as int;
    let p = pc as int;
    if p == s1_fence_pc(ctx) {
        lemma_hopper_s1_step_fence(ctx, pre, g, wg)
    } else if p == s1_commit_pc(ctx) {
        lemma_hopper_s1_step_commit(ctx, pre, g, wg).0
    } else if pc == lp.wgmma_wait_s1_pc as nat {
        lemma_hopper_step_wait_s1(ctx, pre, g, wg)
    } else if exists|s: int|
        0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s) {
        let s = choose|s: int|
            0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s);
        lemma_hopper_s1_step_mma_safe(ctx, pre, g, wg, s)
    } else if p == s2 {
        lemma_hopper_s2_step_fence(ctx, pre, g, wg)
    } else if p == s2 + 8 {
        lemma_hopper_s2_step_commit(ctx, pre, g, wg)
    } else if pc == lp.wgmma_wait_s2_pc as nat {
        lemma_hopper_s2_step_wait0(ctx, pre, g, wg).0
    } else {
        let kb = choose|kb: int| 0 <= kb < 4 && p == #[trigger] s2_issue_pc(ctx, kb);
        lemma_hopper_s2_step_mma_safe(ctx, pre, g, wg, kb)
    }
}

pub(super) proof fn lemma_dispatch_wg_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        0 <= wg && 128 * wg + 128 <= ctx.n_threads(),
        hopper_pc(ctx, pc),
        cta_state_shapes(pre, ctx.n_threads()),
        hopper_wg_env(ctx).step_wg(pre, post, wg, pc),
    ensures
        tc_matrix_effect(ctx, g, g2, (128 * wg, 128), pc),
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
        hopper_advance(pre, post, 128 * wg, 128),
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter,
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    let lp = &ctx.plan.lp;
    let s2 = ctx.plan.pcs.stage2_pc as int;
    let p = pc as int;
    lemma_wg_step_pc_frame(hopper_wg_env(ctx), pre, post, wg, pc);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] post.threads[u]).pc
        == pre.threads[u].pc + (if 128 * wg <= u < 128 * wg + 128 {
        1nat
    } else {
        0nat
    }) by {
        if 128 * wg <= u < 128 * wg + 128 {
            touch(pre.threads[128 * wg + (u - 128 * wg)]);
        }
    }
    if p == s1_fence_pc(ctx) {
        let p2 = lemma_hopper_s1_step_fence(ctx, pre, g, wg);
        assert(p2 == post);
        g
    } else if p == s1_commit_pc(ctx) {
        let (p2, g2) = lemma_hopper_s1_step_commit(ctx, pre, g, wg);
        assert(p2 == post);
        g2
    } else if pc == lp.wgmma_wait_s1_pc as nat {
        let p2 = lemma_hopper_step_wait_s1(ctx, pre, g, wg);
        assert(p2 == post);
        g
    } else if exists|s: int|
        0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s) {
        let s = choose|s: int|
            0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s);
        lemma_hopper_s1_step_mma_preserves(ctx, pre, post, g, wg, s)
    } else if p == s2 {
        let p2 = lemma_hopper_s2_step_fence(ctx, pre, g, wg);
        assert(p2 == post);
        g
    } else if p == s2 + 8 {
        let p2 = lemma_hopper_s2_step_commit(ctx, pre, g, wg);
        assert(p2 == post);
        g
    } else if pc == lp.wgmma_wait_s2_pc as nat {
        let (p2, g2) = lemma_hopper_s2_step_wait0(ctx, pre, g, wg);
        assert(p2 == post);
        g2
    } else {
        let kb = choose|kb: int| 0 <= kb < 4 && p == #[trigger] s2_issue_pc(ctx, kb);
        lemma_hopper_s2_step_mma_preserves(ctx, pre, post, g, wg, kb)
    }
}

} // verus!
