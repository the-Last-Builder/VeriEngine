//! Collective epoch alignment at a minimum thread.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_pc::*;
use super::cta_wgmma_vt_addr::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epoch_gap(i: nat, j: nat, count: nat, sub: nat)
    requires
        i < j,
        sub < count,
    ensures
        i * count + sub < j * count,
{
    assert(i * count + sub < j * count) by (nonlinear_arith)
        requires
            i < j,
            sub < count,
    ;
}

proof fn lemma_loop_progress(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, u: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_threads(ctx, st, g),
        0 <= u < ctx.n_threads(),
    ensures
        hopper_pc(ctx, st.threads[u].pc) ==> g.th[u].iter < ctx.num_iters(),
        st.threads[u].pc < ctx.plan.pcs.loop_hdr_pc as nat ==> g.th[u].iter == 0,
{
    lemma_hopper_pcs_order(ctx);
    reveal(tc_inv_threads);
    touch(st.threads[u]);
}

proof fn lemma_wg_increment(ctx: TcCtaCtx, pc: nat, later: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_pc(ctx, pc),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
    ensures
        tc_wg_sub_epoch(ctx, pc) < tc_wgmma_ops_per_iter(ctx.geo()),
        pc < later ==> tc_wg_sub_epoch(ctx, pc) < tc_wg_sub_epoch(ctx, later),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_pc_classify(ctx, pc);
    let p = pc as int;
    if exists|s: int|
        0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s) {
        let s = choose|s: int|
            0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s);
        assert(tc_wg_sub_epoch(ctx, pc) == 1 + s);
    } else if exists|kb: int| 0 <= kb < 4 && p == #[trigger] s2_issue_pc(ctx, kb) {
        let kb = choose|kb: int| 0 <= kb < 4 && p == #[trigger] s2_issue_pc(ctx, kb);
        assert(tc_wg_sub_epoch(ctx, pc) == 4 * ctx.geo().d_halves + 4 + kb);
    }
}

proof fn lemma_warp_increment(ctx: TcCtaCtx, sl: int, j: int, pc: nat, later: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= sl < tc_vt_spw(ctx.geo()),
        0 <= j < 4,
        pc == vt_ld_pc(ctx, sl, j) || pc == vt_st_pc(ctx, sl, j),
        pc < later,
    ensures
        tc_vt_warp_epoch_of(ctx, pc) < tc_vt_warp_epoch_of(ctx, later),
{
    lemma_vt_matrix_lines(ctx, sl, j);
    if sl == 0 {
        if j == 0 {
        } else if j == 1 {
        } else if j == 2 {
        } else {
        }
    } else {
        if j == 0 {
        } else if j == 1 {
        } else if j == 2 {
        } else {
        }
    }
}

pub(super) proof fn lemma_min_warp(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        hopper_pc(ctx, st.threads[t].pc),
        line_in_scope(ctx.lines()[st.threads[t].pc as int], CollectiveScope::Warp),
    ensures
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * (t / 32) + l]).pc == st.threads[t].pc,
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let pc = st.threads[t].pc;
    lemma_hopper_pc_classify(ctx, pc);
    let gw = t / 32;
    let leader = 32 * gw;
    let (sl, j) = choose|sl: int, j: int|
        #![trigger vt_ld_pc(ctx, sl, j)]
        #![trigger vt_st_pc(ctx, sl, j)]
        0 <= sl < tc_vt_spw(ctx.geo()) && 0 <= j < 4 && (pc as int == vt_ld_pc(ctx, sl, j)
            || pc as int == vt_st_pc(ctx, sl, j));
    lemma_vt_matrix_lines(ctx, sl, j);
    lemma_vt_active(ctx, st, g, t);
    touch(st.threads[t]);
    touch(g.vt.warps_done[gw]);
    touch(st.threads[leader + (t - leader)]);
    touch(st.threads[leader + 0]);
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] st.threads[leader + l]).pc == pc by {
        let u = leader + l;
        touch(st.threads[u]);
        assert(g.th[u].iter == g.vt.iter && g.th[t].iter == g.vt.iter && st.threads[u].pc >= pc);
        assert(tc_vt_warp_epoch_of(ctx, st.threads[u].pc) == tc_vt_warp_epoch_of(ctx, pc));
        if st.threads[u].pc > pc {
            lemma_warp_increment(ctx, sl, j, pc, st.threads[u].pc);
        }
    }
}

pub(super) proof fn lemma_min_wg(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        hopper_pc(ctx, st.threads[t].pc),
        line_in_scope(ctx.lines()[st.threads[t].pc as int], CollectiveScope::Warpgroup),
    ensures
        forall|l: int|
            0 <= l < 128 ==> (#[trigger] st.threads[128 * (t / 128) + l]).pc == st.threads[t].pc,
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let pc = st.threads[t].pc;
    lemma_hopper_pc_classify(ctx, pc);
    reveal(tc_wgmma_local_inv);

    let wg = t / 128;
    let leader = 128 * wg;
    assert(tc_hopper_wg_ok(ctx, st, g, wg));
    touch(st.threads[leader + (t - leader)]);
    touch(st.threads[leader + 0]);
    lemma_loop_progress(ctx, st, g, t);
    let i = g.th[t].iter;
    let count = tc_wgmma_ops_per_iter(ctx.geo());
    let sub = tc_wg_sub_epoch(ctx, pc);
    assert forall|l: int| 0 <= l < 128 implies (#[trigger] st.threads[leader + l]).pc == pc by {
        let u = leader + l;
        touch(st.threads[leader + l]);
        let later = st.threads[u].pc;
        let j = g.th[u].iter;
        assert(tc_wg_epoch_of(ctx, j, later) == tc_wg_epoch_of(ctx, i, pc));
        lemma_wg_increment(ctx, pc, later);
        if later >= ctx.plan.pcs.loop_exit_pc as nat {
            lemma_epoch_gap(i, ctx.num_iters(), count, sub);
        } else if later < ctx.plan.pcs.loop_hdr_pc as nat {
            lemma_loop_progress(ctx, st, g, u);
        } else if i < j {
            lemma_epoch_gap(i, j, count, sub);
        }
    }
}

pub(super) proof fn lemma_min_block(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        hopper_pc(ctx, st.threads[t].pc),
        line_in_scope(ctx.lines()[st.threads[t].pc as int], CollectiveScope::Block),
    ensures
        forall|l: int|
            0 <= l < ctx.n_threads() ==> (#[trigger] st.threads[l]).pc == st.threads[t].pc,
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let pc = st.threads[t].pc;
    lemma_hopper_pc_classify(ctx, pc);
    reveal(tc_wgmma_local_inv);

    lemma_loop_progress(ctx, st, g, t);
    reveal(tc_inv_shapes);
    touch(st.threads[t]);
    touch(st.bar_epoch[t]);
    assert forall|l: int| 0 <= l < ctx.n_threads() implies (#[trigger] st.threads[l]).pc == pc by {
        touch(st.threads[l]);
        touch(st.bar_epoch[l]);
        assert(tc_bar_epoch_of(ctx, g.th[l].iter, st.threads[l].pc) == tc_bar_epoch_of(
            ctx,
            g.th[t].iter,
            pc,
        ));
        if ctx.geo().n_wgs == 2 {
            assert(tc_loop_bars_per_iter(ctx.geo()) == 2);
        } else {
            assert(tc_loop_bars_per_iter(ctx.geo()) == 1);
        }
    }
}

} // verus!
