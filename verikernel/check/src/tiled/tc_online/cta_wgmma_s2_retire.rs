//! Register retirement and the online accumulator after the second wait.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s2_effect::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_s2_wait::*;
use super::cta_wgmma_wg_util::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_wait_acc(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g),
        tc_th_persist_ok(ctx, pre, g, t),
        tc_th_loop_ok(ctx, pre, g, t),
        tc_hopper_s2_entry_ok(ctx, pre, g, t),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count() as int,
        pre.threads[t].pc == ctx.plan.lp.wgmma_wait_s2_pc as nat,
    ensures
        ({
            let row = tc_o_row(ctx, t, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, t, oi), g.row_scores[row - ctx.q_cta_row0()]);
            let next = s2_next_acc(ctx, g, t, oi);
            &&& tc_online_acc_inv(rv, next) && next.t == g.th[t].iter + 1
            &&& next.k_done == (g.th[t].iter + 1) * 64
            &&& next.mass_ge_one
        }),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_scaled_score);
    hide(tc_weight_ideal);
    hide(Storage::decode);
    hide(Samples::fold);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let scores = g.row_scores[row - ctx.q_cta_row0()];
    let rv = ctx.row_vecs(row, col, scores);
    assert(0 <= row - ctx.q_cta_row0() < ctx.geo().br as int && 0 <= col
        < ctx.geo().feat_dim as int);
    assert(rv.valid()) by {
        reveal(tc_inv_shapes);
        touch(g.row_scores[row - ctx.q_cta_row0()]);
        lemma_tc_row_vecs_valid(ctx, g.row_scores, row - ctx.q_cta_row0(), col);
    }
    touch(g.th[t].o_acc[oi]);
    touch(g.th[t].o_tile[oi]);
    lemma_tc_online_tile_step(rv, acc, tile);
    assert(tile.num_words.len() == 5) by {
        reveal(tc_bf16_tile_valid);
    }
    assert(s2_next_acc(ctx, g, t, oi).mass_ge_one) by {
        reveal(tc_hopper_s2_entry_ok);
        touch(g.th[t].o_tile[oi]);
    }
    assert(rv.base.scores == scores && (forall|j: int|
        tile.lo <= j < tile.hi ==> (#[trigger] rv.base.active[j]) == (j <= row))) by {
        reveal(TcCtaCtx::row_vecs);
    }
    assert((acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(tile.m_new))
        || exists|j: int|
        tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
            rv.base.scores[j],
        ) == Storage::F32.decode(tile.m_new)) by {
        if !(acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(
            tile.m_new,
        )) {
            let j = choose|j: int|
                tile.lo <= j < tile.hi && j <= row && Storage::F32.decode(#[trigger] scores[j])
                    == Storage::F32.decode(tile.m_new);
            touch(rv.base.active[j]);
        }
    }
}

pub(super) proof fn lemma_s2_wait_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    next: CtaState,
    g: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
        hopper_wg_env(ctx).step_wg(pre, next, wg, ctx.plan.lp.wgmma_wait_s2_pc as nat),
        tc_inv_shapes(ctx, next, s2_wait_ghost(ctx, g, wg)),
    ensures
        tc_inv_threads(ctx, next, s2_wait_ghost(ctx, g, wg)),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(tc_s_col);
    hide(tc_weight_ideal);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(Storage::decode);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s2_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.wgmma_wait_s2_pc as nat;
    let leader = 128 * wg;
    let o_len = geo.o_reg_count() as int;
    let d_set = regf32_seq_set(ctx.plan.regs.o_regs@);
    let wgc = tc_wgmma_ops_per_iter(geo);
    lemma_wg_same_iter(ctx, pre, g, wg, pc);
    assert(cta_state_shapes(pre, n) && g.th.len() == n) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_wg_step_wait0(hopper_wg_env(ctx), pre, wg, pc);
    let cutoff = pre.next_wgmma_group[wg];
    let iter = g.th[leader].iter;
    lemma_s2_retire_effect(ctx, pre, g, wg);
    let g2 = s2_wait_ghost(ctx, g, wg);
    lemma_wg_pending_retire(pre.pending_wgmmas, wg as nat, cutoff, wg as nat);
    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    touch(wgp[3]);
    assert(next == post);
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies {
            let upc = (#[trigger] post.threads[t]).pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, t)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t)
            } else {
                tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t)
            }
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                let lt = t - leader;
                touch(pre.threads[leader + lt]);
                touch(
                    wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads)[leader + lt],
                );
                touch(
                    wgmma_retire_ideals(pre.pending_wgmmas, wg, cutoff, pre.ideal_regs)[leader
                        + lt],
                );
                assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
                assert forall|id: u32|
                    (id == ctx.plan.regs.m0.id || id == ctx.plan.regs.m1.id || id
                        == ctx.plan.regs.l0.id || id
                        == ctx.plan.regs.l1.id) implies !#[trigger] d_set.contains(id) by {
                    reveal(tc_regs_disjoint);
                    if d_set.contains(id) {
                        let oi = lemma_regf32_seq_set_in(ctx.plan.regs.o_regs@, id);
                        touch(ctx.plan.regs.o_regs@[oi]);
                    }
                }
                assert forall|oi: int| 0 <= oi < o_len implies {
                    let row = tc_o_row(ctx, t, oi);
                    let col = tc_o_col(ctx, t, oi);
                    let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
                    let acc2 = #[trigger] g2.th[t].o_acc[oi];
                    let m_r = if (oi % 4) < 2 {
                        ctx.plan.regs.m0
                    } else {
                        ctx.plan.regs.m1
                    };
                    let l_r = if (oi % 4) < 2 {
                        ctx.plan.regs.l0
                    } else {
                        ctx.plan.regs.l1
                    };
                    let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                    let fold = rv.samples().fold(0, acc2.k_done, acc2.m_ideal);
                    &&& acc2.t == (g2.th[t].iter + 1) as int && acc2.k_done == ((g2.th[t].iter + 1)
                        * 64) as int
                    &&& (row < acc2.k_done ==> acc2.mass_ge_one)
                    &&& tc_online_acc_inv(rv, acc2)
                    &&& spec_current_f(post.threads[t], m_r) == Ok(acc2.m_word)
                    &&& spec_current_f(post.threads[t], l_r) == Ok(acc2.mass_word)
                    &&& spec_current_f(post.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(
                        acc2.num_word,
                    )
                    &&& ideal_reg(post.threads[t], iv, m_r) == Some(acc2.m_ideal)
                    &&& ideal_reg(post.threads[t], iv, l_r) == Some(fold.mass)
                    &&& ideal_reg(post.threads[t], iv, ctx.plan.regs.o_regs@[oi]) == Some(
                        fold.numerator,
                    )
                } by {
                    let row = tc_o_row(ctx, t, oi);
                    let col = tc_o_col(ctx, t, oi);
                    let scores = g.row_scores[row - ctx.q_cta_row0()];
                    let rv = ctx.row_vecs(row, col, scores);
                    let acc = g.th[t].o_acc[oi];
                    let tile = g.th[t].o_tile[oi];
                    touch(g.th[t].o_acc[oi]);
                    touch(g.th[t].o_tile[oi]);
                    touch(wgp[3].result_words[lt][ctx.plan.regs.o_regs@[oi].id]);
                    lemma_regf32_seq_set_contains(ctx.plan.regs.o_regs@, oi);
                    assert(tc_hopper_s2_entry_ok(ctx, pre, g, t)) by {
                        reveal(tc_wgmma_local_inv);
                        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
                        touch(pre.threads[leader + lt]);
                    }
                    lemma_wait_acc(ctx, pre, g, t, oi);
                    let reg = ctx.plan.regs.o_regs@[oi];
                    assert(reg.id < pre.threads[t].f.len()) by {
                        reveal(tc_inv_shapes);
                        touch(pre.threads[t]);
                    }
                    let acc2 = g2.th[t].o_acc[oi];
                    assert(Storage::F32.finite(acc2.num_word)) by {
                        assert(tc_online_acc_inv(rv, acc2));
                        reveal(tc_online_acc_inv);
                    }
                    touch(wgp.last().result_words[lt]);
                    assert(spec_current_f(post.threads[t], reg) == Ok(acc2.num_word));
                    assert(post.ideal_regs[t].get(reg.id) == Some(
                        rv.samples().fold(0, acc2.k_done, acc2.m_ideal).numerator,
                    ));
                    touch(ctx.plan.regs.o_regs@[oi]);
                }
            } else {
                lemma_hopper_th_unchanged(ctx, pre, post, g, g2, t);
            }
        }
    }
}

} // verus!
