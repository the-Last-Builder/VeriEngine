//! Bridge hardware words and ideals to the next Stage-2 tile for one output cell.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_rs::*;
use super::cta_wgmma_s2_dot::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_wg_util::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_cell_input(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        0 <= rc.0 < 64 && 0 <= rc.1 < ctx.geo().feat_dim as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        ({
            let leader = 128 * wg;
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let rv = ctx.row_vecs(row, rc.1, g.row_scores[row - ctx.q_cta_row0()]);
            let acc = g.th[t].o_acc[oi];
            let tile = g.th[t].o_tile[oi];
            let scores = g.row_scores[row - ctx.q_cta_row0()];
            let iter = g.th[leader].iter;
            &&& scores.len() == ctx.kv_limit()
            &&& (forall|j: int|
                0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                    ctx.geo().feat_dim,
                    ctx.row_dot(row, j),
                    scores[j],
                ))
            &&& rv.valid() && iter < ctx.num_iters() && tc_online_acc_inv(rv, acc)
            &&& tc_bf16_tile_valid(rv, acc, tile)
            &&& tile.lo == (iter as int) * 64 && tile.hi == ((iter + 1) as int) * 64
        }),
{
    hide(wg::d_slot);
    hide(wg::d_coord);
    hide(tc_scaled_score);
    hide(tc_weight_ideal);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    hide(tc_o_row);
    hide(tc_o_col);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_wg_same_iter(ctx, pre, g, wg, s2_issue_pc(ctx, kb) as nat);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let (lt, oi) = wg::d_slot(rc.0, rc.1);
    let t = leader + lt;
    let row = ctx.q_cta_row0() + 64 * wg + rc.0;
    lemma_s2_slot(ctx, wg, rc);
    let scores = g.row_scores[row - ctx.q_cta_row0()];
    let rv = ctx.row_vecs(row, rc.1, scores);
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let oid = ctx.plan.regs.o_regs@[oi].id;
    let iter = g.th[leader].iter;
    assert(tc_o_row(ctx, t, oi) == row && tc_o_col(ctx, t, oi) == rc.1);
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.row_scores.len() == ctx.geo().br as nat
        && scores.len() == ctx.kv_limit() && (forall|j: int|
        0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
            ctx.geo().feat_dim,
            ctx.row_dot(row, j),
            scores[j],
        ))) by {
        reveal(tc_inv_shapes);
        touch(g.row_scores[row - ctx.q_cta_row0()]);
    }
    lemma_tc_row_vecs_valid(ctx, g.row_scores, row - ctx.q_cta_row0(), rc.1);
    assert(rv.valid() && iter < ctx.num_iters() && tc_online_acc_inv(rv, acc) && tc_bf16_tile_valid(
        rv,
        acc,
        tile,
    ) && tile.lo == (iter as int) * 64 && tile.hi == ((iter + 1) as int) * 64) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader + lt]);
        touch(pre.wg_branch_history[leader + lt]);
        assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
        touch(g.th[t].o_acc[oi]);
        touch(g.th[t].o_tile[oi]);

    }
}

proof fn lemma_cell_prev(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        0 <= rc.0 < 64 && 0 <= rc.1 < ctx.geo().feat_dim as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
        ({
            let leader = 128 * wg;
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let rv = ctx.row_vecs(row, rc.1, g.row_scores[row - ctx.q_cta_row0()]);
            let acc = g.th[t].o_acc[oi];
            let tile = g.th[t].o_tile[oi];
            tc_bf16_tile_valid(rv, acc, tile)
        }),
    ensures
        ({
            let leader = 128 * wg;
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let rv = ctx.row_vecs(row, rc.1, g.row_scores[row - ctx.q_cta_row0()]);
            let acc = g.th[t].o_acc[oi];
            let tile = g.th[t].o_tile[oi];
            let oid = ctx.plan.regs.o_regs@[oi].id;
            &&& (match wgmma_latest_pending(pre.pending_wgmmas, wg, oid) {
                Some(prev) => kb > 0 && prev.result_words[lt].dom().contains(oid)
                    && prev.result_ideals[lt].dom().contains(oid)
                    && prev.result_words[lt][oid] as u32 == tile.num_words[kb]
                    && prev.result_ideals[lt][oid] == rv.samples().fold(
                    0,
                    tile.lo + 16 * kb,
                    tile.m_new_ideal,
                ).numerator,
                None => kb == 0 && spec_current_f(pre.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(
                    tile.num_words[0] as int,
                ) && ideal_reg(
                    pre.threads[t],
                    IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                    ctx.plan.regs.o_regs@[oi],
                ) == Some(rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator),
            })
        }),
{
    hide(wg::d_slot);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(wgmma_latest_pending);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_weight_ideal);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(Storage::decode);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_wg_same_iter(ctx, pre, g, wg, s2_issue_pc(ctx, kb) as nat);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let (lt, oi) = wg::d_slot(rc.0, rc.1);
    let t = leader + lt;
    let row = ctx.q_cta_row0() + 64 * wg + rc.0;
    lemma_s2_slot(ctx, wg, rc);
    let scores = g.row_scores[row - ctx.q_cta_row0()];
    let rv = ctx.row_vecs(row, rc.1, scores);
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let oid = ctx.plan.regs.o_regs@[oi].id;
    let iter = g.th[leader].iter;
    assert(tc_hopper_wg_ok(ctx, pre, g, wg)) by {
        reveal(tc_wgmma_local_inv);
    }
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let sub0 = tc_wg_sub_epoch(ctx, s2_issue_pc(ctx, kb) as nat);
    assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
    lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
    lemma_small_mod(sub0, wgc);
    touch(pre.threads[leader + 0]);
    touch(pre.threads[leader + lt]);
    if kb == 0 {
        lemma_wg_latest_pending(pre.pending_wgmmas, wg, oid);
        assert(spec_current_f(pre.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(tile.num_rescaled)
            && ideal_reg(
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
            ctx.plan.regs.o_regs@[oi],
        ) == Some(rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator)) by {
            assert(tc_hopper_s2_entry_ok(ctx, pre, g, t));
            reveal(tc_hopper_s2_entry_ok);
            touch(g.th[t].o_tile[oi]);
        }
        assert(tile.num_words[0] as int == tile.num_rescaled) by {
            reveal(tc_bf16_tile_valid);
        }
    } else {
        lemma_regf32_seq_set_contains(ctx.plan.regs.o_regs@, oi);
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        touch(wgp[(kb - 1) as int]);
        touch(wgp[(kb - 1) as int].result_words[lt][oid]);
        lemma_wg_latest_pending(pre.pending_wgmmas, wg, oid);
        assert(wgp.last().result_words[lt].dom().contains(oid)
            && wgp.last().result_ideals[lt].dom().contains(oid)) by {
            reveal(tc_inv_pending);
            let last_i = lemma_filter_elem_orig(pre.pending_wgmmas, wg as nat, kb - 1);
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[last_i]));
            touch(pre.pending_wgmmas[last_i].result_words[lt]);
        }
    }
}

/// Per-cell Stage-2 `WgmmaMmaAsyncRsBf16` readiness and exact word/ideal extension for `(row_loc, col_loc)`.
pub proof fn lemma_hopper_s2_step_cell(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        0 <= rc.0 < 64 && 0 <= rc.1 < ctx.geo().feat_dim as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
        ({
            let a = s2_step_args(ctx, wg, kb);
            let leader = 128 * wg;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let iter = g.th[leader].iter;
            let n_dim = ctx.geo().feat_dim as int;
            forall|k: int|
                0 <= k < 16 ==> {
                    let hb = #[trigger] general_wgmma_half_addr(
                        &ctx.l,
                        ctx.place(),
                        wb,
                        n_dim,
                        rc.1,
                        k,
                    );
                    let vh = ctx.v_half((iter as int) * 64 + 16 * kb + k, rc.1);
                    &&& halves.dom().contains(hb) && halves[hb] == vh
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(vh as int)),
                    )
                }
        }),
    ensures
        ({
            let a = s2_step_args(ctx, wg, kb);
            let env = hopper_wg_env(ctx);
            let leader = 128 * wg;
            let (lt, oi) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let rv = ctx.row_vecs(row, rc.1, g.row_scores[row - ctx.q_cta_row0()]);
            let acc = g.th[t].o_acc[oi];
            let tile = g.th[t].o_tile[oi];
            let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], rc.0, rc.1);
            let tile2 = s2_next_tile(ctx, pre, g, wg, kb, lt, oi);
            let oid = ctx.plan.regs.o_regs@[oi].id;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let n_dim = ctx.geo().feat_dim as int;
            let a_seq = Seq::new(
                16,
                |k: int|
                    {
                        let (u, j, h) = wg::a_slot(rc.0, k);
                        bf16_half(
                            spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32,
                            h,
                        )
                    },
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k)],
            );
            let dot = Bf16Dot { a: a_seq, b: b_seq, c: tile.num_words[kb] };
            let terms = |k: int|
                {
                    let (u, j, h) = wg::a_slot(rc.0, k);
                    pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(
                        smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k),
                        )->Some_0,
                    )
                };
            &&& 0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int
            &&& tc_o_row(ctx, t, oi) == row && tc_o_col(ctx, t, oi) == rc.1
            &&& wgmma_rs_cell_ready(env, a, pre, rc.0, rc.1)
            &&& s2_tile_extended(rv, acc, tile, kb, ch, tile2)
            &&& resolve_bf16_dot(dot, ctx.l.target_arch, ch) == Some(tile2.num_words[kb + 1])
            &&& (match wgmma_latest_pending(pre.pending_wgmmas, wg, oid) {
                Some(prev) => kb > 0 && prev.result_words[lt][oid] as u32 == tile.num_words[kb]
                    && prev.result_ideals[lt][oid] == rv.samples().fold(
                    0,
                    tile.lo + 16 * kb,
                    tile.m_new_ideal,
                ).numerator,
                None => kb == 0 && spec_current_f(pre.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(
                    tile.num_words[0] as int,
                ) && ideal_reg(
                    pre.threads[t],
                    IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                    ctx.plan.regs.o_regs@[oi],
                ) == Some(rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator),
            })
            &&& rv.samples().fold(0, tile.lo + 16 * kb, tile.m_new_ideal).numerator.add(
                quantity::sum_cuts(16, terms),
            ) == rv.samples().fold(0, tile.lo + 16 * (kb + 1), tile.m_new_ideal).numerator
        }),
{
    hide(wg::d_slot);
    hide(wg::d_coord);
    hide(tc_scaled_score);
    hide(wg::a_slot);
    hide(bf16_half);
    hide(wgmma_latest_pending);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(quantity::sum_cuts);
    hide(resolve_bf16_dot);
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_weight_ideal);
    hide(Samples::fold);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_s2_a_slot_match(ctx, pre, g, wg, kb, rc);
    lemma_cell_input(ctx, pre, g, wg, kb, rc);
    lemma_cell_prev(ctx, pre, g, wg, kb, rc);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let (lt, oi) = wg::d_slot(rc.0, rc.1);
    let t = leader + lt;
    let row = ctx.q_cta_row0() + 64 * wg + rc.0;
    lemma_s2_slot(ctx, wg, rc);
    let scores = g.row_scores[row - ctx.q_cta_row0()];
    let rv = ctx.row_vecs(row, rc.1, scores);
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let oid = ctx.plan.regs.o_regs@[oi].id;
    let iter = g.th[leader].iter;
    let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], rc.0, rc.1);
    let tile2 = lemma_hopper_s2_extend_tile(rv, acc, tile, kb, ch);
    assert(rv.base.arch == ctx.l.target_arch) by {
        reveal(TcCtaCtx::row_vecs);
    }
    assert(exists|t2: TcBf16TileStep| s2_tile_extended(rv, acc, tile, kb, ch, t2));

    assert(s2_tile_extended(rv, acc, tile, kb, ch, s2_next_tile(ctx, pre, g, wg, kb, lt, oi)));
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let n_dim = ctx.geo().feat_dim as int;
    let a_seq = Seq::new(
        16,
        |k: int|
            {
                let (u, j, h) = wg::a_slot(rc.0, k);
                bf16_half(spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32, h)
            },
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k)],
    );
    assert(a_seq =~= tile.dots[kb].a && b_seq =~= tile.dots[kb].b) by {
        reveal(tc_bf16_tile_valid);
        touch(tile.dots[kb]);
        assert forall|k: int| #![trigger a_seq[k]] #![trigger b_seq[k]] 0 <= k < 16 implies a_seq[k]
            == tile.dots[kb].a[k] && b_seq[k] == tile.dots[kb].b[k] by {
            touch(wg::a_slot(rc.0, k));
            touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k));
            touch(tile.dots[kb].a[k]);
            assert(rv.v_halves[tile.lo + 16 * kb + k] == ctx.v_half(tile.lo + 16 * kb + k, rc.1))
                by {
                reveal(TcCtaCtx::row_vecs);
            }
        }
    }
    assert(Bf16Dot { a: a_seq, b: b_seq, c: tile.num_words[kb] } == tile.dots[kb]) by {
        reveal(tc_bf16_tile_valid);
        touch(tile.dots[kb]);
    }
    reveal(wgmma_rs_cell_ready);
    assert(tile.m_new_ideal.wf()) by {
        reveal(tc_bf16_tile_valid);
    }
    let terms = |k: int|
        {
            let (u, j, h) = wg::a_slot(rc.0, k);
            pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k),
                )->Some_0,
            )
        };
    let fold_terms = |k: int|
        tc_weight_ideal(ctx, row, tile.lo + 16 * kb + k, tile.m_new_ideal).mul(
            Cut::point(Storage::Bf16.decode(ctx.v_half(tile.lo + 16 * kb + k, rc.1) as int)),
        );
    assert forall|k: int| 0 <= k < 16 implies #[trigger] terms(k) == fold_terms(k) by {
        touch(wg::a_slot(rc.0, k));
        touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, rc.1, k));
    }
    lemma_sum_cuts_ext(16, terms, fold_terms);
    assert(0 <= row < ctx.sp().seq_len as int);
    lemma_s2_fold_prefix(ctx, (row, rc.1), scores, (tile.lo, kb), tile.m_new_ideal, 16);
}

} // verus!
