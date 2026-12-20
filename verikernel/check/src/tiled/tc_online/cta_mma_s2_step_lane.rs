//! Blackwell Stage-2 MmaS2 single-lane tile-step and final-word helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_dot::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated single-`(lane, oi)` tile-step and exact `Samples::fold` update for Stage-2 `MmaS2`.
#[verifier::rlimit(60)]
pub proof fn lemma_s2_mma_lane_oi_ok(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int, int),  // (dh, k_blk, dp, panel)
    lane_oi: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        0 <= f.gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4 && (info.3 == 0 || info.3 == 1),
        0 <= lane_oi.0 < 32,
        4 * (info.0 * 8 + info.2 * 2 + info.3) <= lane_oi.1 < 4 * (info.0 * 8 + info.2 * 2 + info.3)
            + 4,
        f.pc as int == mma_s2_mma_pc(ctx.plan.pcs.stage2_pc as int, info.0, info.1, info.2, info.3),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] f.pre.threads[32 * f.gw + l]).pc == f.pc,
        ({
            let (dh, k_blk, dp, panel) = info;
            let (lane, oi) = lane_oi;
            let leader = 32 * f.gw;
            let u = leader + lane;
            let b0 = 4 * (dh * 8 + dp * 2 + panel);
            let ic = oi - b0;
            let (row_loc, col_loc) = cd_coord(lane, ic);
            let o = ctx.plan.regs.o_regs@;
            let inst = ctx.lines()[f.pc as int]->Inst_inst;
            let w_pre = f.pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(f.pre, f.gw);
            let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
            let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
            let arch = ctx.members()[leader].target_arch;
            let ch_val = (ctx.svc.mma_choices)(
                ctx.c,
                f.gw,
                f.pre.mma_ordinal[f.gw],
                row_loc,
                col_loc,
            );
            let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
            let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
            &&& f.post.threads.len() == 128 && f.post.ideal_regs.len() == 128 && f.g2.th.len()
                == 128
            &&& f.g2.th[u].o_tile.len() == ctx.geo().o_reg_count()
            &&& f.g2.th[u].iter == f.g.th[u].iter && f.g2.th[u].o_acc == f.g.th[u].o_acc
            &&& f.g2.row_scores == f.g.row_scores && f.post.global_ideal == f.pre.global_ideal
            &&& spec_current_f(f.post.threads[u], o[oi]) == Ok(out_w as int)
            &&& ideal_reg(f.post.threads[u], iv1, o[oi]) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row_loc, col_loc),
            )
            &&& f.g2.th[u].o_tile[oi] == mma_update_s2_tile(
                f.g.th[u].o_tile[oi],
                k_blk,
                ch_val,
                out_w,
                arch,
            )
        }),
    ensures
        ({
            let (_, k_blk, _, _) = info;
            let (lane, oi) = lane_oi;
            let u = 32 * f.gw + lane;
            let nd2 = (k_blk + 1) as nat;
            let row = tc_o_row(ctx, u, oi);
            let col = tc_o_col(ctx, u, oi);
            let rv = ctx.row_vecs(row, col, f.g2.row_scores[row - ctx.q_cta_row0()]);
            let tile2 = f.g2.th[u].o_tile[oi];
            let tile1 = f.g.th[u].o_tile[oi];
            let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
            &&& tile2.lo == (f.g2.th[u].iter * 32) as int && tile2.hi == ((f.g2.th[u].iter + 1)
                * 32) as int
            &&& tc_bf16_tile_valid(rv, f.g2.th[u].o_acc[oi], tile2)
            &&& tile2.m_new == tile1.m_new && tile2.m_new_ideal == tile1.m_new_ideal
            &&& tile2.mass_next == tile1.mass_next && tile2.p_bf16 == tile1.p_bf16
            &&& spec_current_f(f.post.threads[u], ctx.plan.regs.o_regs@[oi]) == Ok(
                tile2.num_words[nd2 as int] as int,
            )
            &&& ideal_reg(f.post.threads[u], iv1, ctx.plan.regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile2.lo + 16 * (nd2 as int), tile2.m_new_ideal).numerator,
            )
        }),
{
    hide(mma_dot);
    hide(product::ideal_product);
    hide(Bf16Dot::permits);
    hide(ideal_reg);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_weight_ideal);
    hide(cd_slot);
    hide(cd_coord);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(mma_s2_oi_done);
    hide(mma_update_s2_tile);
    hide(tc_th_prologue_ok);
    hide(tc_th_epi_ok);
    let (dh, k_blk, dp, panel) = info;
    let (lane, oi) = lane_oi;
    let leader = 32 * f.gw;
    let u = leader + lane;
    let b0 = 4 * (dh * 8 + dp * 2 + panel);
    let ic = oi - b0;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s2_mma_inst(ctx, dh, k_blk, dp, panel);
    lemma_mma_s2_done_step(s2_pc, dh_n, f.pc as int, oi);
    assert(f.pre.threads[32 * f.gw].pc == f.pc) by {
        assert(f.pre.threads[32 * f.gw + 0].pc == f.pc);
    }
    lemma_mma_warp_converged_iter(ctx, f.pre, f.g, f.gw);
    lemma_lane_coverage(lane, ic, 0);
    let (row_loc, col_loc) = cd_coord(lane, ic);
    assert(cd_slot(row_loc, col_loc) == (lane, ic));
    assert(cta_state_shapes(f.pre, 128) && f.g.th.len() == 128) by {
        reveal(tc_inv_shapes);
    }
    assert(f.g.th[u].iter == f.g.th[leader].iter);
    lemma_s2_cell_dot_ok(ctx, f.pre, f.g, f.gw, info, (row_loc, col_loc));
    let arch = ctx.members()[leader].target_arch;
    lemma_mma_member_arch(ctx, leader);
    let row = tc_o_row(ctx, u, oi);
    let col = tc_o_col(ctx, u, oi);
    let r_loc = row - ctx.q_cta_row0();
    assert(0 <= r_loc < 64 && 0 <= col < ctx.geo().feat_dim as int) by {
        reveal(tc_o_row);
        reveal(tc_o_col);
        reveal(TcCtaCtx::q_cta_row0);
    }
    assert(tc_th_persist_ok(ctx, f.pre, f.g, u) && tc_th_loop_ok(ctx, f.pre, f.g, u)
        && mma_th_s2_inv(ctx, f.pre, f.g, u)) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_threads);
        reveal(tc_mma_local_inv);
        assert(f.pre.threads[u].pc == f.pc);
    }
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    assert(f.g.th[u].o_acc[oi].t == f.g.th[u].iter as int && f.g.th[u].o_tile[oi].lo == (
    f.g.th[u].iter * 32) as int);
    assert(f.g.row_scores.len() == 64 && f.g.row_scores[r_loc].len() == ctx.kv_limit() && forall|
        j: int,
    |
        0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
            ctx.geo().feat_dim,
            ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
            f.g.row_scores[r_loc][j],
        )) by {
        reveal(tc_inv_shapes);
        assert(f.g.row_scores[r_loc].len() == ctx.kv_limit());
    }
    lemma_tc_row_vecs_valid(ctx, f.g.row_scores, r_loc, col);
    let rv = ctx.row_vecs(row, col, f.g.row_scores[r_loc]);
    let inst = ctx.lines()[f.pc as int]->Inst_inst;
    let w_pre = f.pre.threads.subrange(leader, leader + 32);
    let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
    let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
    let w_ws = mma_warp_ws(f.pre, f.gw);
    let dest = ctx.plan.regs.o_regs@[oi];
    assert(inst is MmaSyncBf16M16N8K16 && inst->MmaSyncBf16M16N8K16_c_f4[ic] == dest);
    assert(w_ws.threads[lane] == f.pre.threads[u]);
    assert(w_ws.ideals[lane] == (IdealValues {
        regs: f.pre.ideal_regs[u],
        words: f.pre.global_ideal,
    }));
    let ch_val = (ctx.svc.mma_choices)(ctx.c, f.gw, f.pre.mma_ordinal[f.gw], row_loc, col_loc);
    let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
    let tile1 = f.g.th[u].o_tile[oi];
    assert(mma_s2_oi_done(s2_pc, f.pc as int, oi) == k_blk as nat);
    assert(ideal_reg(w_ws.threads[lane], w_ws.ideals[lane], dest) == Some(
        rv.samples().fold(0, tile1.lo + 16 * k_blk, tile1.m_new_ideal).numerator,
    ));
    assert(dot == tile1.dots[k_blk] && rv.base.arch == arch);
    lemma_s2_tile_step_ok(rv, f.g.th[u].o_acc[oi], tile1, k_blk, (ch_val, out_w));
    let f_cut = |k: int|
        tc_weight_ideal(ctx, row, tile1.lo + 16 * k_blk + k, tile1.m_new_ideal).mul(
            Cut::point(Storage::Bf16.decode(ctx.v_half(tile1.lo + 16 * k_blk + k, col) as int)),
        );
    lemma_mma_sum_cuts_ext(
        16,
        |k: int| product::ideal_product(inst, w_packed, row_loc, col_loc, k),
        f_cut,
    );
    assert(tile1.hi <= ctx.kv_limit() && tile1.m_new_ideal.wf()) by {
        reveal(tc_bf16_tile_valid);
    }
    lemma_s2_fold_step_sum_cuts(ctx, rv, (row, col, tile1.lo + 16 * k_blk), tile1.m_new_ideal, 16);
    assert(product::ideal_dot(inst, w_ws, w_packed, row_loc, col_loc) == rv.samples().fold(
        0,
        tile1.lo + 16 * (k_blk + 1),
        tile1.m_new_ideal,
    ).numerator);
}

/// At the arrival instruction both 16-element products have been accumulated.
pub proof fn lemma_s2_final_word(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, u: int, oi: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
        0 <= u < 128 && 0 <= oi < ctx.geo().o_reg_count(),
        st.threads[u].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        ({
            let row = tc_o_row(ctx, u, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, u, oi), g.row_scores[row - ctx.q_cta_row0()]);
            let tile = g.th[u].o_tile[oi];
            tile.hi == tile.lo + 32 && tc_bf16_tile_valid(rv, g.th[u].o_acc[oi], tile)
        }),
    ensures
        ({
            let row = tc_o_row(ctx, u, oi);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, u, oi), g.row_scores[row - ctx.q_cta_row0()]);
            let tile = g.th[u].o_tile[oi];
            let out = ctx.plan.regs.o_regs@[oi];
            let iv = IdealValues { regs: st.ideal_regs[u], words: st.global_ideal };
            &&& spec_current_f(st.threads[u], out) == Ok(
                tile.num_words[tile.num_words.len() - 1] as int,
            )
            &&& ideal_reg(st.threads[u], iv, out) == Some(
                rv.samples().fold(0, tile.hi, tile.m_new_ideal).numerator,
            )
        }),
{
    hide(TcCtaCtx::row_vecs);
    hide(ideal_reg);
    lemma_mma_ctx_facts(ctx);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    reveal(mma_s2_oi_done);
    assert(mma_th_s2_inv(ctx, st, g, u));
    assert(mma_s2_oi_done(ctx.plan.pcs.stage2_pc as int, st.threads[u].pc as int, oi) == 2nat);
    assert(g.th[u].o_tile[oi].num_words.len() == 3) by {
        reveal(tc_bf16_tile_valid);
    }
}

} // verus!
