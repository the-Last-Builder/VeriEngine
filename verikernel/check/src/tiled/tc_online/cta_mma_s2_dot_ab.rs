//! Blackwell Stage-2 per-k A/B fragment and tile-dot extraction helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_s2_dot_aux::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_p_bf16::*;
use super::error_p_hw::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated per-`k` A/B fragment match for Stage-2 `mma_dot` and `ideal_product` (ZERO `tc_inv_*`/`tc_th_loop_ok`).
pub proof fn lemma_s2_cell_ab_k(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    info: (int, int, int, int),
    rck: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        pre.threads.len() == 128 && pre.packed_regs.len() == 128 && g.th.len() == 128,
        0 <= gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4 && (info.3 == 0 || info.3 == 1),
        0 <= rck.0 < 16 && 0 <= rck.1 < 8 && 0 <= rck.2 < 16,
        ({
            let (dh, k_blk, dp, panel) = info;
            let (row_loc, col_loc, k) = rck;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let u = leader + lc;
            let ua = leader + la;
            let ub = leader + lb;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let pr_idx = 4 * k_blk + ia;
            let iter = g.th[leader].iter;
            let tile = g.th[u].o_tile[oi];
            let row = tc_o_row(ctx, u, oi);
            let lsc = ctx.plan.lp.lsc@;
            &&& g.th[ua].p_bf16.len() == 16 && g.th[u].o_tile.len() == ctx.geo().o_reg_count()
            &&& spec_current_r(pre.threads[ua], lsc[pr_idx]) == Ok(
                (g.th[ua].p_bf16[2 * pr_idx] as int) + 65536 * (g.th[ua].p_bf16[2 * pr_idx
                    + 1] as int),
            )
            &&& pre.packed_regs[ua].get((lsc[pr_idx].id, ha)) == Some(
                tc_weight_ideal(ctx, row, (iter as int) * 32 + 16 * k_blk + k, tile.m_new_ideal),
            )
            &&& g.th[ua].p_bf16[2 * pr_idx + ha] == tile.p_bf16[16 * k_blk + k]
            &&& mma_s2_vfrag_cell(ctx, pre, iter, ub, dh, k_blk, dp, ib, panel, hb)
        }),
    ensures
        ({
            let (dh, k_blk, dp, panel) = info;
            let (row_loc, col_loc, k) = rck;
            let leader = 32 * gw;
            let pc = mma_s2_mma_pc(ctx.plan.pcs.stage2_pc as int, dh, k_blk, dp, panel);
            let inst = ctx.lines()[pc]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let u = leader + lc;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let tile = g.th[u].o_tile[oi];
            let row = tc_o_row(ctx, u, oi);
            let col = tc_o_col(ctx, u, oi);
            &&& dot.a[k] == tile.p_bf16[16 * k_blk + k]
            &&& dot.b[k] == ctx.v_half((g.th[leader].iter as int) * 32 + 16 * k_blk + k, col)
            &&& product::ideal_product(inst, w_packed, row_loc, col_loc, k) == tc_weight_ideal(
                ctx,
                row,
                (g.th[leader].iter as int) * 32 + 16 * k_blk + k,
                tile.m_new_ideal,
            ).mul(
                Cut::point(
                    Storage::Bf16.decode(
                        ctx.v_half((g.th[leader].iter as int) * 32 + 16 * k_blk + k, col) as int,
                    ),
                ),
            )
        }),
{
    hide(mma_dot);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_weight_ideal);
    hide(a_slot);
    hide(b_slot);
    hide(cd_slot);
    hide(b_coord);
    hide(bf16_half);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::t_lane);
    let (dh, k_blk, dp, panel) = info;
    let (row_loc, col_loc, k) = rck;
    let leader = 32 * gw;
    let pc = mma_s2_mma_pc(ctx.plan.pcs.stage2_pc as int, dh, k_blk, dp, panel);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s2_mma_inst(ctx, dh, k_blk, dp, panel);
    lemma_s2_cell_coords(ctx, gw, info, (row_loc, col_loc), k);
    let inst = ctx.lines()[pc]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    lemma_mma_dot_elem(inst, r_bank(w_pre), f_bank(w_pre), (row_loc, col_loc), k);
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let (la, ia, ha) = a_slot(row_loc, k);
    let (lb, ib, hb) = b_slot(k, col_loc);
    let ua = leader + la;
    let ub = leader + lb;
    let pr_idx = 4 * k_blk + ia;
    let lsc = ctx.plan.lp.lsc@;
    let pr = lsc[pr_idx];
    let vb = lsc[8 + 2 * panel + ib];
    assert(inst->MmaSyncBf16M16N8K16_a_r4[ia] == pr && inst->MmaSyncBf16M16N8K16_b_r2[ib] == vb);
    assert(w_pre[la] == pre.threads[ua] && w_pre[lb] == pre.threads[ub]);
    assert(w_packed[la] == pre.packed_regs[ua] && w_packed[lb] == pre.packed_regs[ub]);
    let pw = ((g.th[ua].p_bf16[2 * pr_idx] as int) + 65536 * (g.th[ua].p_bf16[2 * pr_idx
        + 1] as int)) as u32;
    let vw = spec_current_r(pre.threads[ub], vb)->Ok_0;
    lemma_word(pre.threads[ua].r, pr.id as int, pw);
    lemma_word(pre.threads[ub].r, vb.id as int, vw as u32);
    lemma_packed_pair(pw, g.th[ua].p_bf16[2 * pr_idx], g.th[ua].p_bf16[2 * pr_idx + 1]);
}

/// Isolated Stage-2 `tile.dots[k_blk]` metadata extraction (ZERO `mma_dot` / `warp`).
#[verifier::rlimit(40)]
pub proof fn lemma_s2_cell_tdot_props(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    info: (int, int, int, int),
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4 && (info.3 == 0 || info.3 == 1),
        0 <= rc.0 < 16 && 0 <= rc.1 < 8,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc as int == mma_s2_mma_pc(
                ctx.plan.pcs.stage2_pc as int,
                info.0,
                info.1,
                info.2,
                info.3,
            ),
    ensures
        ({
            let (dh, k_blk, dp, panel) = info;
            let (row_loc, col_loc) = rc;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let u = leader + lc;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let row = tc_o_row(ctx, u, oi);
            let col = tc_o_col(ctx, u, oi);
            let tile = g.th[u].o_tile[oi];
            let tdot = tile.dots[k_blk];
            let o_reg = ctx.plan.regs.o_regs@[oi];
            &&& pre.threads.len() == 128 && pre.packed_regs.len() == 128 && g.th.len() == 128
            &&& tile.lo == (g.th[leader].iter * 32) as int
            &&& spec_current_f(pre.threads[u], o_reg) == Ok(tdot.c as int)
            &&& tdot.a.len() == 16 && tdot.b.len() == 16
            &&& tdot.permits(ctx.l.target_arch, tile.num_words[k_blk + 1])
            &&& (forall|k: int|
                #![trigger tdot.a[k]]
                #![trigger tdot.b[k]]
                0 <= k < 16 ==> tdot.a[k] == tile.p_bf16[16 * k_blk + k] && tdot.b[k] == ctx.v_half(
                    tile.lo + 16 * k_blk + k,
                    col,
                ))
        }),
{
    hide(Bf16Dot::permits);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_weight_ideal);
    hide(a_slot);
    hide(b_slot);
    hide(cd_slot);
    hide(b_coord);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::t_lane);
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_epi_ok);
    let (dh, k_blk, dp, panel) = info;
    let (row_loc, col_loc) = rc;
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    assert(pre.threads[32 * gw].pc as int == mma_s2_mma_pc(
        ctx.plan.pcs.stage2_pc as int,
        dh,
        k_blk,
        dp,
        panel,
    )) by {
        assert(pre.threads[32 * gw + 0].pc as int == mma_s2_mma_pc(
            ctx.plan.pcs.stage2_pc as int,
            dh,
            k_blk,
            dp,
            panel,
        ));
    }
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    lemma_s2_cell_coords(ctx, gw, info, (row_loc, col_loc), 0);
    let pc = pre.threads[leader].pc;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let u = leader + lc;
    let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
    let tile = g.th[u].o_tile[oi];
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    reveal(tc_bf16_tile_valid);
    assert(pre.threads[u].pc == pc);
    assert(g.th[u].o_tile[oi].lo == (g.th[leader].iter * 32) as int);
    lemma_mma_s2_done_step(s2_pc, ctx.geo().d_halves as int, pc as int, oi);
    assert(tile.dots[k_blk].a.len() == 16);
}

/// Isolated per-`k` scalar input extraction for `lemma_s2_cell_ab_k` (ZERO `mma_dot` / `tc_bf16_tile_valid`).
#[verifier::rlimit(40)]
pub proof fn lemma_s2_cell_k_inputs(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    info: (int, int, int, int),
    rck: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4 && (info.3 == 0 || info.3 == 1),
        0 <= rck.0 < 16 && 0 <= rck.1 < 8 && 0 <= rck.2 < 16,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc as int == mma_s2_mma_pc(
                ctx.plan.pcs.stage2_pc as int,
                info.0,
                info.1,
                info.2,
                info.3,
            ),
    ensures
        ({
            let (dh, k_blk, dp, panel) = info;
            let (row_loc, col_loc, k) = rck;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let u = leader + lc;
            let ua = leader + la;
            let ub = leader + lb;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let pr_idx = 4 * k_blk + ia;
            let iter = g.th[leader].iter;
            let tile = g.th[u].o_tile[oi];
            let row = tc_o_row(ctx, u, oi);
            let lsc = ctx.plan.lp.lsc@;
            &&& g.th[ua].p_bf16.len() == 16 && g.th[u].o_tile.len() == ctx.geo().o_reg_count()
            &&& spec_current_r(pre.threads[ua], lsc[pr_idx]) == Ok(
                (g.th[ua].p_bf16[2 * pr_idx] as int) + 65536 * (g.th[ua].p_bf16[2 * pr_idx
                    + 1] as int),
            )
            &&& pre.packed_regs[ua].get((lsc[pr_idx].id, ha)) == Some(
                tc_weight_ideal(ctx, row, (iter as int) * 32 + 16 * k_blk + k, tile.m_new_ideal),
            )
            &&& g.th[ua].p_bf16[2 * pr_idx + ha] == tile.p_bf16[16 * k_blk + k]
            &&& mma_s2_vfrag_cell(ctx, pre, iter, ub, dh, k_blk, dp, ib, panel, hb)
        }),
{
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(TcCtaCtx::row_vecs);
    hide(tc_weight_ideal);
    hide(bf16_half);
    hide(a_slot);
    hide(b_slot);
    hide(cd_slot);
    hide(b_coord);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::t_lane);
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_epi_ok);
    let (dh, k_blk, dp, panel) = info;
    let (row_loc, col_loc, k) = rck;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    let leader = 32 * gw;
    assert(pre.threads[32 * gw].pc as int == mma_s2_mma_pc(
        ctx.plan.pcs.stage2_pc as int,
        dh,
        k_blk,
        dp,
        panel,
    )) by {
        assert(pre.threads[32 * gw + 0].pc as int == mma_s2_mma_pc(
            ctx.plan.pcs.stage2_pc as int,
            dh,
            k_blk,
            dp,
            panel,
        ));
    }
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    lemma_s2_cell_coords(ctx, gw, info, (row_loc, col_loc), k);
    let pc = pre.threads[leader].pc;
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let (la, ia, ha) = a_slot(row_loc, k);
    let (lb, ib, hb) = b_slot(k, col_loc);
    let u = leader + lc;
    let ua = leader + la;
    let ub = leader + lb;
    let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
    let pr_idx = 4 * k_blk + ia;
    let r0: int = if (oi % 4) < 2 {
        0
    } else {
        2
    };
    let lsc = ctx.plan.lp.lsc@;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    reveal(mma_s2_vfrag_ok);
    assert(pre.threads[u].pc == pc && pre.threads[ua].pc == pc && pre.threads[ub].pc == pc);
    assert(g.th[u].o_tile[oi].p_bf16 == g.th[u].o_tile[r0].p_bf16 && g.th[u].o_tile[oi].m_new_ideal
        == g.th[u].o_tile[r0].m_new_ideal);
    assert(pre.threads[4 * (u / 4) + (la % 4)].pc == pc);
    assert(g.th[ua].p_bf16[2 * pr_idx + ha] == g.th[ua].o_tile[r0].p_bf16[16 * k_blk + k]);
    assert(lsc[pr_idx].id < ctx.p.reg_r_count);
    assert(mma_s2_vfrag_ok(ctx, pre, g.th[leader].iter, ub, dh, k_blk, dp));
}

} // verus!
