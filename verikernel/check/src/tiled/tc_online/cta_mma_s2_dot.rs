//! Blackwell (`TcBackend::MmaSync`) Stage-2 tile-step update, exact algebraic
//! `Samples::fold` numerator step, and per-cell `mma_dot` matching lemmas.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_s2_dot_ab::*;
pub use super::cta_mma_s2_dot_aux::*;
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

/// Match one `(row_loc, col_loc)` Stage-2 `mma_dot` against `tile.dots[k_blk]`
/// and `ideal_product` against `tc_weight_ideal * Cut::point(v_half)`.
#[verifier::rlimit(60)]
pub proof fn lemma_s2_cell_dot_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    info: (int, int, int, int),  // (dh, k_blk, dp, panel)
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
            let pc = pre.threads[leader].pc;
            let inst = ctx.lines()[pc as int]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            let r = r_bank(w_pre);
            let f = f_bank(w_pre);
            let dot = mma_dot(inst, r, f, row_loc, col_loc);
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let u = leader + lc;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let tile = g.th[u].o_tile[oi];
            let row = tc_o_row(ctx, u, oi);
            let col = tc_o_col(ctx, u, oi);
            let arch = ctx.members()[leader].target_arch;
            let choice = (ctx.svc.mma_choices)(ctx.c, gw, pre.mma_ordinal[gw], row_loc, col_loc);
            &&& 0 <= row < ctx.kv_limit() <= ctx.geo().seq_len as int && 0 <= col
                < ctx.geo().feat_dim as int
            &&& dot == tile.dots[k_blk]
            &&& resolve_bf16_dot(dot, arch, choice) is Some
            &&& (forall|k: int|
                0 <= k < 16 ==> #[trigger] product::ideal_product(
                    inst,
                    w_packed,
                    row_loc,
                    col_loc,
                    k,
                ) == tc_weight_ideal(ctx, row, tile.lo + 16 * k_blk + k, tile.m_new_ideal).mul(
                    Cut::point(
                        Storage::Bf16.decode(ctx.v_half(tile.lo + 16 * k_blk + k, col) as int),
                    ),
                ))
        }),
{
    hide(Bf16Dot::permits);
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
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::t_lane);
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
    let pc = pre.threads[leader].pc;
    lemma_mma_s2_mma_inst(ctx, dh, k_blk, dp, panel);
    let inst = ctx.lines()[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let dot = mma_dot(inst, r, f, row_loc, col_loc);
    lemma_mma_dot_elem(inst, r, f, (row_loc, col_loc), 0);
    lemma_s2_cell_coords(ctx, gw, info, (row_loc, col_loc), 0);
    lemma_s2_cell_tdot_props(ctx, pre, g, gw, info, rc);
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let u = leader + lc;
    let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
    let row = tc_o_row(ctx, u, oi);
    let col = tc_o_col(ctx, u, oi);
    let tile = g.th[u].o_tile[oi];
    let arch = ctx.members()[leader].target_arch;
    lemma_mma_member_arch(ctx, leader);
    let tdot = tile.dots[k_blk];
    let o_reg = ctx.plan.regs.o_regs@[oi];
    assert(w_pre[lc] == pre.threads[u] && inst->MmaSyncBf16M16N8K16_c_f4[ic] == o_reg);
    lemma_word(pre.threads[u].f, o_reg.id as int, tdot.c);
    assert(dot.c == tdot.c);
    assert forall|k: int|
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        #![trigger product::ideal_product(inst, w_packed, row_loc, col_loc, k)]
        0 <= k < 16 implies {
        &&& dot.a[k] == tdot.a[k] && dot.b[k] == tdot.b[k]
        &&& product::ideal_product(inst, w_packed, row_loc, col_loc, k) == tc_weight_ideal(
            ctx,
            row,
            tile.lo + 16 * k_blk + k,
            tile.m_new_ideal,
        ).mul(Cut::point(Storage::Bf16.decode(ctx.v_half(tile.lo + 16 * k_blk + k, col) as int)))
    } by {
        lemma_s2_cell_k_inputs(ctx, pre, g, gw, info, (row_loc, col_loc, k));
        lemma_s2_cell_ab_k(ctx, pre, g, gw, info, (row_loc, col_loc, k));
        assert(tdot.a[k] == tile.p_bf16[16 * k_blk + k]);
    }
    assert(dot.a =~= tdot.a);
    assert(dot.b =~= tdot.b);
    assert(dot == tdot);
    let choice = (ctx.svc.mma_choices)(ctx.c, gw, pre.mma_ordinal[gw], row_loc, col_loc);
    assert(resolve_bf16_dot(dot, arch, choice) is Some);
}

} // verus!
