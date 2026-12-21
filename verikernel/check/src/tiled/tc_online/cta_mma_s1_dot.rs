//! Blackwell (`TcBackend::MmaSync`) Stage-1 dot-chain extension, flat-dot
//! `Cut` identity, and per-cell `mma_dot` matching lemmas.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
pub use super::cta_mma_s1_dot_aux::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Pure integer div/mod coordinate helper for Stage-1 cell `(row_loc, col_loc, k)` (ZERO `CtaState`/`mma_dot`).
#[verifier::rlimit(50)]
proof fn lemma_s1_cell_coords(ctx: TcCtaCtx, gw: int, panel: int, rc: (int, int), k: int)
    requires
        0 <= gw < 4 && 0 <= panel < 4 && 0 <= rc.0 < 16 && 0 <= rc.1 < 8 && 0 <= k < 16,
    ensures
        ({
            let (row_loc, col_loc) = rc;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let si = 4 * panel + ic;
            &&& 0 <= lc < 32 && 0 <= ic < 4
            &&& 0 <= la < 32 && 0 <= ia < 4 && 0 <= ha < 2
            &&& 0 <= lb < 32 && 0 <= ib < 2 && 0 <= hb < 2
            &&& a_coord(la, ia, ha) == (row_loc, k)
            &&& b_coord(lb, ib, hb) == (k, col_loc)
            &&& ctx.t_gwarp(leader + la) == gw && ctx.t_lane(leader + la) == la && ctx.t_lane(
                leader + lb,
            ) == lb
            &&& tc_o_row(ctx, leader + lc, si) == ctx.q_cta_row0() + 16 * gw + row_loc
            &&& tc_s_col(ctx, leader + lc, si) == 8 * panel + col_loc
        }),
{
    hide(TcCtaCtx::q_cta_row0);
    lemma_fragment_coverage(rc.0, rc.1, k);
    let (row_loc, col_loc) = rc;
    let leader = 32 * gw;
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let (la, ia, ha) = a_slot(row_loc, k);
    let (lb, ib, hb) = b_slot(k, col_loc);
    assert((leader + la) / 32 == gw && (leader + la) % 32 == la && (leader + lb) % 32 == lb && (
    leader + lc) / 32 == gw && (leader + lc) % 32 == lc && (4 * panel + ic) / 4 == panel && (4
        * panel + ic) % 4 == ic);
}

/// Isolated per-`k` A/B fragment match for Stage-1 `mma_dot` and `ideal_product` (ZERO `tc_inv_*`).
proof fn lemma_s1_cell_ab_k(
    ctx: TcCtaCtx,
    pre: CtaState,
    iter: nat,
    gw: int,
    info: (int, int, int),
    rck: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        pre.threads.len() == 128 && pre.packed_regs.len() == 128,
        0 <= gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && 0 <= info.1 < 4
            && 0 <= info.2 < 4,
        0 <= rck.0 < 16 && 0 <= rck.1 < 8 && 0 <= rck.2 < 16,
        ({
            let (dh, ks, panel) = info;
            let (row_loc, col_loc, k) = rck;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let si = 4 * panel + ic;
            let row = tc_o_row(ctx, leader + lc, si);
            let j = (iter as int) * 32 + tc_s_col(ctx, leader + lc, si);
            &&& 0 <= row < ctx.geo().seq_len as int && 0 <= j < ctx.geo().seq_len as int
            &&& mma_s1_afrag_cell(ctx, pre, leader + la, dh, ks, ia, ha)
            &&& mma_s1_bfrag_cell(ctx, pre, iter, leader + lb, dh, ks, panel / 2, ib, panel % 2, hb)
        }),
    ensures
        ({
            let (dh, ks, panel) = info;
            let (row_loc, col_loc, k) = rck;
            let leader = 32 * gw;
            let pc = mma_s1_mma_pc(ctx.plan.pcs.stage1_pc as int, dh, ks, panel);
            let inst = ctx.lines()[pc]->Inst_inst;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_packed = pre.packed_regs.subrange(leader, leader + 32);
            let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let si = 4 * panel + ic;
            let nd = (4 * dh + ks) as nat;
            let row = tc_o_row(ctx, leader + lc, si);
            let j = (iter as int) * 32 + tc_s_col(ctx, leader + lc, si);
            &&& dot.a[k] == ctx.q_half(row, (16 * nd) as int + k)
            &&& dot.b[k] == ctx.k_half(j, (16 * nd) as int + k)
            &&& Storage::Bf16.finite(dot.a[k] as int) && abs(Storage::Bf16.decode(dot.a[k] as int))
                <= 1real
            &&& Storage::Bf16.finite(dot.b[k] as int) && abs(Storage::Bf16.decode(dot.b[k] as int))
                <= 1real
            &&& product::ideal_product(inst, w_packed, row_loc, col_loc, k) == Cut::point(
                Storage::Bf16.decode(dot.a[k] as int),
            ).mul(Cut::point(Storage::Bf16.decode(dot.b[k] as int)))
        }),
{
    hide(mma_dot);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(a_slot);
    hide(b_slot);
    hide(cd_slot);
    hide(a_coord);
    hide(b_coord);
    hide(cd_coord);
    hide(bf16_half);
    hide(tc_o_row);
    hide(tc_s_col);
    hide(TcCtaCtx::t_gwarp);
    hide(TcCtaCtx::t_lane);
    let (dh, ks, panel) = info;
    let (row_loc, col_loc, k) = rck;
    let leader = 32 * gw;
    let pc = mma_s1_mma_pc(ctx.plan.pcs.stage1_pc as int, dh, ks, panel);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s1_mma_inst(ctx, dh, ks, panel);
    lemma_s1_cell_coords(ctx, gw, panel, (row_loc, col_loc), k);
    let inst = ctx.lines()[pc]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    lemma_mma_dot_elem(inst, r_bank(w_pre), f_bank(w_pre), (row_loc, col_loc), k);
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let (la, ia, ha) = a_slot(row_loc, k);
    let (lb, ib, hb) = b_slot(k, col_loc);
    let si = 4 * panel + ic;
    let nd = (4 * dh + ks) as nat;
    let row = tc_o_row(ctx, leader + lc, si);
    let j = (iter as int) * 32 + tc_s_col(ctx, leader + lc, si);
    let lsc = ctx.plan.lp.lsc@;
    let a_reg = lsc[ia];
    let b_reg = lsc[4 + 2 * ib + (panel % 2)];
    assert(inst->MmaSyncBf16M16N8K16_a_r4[ia] == a_reg && inst->MmaSyncBf16M16N8K16_b_r2[ib]
        == b_reg);
    assert(w_pre[la] == pre.threads[leader + la] && w_pre[lb] == pre.threads[leader + lb]);
    assert(w_packed[la] == pre.packed_regs[leader + la] && w_packed[lb] == pre.packed_regs[leader
        + lb]);
    let aw = spec_current_r(pre.threads[leader + la], a_reg)->Ok_0;
    let bw = spec_current_r(pre.threads[leader + lb], b_reg)->Ok_0;
    lemma_word(pre.threads[leader + la].r, a_reg.id as int, aw as u32);
    lemma_word(pre.threads[leader + lb].r, b_reg.id as int, bw as u32);
    assert(8 * panel == 16 * (panel / 2) + 8 * (panel % 2));
    assert(64 * dh + 16 * ks + k == (16 * nd) as int + k);
    lemma_qkv_half_valid(ctx, row, j, (16 * nd) as int + k);
}

/// Match one `(row_loc, col_loc)` Stage-1 `mma_dot` and `ideal_product` against `ctx.q_half`/`ctx.k_half`.
#[verifier::rlimit(60)]
pub proof fn lemma_s1_cell_dot_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    info: (int, int, int),
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && 0 <= info.1 < 4
            && 0 <= info.2 < 4,
        0 <= rc.0 < 16 && 0 <= rc.1 < 8,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc as int == mma_s1_mma_pc(
                ctx.plan.pcs.stage1_pc as int,
                info.0,
                info.1,
                info.2,
            ),
    ensures
        ({
            let (dh, ks, panel) = info;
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
            let si = 4 * panel + ic;
            let nd = (4 * dh + ks) as nat;
            let row = tc_o_row(ctx, u, si);
            let j = (g.th[leader].iter as int) * 32 + tc_s_col(ctx, u, si);
            let arch = ctx.members()[leader].target_arch;
            let choice = (ctx.svc.mma_choices)(ctx.c, gw, pre.mma_ordinal[gw], row_loc, col_loc);
            &&& 0 <= row < ctx.geo().seq_len as int && 0 <= j < ctx.geo().seq_len as int
            &&& dot.a.len() == 16 && dot.b.len() == 16
            &&& dot.c == g.th[u].s1_dots[si].words[nd as int]
            &&& (forall|k: int|
                #![trigger dot.a[k]]
                #![trigger dot.b[k]]
                #![trigger product::ideal_product(inst, w_packed, row_loc, col_loc, k)]
                0 <= k < 16 ==> {
                    &&& dot.a[k] == ctx.q_half(row, (16 * nd) as int + k)
                    &&& dot.b[k] == ctx.k_half(j, (16 * nd) as int + k)
                    &&& Storage::Bf16.finite(dot.a[k] as int) && abs(
                        Storage::Bf16.decode(dot.a[k] as int),
                    ) <= 1real
                    &&& Storage::Bf16.finite(dot.b[k] as int) && abs(
                        Storage::Bf16.decode(dot.b[k] as int),
                    ) <= 1real
                    &&& product::ideal_product(inst, w_packed, row_loc, col_loc, k) == Cut::point(
                        Storage::Bf16.decode(dot.a[k] as int),
                    ).mul(Cut::point(Storage::Bf16.decode(dot.b[k] as int)))
                })
            &&& resolve_bf16_dot(dot, arch, choice) is Some
        }),
{
    hide(Bf16Dot::permits);
    hide(resolve_bf16_dot);
    hide(product::ideal_product);
    hide(mma_s1_afrag_cell);
    hide(mma_s1_bfrag_cell);
    hide(mma_dot);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(bf16_half);
    hide(a_slot);
    hide(b_slot);
    hide(cd_slot);
    hide(a_coord);
    hide(b_coord);
    hide(tc_o_row);
    hide(tc_s_col);
    hide(TcCtaCtx::t_gwarp);
    hide(TcCtaCtx::t_lane);
    hide(tc_th_prologue_ok);
    hide(tc_th_persist_ok);
    hide(tc_th_epi_ok);
    let (dh, ks, panel) = info;
    let (row_loc, col_loc) = rc;
    lemma_cta_ctx_coords(ctx);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    assert(pre.threads[32 * gw].pc as int == mma_s1_mma_pc(
        ctx.plan.pcs.stage1_pc as int,
        dh,
        ks,
        panel,
    )) by {
        assert(pre.threads[32 * gw + 0].pc as int == mma_s1_mma_pc(
            ctx.plan.pcs.stage1_pc as int,
            dh,
            ks,
            panel,
        ));
    }
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    let pc = pre.threads[leader].pc;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    lemma_mma_s1_mma_inst(ctx, dh, ks, panel);
    let inst = ctx.lines()[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_packed = pre.packed_regs.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let dot = mma_dot(inst, r, f, row_loc, col_loc);
    lemma_mma_dot_elem(inst, r, f, (row_loc, col_loc), 0);
    lemma_s1_cell_coords(ctx, gw, panel, (row_loc, col_loc), 0);
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let u = leader + lc;
    let si = 4 * panel + ic;
    let nd = (4 * dh + ks) as nat;
    let iter = g.th[leader].iter;
    assert(pre.threads.len() == 128 && pre.packed_regs.len() == 128 && iter < ctx.num_iters()) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_threads);
        assert(tc_th_loop_ok(ctx, pre, g, leader));
    }
    assert(w_pre[lc] == pre.threads[u]);
    assert(inst->MmaSyncBf16M16N8K16_c_f4[ic] == ctx.plan.lp.s_regs@[si]);
    lemma_s1_row_col_bounds(ctx, u, iter, si);
    let row = tc_o_row(ctx, u, si);
    let j = (iter as int) * 32 + tc_s_col(ctx, u, si);
    let arch = ctx.members()[leader].target_arch;
    lemma_mma_member_arch(ctx, leader);
    let ch = g.th[u].s1_dots[si];
    let sr = ctx.plan.lp.s_regs@[si];
    assert(s1_chain_valid(arch, ctx.geo().feat_dim, ch, nd) && spec_current_f(pre.threads[u], sr)
        == Ok(ch.words[nd as int] as int)) by {
        reveal(tc_inv_shapes);
        reveal(tc_mma_local_inv);
        reveal(mma_th_s1_inv);
        assert(pre.threads[u].pc == pc);
        assert(mma_th_s1_inv(ctx, pre, g, u));
        lemma_mma_s1_done_step(s1_pc, ctx.geo().d_halves as int, pc as int, si);
        assert(ctx.plan.lp.s_regs@[si].id == sr.id);
    }
    lemma_word(pre.threads[u].f, sr.id as int, ch.words[nd as int]);
    assert(dot.c == ch.words[nd as int]);
    let exact_d = lemma_s1_dot_chain(arch, ctx.geo().feat_dim, ch, nd);
    assert(Storage::F32.finite(dot.c as int));
    assert(abs(Storage::F32.decode(dot.c as int)) <= 30000real) by (nonlinear_arith)
        requires
            nd <= 8,
            abs(exact_d) <= (16 * nd) as real,
            abs(Storage::F32.decode(dot.c as int) - exact_d) <= (nd as real) / 8192real,
    ;
    assert forall|k: int|
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        #![trigger product::ideal_product(inst, w_packed, row_loc, col_loc, k)]
        0 <= k < 16 implies {
        &&& dot.a[k] == ctx.q_half(row, (16 * nd) as int + k)
        &&& dot.b[k] == ctx.k_half(j, (16 * nd) as int + k)
        &&& Storage::Bf16.finite(dot.a[k] as int) && abs(Storage::Bf16.decode(dot.a[k] as int))
            <= 1real
        &&& Storage::Bf16.finite(dot.b[k] as int) && abs(Storage::Bf16.decode(dot.b[k] as int))
            <= 1real
        &&& product::ideal_product(inst, w_packed, row_loc, col_loc, k) == Cut::point(
            Storage::Bf16.decode(dot.a[k] as int),
        ).mul(Cut::point(Storage::Bf16.decode(dot.b[k] as int)))
    } by {
        lemma_s1_cell_coords(ctx, gw, panel, (row_loc, col_loc), k);
        let (la, ia, ha) = a_slot(row_loc, k);
        let (lb, ib, hb) = b_slot(k, col_loc);
        assert(mma_s1_afrag_cell(ctx, pre, leader + la, dh, ks, ia, ha) && mma_s1_bfrag_cell(
            ctx,
            pre,
            iter,
            leader + lb,
            dh,
            ks,
            panel / 2,
            ib,
            panel % 2,
            hb,
        )) by {
            reveal(tc_mma_local_inv);
            reveal(mma_th_s1_inv);
            reveal(mma_s1_afrag_ok);
            reveal(mma_s1_bfrag_ok);
            assert(pre.threads[leader + la].pc == pc && pre.threads[leader + lb].pc == pc);
            assert(g.th[leader + lb].iter == iter);
            assert(mma_s1_afrag_ok(ctx, pre, leader + la, dh, ks));
            assert(mma_s1_bfrag_ok(ctx, pre, iter, leader + lb, dh, ks, panel / 2));
        }
        lemma_s1_cell_ab_k(ctx, pre, iter, gw, info, (row_loc, col_loc, k));
    }
    let choice = (ctx.svc.mma_choices)(ctx.c, gw, pre.mma_ordinal[gw], row_loc, col_loc);
    let _ = lemma_bf16_dot_feasible(dot, arch, choice);
}

} // verus!
