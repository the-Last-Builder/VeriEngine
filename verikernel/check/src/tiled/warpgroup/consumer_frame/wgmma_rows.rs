//! Operand rows and the resulting pending WGMMA entry.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_inv_intro::*;
use super::cons_wgmma_cell::*;
use super::cons_wgmma_sync::*;
use super::epi_global_store::*;
use super::wgmma_issue_pack::*;
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use super::wgmma_step_acc::*;
use super::wgmma_tile_addr::*;
use super::wgmma_tile_geom::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `pw.smem_rows` slot-bounds projection (ZERO `wg::d_coord` / `wg_acc_word_ok` in scope).
pub proof fn lemma_cons_wgmma_issue_smem_rows(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    pw: PendingWgmma,
    qa: WgTileQuery,
    qb: WgTileQuery,
)
    requires
        0 <= qa.cwg < plan.layout.cons_wgs as int && qb.cwg == qa.cwg,
        !qa.is_b && qb.is_b && qa.k_iter == qb.k_iter && qa.ks == qb.ks,
        forall|r: int| #[trigger]
            pw.smem_rows.contains(r) ==> (exists|row: int, kk: int|
                wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(
                    &ctx.l,
                    ctx.place(),
                    qa.word,
                    64,
                    row,
                    kk,
                ) == Some(r)) || (exists|col: int, kk: int|
                wgmma_desc::coordinate(plan.layout.tile_n as int, col, kk)
                    && #[trigger] general_wgmma_row(
                    &ctx.l,
                    ctx.place(),
                    qb.word,
                    plan.layout.tile_n as int,
                    col,
                    kk,
                ) == Some(r)),
        forall|line: int, kk: int|
            wgmma_desc::coordinate(64, line, kk) ==> #[trigger] wg_wgmma_half_ok(
                ctx,
                plan,
                pre,
                qa,
                line,
                kk,
            ),
        forall|line: int, kk: int|
            wgmma_desc::coordinate(plan.layout.tile_n as int, line, kk)
                ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qb, line, kk),
    ensures
        ({
            let lay = plan.layout;
            let si = qa.slot(plan);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb
                    <= r && r + 16 <= sb + (lay.b_bytes as int))
        }),
{
    let lay = plan.layout;
    let si = qa.slot(plan);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies (sa <= r && r + 16 <= sa + (
    lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)) by {
        if exists|row: int, kk: int|
            wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(
                &ctx.l,
                ctx.place(),
                qa.word,
                64,
                row,
                kk,
            ) == Some(r) {
            let (row, kk) = choose|row: int, kk: int|
                wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(
                    &ctx.l,
                    ctx.place(),
                    qa.word,
                    64,
                    row,
                    kk,
                ) == Some(r);
            assert(wg_wgmma_half_ok(ctx, plan, pre, qa, row, kk));
            reveal(wg_wgmma_half_ok);
        } else {
            let (col, kk) = choose|col: int, kk: int|
                wgmma_desc::coordinate(lay.tile_n as int, col, kk) && #[trigger] general_wgmma_row(
                    &ctx.l,
                    ctx.place(),
                    qb.word,
                    lay.tile_n as int,
                    col,
                    kk,
                ) == Some(r);
            assert(wg_wgmma_half_ok(ctx, plan, pre, qb, col, kk));
            reveal(wg_wgmma_half_ok);
        }
    }
}

/// Isolated post-issue `pw` accumulator-word projection (`wg_acc_word_ok` + `pending_wgmmas_words_bounded`).
#[verifier::rlimit(40)]
pub proof fn lemma_cons_wgmma_issue_pw_props(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    qa: WgTileQuery,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        pending_wgmmas_words_bounded(pre.pending_wgmmas),
        0 <= qa.cwg < plan.layout.cons_wgs as int && !qa.is_b && 0 <= qa.ks
            < plan.layout.k_steps as int,
        post.pending_wgmmas.len() > 0 && post.pending_wgmmas == pre.pending_wgmmas.push(
            post.pending_wgmmas.last(),
        ),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let wg = 1 + qa.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa.ks);
            let pw = post.pending_wgmmas.last();
            let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
            &&& pw.result_words.len() == 128 && pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == pw.d_reg_ids)
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < lay.tile_n as int ==> #[trigger] wg_cell_dot_ok(
                    d,
                    pre,
                    pw,
                    row,
                    col,
                ))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < lay.tile_n as int && #[trigger] wg_cell_dot_ok(
                    d,
                    pre,
                    pw,
                    row,
                    col,
                ) ==> {
                    let (lt, ai) = wg::d_slot(row, col);
                    let reg = pcs.cons_acc_regs@[ai];
                    wg_acc_word_ok(
                        ctx,
                        plan,
                        128 * qa.cwg + lt,
                        ai,
                        pw.result_words[lt][reg.id],
                        pw.result_ideals[lt][reg.id],
                        steps + 1,
                    )
                })
        }),
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let pw = post.pending_wgmmas.last();
            let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
            &&& pending_wgmmas_words_bounded(post.pending_wgmmas)
            &&& (forall|lt: int, a: int|
                #![trigger wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1)]
                0 <= lt < 128 && 0 <= a < lay.num_acc() ==> wg_acc_word_ok(
                    ctx,
                    plan,
                    128 * qa.cwg + lt,
                    a,
                    pw.result_words[lt][pcs.cons_acc_regs@[a].id],
                    pw.result_ideals[lt][pcs.cons_acc_regs@[a].id],
                    steps + 1,
                ))
        }),
{
    hide(wg_acc_word_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let wg = 1 + qa.cwg;
    let d = wg_issue_desc(ctx, plan, wg, qa.ks);
    let pw = post.pending_wgmmas.last();
    let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
    assert(spec_wgmma_bf16_width(lay.tile_n as int)) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    assert forall|lt: int, a: int|
        #![trigger wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1)]
        #![trigger pw.result_words[lt][pcs.cons_acc_regs@[a].id]]
        0 <= lt < 128 && 0 <= a < lay.num_acc() implies wg_acc_word_ok(
        ctx,
        plan,
        128 * qa.cwg + lt,
        a,
        pw.result_words[lt][pcs.cons_acc_regs@[a].id],
        pw.result_ideals[lt][pcs.cons_acc_regs@[a].id],
        steps + 1,
    ) && 0 <= pw.result_words[lt][pcs.cons_acc_regs@[a].id] < 4294967296 by {
        let (row, col) = wg::d_coord(lt, a);
        lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (0, lt, a), (0, lt, a));
        lemma_d_slot_bounds(row, col, lay.tile_n);
        let (lt2, a2) = wg::d_slot(row, col);
        lemma_wg_d_coord_injective(
            lay.cons_wgs as int,
            lay.tile_n as int,
            (0, lt, a),
            (0, lt2, a2),
        );
        assert(0 <= row < 64 && 0 <= col < lay.tile_n as int && wg::d_slot(row, col) == (lt, a));
        assert(wg_cell_dot_ok(d, pre, pw, row, col));
        assert(0 <= pw.result_words[lt][pcs.cons_acc_regs@[a].id] < 4294967296) by {
            reveal(wg_cell_dot_ok);
        }
    }
    assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
        assert forall|i: int, lt: int, id: u32|
            #![trigger post.pending_wgmmas[i].result_words[lt][id]]
            #![trigger post.pending_wgmmas[i].result_words[lt].dom().contains(id)]
            0 <= i < post.pending_wgmmas.len() && 0 <= lt
                < post.pending_wgmmas[i].result_words.len()
                && post.pending_wgmmas[i].result_words[lt].dom().contains(id) implies 0
            <= post.pending_wgmmas[i].result_words[lt][id] < 4294967296 by {
            if i < pre.pending_wgmmas.len() {
                assert(post.pending_wgmmas[i] == pre.pending_wgmmas[i]
                    && pre.pending_wgmmas[i].result_words[lt].dom().contains(id));
            } else {
                assert(post.pending_wgmmas[i] == pw && pw.d_reg_ids.contains(id));
                lemma_regf32_seq_set_index(pcs.cons_acc_regs@, id);
                let a = choose|a: int|
                    0 <= a < pcs.cons_acc_regs@.len() && (#[trigger] pcs.cons_acc_regs@[a]).id
                        == id;
                assert(pw.result_words[lt][pcs.cons_acc_regs@[a].id] == pw.result_words[lt][id]);
            }
        }
    }
}

} // verus!
