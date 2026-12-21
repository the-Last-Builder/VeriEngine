//! WGMMA cell projection and packing prerequisites.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::epi_global_store::*;
use super::wgmma_dot::*;
use super::wgmma_issue_pack::*;
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
pub use super::wgmma_rows::*;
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

/// Build `WgWgmmaDesc` for `WgmmaMmaAsyncSsBf16` at Consumer WG `wg = 1 + cwg`, step `ks`.
pub open spec fn wg_issue_desc(ctx: WgCtx, plan: WgPlan, wg: int, ks: int) -> WgWgmmaDesc {
    let spc = plan.pcs.cons_wgmma_pcs@[ks];
    let (desc_a, desc_b) = match ctx.lines()[spc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (
            desc_a,
            desc_b,
        ),
        _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
    };
    WgWgmmaDesc {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        g: wg,
        spc: spc as nat,
        d_regs: plan.pcs.cons_acc_regs@,
        desc_a,
        desc_b,
        n_dim: plan.layout.tile_n,
    }
}

/// All-cell `(row, col)` readiness (`wg_cell_ready`) and post-step `wg_acc_word_ok` bridge.
pub proof fn lemma_cons_wgmma_cell_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    qa: WgTileQuery,
    qb: WgTileQuery,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= qa.cwg < plan.layout.cons_wgs as int && qb.cwg == qa.cwg,
        !qa.is_b && qb.is_b && qa.k_iter == g.cons_iter[128 * qa.cwg] && qb.k_iter == qa.k_iter,
        qa.k_iter < plan.layout.trips(),
        qa.ks == g.wgmma_k[qa.cwg] as int && qb.ks == qa.ks && qa.ks < plan.layout.k_steps as int,
        ({
            let wg = 1 + qa.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa.ks);
            let leader = 128 * wg;
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == d.spc)
            &&& spec_current_rd(pre.threads[leader], d.desc_a) == Ok(qa.word)
            &&& spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qb.word)
            &&& (forall|line: int, kk: int|
                wgmma_desc::coordinate(64, line, kk) ==> #[trigger] wg_wgmma_half_ok(
                    ctx,
                    plan,
                    pre,
                    qa,
                    line,
                    kk,
                ))
            &&& (forall|line: int, kk: int|
                wgmma_desc::coordinate(plan.layout.tile_n as int, line, kk)
                    ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qb, line, kk))
        }),
    ensures
        ({
            let wg = 1 + qa.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa.ks);
            let steps = qa.k_iter * (plan.layout.k_steps as nat) + (qa.ks as nat);
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < plan.layout.tile_n as int ==> #[trigger] wg_cell_ready(
                    d,
                    pre,
                    row,
                    col,
                ))
            &&& (forall|pw: PendingWgmma, row: int, col: int|
                0 <= row < 64 && 0 <= col < plan.layout.tile_n as int && #[trigger] wg_cell_dot_ok(
                    d,
                    pre,
                    pw,
                    row,
                    col,
                ) ==> {
                    let (lt, ai) = wg::d_slot(row, col);
                    let reg = plan.pcs.cons_acc_regs@[ai];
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
{
    lemma_cons_wg_pc_order(ctx, plan);
    let wg = 1 + qa.cwg;
    let d = wg_issue_desc(ctx, plan, wg, qa.ks);
    let steps = qa.k_iter * (plan.layout.k_steps as nat) + (qa.ks as nat);
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < plan.layout.tile_n as int implies #[trigger] wg_cell_ready(
        d,
        pre,
        row,
        col,
    ) && (forall|pw: PendingWgmma| #[trigger]
        wg_cell_dot_ok(d, pre, pw, row, col) ==> {
            let (lt, ai) = wg::d_slot(row, col);
            let reg = plan.pcs.cons_acc_regs@[ai];
            wg_acc_word_ok(
                ctx,
                plan,
                128 * qa.cwg + lt,
                ai,
                pw.result_words[lt][reg.id],
                pw.result_ideals[lt][reg.id],
                steps + 1,
            )
        }) by {
        assert forall|kk: int| 0 <= kk < 16 implies #[trigger] wg_wgmma_half_ok(
            ctx,
            plan,
            pre,
            qa,
            row,
            kk,
        ) && wg_wgmma_half_ok(ctx, plan, pre, qb, col, kk) by {
            assert(wgmma_desc::coordinate(64, row, kk) && wgmma_desc::coordinate(
                plan.layout.tile_n as int,
                col,
                kk,
            ));
        }
        lemma_cons_wgmma_one_cell_ok(ctx, plan, pre, g, (qa, qb), (row, col));
    }
    assert forall|pw: PendingWgmma, row: int, col: int|
        0 <= row < 64 && 0 <= col < plan.layout.tile_n as int && #[trigger] wg_cell_dot_ok(
            d,
            pre,
            pw,
            row,
            col,
        ) implies {
        let (lt, ai) = wg::d_slot(row, col);
        let reg = plan.pcs.cons_acc_regs@[ai];
        wg_acc_word_ok(
            ctx,
            plan,
            128 * qa.cwg + lt,
            ai,
            pw.result_words[lt][reg.id],
            pw.result_ideals[lt][reg.id],
            steps + 1,
        )
    } by {
        assert(wg_cell_ready(d, pre, row, col));
    }
}

/// Isolated `lemma_wg_issue_pack` precondition projection (each opaque revealed separately!).
pub proof fn lemma_cons_wgmma_issue_pack_pre(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int],
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let ks = g.wgmma_k[wg - 1] as int;
            let spc = pcs.cons_wgmma_pcs@[ks];
            let leader = 128 * wg;
            let d = wg_issue_desc(ctx, plan, wg, ks);
            &&& cta_state_shapes(pre, ctx.n_threads()) && wg_issue_inst_matches(d)
            &&& ctx.l.target_arch.spec_supports_wgmma() && spec_wgmma_bf16_width(lay.tile_n as int)
            &&& pcs.cons_acc_regs@.len() == (lay.tile_n as int) / 2
            &&& spec_wgmma_reg_cap_ok(
                &ctx.l,
                ctx.lines(),
                pre.wg_reg_cap,
                wg as nat,
                lay.tile_n as int,
            )
            &&& pre.wgmma_seen_fence[wg] && pre.wgmma_unfenced_f[wg] == Set::<u32>::empty()
            &&& (forall|i: int, j: int|
                0 <= i < j < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id != (
                #[trigger] pcs.cons_acc_regs@[j]).id)
            &&& (forall|t: int|
                leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
                    && pre.wg_branch_history[t] == pre.wg_branch_history[leader])
            &&& (forall|t: int, i: int|
                leader <= t < leader + 128 && 0 <= i < pcs.cons_acc_regs@.len() ==> (
                #[trigger] pcs.cons_acc_regs@[i]).id < (#[trigger] pre.threads[t]).f.len())
            &&& (forall|pi: int|
                0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                    == wg as nat ==> pre.pending_wgmmas[pi].n_dim == lay.tile_n)
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg = wg - 1;
    let ks = g.wgmma_k[cwg] as int;
    let spc = pcs.cons_wgmma_pcs@[ks];
    let leader = 128 * wg;
    let d = wg_issue_desc(ctx, plan, wg, ks);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(wg_issue_inst_matches(d) && spec_wgmma_bf16_width(lay.tile_n as int) && (forall|
        i: int,
        j: int,
    |
        0 <= i < j < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id != (
        #[trigger] pcs.cons_acc_regs@[j]).id) && (forall|i: int|
        0 <= i < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id
            < ctx.p.reg_f_count)) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[ks];
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && (forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).f.len()
            == ctx.p.reg_f_count as nat)) by {
        reveal(wg_prologue_inv);
    }
    assert(pre.threads[leader].pc == spc) by {
        assert(pre.threads[leader + 0].pc == spc);
    }
    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
    assert(g.wg_reg_done[wg] && (forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_cons_inv);
        assert(128 + 128 * cwg == leader);
        let _ = pre.threads[128 + 128 * cwg];
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc
            == spc && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            let lt = t - leader;
            assert(pre.threads[leader + lt] == pre.threads[t] && 128 + (128 * cwg + lt) == t);
            assert(g.cons_iter[128 * cwg + lt] == g.cons_iter[128 * cwg]);
            reveal(expected_branch_hist);
        }
    }
    assert(spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), pre.wg_reg_cap, wg as nat, lay.tile_n as int))
        by {
        reveal(wg_reg_inv);
        let _ = pre.wg_reg_cap[wg as nat];
    }
    assert forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
            == wg as nat implies pre.pending_wgmmas[pi].n_dim == lay.tile_n by {
        assert((|p: PendingWgmma| p.warpgroup == wg as nat) =~= wg_is_wg(wg as nat));
        lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg as nat), pi);
    }
}

} // verus!
