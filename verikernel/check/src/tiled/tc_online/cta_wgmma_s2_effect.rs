//! Last committed group and thread shapes after retirement.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_s2_wait::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_s2_retire_effect(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, wg: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == ctx.plan.lp.wgmma_wait_s2_pc as nat,
    ensures
        tc_hopper_s2_pending_ok(ctx, pre, g, wg, 4nat, true),
        g.vt.ready,
        wg_pending(pre.pending_wgmmas, wg as nat).len() == 4,
        forall|lt: int|
            0 <= lt < 128 ==> {
                let pw = wg_pending(pre.pending_wgmmas, wg as nat).last();
                let ds = regf32_seq_set(ctx.plan.regs.o_regs@);
                (#[trigger] wg_pending(pre.pending_wgmmas, wg as nat).last().result_words[lt]).dom()
                    == ds && pw.result_ideals[lt].dom() == ds
            },
        ({
            let pending = pre.pending_wgmmas;
            let cutoff = pre.next_wgmma_group[wg];
            let threads = pre.threads;
            let ideals = pre.ideal_regs;
            let d_ids = regf32_seq_set(ctx.plan.regs.o_regs@);
            let rt = wgmma_retire_threads(pending, wg, cutoff, threads);
            let ri = wgmma_retire_ideals(pending, wg, cutoff, ideals);
            let rr = retired_wgmma_rows(pending, wg, cutoff);
            let wgp = wg_pending(pending, wg as nat);
            &&& rt.len() == threads.len() && ri.len() == ideals.len()
            &&& (forall|u: int|
                0 <= u < threads.len() && !(128 * wg <= u < 128 * wg + 128) ==> rt[u] == threads[u]
                    && ri[u] == ideals[u])
            &&& (forall|lt: int|
                #![trigger rt[128 * wg + lt]]
                #![trigger ri[128 * wg + lt]]
                0 <= lt < 128 ==> {
                    let t = 128 * wg + lt;
                    if wgp.len() == 0 {
                        rt[t] == threads[t] && ri[t] == ideals[t]
                    } else {
                        rt[t] == apply_one_wgmma_thread(
                            threads[t],
                            wgp.last().result_words[lt],
                            d_ids,
                        ) && ri[t] == apply_one_wgmma_ideals(
                            ideals[t],
                            wgp.last().result_ideals[lt],
                            d_ids,
                        )
                    }
                })
            &&& (forall|r: int| #[trigger]
                rr.contains(r) ==> exists|k: int|
                    0 <= k < wgp.len() && (#[trigger] wgp[k]).smem_rows.contains(r))
        }),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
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
    let cutoff = pre.next_wgmma_group[wg];
    let iter = g.th[leader].iter;
    assert(tc_hopper_s2_pending_ok(ctx, pre, g, wg, 4nat, true) && g.vt.ready) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader + 0]);
        touch(pre.threads[0]);
        let sub0 = tc_wg_sub_epoch(ctx, pc);
        assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
        lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
        lemma_small_mod(sub0, wgc);
        assert(tc_hopper_wg_ok(ctx, pre, g, wg) && tc_hopper_vt_ok(ctx, pre, g));
    }
    assert forall|i: int|
        0 <= i < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[i]).warpgroup
            == wg as nat implies {
        let pw = pre.pending_wgmmas[i];
        wgmma_is_retired(pw, wg, cutoff) && pw.d_reg_ids == d_set && pw.result_words.len() == 128
            && pw.result_ideals.len() == 128 && (forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                && pw.result_ideals[lt].dom() == d_set)
    } by {
        lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, i);
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        let k = choose|k: int| 0 <= k < wgp.len() && (#[trigger] wgp[k]) == pre.pending_wgmmas[i];
        touch(wgp[k]);
        reveal(tc_inv_pending);
        let pw = pre.pending_wgmmas[i];
        assert(tc_pending_wgmma_ok(ctx, g, pw));
        assert forall|lt: int|
            #![trigger pw.result_words[lt]]
            #![trigger pw.result_ideals[lt]]
            0 <= lt < 128 implies pw.result_words[lt].dom() == d_set && pw.result_ideals[lt].dom()
            == d_set by {
            touch(pw.result_words[lt]);
        }
    }
    lemma_wg_retire_effect(pre.pending_wgmmas, wg, cutoff, pre.threads, pre.ideal_regs, d_set);

    let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
    let i = lemma_filter_elem_orig(pre.pending_wgmmas, wg as nat, 3);
    assert(wgp.last() == wgp[3]);
    reveal(tc_inv_pending);
    assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[i]));
    assert(wgp[3].d_reg_ids == d_set);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wgp.last().result_words[lt]).dom()
        == d_set && wgp.last().result_ideals[lt].dom() == d_set by {
        touch(pre.pending_wgmmas[i].result_words[lt]);
    }
}

pub(super) proof fn lemma_s2_wait_shapes(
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
    ensures
        tc_inv_shapes(ctx, next, s2_wait_ghost(ctx, g, wg)),
{
    hide(tc_o_row);
    hide(tc_o_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    hide(s2_next_acc);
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
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g2.th[t];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th)
                && spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == geo.stages as nat && gt.empty_laps.len() == geo.stages as nat
            &&& gt.s1_dots.len() == geo.s_reg_count() && gt.s_scaled.len() == geo.s_reg_count()
            &&& gt.p_f32.len() == geo.s_reg_count() && gt.p_bf16.len() == geo.s_reg_count()
            &&& gt.o_acc.len() == geo.o_reg_count() && gt.o_tile.len() == geo.o_reg_count()
            &&& gt.o_norm_f32.len() == geo.o_reg_count() && gt.o_out_bf16.len() == geo.o_reg_count()
            &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Block,
            )
            &&& post.warp_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warp,
            )
            &&& post.wg_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warpgroup,
            )
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int|
                0 <= ti < (geo.n_wgs * geo.d_halves) as int
                    ==> !#[trigger] g2.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by {
            touch(pre.threads[t]);
            if leader <= t < leader + 128 {
                let lt = t - leader;
                touch(pre.threads[leader + lt]);
                touch(
                    wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads)[leader + lt],
                );
                assert forall|id: int|
                    0 <= id
                        < post.threads[t].f.len() implies match #[trigger] post.threads[t].f[id] {
                    Some(val) => 0 <= val < 4294967296,
                    None => true,
                } by {
                    if d_set.contains(id as u32) {
                        let oi = lemma_regf32_seq_set_in(ctx.plan.regs.o_regs@, id as u32);
                        touch(wgp[3].result_words[lt][id as u32]);
                    }
                }
            }
        }
    }
}

} // verus!
