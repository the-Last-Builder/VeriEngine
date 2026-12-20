//! Stage-2 issue preconditions and constructive safety.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_rs::*;
use super::cta_wgmma_model_rs_pack::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_smnr::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::product as warp_mma;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Scalar/register/fence preconditions for packing Stage-2 `WgmmaMmaAsyncRsBf16`.
proof fn lemma_s2_mma_pack_hyps(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, wg: int, kb: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        ({
            let a = s2_step_args(ctx, wg, kb);
            let leader = 128 * wg;
            let wg_pre = pre.threads.subrange(leader, leader + 128);
            &&& a.d_regs.len() == (a.n_dim / 2) as nat
            &&& cta_state_shapes(pre, ctx.n_threads())
            &&& spec_wgmma_reg_cap_ok(
                &ctx.l,
                ctx.lines(),
                pre.wg_reg_cap,
                wg as nat,
                a.n_dim as int,
            )
            &&& pre.wgmma_seen_fence[wg]
            &&& (forall|i: int|
                0 <= i < a.d_regs.len() ==> !pre.wgmma_unfenced_f[wg].contains(
                    (#[trigger] a.d_regs[i]).id,
                ))
            &&& (forall|j: int|
                0 <= j < 4 ==> !pre.wgmma_unfenced_r[wg].contains((#[trigger] a.a_r4[j]).id))
            &&& (forall|i: int, j: int|
                0 <= i < j < a.d_regs.len() ==> (#[trigger] a.d_regs[i]).id != (
                #[trigger] a.d_regs[j]).id)
            &&& (forall|pi: int|
                0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                    == wg as nat ==> forall|di: int|
                    0 <= di < a.d_regs.len() && pre.pending_wgmmas[pi].d_reg_ids.contains(
                        (#[trigger] a.d_regs[di]).id,
                    ) ==> pre.pending_wgmmas[pi].n_dim == a.n_dim)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] wg_pre[lt]).pc == a.spc
                    && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader])
            &&& (forall|lt: int, i: int|
                #![trigger wg_pre[lt], a.d_regs[i]]
                0 <= lt < 128 && 0 <= i < a.d_regs.len() ==> a.d_regs[i].id < wg_pre[lt].f.len())
            &&& (forall|lt: int, j: int|
                #![trigger wg_pre[lt], a.a_r4[j]]
                0 <= lt < 128 && 0 <= j < 4 ==> spec_current_r(wg_pre[lt], a.a_r4[j]) is Ok
                    && warp_mma::packed_pair(pre.packed_regs[leader + lt], a.a_r4[j].id))
            &&& match ctx.lines()[a.spc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaMmaAsyncRsBf16 {
                        d_regs: dr,
                        a_r4: ar,
                        desc_b: db,
                        n_dim: nd,
                        scale_d: true,
                        trans_b: false,
                    },
                } => dr@ == a.d_regs && ar == a.a_r4 && db == a.desc_b && nd == a.n_dim,
                _ => false,
            }
        }),
{
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_weight_ideal);
    hide(TcCtaCtx::row_vecs);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_hopper_no_setmaxnreg(ctx);
    lemma_s2_instruction(ctx, wg, kb);
    lemma_wg_same_iter(ctx, pre, g, wg, s2_issue_pc(ctx, kb) as nat);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    assert(cta_state_shapes(pre, ctx.n_threads()) && pre.wg_reg_cap == Map::<nat, nat>::empty() && (
    forall|lt: int, i: int|
        #![trigger wg_pre[lt], a.d_regs[i]]
        0 <= lt < 128 && 0 <= i < a.d_regs.len() ==> a.d_regs[i].id < wg_pre[lt].f.len())) by {
        reveal(tc_inv_shapes);
        assert forall|lt: int, i: int|
            #![trigger wg_pre[lt], a.d_regs[i]]
            0 <= lt < 128 && 0 <= i < a.d_regs.len() implies a.d_regs[i].id
            < wg_pre[lt].f.len() by {
            touch(pre.threads[leader + lt]);
            assert(wg_pre[lt] == pre.threads[leader + lt] && spec_state_reg_counts_match(
                wg_pre[lt],
                &ctx.p,
            ));
        }
    }
    assert(pre.wgmma_seen_fence[wg] && pre.wgmma_unfenced_f[wg] == Set::<u32>::empty()
        && pre.wgmma_unfenced_r[wg] == Set::<u32>::empty() && (forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
            == wg as nat ==> pre.pending_wgmmas[pi].n_dim == a.n_dim)) by {
        reveal(tc_wgmma_local_inv);
        let wgc = tc_wgmma_ops_per_iter(ctx.geo());
        let iter = g.th[leader].iter;
        let sub0 = tc_wg_sub_epoch(ctx, a.spc);
        assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
        lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
        lemma_small_mod(sub0, wgc);
        touch(pre.threads[leader + 0]);
        assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        assert forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                == wg as nat implies pre.pending_wgmmas[pi].n_dim == a.n_dim by {
            lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, pi);
            let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
            let k = choose|k: int|
                0 <= k < wgp.len() && (#[trigger] wgp[k]) == pre.pending_wgmmas[pi];
            touch(wgp[k]);
        }
    }
    assert forall|lt: int, j: int|
        #![trigger wg_pre[lt], a.a_r4[j]]
        0 <= lt < 128 && 0 <= j < 4 implies spec_current_r(wg_pre[lt], a.a_r4[j]) is Ok
        && warp_mma::packed_pair(pre.packed_regs[leader + lt], a.a_r4[j].id) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader + lt]);
        assert(wg_pre[lt] == pre.threads[leader + lt] && tc_th_loop_ok(ctx, pre, g, leader + lt));
        touch(ctx.plan.lp.lsc@[4 * kb + j]);
        assert(a.a_r4[j] == ctx.plan.lp.lsc@[4 * kb + j]);
    }
    assert(forall|lt: int|
        0 <= lt < 128 ==> (#[trigger] wg_pre[lt]).pc == a.spc && pre.wg_branch_history[leader + lt]
            == pre.wg_branch_history[leader]) by {
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_pre[lt]).pc == a.spc
            && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
            touch(pre.threads[leader + lt]);
            touch(pre.wg_branch_history[leader + lt]);
            assert(wg_pre[lt] == pre.threads[leader + lt]);
        }
    }
}

/// Constructive safety step for Stage-2 `WgmmaMmaAsyncRsBf16` at `s2_issue_pc(ctx, kb)`.
pub proof fn lemma_hopper_s2_step_mma_safe(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, s2_issue_pc(ctx, kb) as nat),
{
    hide(general_wgmma_tile_readable);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_vt_wgmma_readable(ctx, pre, g, wg, kb);
    lemma_s2_mma_pack_hyps(ctx, pre, g, wg, kb);
    let a = s2_step_args(ctx, wg, kb);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    let n_dim = ctx.geo().feat_dim as int;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < n_dim implies #[trigger] wgmma_rs_cell_ready(
        env,
        a,
        pre,
        row,
        col,
    ) by {
        assert forall|k: int| 0 <= k < 16 implies {
            let hb = #[trigger] general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k);
            let vh = ctx.v_half((g.th[leader].iter as int) * 64 + 16 * kb + k, col);
            smem_halves(pre.smem).dom().contains(hb) && smem_halves(pre.smem)[hb] == vh
                && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                Cut::point(Storage::Bf16.decode(vh as int)),
            )
        } by {
            touch(general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k));
        }
        lemma_hopper_s2_step_cell(ctx, pre, g, wg, kb, (row, col));
    }
    lemma_wg_rs_pack(env, a, pre)
}

} // verus!
