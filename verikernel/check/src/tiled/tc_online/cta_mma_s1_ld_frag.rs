//! Blackwell Stage-1 LdQ/LdK A/B fragment and per-lane local invariant update.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
pub use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_warp::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated Q A-fragment update for one lane after Stage-1 `LdQ` (ZERO `mma_th_s1_inv`).
#[verifier::rlimit(40)]
pub proof fn lemma_s1_ld_q_afrag(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    args: MmaLdArgs,
    gw_lane: (int, int),
    dh_ks: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= gw_lane.0 < 4 && 0 <= gw_lane.1 < 32,
        (dh_ks.0 == 0 || (ctx.geo().d_halves == 2 && dh_ks.0 == 1)) && 0 <= dh_ks.1 < 4,
        pre.threads.len() == 128 && post.threads.len() == 128 && post.packed_regs.len() == 128,
        mma_ld_post_props(args, pre, post, gw_lane.0, pre.threads[32 * gw_lane.0 + gw_lane.1].pc),
        args.trans == false,
        args.dst_r4 == [
            ctx.plan.lp.lsc@[0],
            ctx.plan.lp.lsc@[1],
            ctx.plan.lp.lsc@[2],
            ctx.plan.lp.lsc@[3],
        ],
        args.row_addrs == Seq::new(
            32,
            |p: int|
                tc_swz_half_addr(
                    ctx.q_tile_addr(0, dh_ks.0),
                    16 * gw_lane.0 + (p % 16),
                    16 * dh_ks.1 + 8 * (p / 16),
                ),
        ),
        tc_q_tile_ok(ctx, pre, 0, dh_ks.0),
    ensures
        mma_s1_afrag_ok(ctx, post, 32 * gw_lane.0 + gw_lane.1, dh_ks.0, dh_ks.1),
{
    hide(matrix::loaded);
    hide(spec_state_well_formed);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(bf16_half);
    hide(tc_swz_half_addr);
    let (gw, lane) = gw_lane;
    let (dh, ks) = dh_ks;
    let u = 32 * gw + lane;
    let q_h = ctx.q_tile_addr(0, dh);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_slot_disjoint(ctx, 0nat, 0nat);
    assert(post.threads[32 * gw + lane].pc == pre.threads[u].pc + 1);
    reveal(mma_s1_afrag_ok);
    assert forall|ia: int, ha: int| 0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
        ctx,
        post,
        u,
        dh,
        ks,
        ia,
        ha,
    ) by {
        assert(ctx.t_gwarp(u) == gw && ctx.t_lane(u) == lane);
        let (p, c) = matrix::matrix_coord(false, lane, ia, ha);
        let ma = matrix::matrix_addr(args.row_addrs, false, lane, ia, ha);
        assert(0 <= p < 32 && 0 <= c < 8);
        assert(p % 16 == lane / 4 + 8 * (ia % 2) && p / 16 == ia / 2);
        let r = 16 * gw + (p % 16);
        let c0 = 16 * ks + 8 * (p / 16);
        assert(args.row_addrs[p] == tc_swz_half_addr(q_h, r, c0));
        lemma_mma_tile_row_swz(q_h, 64, r, c0);
        assert(tc_swz_half_addr(q_h, r, c0 + c) == args.row_addrs[p] + 2 * c);
        assert(ma == tc_swz_half_addr(
            q_h,
            16 * gw + (lane / 4 + 8 * (ia % 2)),
            16 * ks + 2 * (lane % 4) + ha + 8 * (ia / 2),
        ));
    }
}

/// Isolated K B-fragment update for one lane after Stage-1 `LdK` (ZERO `mma_th_s1_inv`).
#[verifier::rlimit(70)]
pub proof fn lemma_s1_ld_k_bfrag(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    args: MmaLdArgs,
    gw_lane_it: (int, int, nat),
    dh_ks_hk: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= gw_lane_it.0 < 4 && 0 <= gw_lane_it.1 < 32,
        (dh_ks_hk.0 == 0 || (ctx.geo().d_halves == 2 && dh_ks_hk.0 == 1)) && 0 <= dh_ks_hk.1 < 4
            && (dh_ks_hk.2 == 0 || dh_ks_hk.2 == 1),
        pre.threads.len() == 128 && post.threads.len() == 128 && post.packed_regs.len() == 128,
        mma_ld_post_props(
            args,
            pre,
            post,
            gw_lane_it.0,
            pre.threads[32 * gw_lane_it.0 + gw_lane_it.1].pc,
        ),
        args.trans == false,
        args.dst_r4 == [
            ctx.plan.lp.lsc@[4],
            ctx.plan.lp.lsc@[5],
            ctx.plan.lp.lsc@[6],
            ctx.plan.lp.lsc@[7],
        ],
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, gw_lane_it.2);
            let k_h = ctx.k_slot_addr(cs, dh_ks_hk.0);
            &&& args.row_addrs == Seq::new(
                32,
                |p: int|
                    tc_swz_half_addr(
                        k_h,
                        16 * dh_ks_hk.2 + (p % 16),
                        16 * dh_ks_hk.1 + 8 * (p / 16),
                    ),
            )
            &&& exists|ep: nat| #[trigger]
                tc_kv_tile_ok(ctx, pre, cs, dh_ks_hk.0, false, gw_lane_it.2, ep)
        }),
    ensures
        mma_s1_bfrag_ok(
            ctx,
            post,
            gw_lane_it.2,
            32 * gw_lane_it.0 + gw_lane_it.1,
            dh_ks_hk.0,
            dh_ks_hk.1,
            dh_ks_hk.2,
        ),
{
    hide(matrix::loaded);
    hide(spec_state_well_formed);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::k_half);
    hide(bf16_half);
    hide(tc_swz_half_addr);
    let (gw, lane, iter) = gw_lane_it;
    let (dh, ks, half_k) = dh_ks_hk;
    let u = 32 * gw + lane;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let k_h = ctx.k_slot_addr(cs, dh);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    assert(post.threads[32 * gw + lane].pc == pre.threads[u].pc + 1);
    reveal(mma_s1_bfrag_ok);
    assert forall|ib: int, bh: int, hb: int|
        0 <= ib < 2 && 0 <= bh < 2 && 0 <= hb < 2 implies #[trigger] mma_s1_bfrag_cell(
        ctx,
        post,
        iter,
        u,
        dh,
        ks,
        half_k,
        ib,
        bh,
        hb,
    ) by {
        assert(ctx.t_lane(u) == lane);
        let i = 2 * ib + bh;
        let (p, c) = matrix::matrix_coord(false, lane, i, hb);
        let ma = matrix::matrix_addr(args.row_addrs, false, lane, i, hb);
        assert(0 <= p < 32 && 0 <= c < 8);
        assert(p % 16 == lane / 4 + 8 * bh && p / 16 == ib);
        let r = 16 * half_k + (p % 16);
        let c0 = 16 * ks + 8 * (p / 16);
        assert(args.row_addrs[p] == tc_swz_half_addr(k_h, r, c0));
        lemma_mma_tile_row_swz(k_h, 32, r, c0);
        assert(tc_swz_half_addr(k_h, r, c0 + c) == args.row_addrs[p] + 2 * c);
        let (k_loc, c_loc) = b_coord(lane, ib, hb);
        assert(ma == tc_swz_half_addr(
            tc_kv_tile_base(ctx, cs, dh, false),
            16 * half_k + 8 * bh + c_loc,
            16 * ks + k_loc,
        ));
        assert(args.dst_r4[i] == ctx.plan.lp.lsc@[4 + i]);
        assert(smem_halves(pre.smem)[ma] == ctx.k_half((iter as int) * 32 + r, 64 * dh + c0 + c));
    }
}

/// Isolated single-lane `mma_th_s1_inv` update after Stage-1 `LdQ`/`LdK` (ZERO `tc_inv_smem`).
#[verifier::rlimit(40)]
pub proof fn lemma_s1_ld_lane_local_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    args: MmaLdArgs,
    gw_lane: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= gw_lane.0 < 4 && 0 <= gw_lane.1 < 32,
        pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && pre.packed_regs.len() == 128,
        post.threads.len() == 128 && post.ideal_regs.len() == 128 && post.packed_regs.len() == 128,
        g.th.len() == 128 && g.slots.len() == ctx.geo().stages as nat,
        ({
            let (gw, lane) = gw_lane;
            let u = 32 * gw + lane;
            let pc = pre.threads[u].pc;
            let s1_pc = ctx.plan.pcs.stage1_pc as int;
            let dh_n = ctx.geo().d_halves as int;
            let lsc = ctx.plan.lp.lsc@;
            let iter = g.th[u].iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            &&& mma_in_s1(ctx.plan.pcs, pc) && mma_th_s1_inv(ctx, pre, g, u)
            &&& mma_ld_post_props(args, pre, post, gw, pc)
            &&& args.trans == false
            &&& match mma_classify_s1(s1_pc, dh_n, pc as int) {
                MmaS1Kind::LdQ { dh, ks } => {
                    let q_h = ctx.q_tile_addr(0, dh);
                    args.dst_r4 == [lsc[0], lsc[1], lsc[2], lsc[3]] && args.row_addrs == Seq::new(
                        32,
                        |p: int| tc_swz_half_addr(q_h, 16 * gw + (p % 16), 16 * ks + 8 * (p / 16)),
                    ) && tc_q_tile_ok(ctx, pre, 0, dh)
                },
                MmaS1Kind::LdK { dh, ks, half_k } => {
                    let k_h = ctx.k_slot_addr(cs, dh);
                    args.dst_r4 == [lsc[4], lsc[5], lsc[6], lsc[7]] && args.row_addrs == Seq::new(
                        32,
                        |p: int|
                            tc_swz_half_addr(k_h, 16 * half_k + (p % 16), 16 * ks + 8 * (p / 16)),
                    ) && g.slots[cs as int] is Readable && tc_kv_tile_ok(
                        ctx,
                        pre,
                        cs,
                        dh,
                        false,
                        iter,
                        g.slots[cs as int]->Readable_ep,
                    )
                },
                _ => false,
            }
        }),
    ensures
        mma_th_s1_inv(ctx, post, g, 32 * gw_lane.0 + gw_lane.1),
{
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(bf16_half);
    hide(tc_swz_half_addr);
    hide(mma_s1_si_done);
    hide(s1_prod_cut);
    hide(tc_o_row);
    hide(tc_s_col);
    let (gw, lane) = gw_lane;
    let u = 32 * gw + lane;
    let pc = pre.threads[u].pc as int;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let lsc = ctx.plan.lp.lsc@;
    let iter = g.th[u].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    reveal(mma_th_s1_inv);
    assert(post.threads[32 * gw + lane].pc == pc as nat + 1);
    assert forall|si: int| 0 <= si < 16 implies mma_s1_si_done(s1_pc, dh_n, pc + 1, si)
        == mma_s1_si_done(s1_pc, dh_n, pc, si) by {
        lemma_mma_s1_done_step(s1_pc, dh_n, pc, si);
    }
    assert forall|k: int| 8 <= k < 12 implies post.threads[u].r[(#[trigger] lsc[k]).id as int]
        == pre.threads[u].r[lsc[k].id as int] by {
        assert(lsc[k].id != args.dst_r4[0].id && lsc[k].id != args.dst_r4[1].id && lsc[k].id
            != args.dst_r4[2].id && lsc[k].id != args.dst_r4[3].id);
    }
    match mma_classify_s1(s1_pc, dh_n, pc) {
        MmaS1Kind::LdQ { dh, ks } => {
            lemma_s1_ld_q_afrag(ctx, pre, post, args, (gw, lane), (dh, ks));
        },
        MmaS1Kind::LdK { dh, ks, half_k } => {
            assert(mma_s1_afrag_ok(ctx, pre, u, dh, ks));
            assert(mma_s1_afrag_ok(ctx, post, u, dh, ks)) by {
                reveal(mma_s1_afrag_ok);
                assert forall|ia: int, ha: int|
                    0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
                    ctx,
                    post,
                    u,
                    dh,
                    ks,
                    ia,
                    ha,
                ) by {
                    assert(mma_s1_afrag_cell(ctx, pre, u, dh, ks, ia, ha));
                    assert(lsc[ia].id != lsc[4].id && lsc[ia].id != lsc[5].id && lsc[ia].id
                        != lsc[6].id && lsc[ia].id != lsc[7].id);
                    assert(post.threads[u].r[lsc[ia].id as int]
                        == pre.threads[u].r[lsc[ia].id as int]);
                    assert(post.packed_regs[u].get((lsc[ia].id, ha)) == pre.packed_regs[u].get(
                        (lsc[ia].id, ha),
                    ));
                }
            }
            assert(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, g.slots[cs as int]->Readable_ep));
            lemma_s1_ld_k_bfrag(ctx, pre, post, args, (gw, lane, iter), (dh, ks, half_k));
        },
        _ => {},
    }
}

} // verus!
