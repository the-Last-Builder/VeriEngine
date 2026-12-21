//! Hopper (`TcBackend::Wgmma`) Stage-2 `V_T` tile readability, `wg::a_slot`
//! register-fragment correspondence, and per-cell `WgmmaMmaAsyncRsBf16` readiness.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_rs::*;
pub use super::cta_wgmma_s2_cell::*;
use super::cta_wgmma_s2_dot::*;
use super::cta_wgmma_s2_reads::*;
pub use super::cta_wgmma_s2_slot::*;
use super::cta_wgmma_wg_util::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Extract `wgmma_stage2_valid` from `ctx.wf()`.
pub proof fn lemma_extract_s2_valid(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        wgmma_stage2_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.stage2_pc as int,
            ctx.plan.pcs.advance_pc as int,
        ),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_wgmma_loop_valid);
}

/// Exact `WgRsArgs` for Stage-2 `WgmmaMmaAsyncRsBf16` step `kb in 0..4`.
pub open spec fn s2_step_args(ctx: TcCtaCtx, wg: int, kb: int) -> WgRsArgs {
    let inst = ctx.lines()[s2_issue_pc(ctx, kb)]->Inst_inst;
    let desc_b = if kb == 0 {
        ctx.plan.regs.dvt0->Some_0
    } else {
        ctx.plan.lp.da_s->Some_0
    };
    WgRsArgs {
        wg,
        spc: s2_issue_pc(ctx, kb) as nat,
        d_regs: ctx.plan.regs.o_regs@,
        a_r4: inst->WgmmaMmaAsyncRsBf16_a_r4,
        desc_b,
        n_dim: ctx.geo().feat_dim,
    }
}

/// Use the instruction's actual operand array. The plan specifies its four entries by view.
pub(super) proof fn lemma_s2_instruction(ctx: TcCtaCtx, wg: int, kb: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= kb < 4,
    ensures
        ({
            let a = s2_step_args(ctx, wg, kb);
            &&& a.spc < ctx.lines().len()
            &&& (forall|j: int|
                0 <= j < 4 ==> (#[trigger] a.a_r4[j]) == ctx.plan.lp.lsc@[4 * kb + j])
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
    lemma_extract_s2_valid(ctx);
    let a = s2_step_args(ctx, wg, kb);
    let lsc = ctx.plan.lp.lsc@;
    if kb > 0 {
        touch(ctx.lines()[ctx.plan.pcs.stage2_pc as int + 2 + 2 * (kb - 1)]);
    }
    let regs = [lsc[4 * kb], lsc[4 * kb + 1], lsc[4 * kb + 2], lsc[4 * kb + 3]];
    assert(a.a_r4@ == regs@);
    assert forall|j: int| 0 <= j < 4 implies (#[trigger] a.a_r4[j]) == lsc[4 * kb + j] by {
        assert(a.a_r4[j] == regs[j]);
        if j == 0 {
        } else if j == 1 {
        } else if j == 2 {
        } else {
            assert(j == 3);
        }
    }
}

/// Deterministic next `TcBf16TileStep` witness for `(wg, kb, lt, oi)`.
pub open spec fn s2_next_tile(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
    lt: int,
    oi: int,
) -> TcBf16TileStep {
    let t = 128 * wg + lt;
    let (row_loc, col_loc) = wg::d_coord(lt, oi);
    let row = tc_o_row(ctx, t, oi);
    let col = tc_o_col(ctx, t, oi);
    let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
    let acc = g.th[t].o_acc[oi];
    let tile = g.th[t].o_tile[oi];
    let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], row_loc, col_loc);
    choose|t2: TcBf16TileStep| s2_tile_extended(rv, acc, tile, kb, ch, t2)
}

/// Proves `general_wgmma_tile_readable` on `V_T` and exact BF16 half/ideal lookup at `kb in 0..4`.
pub proof fn lemma_hopper_vt_wgmma_readable(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    kb: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        ({
            let a = s2_step_args(ctx, wg, kb);
            let leader = 128 * wg;
            let wg_pre = st.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
            let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
            let halves = smem_halves(st.smem);
            let iter = g.th[leader].iter;
            let n_dim = ctx.geo().feat_dim as int;
            let wb = spec_current_rd(st.threads[leader], a.desc_b)->Ok_0;
            &&& iter < ctx.num_iters() && g.vt.ready && g.vt.iter == iter
            &&& general_wgmma_tile_readable(
                &ctx.l,
                ctx.place(),
                wg_pre,
                vc_wg,
                acq_wg,
                st,
                halves,
                a.desc_b,
                n_dim,
            )
            &&& (forall|col: int, k: int|
                wgmma_desc::coordinate(n_dim, col, k) ==> {
                    let rb = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k);
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k);
                    let vh = ctx.v_half((iter as int) * 64 + 16 * kb + k, col);
                    &&& rb is Some && ctx.vt_base() <= rb->Some_0 && rb->Some_0 + 16
                        <= ctx.vt_base() + n_dim * 128
                    &&& halves.dom().contains(hb) && halves[hb] == vh
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(vh as int)),
                    )
                })
        }),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_hist_of);
    hide(general_wgmma_tile_readable);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_ideal_typed);
    hide(smem_halves);
    hide(Cut::point);
    hide(Storage::decode);
    hide(tc_vt_strip_lane_ok);
    hide(tc_vt_loaded_tile_ok);
    hide(tc_swz_half_addr);
    hide(smem_byte_writable);
    hide(tc_bar_epoch_of);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_wg_same_iter(ctx, st, g, wg, s2_issue_pc(ctx, kb) as nat);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let iter = g.th[leader].iter;
    let n_dim = ctx.geo().feat_dim as int;
    let wb = encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B);
    let wg_pre = st.threads.subrange(leader, leader + 128);
    assert(cta_state_shapes(st, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_s2_descriptor(ctx, st, g, wg, kb);
    assert(g.vt.ready && g.vt.iter == iter && g.q_phase is Ready && (forall|lt: int|
        0 <= lt < 128 ==> #[trigger] spec_current_rd(wg_pre[lt], a.desc_b) == Ok(wb))) by {
        reveal(tc_wgmma_local_inv);
        touch(st.threads[leader + 0]);
        assert(tc_hopper_vt_ok(ctx, st, g) && tc_hopper_wg_ok(ctx, st, g, wg));
        if kb > 0 {
            assert forall|lt: int| 0 <= lt < 128 implies #[trigger] spec_current_rd(
                wg_pre[lt],
                a.desc_b,
            ) == Ok(wb) by {
                touch(st.threads[leader + lt]);
                touch(s2_issue_pc(ctx, kb));
                assert(wg_pre[lt] == st.threads[leader + lt]);
            }
        }
        assert(g.th[leader].q_waited);
    }
    touch(st.threads[leader + 0]);
    lemma_s2_rows(ctx, st, g, wg, kb);
}

proof fn lemma_s2_descriptor(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, wg: int, kb: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        tc_cta_inv(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == s2_issue_pc(
                ctx,
                kb,
            ) as nat,
    ensures
        g.th[128 * wg].iter < ctx.num_iters(),
        g.th[128 * wg].q_waited,
        kb == 0 ==> forall|lt: int|
            0 <= lt < 128 ==> #[trigger] spec_current_rd(
                st.threads.subrange(128 * wg, 128 * wg + 128)[lt],
                s2_step_args(ctx, wg, kb).desc_b,
            ) == Ok(
                encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B),
            ),
{
    hide(tc_weight_ideal);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(TcCtaCtx::row_vecs);
    hide(Samples::fold);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let iter = g.th[leader].iter;
    let n_dim = ctx.geo().feat_dim as int;
    let wb = encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B);
    let wg_pre = st.threads.subrange(leader, leader + 128);
    assert(st.threads.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    assert(iter < ctx.num_iters() && g.th[leader].q_waited && (kb == 0 ==> forall|lt: int|
        0 <= lt < 128 ==> #[trigger] spec_current_rd(wg_pre[lt], a.desc_b) == Ok(wb))) by {
        reveal(tc_inv_threads);
        touch(st.threads[leader + 0]);
        assert(tc_th_persist_ok(ctx, st, g, leader) && tc_th_loop_ok(ctx, st, g, leader));
        if kb == 0 {
            assert forall|lt: int| 0 <= lt < 128 implies #[trigger] spec_current_rd(
                wg_pre[lt],
                a.desc_b,
            ) == Ok(wb) by {
                touch(st.threads[leader + lt]);
                assert(wg_pre[lt] == st.threads[leader + lt] && tc_th_persist_ok(
                    ctx,
                    st,
                    g,
                    leader + lt,
                ));
            }
        }
    }
}

} // verus!
