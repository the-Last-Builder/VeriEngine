//! Blackwell (`TcBackend::MmaSync`) Stage-1 warp `LdMatrixX4B16 { trans: false }`
//! steps loading Q (`a4 = lsc[0..4]`) and K (`b4 = lsc[4..8]`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
pub use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_ld_frag::*;
use super::cta_mma_s1_ld_prep::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_ld::*;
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

/// Preserve `tc_cta_inv` and `tc_mma_local_inv` for ANY `post` of Stage-1 `LdQ`/`LdK`.
pub proof fn lemma_mma_s1_ld_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        cta_state_shapes(post, 128),
        0 <= gw < 4,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        ({
            let k = mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[32 * gw].pc as int,
            );
            k is LdQ || k is LdK
        }),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            gw,
            pre.threads[32 * gw].pc,
        ),
    ensures
        tc_cta_inv(ctx, post, g),
        tc_mma_local_inv(ctx, post, g),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] post.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc + 1,
        forall|u: int|
            0 <= u < 128 && !(32 * gw <= u < 32 * gw + 32) ==> (#[trigger] post.threads[u]).pc
                == pre.threads[u].pc,
{
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    let pc = pre.threads[leader].pc;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let args = lemma_s1_ld_prepare(ctx, pre, g, gw);
    lemma_ldmatrix_any_post(mma_warp_env(ctx), args, pre, post, gw, pc);
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    lemma_mma_leader_tma_acq(ctx, pre, g, gw);
    assert(cta_state_shapes(pre, 128) && g.th.len() == 128 && g.slots.len()
        == ctx.geo().stages as nat && forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] g.th[leader + lane]).s1_dots.len() == 16 && g.th[leader
            + lane].o_tile.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.th[leader
            + lane]).s1_dots.len() == 16 && g.th[leader + lane].o_tile.len()
            == ctx.geo().o_reg_count() by {
            assert(pre.threads[leader + lane].pc == pc);
        }
    }
    let is_q = mma_classify_s1(s1_pc, dh_n, pc as int) is LdQ;
    lemma_mma_warp_base_and_global(
        ctx,
        MmaWarpFrame {
            pre,
            post,
            g,
            g2: g,
            gw,
            pc,
            read_rows: Some(int_seq_set(args.row_addrs)),
            read_in_q: is_q,
        },
    );
    lemma_mma_warp_ld_threads_ok(ctx, pre, post, g, gw, args.dst_r4);
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let ep = g.slots[cs as int]->Readable_ep;
    assert(match mma_classify_s1(s1_pc, dh_n, pc as int) {
        MmaS1Kind::LdQ { dh, .. } => tc_q_tile_ok(ctx, pre, 0, dh),
        MmaS1Kind::LdK { dh, .. } => tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep),
        _ => true,
    }) by {
        reveal(tc_inv_smem);
        assert(g.slots[cs as int] is Readable);
    }
    assert(tc_mma_local_inv(ctx, post, g)) by {
        reveal(tc_mma_local_inv);
        let pcs = ctx.plan.pcs;
        assert forall|u: int| 0 <= u < 128 implies {
            let pcu = (#[trigger] post.threads[u]).pc;
            &&& (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
                ctx,
                post,
                g,
                u,
            ))
            &&& (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
                ctx,
                post,
                g,
                u,
            ))
        } by {
            if leader <= u < leader + 32 {
                let lane = u - leader;
                assert(pre.threads[32 * gw + lane].pc == pc && post.threads[32 * gw + lane].pc == pc
                    + 1);
                lemma_s1_ld_lane_local_ok(ctx, pre, post, g, args, (gw, lane));
            }
        }
    }
}

/// Construct a canonical witness step for Stage-1 `LdQ` or `LdK`.
pub proof fn lemma_mma_s1_ld_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        ({
            let k = mma_classify_s1(
                ctx.plan.pcs.stage1_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[32 * gw].pc as int,
            );
            k is LdQ || k is LdK
        }),
    ensures
        ({
            let pc = pre.threads[32 * gw].pc;
            &&& cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
                gw,
                pc,
            )
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[32 * gw + lane]).pc == pc + 1)
            &&& (forall|u: int|
                0 <= u < 128 && !(32 * gw <= u < 32 * gw + 32) ==> (#[trigger] post.threads[u]).pc
                    == pre.threads[u].pc)
            &&& tc_cta_inv(ctx, post, g)
            &&& tc_mma_local_inv(ctx, post, g)
        }),
{
    let pc = pre.threads[32 * gw].pc;
    let args = lemma_s1_ld_prepare(ctx, pre, g, gw);
    let post = lemma_exec_ldmatrix_x4(mma_warp_env(ctx), args, pre, gw, pc);
    lemma_mma_s1_ld_preserves(ctx, pre, post, g, gw);
    post
}

} // verus!
