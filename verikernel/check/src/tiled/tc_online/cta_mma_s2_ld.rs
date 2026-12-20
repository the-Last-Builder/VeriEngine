//! Blackwell (`TcBackend::MmaSync`) Stage-2 warp `LdMatrixX4B16 { trans: true }`
//! step loading transposed V panels into `vb4 = lsc[8..12]` via
//! `v_transpose::lemma_blackwell_ld_v_trans_bfrag`.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_s2_ld_aux::*;
use super::cta_mma_s2_ld_prep::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_ld::*;
use super::cta_mma_wframe::*;
use super::cta_pat_sound::*;
use super::plan_types::*;
use super::types::*;
use super::v_transpose::*;
use super::v_transpose_addr::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Preserve `tc_cta_inv` and `tc_mma_local_inv` for ANY `post` of Stage-2 `LdV`.
pub proof fn lemma_mma_s2_ld_preserves(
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
        mma_in_s2(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        mma_classify_s2(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[32 * gw].pc as int,
        ) is LdV,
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
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_cta_ctx_coords(ctx);
    lemma_mma_arena_range(ctx);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    let pc = pre.threads[leader].pc;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    lemma_mma_s2_inst(ctx, pc as int);
    let (dh, k_blk, dp) = match mma_classify_s2(s2_pc, dh_n, pc as int) {
        MmaS2Kind::LdV { dh, k_blk, dp } => (dh, k_blk, dp),
        _ => {
            assert(false);
            (0int, 0int, 0int)
        },
    };
    let args = lemma_s2_ld_prepare(ctx, pre, g, gw);
    lemma_ldmatrix_any_post(mma_warp_env(ctx), args, pre, post, gw, pc);
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    lemma_mma_leader_tma_acq(ctx, pre, g, gw);
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
    let range = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    let tw_ctx = TransposeWarpCtx {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members(),
        g: gw,
        rid_v: ctx.geo().arena_region,
        rid_vt: ctx.geo().arena_region,
        range_v: range,
        range_vt: range,
    };
    let tr = BlackwellLoadStep {
        pre,
        post,
        pc_ld: pc,
        addr_ld: args.addr_r,
        dst_r4: args.dst_r4,
        panel2: true,
    };
    lemma_blackwell_ld_v_trans_bfrag(tw_ctx, spec, tr);
    assert(g.th.len() == 128 && g.slots.len() == ctx.geo().stages as nat && forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] g.th[leader + lane]).s1_dots.len() == 16 && g.th[leader
            + lane].o_tile.len() == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.th[leader
            + lane]).s1_dots.len() == 16 && g.th[leader + lane].o_tile.len()
            == ctx.geo().o_reg_count() by {
            assert(pre.threads[leader + lane].pc == pc);
        }
    }
    let wf = MmaWarpFrame {
        pre,
        post,
        g,
        g2: g,
        gw,
        pc,
        read_rows: Some(int_seq_set(args.row_addrs)),
        read_in_q: false,
    };
    lemma_mma_warp_base_and_global(ctx, wf);
    lemma_mma_warp_ld_threads_ok(ctx, pre, post, g, gw, args.dst_r4);
    assert(tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, g.slots[cs as int]->Readable_ep)) by {
        reveal(tc_inv_smem);
        assert(g.slots[cs as int] is Readable);
        assert(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, g.slots[cs as int]->Readable_ep));
    }
    lemma_s2_ld_post_local(ctx, wf, (dh, k_blk, dp), tr);
}

/// Construct a canonical witness step for Stage-2 `LdV`.
pub proof fn lemma_mma_s2_ld_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s2(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        mma_classify_s2(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[32 * gw].pc as int,
        ) is LdV,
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
    let args = lemma_s2_ld_prepare(ctx, pre, g, gw);
    let post = lemma_exec_ldmatrix_x4(mma_warp_env(ctx), args, pre, gw, pc);
    lemma_mma_s2_ld_preserves(ctx, pre, post, g, gw);
    post
}

} // verus!
