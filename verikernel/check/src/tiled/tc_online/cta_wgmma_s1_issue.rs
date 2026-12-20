//! Hopper (`TcBackend::Wgmma`) Stage-1 `WgmmaMmaAsyncSsBf16` warpgroup issue
//! safety and inductive preservation proofs (`s1_issue_pc(step)`).
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_ss::*;
pub use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s1_pending::*;
use super::cta_wgmma_s1_tile::*;
use super::cta_wgmma_smnr::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `lemma_wg_ss_pack` precondition extractor (zero `tc_cta_inv` in scope).
proof fn lemma_s1_mma_pack_hyps(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, wg: int, step: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        tc_inv_shapes(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_issue_pc(
                ctx,
                step,
            ) as nat,
    ensures
        ({
            let a = s1_step_args(ctx, wg, step);
            let leader = 128 * wg;
            &&& cta_state_shapes(pre, ctx.n_threads())
            &&& pre.wg_reg_cap == Map::<nat, nat>::empty()
            &&& pre.wgmma_seen_fence[wg]
            &&& (forall|i: int|
                0 <= i < 32 ==> !pre.wgmma_unfenced_f[wg].contains((#[trigger] a.d_regs[i]).id))
            &&& (forall|lt: int, i: int|
                #![trigger pre.threads[leader + lt], a.d_regs[i]]
                0 <= lt < 128 && 0 <= i < 32 ==> a.d_regs[i].id < pre.threads[leader + lt].f.len())
            &&& (forall|pi: int|
                0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                    == wg as nat ==> forall|di: int|
                    0 <= di < 32 && pre.pending_wgmmas[pi].d_reg_ids.contains(
                        (#[trigger] a.d_regs[di]).id,
                    ) ==> pre.pending_wgmmas[pi].n_dim == 64u32)
            &&& match ctx.lines()[a.spc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                        d_regs: dr,
                        desc_a: da,
                        desc_b: db,
                        n_dim: 64,
                        scale_d: sd,
                        trans_a: false,
                        trans_b: false,
                    },
                } => dr@ == a.d_regs && da == a.desc_a && db == a.desc_b && sd == a.scale_d,
                _ => false,
            }
        }),
{
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_scaled_score);
    hide(tc_bar_epoch_of);
    hide(tc_hist_of);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_s1_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    let spc = s1_issue_pc(ctx, step) as nat;
    let leader = 128 * wg;
    assert(pre.threads[128 * wg + 0] == pre.threads[leader]);
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let sub_l = tc_wg_sub_epoch(ctx, spc);
    let iter = g.th[leader].iter;
    assert(tc_hopper_wg_ok(ctx, pre, g, wg));
    assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
    lemma_mod_multiples_vanish(iter as int, sub_l as int, wgc as int);
    lemma_small_mod(sub_l, wgc);
    assert(tc_wg_epoch_of(ctx, iter, pre.threads[leader].pc) % wgc == sub_l);
    assert(sub_l == step + 1);
    assert forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
            == wg as nat implies pre.pending_wgmmas[pi].n_dim == 64u32 by {
        lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, pi);
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == pre.pending_wgmmas[pi];
        touch(wgp[k]);
    }
    let dh = step / 4;
    let ks = step % 4;
    if ks > 0 {
        touch(
            ctx.lines()[s1_fence_pc(ctx) + (if dh == 0 {
                2int
            } else {
                12int
            }) + 3 * (ks - 1)],
        );
    }
}

/// Constructive safety step for Stage-1 `WgmmaMmaAsyncSsBf16` at `s1_issue_pc(ctx, step)`.
#[verifier::rlimit(25)]
pub proof fn lemma_hopper_s1_step_mma_safe(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_issue_pc(
                ctx,
                step,
            ) as nat,
    ensures
        hopper_wg_env(ctx).step_wg(pre, post, wg, s1_issue_pc(ctx, step) as nat),
{
    hide(general_wgmma_tile_readable);
    hide(tma_swizzle_addr);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_hopper_no_setmaxnreg(ctx);
    lemma_wg_same_iter(ctx, pre, g, wg, s1_issue_pc(ctx, step) as nat);
    lemma_hopper_s1_tiles_readable(ctx, pre, g, wg, step);
    lemma_s1_mma_pack_hyps(ctx, pre, g, wg, step);
    let a = s1_step_args(ctx, wg, step);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < 64 implies #[trigger] wgmma_ss_cell_ready(
        env,
        a,
        pre,
        row,
        col,
    ) by {
        assert forall|k: int| 0 <= k < 16 implies {
            let ha = #[trigger] general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, row, k);
            let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, col, k);
            let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + row, 16 * step + k);
            let kh = ctx.k_half((g.th[leader].iter as int) * 64 + col, 16 * step + k);
            &&& smem_halves(pre.smem).dom().contains(ha) && smem_halves(pre.smem)[ha] == qh
            &&& smem_halves(pre.smem).dom().contains(hb) && smem_halves(pre.smem)[hb] == kh
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
                Cut::point(Storage::Bf16.decode(qh as int)),
            )
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                Cut::point(Storage::Bf16.decode(kh as int)),
            )
        } by {
            touch(general_wgmma_row(&ctx.l, ctx.place(), wa, 64, row, k));
            touch(general_wgmma_row(&ctx.l, ctx.place(), wa, 64, col, k));
        }
        lemma_hopper_s1_step_cell(ctx, pre, g, wg, step, (row, col));
    }
    lemma_wg_ss_pack(env, a, pre)
}

/// Preservation of `tc_cta_inv && tc_wgmma_local_inv` across any Stage-1 `WgmmaMmaAsyncSsBf16` step.
pub proof fn lemma_hopper_s1_step_mma_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_issue_pc(
                ctx,
                step,
            ) as nat,
        hopper_wg_env(ctx).step_wg(pre, post, wg, s1_issue_pc(ctx, step) as nat),
    ensures
        tc_product(ctx, g, g2, (128 * wg, 128), false),
        g2.vt == g.vt && g2.slots == g.slots,
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter,
        tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, post, g2),
{
    hide(general_wgmma_tile_readable);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let spc = s1_issue_pc(ctx, step) as nat;
    let a = s1_step_args(ctx, wg, step);
    let env = hopper_wg_env(ctx);
    let leader = 128 * wg;
    touch(pre.threads[leader + 0]);
    lemma_wg_same_iter(ctx, pre, g, wg, spc);
    lemma_hopper_s1_tiles_readable(ctx, pre, g, wg, step);
    lemma_s1_mma_pack_hyps(ctx, pre, g, wg, step);
    lemma_wg_ss_unpack(env, a, pre, post);
    let g2 = TcCtaGhost {
        th: Seq::new(
            ctx.n_threads(),
            |t: int|
                if leader <= t < leader + 128 {
                    TcThreadGhost {
                        s1_dots: Seq::new(
                            32nat,
                            |si: int| s1_next_chain(ctx, pre, g, wg, step, t - leader, si),
                        ),
                        ..g.th[t]
                    }
                } else {
                    g.th[t]
                },
        ),
        ..g
    };
    assert(g2.vt.warps_done.len() == ctx.n_threads() / 32 && g2.vt.fenced.len() == ctx.n_threads()
        && g.th.len() == ctx.n_threads() && (forall|t: int|
        0 <= t < ctx.n_threads() ==> (#[trigger] g2.th[t]).s1_dots.len()
            == ctx.geo().s_reg_count())) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] g2.th[t]).s1_dots.len()
            == ctx.geo().s_reg_count() by {
            touch(pre.threads[t]);
        }
    }
    lemma_hopper_past_bar0(ctx, pre, g, leader);
    lemma_s1_wg_shapes_barriers(ctx, pre, post, g, g2, (wg, spc));
    lemma_s1_wg_threads(ctx, pre, post, g, g2, (wg, spc));
    assert forall|t: int| 0 <= t < ctx.n_threads() implies ((#[trigger] post.threads[t]).pc
        > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc
        > ctx.plan.lp.vt_bar_post_pc as nat) && ((ctx.plan.lp.vt_start_pc as nat
        <= post.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat) ==> (ctx.plan.lp.vt_start_pc as nat
        <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)) by {
        if leader <= t < leader + 128 {
            touch(pre.threads[leader + (t - leader)]);
        }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    lemma_smem_ghost_eq(ctx, post, g, g2);
    let pw = post.pending_wgmmas.last();
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
    assert(post.pending_wgmmas =~= pre.pending_wgmmas.push(pw));
    assert(forall|r: int| #[trigger]
        pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(wg) <= r && r + 16 <= ctx.q_wg_smem_base(
            wg,
        ) + (ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(cs, 0) <= r && r + 16
            <= ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int))) by {
        let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
        let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
        assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies (ctx.q_wg_smem_base(wg)
            <= r && r + 16 <= ctx.q_wg_smem_base(wg) + (ctx.geo().q_wg_bytes as int)) || (
        ctx.k_slot_addr(cs, 0) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (
        ctx.geo().kv_tile_bytes as int)) by {
            if exists|line: int, k: int|
                verikernel_model::warp::descriptor::coordinate(64, line, k)
                    && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k) == Some(
                    r,
                ) {
                let (line, k) = choose|line: int, k: int|
                    verikernel_model::warp::descriptor::coordinate(64, line, k)
                        && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k)
                        == Some(r);
                touch(general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k));
            } else {
                let (line, k) = choose|line: int, k: int|
                    verikernel_model::warp::descriptor::coordinate(64, line, k)
                        && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, 64, line, k)
                        == Some(r);
                touch(general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k));
            }
        }
    }
    assert(g.th[leader].q_waited && g.slots[cs as int] is Readable) by {
        reveal(tc_inv_threads);
        touch(pre.threads[leader]);
        assert(tc_th_persist_ok(ctx, pre, g, leader) && tc_th_loop_ok(ctx, pre, g, leader));
    }
    assert(g.q_phase is Ready) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[leader]);
    }
    lemma_s1_mma_pending_ok(ctx, pre, post, g, g2, (wg, spc));
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    assert forall|line: int, k: int| 0 <= line < 64 && 0 <= k < 16 implies {
        let ha = #[trigger] general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, line, k);
        let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, line, k);
        let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + line, 16 * step + k);
        let kh = ctx.k_half((g.th[leader].iter as int) * 64 + line, 16 * step + k);
        &&& smem_halves(pre.smem).dom().contains(ha) && smem_halves(pre.smem)[ha] == qh
        &&& smem_halves(pre.smem).dom().contains(hb) && smem_halves(pre.smem)[hb] == kh
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
            Cut::point(Storage::Bf16.decode(qh as int)),
        )
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
            Cut::point(Storage::Bf16.decode(kh as int)),
        )
    } by {
        touch(general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k));
        touch(general_wgmma_row(&ctx.l, ctx.place(), wb, 64, line, k));
    }
    reveal(tc_wgmma_local_inv);
    lemma_hopper_wg_global_vt_frame(ctx, pre, post, g, g2, (wg, spc));
    assert forall|wg2: int| 0 <= wg2 < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(
        ctx,
        post,
        g2,
        wg2,
    ) by {
        lemma_wg_pending_push(pre.pending_wgmmas, pw, wg2 as nat);
        if wg2 != wg {
            lemma_hopper_wg_other_preserved(ctx, pre, post, g, g2, wg2);
        } else {
            lemma_s1_mma_wg_ok(ctx, pre, post, g, g2, (wg, step));
        }
    }
    g2
}

} // verus!
