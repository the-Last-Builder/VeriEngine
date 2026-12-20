//! Blackwell Stage-2 MmaS2 post-step thread invariant reassembly.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s2_dot::*;
use super::cta_mma_s2_step_lane::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_p_bf16::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Post-step `tc_inv_threads` reassembly for Stage-2 `MmaS2`.
#[verifier::rlimit(60)]
pub proof fn lemma_s2_mma_post_threads(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int, int),  // (dh, k_blk, dp, panel)
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_inv_shapes(ctx, f.post, f.g2),
        tc_mma_local_inv(ctx, f.post, f.g2),
        0 <= f.gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && (info.1 == 0
            || info.1 == 1) && 0 <= info.2 < 4 && (info.3 == 0 || info.3 == 1),
        f.pc as int == mma_s2_mma_pc(ctx.plan.pcs.stage2_pc as int, info.0, info.1, info.2, info.3),
        ({
            let (dh, k_blk, dp, panel) = info;
            let leader = 32 * f.gw;
            let b0 = 4 * (dh * 8 + dp * 2 + panel);
            let o = ctx.plan.regs.o_regs@;
            let o_len = ctx.geo().o_reg_count() as int;
            let pcs = ctx.plan.pcs;
            let inst = ctx.lines()[f.pc as int]->Inst_inst;
            let w_pre = f.pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(f.pre, f.gw);
            let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
            let r = r_bank(w_pre);
            let fbank = f_bank(w_pre);
            let arch = ctx.members()[leader].target_arch;
            let ord = f.pre.mma_ordinal[f.gw];
            &&& f.g2.slots == f.g.slots && f.g2.row_scores == f.g.row_scores && f.post.global_ideal
                == f.pre.global_ideal
            &&& (forall|u: int|
                0 <= u < 128 && !(leader <= u < leader + 32) ==> {
                    let pcu = (#[trigger] f.post.threads[u]).pc;
                    if pcu < pcs.loop_hdr_pc as nat {
                        tc_th_prologue_ok(ctx, f.post, f.g2, u)
                    } else if pcu < pcs.loop_exit_pc as nat {
                        tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_loop_ok(
                            ctx,
                            f.post,
                            f.g2,
                            u,
                        )
                    } else {
                        tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_epi_ok(ctx, f.post, f.g2, u)
                    }
                })
            &&& (forall|lane: int|
                #![trigger f.post.threads[32 * f.gw + lane]]
                0 <= lane < 32 ==> {
                    let u = leader + lane;
                    let th0 = f.pre.threads[u];
                    let th1 = f.post.threads[u];
                    let iv1 = IdealValues {
                        regs: f.post.ideal_regs[u],
                        words: f.post.global_ideal,
                    };
                    &&& th0.pc == f.pc && th1.pc == f.pc + 1 && spec_same_register_shape(th0, th1)
                    &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
                    &&& f.post.packed_regs[u] == f.pre.packed_regs[u]
                    &&& f.g2.th[u].iter == f.g.th[u].iter && f.g2.th[u].q_waited
                        == f.g.th[u].q_waited
                    &&& f.g2.th[u].slot_laps == f.g.th[u].slot_laps && f.g2.th[u].o_acc
                        == f.g.th[u].o_acc
                    &&& f.g2.th[u].p_bf16 == f.g.th[u].p_bf16
                    &&& mma_sync_f_frame(f.pre, f.post, u, [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]])
                    &&& (forall|i: int|
                        0 <= i < 4 ==> {
                            let (row, col) = #[trigger] cd_coord(lane, i);
                            let dot = mma_dot(inst, r, fbank, row, col);
                            let word = resolve_bf16_dot(
                                dot,
                                arch,
                                (ctx.svc.mma_choices)(ctx.c, f.gw, ord, row, col),
                            )->Some_0;
                            &&& spec_current_f(th1, o[b0 + i]) == Ok(word as int)
                            &&& ideal_reg(th1, iv1, o[b0 + i]) == Some(
                                product::ideal_dot(inst, w_ws, w_packed, row, col),
                            )
                        })
                    &&& f.g2.th[u].o_tile.len() == o_len
                    &&& (forall|oi: int|
                        0 <= oi < o_len ==> (#[trigger] f.g2.th[u].o_tile[oi]) == (if b0 <= oi < b0
                            + 4 {
                            let ic = oi - b0;
                            let (row_loc, col_loc) = cd_coord(lane, ic);
                            let dot = mma_dot(inst, r, fbank, row_loc, col_loc);
                            let ch_val = (ctx.svc.mma_choices)(ctx.c, f.gw, ord, row_loc, col_loc);
                            let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
                            mma_update_s2_tile(f.g.th[u].o_tile[oi], k_blk, ch_val, out_w, arch)
                        } else {
                            f.g.th[u].o_tile[oi]
                        }))
                })
        }),
        tc_mma_local_inv(ctx, f.pre, f.g),
    ensures
        tc_inv_threads(ctx, f.post, f.g2),
{
    hide(mma_dot);
    hide(product::ideal_dot);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(TcCtaCtx::row_vecs);
    hide(tc_weight_ideal);
    hide(mma_update_s2_tile);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(cd_coord);
    hide(tc_th_prologue_ok);
    hide(tc_th_epi_ok);
    let (dh, k_blk, dp, panel) = info;
    let leader = 32 * f.gw;
    let b0 = 4 * (dh * 8 + dp * 2 + panel);
    let o = ctx.plan.regs.o_regs@;
    let o_len = ctx.geo().o_reg_count() as int;
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] f.pre.threads[leader + lane]).pc
        == f.pc by {
        assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
    }
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] f.post.threads[u]).pc;
        if pcu < pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, f.post, f.g2, u)
        } else if pcu < pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_loop_ok(ctx, f.post, f.g2, u)
        } else {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_epi_ok(ctx, f.post, f.g2, u)
        }
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1 && f.pre.threads[u].pc == f.pc);
            assert(f.g.th[u].o_tile[0].lo == (f.g.th[u].iter * 32) as int && f.g.th[u].o_tile[2].lo
                == (f.g.th[u].iter * 32) as int);
            assert(f.post.threads[u].f[regs.m0.id as int] == f.pre.threads[u].f[regs.m0.id as int]
                && f.post.threads[u].f[regs.m1.id as int] == f.pre.threads[u].f[regs.m1.id as int]
                && f.post.threads[u].f[regs.l0.id as int] == f.pre.threads[u].f[regs.l0.id as int]
                && f.post.threads[u].f[regs.l1.id as int] == f.pre.threads[u].f[regs.l1.id as int]
                && f.post.ideal_regs[u].get(regs.m0.id) == f.pre.ideal_regs[u].get(regs.m0.id)
                && f.post.ideal_regs[u].get(regs.m1.id) == f.pre.ideal_regs[u].get(regs.m1.id)
                && f.post.ideal_regs[u].get(regs.l0.id) == f.pre.ideal_regs[u].get(regs.l0.id)
                && f.post.ideal_regs[u].get(regs.l1.id) == f.pre.ideal_regs[u].get(regs.l1.id));
            assert forall|oi: int| 0 <= oi < o_len implies {
                let row = tc_o_row(ctx, u, oi);
                let col = tc_o_col(ctx, u, oi);
                let rv = ctx.row_vecs(row, col, f.g2.row_scores[row - ctx.q_cta_row0()]);
                let tile2 = #[trigger] f.g2.th[u].o_tile[oi];
                let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
                &&& tile2.lo == (f.g2.th[u].iter * 32) as int && tile2.hi == ((f.g2.th[u].iter + 1)
                    * 32) as int
                &&& tc_bf16_tile_valid(rv, f.g2.th[u].o_acc[oi], tile2)
                &&& spec_current_f(
                    f.post.threads[u],
                    if (oi % 4) < 2 {
                        regs.m0
                    } else {
                        regs.m1
                    },
                ) == Ok(tile2.m_new)
                &&& spec_current_f(
                    f.post.threads[u],
                    if (oi % 4) < 2 {
                        regs.l0
                    } else {
                        regs.l1
                    },
                ) == Ok(tile2.mass_next)
                &&& ideal_reg(
                    f.post.threads[u],
                    iv1,
                    if (oi % 4) < 2 {
                        regs.m0
                    } else {
                        regs.m1
                    },
                ) == Some(tile2.m_new_ideal)
                &&& ideal_reg(
                    f.post.threads[u],
                    iv1,
                    if (oi % 4) < 2 {
                        regs.l0
                    } else {
                        regs.l1
                    },
                ) == Some(rv.samples().fold(0, tile2.hi, tile2.m_new_ideal).mass)
                &&& (f.pc + 1 == pcs.arrive_ce_pc as nat ==> spec_current_f(
                    f.post.threads[u],
                    o[oi],
                ) == Ok(tile2.num_words[tile2.num_words.len() - 1] as int) && ideal_reg(
                    f.post.threads[u],
                    iv1,
                    o[oi],
                ) == Some(rv.samples().fold(0, tile2.hi, tile2.m_new_ideal).numerator))
            } by {
                assert(f.g.th[u].o_tile[oi].lo == (f.g.th[u].iter * 32) as int
                    && f.g.th[u].o_acc[oi].t == f.g.th[u].iter as int);
                if b0 <= oi < b0 + 4 {
                    lemma_lane_coverage(lane, oi - b0, 0);
                    assert(cd_coord(lane, oi - b0).0 < 16);
                    lemma_s2_mma_lane_oi_ok(ctx, f, info, (lane, oi));
                } else {
                    assert(f.g2.th[u].o_tile[oi] == f.g.th[u].o_tile[oi]);
                }
                if f.pc + 1 == pcs.arrive_ce_pc as nat {
                    lemma_s2_final_word(ctx, f.post, f.g2, u, oi);
                }
            }
        }
    }
}

} // verus!
