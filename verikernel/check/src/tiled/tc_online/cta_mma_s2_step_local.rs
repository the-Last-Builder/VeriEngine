//! Blackwell Stage-2 MmaS2 post-step local invariant reassembly.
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

/// Post-step `tc_mma_local_inv` reassembly for Stage-2 `MmaS2`.
#[verifier::rlimit(60)]
pub proof fn lemma_s2_mma_post_local(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int, int),  // (dh, k_blk, dp, panel)
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        tc_inv_shapes(ctx, f.post, f.g2),
        mma_global_inv(ctx, f.post, f.g2),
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
                    (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
                        ctx,
                        f.post,
                        f.g2,
                        u,
                    )) && (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat
                        ==> mma_th_s2_inv(ctx, f.post, f.g2, u))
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
                    &&& th1.r == th0.r && f.post.packed_regs[u] == f.pre.packed_regs[u]
                    &&& f.g2.th[u].iter == f.g.th[u].iter && f.g2.th[u].o_acc == f.g.th[u].o_acc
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
    ensures
        tc_mma_local_inv(ctx, f.post, f.g2),
{
    hide(mma_dot);
    hide(product::ideal_dot);
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(TcCtaCtx::row_vecs);
    hide(mma_s2_oi_done);
    hide(mma_update_s2_tile);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(cd_coord);
    hide(bf16_half);
    let (dh, k_blk, dp, panel) = info;
    let leader = 32 * f.gw;
    let b0 = 4 * (dh * 8 + dp * 2 + panel);
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let o = ctx.plan.regs.o_regs@;
    let o_len = ctx.geo().o_reg_count() as int;
    let pcs = ctx.plan.pcs;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] f.pre.threads[leader + lane]).pc
        == f.pc by {
        assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
    }
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    reveal(mma_s2_entry_ok);
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] f.post.threads[u]).pc;
        &&& (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            f.post,
            f.g2,
            u,
        ))
        &&& (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            f.post,
            f.g2,
            u,
        ))
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1 && f.pre.threads[u].pc == f.pc);
            assert(mma_th_s2_inv(ctx, f.pre, f.g, u));
            if panel == 0 {
                assert(mma_s2_vfrag_ok(ctx, f.post, f.g2.th[u].iter, u, dh, k_blk, dp)) by {
                    reveal(mma_s2_vfrag_ok);
                    assert forall|ib: int, pn: int, hb: int|
                        0 <= ib < 2 && 0 <= pn < 2 && 0 <= hb
                            < 2 implies #[trigger] mma_s2_vfrag_cell(
                        ctx,
                        f.post,
                        f.g2.th[u].iter,
                        u,
                        dh,
                        k_blk,
                        dp,
                        ib,
                        pn,
                        hb,
                    ) by {
                        assert(mma_s2_vfrag_cell(
                            ctx,
                            f.pre,
                            f.g.th[u].iter,
                            u,
                            dh,
                            k_blk,
                            dp,
                            ib,
                            pn,
                            hb,
                        ));
                    }
                }
            }
            assert forall|k: int| 0 <= k < 4 implies {
                (pcs.stage2_pc as nat <= (#[trigger] f.post.threads[4 * (u / 4) + k]).pc
                    && f.post.threads[4 * (u / 4) + k].pc <= pcs.arrive_ce_pc as nat && f.g2.th[4
                    * (u / 4) + k].iter == f.g2.th[u].iter) ==> f.g2.th[4 * (u / 4)
                    + k].o_tile[0].p_bf16 == f.g2.th[u].o_tile[0].p_bf16 && f.g2.th[4 * (u / 4)
                    + k].o_tile[2].p_bf16 == f.g2.th[u].o_tile[2].p_bf16 && f.g2.th[4 * (u / 4)
                    + k].o_tile[0].m_new_ideal == f.g2.th[u].o_tile[0].m_new_ideal && f.g2.th[4 * (u
                    / 4) + k].o_tile[2].m_new_ideal == f.g2.th[u].o_tile[2].m_new_ideal
            } by {
                reveal(mma_update_s2_tile);
                let peer = 4 * (u / 4) + k;
                assert(f.post.threads[32 * f.gw + (peer - leader)].pc == f.pc + 1);
                assert(f.pre.threads[peer].pc == f.pc);
                assert(f.g2.th[peer].o_tile[0].p_bf16 == f.g.th[peer].o_tile[0].p_bf16
                    && f.g2.th[peer].o_tile[2].p_bf16 == f.g.th[peer].o_tile[2].p_bf16
                    && f.g2.th[peer].o_tile[0].m_new_ideal == f.g.th[peer].o_tile[0].m_new_ideal
                    && f.g2.th[peer].o_tile[2].m_new_ideal == f.g.th[peer].o_tile[2].m_new_ideal);
                assert(f.g2.th[u].o_tile[0].p_bf16 == f.g.th[u].o_tile[0].p_bf16
                    && f.g2.th[u].o_tile[2].p_bf16 == f.g.th[u].o_tile[2].p_bf16
                    && f.g2.th[u].o_tile[0].m_new_ideal == f.g.th[u].o_tile[0].m_new_ideal
                    && f.g2.th[u].o_tile[2].m_new_ideal == f.g.th[u].o_tile[2].m_new_ideal);
            }
            assert forall|oi: int| 0 <= oi < o_len implies {
                let before = f.g.th[u].o_tile[oi];
                let after = #[trigger] f.g2.th[u].o_tile[oi];
                &&& after.lo == before.lo && after.hi == before.hi
                &&& after.m_new == before.m_new && after.m_new_ideal == before.m_new_ideal
                &&& after.mass_next == before.mass_next && after.p_bf16 == before.p_bf16
            } by {
                reveal(mma_update_s2_tile);
                assert(f.post.threads[leader + lane].pc == f.pc + 1);
            }
            assert forall|si: int| 0 <= si < 16 implies {
                let r0: int = if si % 4 < 2 {
                    0
                } else {
                    2
                };
                #[trigger] f.g2.th[u].p_bf16[si] == f.g2.th[u].o_tile[r0].p_bf16[tc_s_col(
                    ctx,
                    u,
                    si,
                )]
            } by {
                let r0: int = if si % 4 < 2 {
                    0
                } else {
                    2
                };
                assert(f.g.th[u].p_bf16[si] == f.g.th[u].o_tile[r0].p_bf16[tc_s_col(ctx, u, si)]);
            }
            assert forall|oi: int| 0 <= oi < o_len implies {
                let r0: int = if (oi % 4) < 2 {
                    0
                } else {
                    2
                };
                let nd2 = mma_s2_oi_done(s2_pc, f.pc as int + 1, oi);
                let row = tc_o_row(ctx, u, oi);
                let col = tc_o_col(ctx, u, oi);
                let rv = ctx.row_vecs(row, col, f.g2.row_scores[row - ctx.q_cta_row0()]);
                let tile2 = #[trigger] f.g2.th[u].o_tile[oi];
                let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
                &&& tile2.m_new == f.g2.th[u].o_tile[r0].m_new && tile2.m_new_ideal
                    == f.g2.th[u].o_tile[r0].m_new_ideal
                &&& tile2.mass_next == f.g2.th[u].o_tile[r0].mass_next && tile2.p_bf16
                    == f.g2.th[u].o_tile[r0].p_bf16
                &&& spec_current_f(f.post.threads[u], o[oi]) == Ok(
                    tile2.num_words[nd2 as int] as int,
                )
                &&& ideal_reg(f.post.threads[u], iv1, o[oi]) == Some(
                    rv.samples().fold(0, tile2.lo + 16 * (nd2 as int), tile2.m_new_ideal).numerator,
                )
                &&& (row < ((f.g2.th[u].iter + 1) * 32) as int ==> (f.g2.th[u].o_acc[oi].mass_ge_one
                    && Storage::F32.decode(f.g2.th[u].o_acc[oi].m_word) == Storage::F32.decode(
                    tile2.m_new,
                )) || exists|j: int|
                    tile2.lo <= j < tile2.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                        rv.base.scores[j],
                    ) == Storage::F32.decode(tile2.m_new))
            } by {
                lemma_mma_s2_done_step(s2_pc, dh_n, f.pc as int, oi);
                assert(f.g.th[u].o_tile[oi].m_new == f.g.th[u].o_tile[if (oi % 4) < 2 {
                    0
                } else {
                    2
                }].m_new);
                let r0: int = if oi % 4 < 2 {
                    0
                } else {
                    2
                };
                assert(f.g2.th[u].o_tile[r0].m_new == f.g.th[u].o_tile[r0].m_new);
                assert(f.g2.th[u].o_tile[oi].m_new == f.g.th[u].o_tile[oi].m_new);
                if b0 <= oi < b0 + 4 {
                    assert(mma_s2_oi_done(s2_pc, f.pc as int + 1, oi) == (k_blk + 1) as nat);
                    lemma_lane_coverage(lane, oi - b0, 0);
                    assert(cd_coord(lane, oi - b0).0 < 16);
                    lemma_s2_mma_lane_oi_ok(ctx, f, info, (lane, oi));
                } else {
                    assert(f.g2.th[u].o_tile[oi] == f.g.th[u].o_tile[oi]);
                    assert(mma_s2_oi_done(s2_pc, f.pc as int + 1, oi) == mma_s2_oi_done(
                        s2_pc,
                        f.pc as int,
                        oi,
                    ));
                    assert(f.post.threads[u].f[o[oi].id as int]
                        == f.pre.threads[u].f[o[oi].id as int]);
                    assert(f.post.ideal_regs[u].get(o[oi].id) == f.pre.ideal_regs[u].get(o[oi].id));
                }
            }
        }
    }
}

} // verus!
