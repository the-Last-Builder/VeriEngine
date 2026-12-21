//! Blackwell Stage-1 MmaS1 post-step local and thread invariant reassembly.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_s1_step_lane::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::error_s1_const::*;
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
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Post-step `tc_mma_local_inv` reassembly for one Stage-1 `MmaS1` warp step.
#[verifier::rlimit(60)]
pub proof fn lemma_s1_mma_post_local(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int),  // (dh, ks, panel)
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        tc_inv_shapes(ctx, f.post, f.g2),
        mma_global_inv(ctx, f.post, f.g2),
        0 <= f.gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && 0 <= info.1
            < 4 && 0 <= info.2 < 4,
        f.pc as int == mma_s1_mma_pc(ctx.plan.pcs.stage1_pc as int, info.0, info.1, info.2),
        ({
            let (dh, ks, panel) = info;
            let leader = 32 * f.gw;
            let p0 = 4 * panel;
            let nd = (4 * dh + ks) as nat;
            let s = ctx.plan.lp.s_regs@;
            let inst = ctx.lines()[f.pc as int]->Inst_inst;
            let w_pre = f.pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(f.pre, f.gw);
            let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
            let r = r_bank(w_pre);
            let fbank = f_bank(w_pre);
            let arch = ctx.members()[leader].target_arch;
            let ord = f.pre.mma_ordinal[f.gw];
            &&& f.post.global_ideal == f.pre.global_ideal
            &&& (forall|u: int|
                0 <= u < 128 && !(leader <= u < leader + 32) ==> {
                    let pcu = (#[trigger] f.post.threads[u]).pc;
                    (ctx.plan.pcs.stage1_pc as nat <= pcu && pcu <= ctx.plan.pcs.after_s1_pc as nat
                        ==> mma_th_s1_inv(ctx, f.post, f.g2, u)) && (ctx.plan.pcs.stage2_pc as nat
                        <= pcu && pcu <= ctx.plan.pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
                        ctx,
                        f.post,
                        f.g2,
                        u,
                    ))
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
                    &&& f.g2.th[u].iter == f.g.th[u].iter
                    &&& mma_sync_f_frame(f.pre, f.post, u, [s[p0], s[p0 + 1], s[p0 + 2], s[p0 + 3]])
                    &&& (forall|i: int|
                        0 <= i < 4 ==> {
                            let (row, col) = #[trigger] cd_coord(lane, i);
                            let dot = mma_dot(inst, r, fbank, row, col);
                            let word = resolve_bf16_dot(
                                dot,
                                arch,
                                (ctx.svc.mma_choices)(ctx.c, f.gw, ord, row, col),
                            )->Some_0;
                            &&& spec_current_f(th1, s[p0 + i]) == Ok(word as int)
                            &&& ideal_reg(th1, iv1, s[p0 + i]) == Some(
                                product::ideal_dot(inst, w_ws, w_packed, row, col),
                            )
                        })
                    &&& f.g2.th[u].s1_dots.len() == 16
                    &&& (forall|si: int|
                        0 <= si < 16 ==> (#[trigger] f.g2.th[u].s1_dots[si]) == (if p0 <= si < p0
                            + 4 {
                            let ic = si - p0;
                            let (row_loc, col_loc) = cd_coord(lane, ic);
                            let dot = mma_dot(inst, r, fbank, row_loc, col_loc);
                            let ch_val = (ctx.svc.mma_choices)(ctx.c, f.gw, ord, row_loc, col_loc);
                            let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
                            mma_extend_s1_chain(f.g.th[u].s1_dots[si], nd, dot, ch_val, out_w)
                        } else {
                            f.g.th[u].s1_dots[si]
                        }))
                })
        }),
    ensures
        tc_mma_local_inv(ctx, f.post, f.g2),
{
    hide(mma_dot);
    hide(product::ideal_dot);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(mma_s1_si_done);
    hide(mma_extend_s1_chain);
    hide(s1_prod_cut);
    hide(tc_o_row);
    hide(tc_s_col);
    hide(cd_coord);
    hide(bf16_half);
    let (dh, ks, panel) = info;
    let leader = 32 * f.gw;
    let p0 = 4 * panel;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let s = ctx.plan.lp.s_regs@;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] f.pre.threads[leader + lane]).pc
        == f.pc by {
        assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
    }
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s1_inv);
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] f.post.threads[u]).pc;
        &&& (ctx.plan.pcs.stage1_pc as nat <= pcu && pcu <= ctx.plan.pcs.after_s1_pc as nat
            ==> mma_th_s1_inv(ctx, f.post, f.g2, u))
        &&& (ctx.plan.pcs.stage2_pc as nat <= pcu && pcu <= ctx.plan.pcs.arrive_ce_pc as nat
            ==> mma_th_s2_inv(ctx, f.post, f.g2, u))
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
            assert(f.pre.threads[u].pc == f.pc);
            assert(mma_th_s1_inv(ctx, f.pre, f.g, u));
            assert(mma_s1_afrag_ok(ctx, f.post, u, dh, ks)) by {
                reveal(mma_s1_afrag_ok);
                assert forall|ia: int, ha: int|
                    0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
                    ctx,
                    f.post,
                    u,
                    dh,
                    ks,
                    ia,
                    ha,
                ) by {
                    assert(mma_s1_afrag_cell(ctx, f.pre, u, dh, ks, ia, ha));
                }
            }
            if panel == 0 || panel == 2 {
                let hk = panel / 2;
                assert(mma_s1_bfrag_ok(ctx, f.post, f.g2.th[u].iter, u, dh, ks, hk)) by {
                    reveal(mma_s1_bfrag_ok);
                    assert forall|ib: int, bh: int, hb: int|
                        0 <= ib < 2 && 0 <= bh < 2 && 0 <= hb
                            < 2 implies #[trigger] mma_s1_bfrag_cell(
                        ctx,
                        f.post,
                        f.g2.th[u].iter,
                        u,
                        dh,
                        ks,
                        hk,
                        ib,
                        bh,
                        hb,
                    ) by {
                        assert(mma_s1_bfrag_cell(
                            ctx,
                            f.pre,
                            f.g.th[u].iter,
                            u,
                            dh,
                            ks,
                            hk,
                            ib,
                            bh,
                            hb,
                        ));
                    }
                }
            }
            assert forall|si: int| 0 <= si < 16 implies {
                let sri = #[trigger] s[si];
                let nd2 = mma_s1_si_done(s1_pc, dh_n, f.pc as int + 1, si);
                let row = tc_o_row(ctx, u, si);
                let j = (f.g2.th[u].iter as int) * 32 + tc_s_col(ctx, u, si);
                let ch2 = f.g2.th[u].s1_dots[si];
                &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, nd2)
                &&& (forall|d: int|
                    0 <= d < (16 * nd2) as int ==> ch2.q[d] == ctx.q_half(row, d) && ch2.k[d]
                        == ctx.k_half(j, d))
                &&& spec_current_f(f.post.threads[u], sri) == Ok(ch2.words[nd2 as int] as int)
                &&& ideal_reg(
                    f.post.threads[u],
                    IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal },
                    sri,
                ) == Some(quantity::sum_cuts(16 * nd2, s1_prod_cut(ch2.q, ch2.k)))
            } by {
                lemma_mma_s1_done_step(s1_pc, dh_n, f.pc as int, si);
                if p0 <= si < p0 + 4 {
                    lemma_lane_coverage(lane, si - p0, 0);
                    assert(cd_coord(lane, si - p0).0 < 16);
                    lemma_s1_mma_lane_si_ok(ctx, f, info, (lane, si));
                } else {
                    assert(f.post.threads[u].f[s[si].id as int]
                        == f.pre.threads[u].f[s[si].id as int]);
                    assert(f.post.ideal_regs[u].get(s[si].id) == f.pre.ideal_regs[u].get(s[si].id));
                }
            }
        }
    }
}

/// Post-step `tc_inv_threads` preservation (including `after_s1_pc` exact `Cut::point(row_dot)` exit).
pub proof fn lemma_s1_mma_post_threads(ctx: TcCtaCtx, f: MmaWarpFrame, p0: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_shapes(ctx, f.post, f.g2),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.post, f.g2),
        0 <= f.gw < 4 && (p0 == 0 || p0 == 4 || p0 == 8 || p0 == 12),
        mma_in_s1(ctx.plan.pcs, f.pc),
        ({
            let leader = 32 * f.gw;
            let pcs = ctx.plan.pcs;
            let s = ctx.plan.lp.s_regs@;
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
                    &&& th0.pc == f.pc && th1.pc == f.pc + 1 && spec_same_register_shape(th0, th1)
                    &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
                    &&& f.g2.th[u].iter == f.g.th[u].iter && f.g2.th[u].q_waited
                        == f.g.th[u].q_waited
                    &&& f.g2.th[u].slot_laps == f.g.th[u].slot_laps && f.g2.th[u].o_acc
                        == f.g.th[u].o_acc
                    &&& mma_sync_f_frame(f.pre, f.post, u, [s[p0], s[p0 + 1], s[p0 + 2], s[p0 + 3]])
                })
        }),
    ensures
        tc_inv_threads(ctx, f.post, f.g2),
{
    hide(tc_th_prologue_ok);
    hide(tc_th_epi_ok);
    hide(TcCtaCtx::row_vecs);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::row_dot);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_o_row);
    hide(tc_s_col);
    hide(tc_o_col);
    hide(mma_s1_si_done);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let leader = 32 * f.gw;
    let s = ctx.plan.lp.s_regs@;
    let o = ctx.plan.regs.o_regs@;
    let regs = &ctx.plan.regs;
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] f.post.threads[u]).pc;
        if pcu < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, f.post, f.g2, u)
        } else if pcu < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_loop_ok(ctx, f.post, f.g2, u)
        } else {
            tc_th_persist_ok(ctx, f.post, f.g2, u) && tc_th_epi_ok(ctx, f.post, f.g2, u)
        }
    } by {
        if leader <= u < leader + 32 {
            let lane = u - leader;
            assert(f.post.threads[32 * f.gw + lane].pc == f.pc + 1);
            assert(f.pre.threads[u].pc == f.pc);
            assert(tc_th_persist_ok(ctx, f.pre, f.g, u));
            assert(tc_th_loop_ok(ctx, f.pre, f.g, u));
            assert(f.g.th[u].o_acc[0].t == f.g.th[u].iter as int && f.g.th[u].o_acc[2].t
                == f.g.th[u].iter as int);
            assert(f.post.threads[u].f[regs.m0.id as int] == f.pre.threads[u].f[regs.m0.id as int]
                && f.post.threads[u].f[regs.m1.id as int] == f.pre.threads[u].f[regs.m1.id as int]
                && f.post.threads[u].f[regs.l0.id as int] == f.pre.threads[u].f[regs.l0.id as int]
                && f.post.threads[u].f[regs.l1.id as int] == f.pre.threads[u].f[regs.l1.id as int]
                && f.post.ideal_regs[u].get(regs.m0.id) == f.pre.ideal_regs[u].get(regs.m0.id)
                && f.post.ideal_regs[u].get(regs.m1.id) == f.pre.ideal_regs[u].get(regs.m1.id)
                && f.post.ideal_regs[u].get(regs.l0.id) == f.pre.ideal_regs[u].get(regs.l0.id)
                && f.post.ideal_regs[u].get(regs.l1.id) == f.pre.ideal_regs[u].get(regs.l1.id));
            assert forall|oi: int| 0 <= oi < o.len() implies {
                let _ = #[trigger] f.g2.th[u].o_acc[oi];
                spec_current_f(f.post.threads[u], o[oi]) == spec_current_f(f.pre.threads[u], o[oi])
                    && f.post.ideal_regs[u].get(o[oi].id) == f.pre.ideal_regs[u].get(o[oi].id)
            } by {
                assert(f.post.threads[u].f[o[oi].id as int] == f.pre.threads[u].f[o[oi].id as int]);
            }
            if f.pc + 1 == ctx.plan.pcs.after_s1_pc as nat {
                reveal(tc_mma_local_inv);
                reveal(mma_th_s1_inv);
                reveal(mma_s1_si_done);
                reveal(TcCtaCtx::row_dot);
                assert(mma_th_s1_inv(ctx, f.post, f.g2, u));
                let s1_steps = (ctx.geo().feat_dim / 16) as nat;
                assert forall|si: int| 0 <= si < 16 implies {
                    let row = tc_o_row(ctx, u, si);
                    let j = (f.g2.th[u].iter * 32) as int + tc_s_col(ctx, u, si);
                    let ch = #[trigger] f.g2.th[u].s1_dots[si];
                    &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch, s1_steps)
                    &&& (forall|d: int|
                        0 <= d < ctx.geo().feat_dim as int ==> ch.q[d] == ctx.q_half(row, d)
                            && ch.k[d] == ctx.k_half(j, d))
                    &&& spec_current_f(f.post.threads[u], s[si]) == Ok(
                        ch.words[s1_steps as int] as int,
                    )
                    &&& ideal_reg(
                        f.post.threads[u],
                        IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal },
                        s[si],
                    ) == Some(Cut::point(ctx.row_dot(row, j)))
                } by {
                    reveal(s1_chain_valid);
                    assert(s[si].id < ctx.p.reg_f_count);
                    assert(mma_s1_si_done(
                        ctx.plan.pcs.stage1_pc as int,
                        ctx.geo().d_halves as int,
                        f.pc as int + 1,
                        si,
                    ) == s1_steps);
                    lemma_s1_row_col_bounds(ctx, u, f.g2.th[u].iter, si);
                    let row = tc_o_row(ctx, u, si);
                    let j = (f.g2.th[u].iter * 32) as int + tc_s_col(ctx, u, si);
                    lemma_s1_sum_cuts_eq_flat_dot(
                        ctx,
                        f.g2.th[u].s1_dots[si].q,
                        f.g2.th[u].s1_dots[si].k,
                        row,
                        j,
                        ctx.geo().feat_dim as nat,
                    );
                }
                assert(tc_th_loop_s1_ok(ctx, f.post, f.g2, u));
            }
        }
    }
}

} // verus!
