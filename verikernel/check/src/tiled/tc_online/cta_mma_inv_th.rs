//! Blackwell per-thread Stage-1 and Stage-2 local invariant framing helpers.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_mma_inv_pred::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_rescaling_aux::*;
use super::error_s1::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Preserve `mma_th_s1_inv(ctx, post, g2, t)` when thread `t`'s state/ghost is unchanged.
pub proof fn lemma_mma_th_s1_inv_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && pre.packed_regs.len()
            == 128 && post.packed_regs.len() == 128 && g.th.len() == 128 && g2.th.len() == 128,
        post.threads[t] == pre.threads[t],
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        g2.th[t] == g.th[t],
        mma_th_s1_inv(ctx, pre, g, t),
    ensures
        mma_th_s1_inv(ctx, post, g2, t),
{
    lemma_mma_ctx_facts(ctx);
    reveal(mma_th_s1_inv);
    let pc = post.threads[t].pc as int;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let iv0 = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let iv1 = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    if pc < s1_pc + 16 {
        assert forall|si: int| 0 <= si < pc - s1_pc implies {
            let sr = #[trigger] ctx.plan.lp.s_regs@[si];
            spec_current_f(post.threads[t], sr) == Ok(0) && ideal_reg(post.threads[t], iv1, sr)
                == Some(Cut::point(0real))
        } by {
            let sr = ctx.plan.lp.s_regs@[si];
            assert(ideal_reg(post.threads[t], iv1, sr) == ideal_reg(pre.threads[t], iv0, sr));
        }
    } else {
        assert forall|si: int| 0 <= si < 16 implies {
            let sr = #[trigger] ctx.plan.lp.s_regs@[si];
            let nd = mma_s1_si_done(s1_pc, dh_n, pc, si);
            let row = tc_o_row(ctx, t, si);
            let j = (g2.th[t].iter as int) * 32 + tc_s_col(ctx, t, si);
            let ch = g2.th[t].s1_dots[si];
            &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch, nd)
            &&& (forall|d: int|
                0 <= d < (16 * nd) as int ==> ch.q[d] == ctx.q_half(row, d) && ch.k[d]
                    == ctx.k_half(j, d))
            &&& spec_current_f(post.threads[t], sr) == Ok(ch.words[nd as int] as int)
            &&& ideal_reg(post.threads[t], iv1, sr) == Some(
                quantity::sum_cuts(16 * nd, s1_prod_cut(ch.q, ch.k)),
            )
        } by {
            let sr = ctx.plan.lp.s_regs@[si];
            assert(ideal_reg(post.threads[t], iv1, sr) == ideal_reg(pre.threads[t], iv0, sr));
        }
    }
    if pc >= s1_pc + 16 && pc < ctx.plan.pcs.after_s1_pc as int && !(dh_n == 2 && (pc == s1_pc + 123
        || pc == s1_pc + 124)) {
        let dh = if pc < s1_pc + 123 {
            0
        } else {
            1
        };
        let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
        let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
        let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
        let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
        if pc > q_swz + 6 {
            assert(mma_s1_afrag_ok(ctx, post, t, dh, ks)) by {
                reveal(mma_s1_afrag_ok);
                assert forall|ia: int, ha: int|
                    0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
                    ctx,
                    post,
                    t,
                    dh,
                    ks,
                    ia,
                    ha,
                ) by {
                    assert(mma_s1_afrag_cell(ctx, pre, t, dh, ks, ia, ha));
                }
            }
        }
        if bp0 + 7 <= pc <= bp0 + 8 {
            assert(mma_s1_bfrag_ok(ctx, post, g2.th[t].iter, t, dh, ks, 0)) by {
                reveal(mma_s1_bfrag_ok);
                assert forall|ib: int, bh: int, hb: int|
                    0 <= ib < 2 && 0 <= bh < 2 && 0 <= hb < 2 implies #[trigger] mma_s1_bfrag_cell(
                    ctx,
                    post,
                    g2.th[t].iter,
                    t,
                    dh,
                    ks,
                    0,
                    ib,
                    bh,
                    hb,
                ) by {
                    assert(mma_s1_bfrag_cell(ctx, pre, g.th[t].iter, t, dh, ks, 0, ib, bh, hb));
                }
            }
        }
        if bp1 + 8 <= pc <= bp1 + 9 {
            assert(mma_s1_bfrag_ok(ctx, post, g2.th[t].iter, t, dh, ks, 1)) by {
                reveal(mma_s1_bfrag_ok);
                assert forall|ib: int, bh: int, hb: int|
                    0 <= ib < 2 && 0 <= bh < 2 && 0 <= hb < 2 implies #[trigger] mma_s1_bfrag_cell(
                    ctx,
                    post,
                    g2.th[t].iter,
                    t,
                    dh,
                    ks,
                    1,
                    ib,
                    bh,
                    hb,
                ) by {
                    assert(mma_s1_bfrag_cell(ctx, pre, g.th[t].iter, t, dh, ks, 1, ib, bh, hb));
                }
            }
        }
    }
}

/// Preserve `mma_th_s2_inv(ctx, post, g2, t)` when thread `t`'s state/ghost is unchanged.
pub proof fn lemma_mma_th_s2_inv_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && pre.packed_regs.len()
            == 128 && post.packed_regs.len() == 128 && g.th.len() == 128 && g2.th.len() == 128
            && g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat
            && tile_scores_unchanged(ctx, g, g2, t),
        post.threads[t] == pre.threads[t],
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        g2.th[t] == g.th[t],
        match g2.slots[tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter) as int] {
            TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter && !arrived[t],
            _ => false,
        },
        forall|k: int|
            0 <= k < 4 ==> {
                (ctx.plan.pcs.stage2_pc as nat <= (#[trigger] post.threads[4 * (t / 4) + k]).pc
                    && post.threads[4 * (t / 4) + k].pc <= ctx.plan.pcs.arrive_ce_pc as nat
                    && g2.th[4 * (t / 4) + k].iter == g2.th[t].iter) ==> g2.th[4 * (t / 4)
                    + k].o_tile[0].p_bf16 == g2.th[t].o_tile[0].p_bf16 && g2.th[4 * (t / 4)
                    + k].o_tile[2].p_bf16 == g2.th[t].o_tile[2].p_bf16 && g2.th[4 * (t / 4)
                    + k].o_tile[0].m_new_ideal == g2.th[t].o_tile[0].m_new_ideal && g2.th[4 * (t
                    / 4) + k].o_tile[2].m_new_ideal == g2.th[t].o_tile[2].m_new_ideal
            },
        mma_th_s2_inv(ctx, pre, g, t),
    ensures
        mma_th_s2_inv(ctx, post, g2, t),
{
    lemma_mma_ctx_facts(ctx);
    reveal(mma_th_s2_inv);
    let geo = ctx.geo();
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = geo.d_halves as int;
    let pc = post.threads[t].pc as int;
    assert(mma_s2_entry_ok(ctx, post, g2, t)) by {
        reveal(mma_s2_entry_ok);
        assert forall|oi: int| 0 <= oi < geo.o_reg_count() as int implies {
            let r0: int = if (oi % 4) < 2 {
                0
            } else {
                2
            };
            let nd = mma_s2_oi_done(s2_pc, pc, oi);
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
            let tile = #[trigger] g2.th[t].o_tile[oi];
            let iv1 = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            &&& tile.m_new == g2.th[t].o_tile[r0].m_new && tile.m_new_ideal
                == g2.th[t].o_tile[r0].m_new_ideal
            &&& tile.mass_next == g2.th[t].o_tile[r0].mass_next && tile.p_bf16
                == g2.th[t].o_tile[r0].p_bf16
            &&& spec_current_f(post.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(
                tile.num_words[nd as int] as int,
            )
            &&& ideal_reg(post.threads[t], iv1, ctx.plan.regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile.lo + 16 * (nd as int), tile.m_new_ideal).numerator,
            )
            &&& (row < ((g2.th[t].iter + 1) * 32) as int ==> (g2.th[t].o_acc[oi].mass_ge_one
                && Storage::F32.decode(g2.th[t].o_acc[oi].m_word) == Storage::F32.decode(
                tile.m_new,
            )) || exists|j: int|
                tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                    rv.base.scores[j],
                ) == Storage::F32.decode(tile.m_new))
        } by {
            assert(g.th[t].o_tile[oi] == g2.th[t].o_tile[oi]);
            let iv0 = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            let iv1 = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            assert(ideal_reg(post.threads[t], iv1, ctx.plan.regs.o_regs@[oi]) == ideal_reg(
                pre.threads[t],
                iv0,
                ctx.plan.regs.o_regs@[oi],
            ));
        }
    }
    if pc < ctx.plan.pcs.arrive_ce_pc as int && !(dh_n == 2 && pc == s2_pc + 79) {
        let dh = if pc < s2_pc + 79 {
            0
        } else {
            1
        };
        let h_base = if dh == 0 {
            s2_pc
        } else {
            s2_pc + 80
        };
        let k_blk = if pc < h_base + 39 {
            0
        } else {
            1
        };
        let dp_base = mma_s2_dp_base(s2_pc, dh, k_blk);
        if pc >= dp_base {
            let dp = mma_s2_dp_of(dp_base, pc);
            let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
            if swz_pc + 7 <= pc <= swz_pc + 8 {
                assert(mma_s2_vfrag_ok(ctx, post, g2.th[t].iter, t, dh, k_blk, dp)) by {
                    reveal(mma_s2_vfrag_ok);
                    assert forall|ib: int, panel: int, hb: int|
                        0 <= ib < 2 && 0 <= panel < 2 && 0 <= hb
                            < 2 implies #[trigger] mma_s2_vfrag_cell(
                        ctx,
                        post,
                        g2.th[t].iter,
                        t,
                        dh,
                        k_blk,
                        dp,
                        ib,
                        panel,
                        hb,
                    ) by {
                        assert(mma_s2_vfrag_cell(
                            ctx,
                            pre,
                            g.th[t].iter,
                            t,
                            dh,
                            k_blk,
                            dp,
                            ib,
                            panel,
                            hb,
                        ));
                    }
                }
            }
        }
    }
}

} // verus!
