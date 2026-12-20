//! Unchanged-thread congruence lemmas for `tc_th_loop_ok` and
//! `lemma_tc_th_unchanged_ok` (split from `cta_inv_frame.rs`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_th::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Congruence of `tc_th_loop_s1_ok` for an unchanged thread `u`.
proof fn lemma_tc_th_loop_s1_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.global_ideal == pre.global_ideal && g2.th[u] == g.th[u],
        tc_th_loop_s1_ok(ctx, pre, g, u),
    ensures
        tc_th_loop_s1_ok(ctx, post, g2, u),
{
    hide(tc_o_row);
    hide(tc_s_col);
    assert(IdealValues { regs: post.ideal_regs[u], words: post.global_ideal } == IdealValues {
        regs: pre.ideal_regs[u],
        words: pre.global_ideal,
    });
}

/// Congruence of `tc_th_loop_scaled_ok` for an unchanged thread `u`.
proof fn lemma_tc_th_loop_scaled_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.threads[u] == pre.threads[u] && g2.th[u] == g.th[u] && g2.row_scores == g.row_scores,
        tc_th_loop_scaled_ok(ctx, pre, g, u),
    ensures
        tc_th_loop_scaled_ok(ctx, post, g2, u),
{
    hide(tc_o_row);
    hide(tc_s_col);
    let s_len = ctx.geo().s_reg_count() as int;
    assert forall|si: int| #![trigger g2.th[u].s_scaled[si]] 0 <= si < s_len implies {
        let row = tc_o_row(ctx, u, si);
        let j = (g2.th[u].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, u, si);
        &&& g2.th[u].s_scaled[si] == g2.row_scores[row - ctx.q_cta_row0()][j]
        &&& (post.threads[u].pc < (ctx.plan.pcs.rescale_pc + 8) as nat ==> spec_current_f(
            post.threads[u],
            ctx.plan.lp.s_regs@[si],
        ) == Ok(
            if j <= row {
                g2.th[u].s_scaled[si]
            } else {
                super::plan_loop_shared::TC_NEG_16 as int
            },
        ))
    } by {
        let row = tc_o_row(ctx, u, si);
        let j = (g.th[u].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, u, si);
        assert(g.th[u].s_scaled[si] == g.row_scores[row - ctx.q_cta_row0()][j]);
        if pre.threads[u].pc < (ctx.plan.pcs.rescale_pc + 8) as nat {
            assert(spec_current_f(pre.threads[u], ctx.plan.lp.s_regs@[si]) == Ok(
                if j <= row {
                    g.th[u].s_scaled[si]
                } else {
                    super::plan_loop_shared::TC_NEG_16 as int
                },
            ));
        }
    }
}

/// Congruence of `tc_th_loop_s2_ok` for an unchanged thread `u`.
proof fn lemma_tc_th_loop_s2_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && post.global_ideal == pre.global_ideal
            && g2.th[u] == g.th[u] && g2.row_scores == g.row_scores,
        tc_th_loop_s2_ok(ctx, pre, g, u),
    ensures
        tc_th_loop_s2_ok(ctx, post, g2, u),
{
    hide(tc_weight_ideal);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    assert(IdealValues { regs: post.ideal_regs[u], words: post.global_ideal } == IdealValues {
        regs: pre.ideal_regs[u],
        words: pre.global_ideal,
    });
}

/// Helper: congruence of `tc_th_loop_ok` for an unchanged thread `u`.
proof fn lemma_tc_th_loop_ok_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < ctx.n_threads() && ctx.geo().stages > 0,
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && g2.th[u] == g.th[u],
        post.global_ideal == pre.global_ideal && g2.row_scores == g.row_scores,
        forall|si: nat|
            si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable
                ==> g2.slots[si as int] == g.slots[si as int],
        tc_th_loop_ok(ctx, pre, g, u),
    ensures
        tc_th_loop_ok(ctx, post, g2, u),
{
    hide(tc_th_loop_s1_ok);
    hide(tc_th_loop_scaled_ok);
    hide(tc_th_loop_s2_ok);
    let upc = post.threads[u].pc;
    let pcs = ctx.plan.pcs;
    let geo = ctx.geo();
    if upc >= pcs.stage1_pc as nat && upc < pcs.arrive_ce_pc as nat {
        let cs = tc_c_slot(geo.stages as nat, g.th[u].iter);
        assert(cs < geo.stages && g.slots[cs as int] is Readable);
        assert(g2.slots[cs as int] == g.slots[cs as int]);
    }
    if upc >= (if geo.backend == TcBackend::Wgmma {
        pcs.arrive_ce_pc
    } else {
        pcs.scale_pc
    }) as nat && upc < pcs.max_shfl0_pc as nat {
        lemma_tc_th_loop_s1_cong(ctx, pre, post, g, g2, u);
    }
    if upc >= pcs.max_shfl0_pc as nat && upc < pcs.ex2_pc as nat {
        lemma_tc_th_loop_scaled_cong(ctx, pre, post, g, g2, u);
    }
    if upc >= pcs.stage2_pc as nat && upc < pcs.advance_pc as nat {
        lemma_tc_th_loop_s2_cong(ctx, pre, post, g, g2, u);
    }
}

/// Reusable congruence lemma for any thread `u` whose thread state and ghost entry are unchanged.
pub proof fn lemma_tc_th_unchanged_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < ctx.n_threads() && ctx.geo().stages > 0,
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && g2.th[u] == g.th[u],
        post.global_ideal == pre.global_ideal && g2.epi == g.epi && g2.row_scores == g.row_scores,
        (u == 0 && pre.threads[0].pc == (ctx.pm.init_if_pc + 1) as nat ==> g2.q_phase == g.q_phase),
        (!(g.q_phase is Uninit) ==> !(g2.q_phase is Uninit)),
        (g.q_phase is ReusedForO ==> g2.q_phase is ReusedForO),
        forall|si: nat|
            si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable
                ==> g2.slots[si as int] == g.slots[si as int],
        ({
            let upc = pre.threads[u].pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, pre, g, u)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, pre, g, u) && tc_th_loop_ok(ctx, pre, g, u)
            } else {
                tc_th_persist_ok(ctx, pre, g, u) && tc_th_epi_ok(ctx, pre, g, u)
            }
        }),
    ensures
        ({
            let upc = post.threads[u].pc;
            if upc < ctx.plan.pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, u)
            } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
            } else {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
            }
        }),
{
    let upc = post.threads[u].pc;
    let pcs = ctx.plan.pcs;
    if upc < pcs.loop_hdr_pc as nat {
        assert(tc_th_prologue_ok(ctx, post, g2, u));
    } else {
        assert(tc_th_persist_ok(ctx, post, g2, u)) by {
            let o_len = ctx.geo().o_reg_count() as int;
            assert forall|oi: int| #![trigger g2.th[u].o_acc[oi]] 0 <= oi < o_len implies {
                let row = tc_o_row(ctx, u, oi);
                let col = tc_o_col(ctx, u, oi);
                let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
                let acc = g2.th[u].o_acc[oi];
                let done_iters: int = if upc >= pcs.advance_pc as nat && upc
                    < pcs.loop_exit_pc as nat {
                    (g2.th[u].iter + 1) as int
                } else {
                    g2.th[u].iter as int
                };
                &&& acc.t == done_iters && acc.k_done == done_iters * (ctx.geo().bc as int)
                &&& (row < done_iters * (ctx.geo().bc as int) ==> acc.mass_ge_one)
                &&& super::types::tc_online_acc_inv(rv, acc)
                &&& (upc < (pcs.rescale_pc + 8) as nat || ((pcs.advance_pc as nat) <= upc && upc
                    <= (pcs.loop_exit_pc as nat)) ==> {
                    let m_r = if (oi % 4) < 2 {
                        ctx.plan.regs.m0
                    } else {
                        ctx.plan.regs.m1
                    };
                    let l_r = if (oi % 4) < 2 {
                        ctx.plan.regs.l0
                    } else {
                        ctx.plan.regs.l1
                    };
                    let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
                    let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
                    &&& spec_current_f(post.threads[u], m_r) == Ok(acc.m_word)
                    &&& spec_current_f(post.threads[u], l_r) == Ok(acc.mass_word)
                    &&& spec_current_f(post.threads[u], ctx.plan.regs.o_regs@[oi]) == Ok(
                        acc.num_word,
                    )
                    &&& ideal_reg(post.threads[u], iv, m_r) == Some(acc.m_ideal)
                    &&& ideal_reg(post.threads[u], iv, l_r) == Some(fold.mass)
                    &&& ideal_reg(post.threads[u], iv, ctx.plan.regs.o_regs@[oi]) == Some(
                        fold.numerator,
                    )
                })
            } by {
                assert(g2.th[u].o_acc[oi] == g.th[u].o_acc[oi]);
            }
        }
        if upc < pcs.loop_exit_pc as nat {
            lemma_tc_th_loop_ok_cong(ctx, pre, post, g, g2, u);
        } else {
            assert(tc_th_epi_ok(ctx, post, g2, u)) by {
                let o_len = ctx.geo().o_reg_count() as int;
                if upc >= pcs.epi_bar0_pc as nat {
                    assert forall|oi: int|
                        #![trigger g2.th[u].o_norm_f32[oi]]
                        0 <= oi < o_len implies {
                        let row = tc_o_row(ctx, u, oi);
                        let col = tc_o_col(ctx, u, oi);
                        let q = g2.th[u].o_norm_f32[oi];
                        let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
                        &&& spec_current_f(post.threads[u], ctx.plan.regs.o_regs@[oi]) == Ok(q)
                        &&& ideal_reg(post.threads[u], iv, ctx.plan.regs.o_regs@[oi]) == Some(
                            tc_out_ideal(ctx, row, col),
                        )
                        &&& verimath_model::opspec::Storage::F32.finite(q)
                        &&& verikernel_model::hardware::scalar::packed::castable(q)
                        &&& (forall|b: int| #[trigger]
                            verikernel_model::hardware::scalar::cvt_rn_bf16_f32(
                                ctx.l.target_arch,
                                q,
                            ).allows(b) ==> 0 <= b < 65536 && tc_out_bf16_ok(
                                ctx,
                                row,
                                col,
                                b as u16,
                            ))
                    } by {
                        assert(g2.th[u].o_norm_f32[oi] == g.th[u].o_norm_f32[oi]);
                    }
                }
            }
        }
    }
}

} // verus!
