//! Isolated per-phase unchanged-thread framing lemmas for `tc_inv_threads`
//! (keeps prologue, persist, loop, and epilogue clauses decoupled for Z3).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_plan::*;
use super::plan_types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated unchanged-thread frame for `tc_th_prologue_ok`.
proof fn lemma_tc_th_prologue_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && g.th.len() == 128
            && g2.th.len() == 128,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u] && g2.th[u]
            == g.th[u] && g2.q_phase == g.q_phase,
        tc_th_prologue_ok(ctx, pre, g, u),
    ensures
        tc_th_prologue_ok(ctx, post, g2, u),
{
}

/// Isolated unchanged-thread frame for `tc_th_persist_ok`.
proof fn lemma_tc_th_persist_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && g.th.len() == 128
            && g2.th.len() == 128,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.global_ideal == pre.global_ideal && g2.th[u] == g.th[u] && g2.row_scores
            == g.row_scores,
        tc_th_persist_ok(ctx, pre, g, u),
    ensures
        tc_th_persist_ok(ctx, post, g2, u),
{
}

/// Isolated unchanged-thread frame for `tc_th_loop_ok` (allows Readable arrival update on `u2 != u`).
proof fn lemma_tc_th_loop_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= u < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && pre.packed_regs.len()
            == 128 && post.packed_regs.len() == 128 && g.th.len() == 128 && g2.th.len() == 128
            && g.slots.len() == ctx.geo().stages as nat && g2.slots.len()
            == ctx.geo().stages as nat,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && post.global_ideal == pre.global_ideal
            && g2.th[u] == g.th[u] && g2.row_scores == g.row_scores,
        ctx.geo().stages >= 2,
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[u].iter) as int;
            let pcs = ctx.plan.pcs;
            let pcu = pre.threads[u].pc;
            !(pcs.stage1_pc as nat <= pcu && pcu < pcs.arrive_ce_pc as nat) || g2.slots[cs]
                == g.slots[cs] || (g2.slots[cs] is Readable && g2.slots[cs]->Readable_iter
                == g2.th[u].iter && g2.slots[cs]->Readable_arrived.len() == 128
                && !g2.slots[cs]->Readable_arrived[u])
        }),
        tc_th_loop_ok(ctx, pre, g, u),
    ensures
        tc_th_loop_ok(ctx, post, g2, u),
{
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::row_dot);
    hide(TcCtaCtx::row_vecs);
    hide(tc_weight_ideal);
    lemma_mma_ctx_facts(ctx);
    let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[u].iter) as int;
    let pcs = ctx.plan.pcs;
    let th = post.threads[u];
    let iv0 = IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal };
    let iv1 = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
    assert(iv1 == iv0);
    if th.pc >= pcs.stage1_pc as nat && th.pc < pcs.arrive_ce_pc as nat {
        match g2.slots[cs] {
            TcSlotPhase::Readable { iter: sit, arrived, .. } => {
                assert(sit == g2.th[u].iter && !arrived[u]);
            },
            _ => {
                assert(false);
            },
        }
    }
    if th.pc >= pcs.scale_pc as nat && th.pc < pcs.max_shfl0_pc as nat {
        assert forall|si: int| 0 <= si < 16 implies #[trigger] g2.th[u].s1_dots[si]
            == g.th[u].s1_dots[si] && ideal_reg(th, iv1, ctx.plan.lp.s_regs@[si]) == ideal_reg(
            pre.threads[u],
            iv0,
            ctx.plan.lp.s_regs@[si],
        ) by {}
    }
    if th.pc >= pcs.max_shfl0_pc as nat && th.pc < pcs.ex2_pc as nat {
        assert forall|si: int| 0 <= si < 16 implies #[trigger] g2.th[u].s_scaled[si]
            == g.th[u].s_scaled[si] by {}
    }
    if th.pc >= pcs.stage2_pc as nat && th.pc < pcs.advance_pc as nat {
        assert forall|r: int| 0 <= r < 8 implies {
            let pr = #[trigger] ctx.plan.lp.lsc@[r];
            spec_current_r(th, pr) == spec_current_r(pre.threads[u], pr) && post.packed_regs[u].get(
                (pr.id, 0int),
            ) == pre.packed_regs[u].get((pr.id, 0int)) && post.packed_regs[u].get((pr.id, 1int))
                == pre.packed_regs[u].get((pr.id, 1int))
        } by {}
        assert forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() as int implies #[trigger] g2.th[u].o_tile[oi]
            == g.th[u].o_tile[oi] && ideal_reg(th, iv1, ctx.plan.regs.o_regs@[oi]) == ideal_reg(
            pre.threads[u],
            iv0,
            ctx.plan.regs.o_regs@[oi],
        ) by {}
    }
}

/// Isolated unchanged-thread frame for `tc_th_epi_ok`.
proof fn lemma_tc_th_epi_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        0 <= u < 128 && pre.threads.len() == 128 && post.threads.len() == 128
            && pre.ideal_regs.len() == 128 && post.ideal_regs.len() == 128 && g.th.len() == 128
            && g2.th.len() == 128,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.global_ideal == pre.global_ideal && g2.th[u] == g.th[u] && g2.row_scores
            == g.row_scores && g2.q_phase == g.q_phase && g2.epi == g.epi,
        tc_th_epi_ok(ctx, pre, g, u),
    ensures
        tc_th_epi_ok(ctx, post, g2, u),
{
}

/// Combined unchanged-thread dispatcher preventing Z3 from unfolding all 4 thread clauses together.
pub proof fn lemma_tc_th_unchanged(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        0 <= u < 128 && post.threads.len() == 128 && post.ideal_regs.len() == 128
            && post.packed_regs.len() == 128 && g2.th.len() == 128 && g2.slots.len()
            == ctx.geo().stages as nat && ctx.geo().stages >= 2,
        post.threads[u] == pre.threads[u] && post.ideal_regs[u] == pre.ideal_regs[u]
            && post.packed_regs[u] == pre.packed_regs[u] && post.global_ideal == pre.global_ideal
            && g2.th[u] == g.th[u] && g2.row_scores == g.row_scores && g2.q_phase == g.q_phase
            && g2.epi == g.epi,
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[u].iter) as int;
            let pcs = ctx.plan.pcs;
            let pcu = pre.threads[u].pc;
            !(pcs.stage1_pc as nat <= pcu && pcu < pcs.arrive_ce_pc as nat) || g2.slots[cs]
                == g.slots[cs] || (g2.slots[cs] is Readable && g2.slots[cs]->Readable_iter
                == g2.th[u].iter && g2.slots[cs]->Readable_arrived.len() == 128
                && !g2.slots[cs]->Readable_arrived[u])
        }),
    ensures
        ({
            let pc = post.threads[u].pc;
            let pcs = ctx.plan.pcs;
            if pc < pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g2, u)
            } else if pc < pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
            } else {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
            }
        }),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert(pre.threads[u].pc < ctx.lines().len());
    let pc = post.threads[u].pc;
    let pcs = ctx.plan.pcs;
    if pc < pcs.loop_hdr_pc as nat {
        lemma_tc_th_prologue_frame(ctx, pre, post, g, g2, u);
    } else if pc < pcs.loop_exit_pc as nat {
        lemma_tc_th_persist_frame(ctx, pre, post, g, g2, u);
        lemma_tc_th_loop_frame(ctx, pre, post, g, g2, u);
    } else {
        lemma_tc_th_persist_frame(ctx, pre, post, g, g2, u);
        lemma_tc_th_epi_frame(ctx, pre, post, g, g2, u);
    }
}

} // verus!
