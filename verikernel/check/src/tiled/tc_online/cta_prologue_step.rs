//! Symbolic prologue steps and the transition to the loop.
use super::cta_ctx::*;
use super::cta_drain_effect::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_regs::*;
use super::cta_sym_sound::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::types::*;
use crate::model_proofs::operational_step::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bridge from `tc_loop_entry_regs_ok` at `th.pc == loop_hdr_pc` to `tc_th_persist_ok && tc_th_loop_ok`.
pub proof fn lemma_prologue_to_loop(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    sf3: TcSymView,
) -> (gt_loop: TcThreadGhost)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads.len() == ctx.n_threads() && st.ideal_regs.len() == ctx.n_threads() && g.th.len()
            == ctx.n_threads(),
        st.threads[t].pc == ctx.pm.loop_hdr_pc as nat,
        g.th[t].iter == 0 && g.th[t].q_waited,
        g.th[t].slot_laps.len() == ctx.geo().stages as nat && g.th[t].empty_laps.len()
            == ctx.geo().stages as nat,
        forall|si: nat|
            si < ctx.geo().stages ==> g.th[t].slot_laps[si as int] == 0
                && g.th[t].empty_laps[si as int] == 0,
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf3),
        tc_sym_agrees(
            ctx.geo(),
            &ctx.l,
            ctx.place(),
            ctx.members()[t],
            sf3,
            st.threads[t],
            st.ideal_regs[t],
        ),
    ensures
        tc_initial_max(ctx, gt_loop),
        ({
            let g2 = TcCtaGhost { th: g.th.update(t, gt_loop), ..g };
            &&& gt_loop.iter == 0 && gt_loop.q_waited
            &&& gt_loop.slot_laps == g.th[t].slot_laps && gt_loop.empty_laps == g.th[t].empty_laps
            &&& gt_loop.s1_dots.len() == ctx.geo().s_reg_count() && gt_loop.s_scaled.len()
                == ctx.geo().s_reg_count()
            &&& gt_loop.p_f32.len() == ctx.geo().s_reg_count() && gt_loop.p_bf16.len()
                == ctx.geo().s_reg_count()
            &&& gt_loop.o_acc.len() == ctx.geo().o_reg_count() && gt_loop.o_tile.len()
                == ctx.geo().o_reg_count()
            &&& gt_loop.o_norm_f32.len() == ctx.geo().o_reg_count() && gt_loop.o_out_bf16.len()
                == ctx.geo().o_reg_count()
            &&& tc_th_persist_ok(ctx, st, g2, t) && tc_th_loop_ok(ctx, st, g2, t)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    assert(spec_state_reg_counts_match(st.threads[t], &ctx.p) && g.th[t].s1_dots.len()
        == ctx.geo().s_reg_count() && g.th[t].s_scaled.len() == ctx.geo().s_reg_count()
        && g.th[t].p_f32.len() == ctx.geo().s_reg_count() && g.th[t].p_bf16.len()
        == ctx.geo().s_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len()
        == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    lemma_to_loop_init_floats(ctx, st, t, sf3);
    lemma_to_loop_persist_common(ctx, st, t, sf3);
    lemma_to_loop_persist_backend(ctx, st, t, sf3);
    let o_acc = lemma_prologue_init_o_acc(ctx, st, g, t);
    let gt_loop = TcThreadGhost { o_acc, ..g.th[t] };
    let g2 = TcCtaGhost { th: g.th.update(t, gt_loop), ..g };
    assert(g2.th[t].q_waited && g2.th[t].iter == 0 && st.threads[t].pc
        == ctx.plan.pcs.loop_hdr_pc as nat && st.threads[t].pc < ctx.plan.pcs.advance_pc as nat
        && st.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat);
    assert((0nat * (ctx.geo().bc as nat)) as int == 0 && (0int * (ctx.geo().bc as int)) == 0);
    assert forall|oi: int|
        #![trigger g2.th[t].o_acc[oi]]
        0 <= oi < ctx.geo().o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let col = tc_o_col(ctx, t, oi);
        let rv = ctx.row_vecs(row, col, g2.row_scores[row - ctx.q_cta_row0()]);
        let acc = g2.th[t].o_acc[oi];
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
        let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
        let fold = rv.samples().fold(0, acc.k_done, acc.m_ideal);
        &&& row >= 0 && acc.t == 0 && acc.k_done == 0 && tc_online_acc_inv(rv, acc)
        &&& spec_current_f(st.threads[t], m_r) == Ok(acc.m_word)
        &&& spec_current_f(st.threads[t], l_r) == Ok(acc.mass_word)
        &&& spec_current_f(st.threads[t], ctx.plan.regs.o_regs@[oi]) == Ok(acc.num_word)
        &&& ideal_reg(st.threads[t], iv, m_r) == Some(acc.m_ideal)
        &&& ideal_reg(st.threads[t], iv, l_r) == Some(fold.mass)
        &&& ideal_reg(st.threads[t], iv, ctx.plan.regs.o_regs@[oi]) == Some(fold.numerator)
    } by {
        assert(g2.th[t].o_acc[oi] == o_acc[oi]);
        assert(ctx.q_cta_row0() >= 0 && ctx.t_wg(t) >= 0 && ctx.t_warp(t) >= 0 && ctx.t_lane(t)
            >= 0);
    }
    assert(tc_th_persist_ok(ctx, st, g2, t));
    assert(tc_th_loop_ok(ctx, st, g2, t));
    gt_loop
}

/// Single-reveal `tc_inv_threads` update for one thread `t` stepping in a symbolic prologue segment.
proof fn lemma_sym_threads_update(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.ideal_regs.len() == ctx.n_threads() && post.ideal_regs.len() == ctx.n_threads(),
        pre.packed_regs.len() == ctx.n_threads() && post.packed_regs.len() == ctx.n_threads(),
        post.global_ideal == pre.global_ideal && g2.q_phase == g.q_phase && g2.slots == g.slots
            && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g.slots.len()
            == ctx.geo().stages as nat,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u] && g2.th[u] == g.th[u],
        if post.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, t)
        } else {
            post.threads[t].pc == ctx.plan.pcs.loop_hdr_pc as nat && tc_th_persist_ok(
                ctx,
                post,
                g2,
                t,
            ) && tc_th_loop_ok(ctx, post, g2, t)
        },
    ensures
        tc_inv_threads(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
        }
    }
}

/// Isolated segment-end symbolic validity check (zero `CtaState`/`tc_inv_*`).
proof fn lemma_prologue_seg_some(ctx: TcCtaCtx, seg_lo: int, seg_hi: int, sf_base: TcSymView)
    requires
        ctx.wf(),
        (seg_lo == 0 && seg_hi == ctx.pm.init_if_pc as int) || (seg_lo == ctx.pm.bar0_pc as int + 1
            && seg_hi == ctx.pm.load_if_pc as int) || (seg_lo == ctx.pm.q_wait_pc as int + 3
            && seg_hi == ctx.pm.loop_hdr_pc as int),
        tc_prologue_sf_at(ctx, seg_lo as nat) == Some(sf_base),
    ensures
        tc_sym_run_spec(ctx.geo(), ctx.lines(), seg_lo, seg_hi, sf_base) is Some,
{
    lemma_plan_extract_prologue(ctx);
    reveal(tc_prologue_valid);
    reveal(tc_prologue_sf_at);
}

/// Isolated loop-entry register validity check (zero `CtaState`/`tc_inv_*`).
proof fn lemma_prologue_loop_entry_regs(ctx: TcCtaCtx, sf_nx: TcSymView)
    requires
        ctx.wf(),
        tc_prologue_sf_at(ctx, ctx.pm.loop_hdr_pc as nat) == Some(sf_nx),
    ensures
        tc_loop_entry_regs_ok(ctx.geo(), &ctx.plan.regs, sf_nx),
{
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    reveal(tc_prologue_valid);
    reveal(tc_prologue_sf_at);
}

/// Preservation and uniqueness of any pure symbolic prologue step.
pub proof fn lemma_prologue_sym_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads() && pre.pending_wgmmas.len()
            == 0,
        ({
            let pc = pre.threads[t].pc as int;
            let pm = &ctx.pm;
            (0 <= pc < pm.init_if_pc as int) || (pm.bar0_pc as int + 1 <= pc < pm.load_if_pc as int)
                || (pm.q_wait_pc as int + 3 <= pc < pm.loop_hdr_pc as int)
        }),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g2),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        g2.row_scores == g.row_scores && g2.th[t].iter == g.th[t].iter && post.threads[t].pc
            == pre.threads[t].pc + 1,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u],
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    let pm = &ctx.pm;
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && spec_state_well_formed(pre.threads[t])
        && spec_state_reg_counts_match(pre.threads[t], &ctx.p) && g.th[t].slot_laps.len()
        == ctx.geo().stages as nat && g.th[t].empty_laps.len() == ctx.geo().stages as nat
        && g.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g.th[t].s_scaled.len()
        == ctx.geo().s_reg_count() && g.th[t].p_f32.len() == ctx.geo().s_reg_count()
        && g.th[t].p_bf16.len() == ctx.geo().s_reg_count() && g.th[t].o_acc.len()
        == ctx.geo().o_reg_count() && g.th[t].o_tile.len() == ctx.geo().o_reg_count()
        && g.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g.th[t].o_out_bf16.len()
        == ctx.geo().o_reg_count()) by {
        reveal(tc_inv_shapes);
    }
    let pc = pre.threads[t].pc as int;
    assert(tc_th_prologue_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.plan.pcs.loop_hdr_pc as nat);
    }
    let (seg_lo, seg_hi, sf_base) = lemma_prologue_sf_at_seg(ctx, pc);
    lemma_prologue_seg_some(ctx, seg_lo, seg_hi, sf_base);
    let (sf_pc, sf_nx) = lemma_tc_sym_run_step(ctx.geo(), ctx.lines(), seg_lo, pc, seg_hi, sf_base);
    let p_det = lemma_tc_sym_step_sound(ctx, pre, t, sf_pc, sf_nx);
    assert(post == p_det);
    assert(spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    ) && post.threads[t].mem == pre.threads[t].mem) by {
        reveal(cta_step_single_thread);
        lemma_step_result_well_formed(ctx.lines(), ctx.members()[t], pre.threads[t]);
    }
    let g2 = if pc + 1 == pm.loop_hdr_pc as int {
        lemma_prologue_loop_entry_regs(ctx, sf_nx);
        lemma_prologue_single_frame(ctx, pre, post, g, g, t);
        let gt_loop = lemma_prologue_to_loop(ctx, post, g, t, sf_nx);
        TcCtaGhost { th: g.th.update(t, gt_loop), ..g }
    } else {
        g
    };
    lemma_prologue_single_frame(ctx, pre, post, g, g2, t);
    lemma_sym_threads_update(ctx, pre, post, g, g2, t);
    g2
}

} // verus!
