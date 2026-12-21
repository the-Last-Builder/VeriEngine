//! Register effects of the scalar mask and arithmetic instructions.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame_th::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_early_history::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_idle::*;
use super::cta_rescaling_idle_weights::*;
use super::cta_rescaling_s1_frame::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub open spec fn scalar_control(ctx: TcCtaCtx, a: ThreadState, b: ThreadState) -> bool {
    let lp = &ctx.plan.lp;
    &&& spec_state_well_formed(b) && spec_state_reg_counts_match(b, &ctx.p)
    &&& b.mem == a.mem && b.rd == a.rd
    &&& (forall|r: Reg32|
        r.id != lp.lsc@[0].id && r.id != lp.lsc@[1].id && r.id != lp.lsc@[2].id
            ==> #[trigger] spec_current_r(b, r) == spec_current_r(a, r))
    &&& (forall|p: Pred|
        p.id != lp.loop_p.id && (lp.is_diag_p is Some ==> p.id != lp.is_diag_p->Some_0.id)
            ==> #[trigger] spec_current_p(b, p) == spec_current_p(a, p))
}

proof fn lemma_scalar_operational(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < pre.threads.len(),
        tc_step_env(ctx).step_single(pre, post, t),
        rescaling_scalar(ctx, ctx.lines()[pre.threads[t].pc as int]),
    ensures
        spec_step(ctx.lines(), ctx.members()[t], pre.threads[t]) == StepOutcome::Next(
            post.threads[t],
        ),
{
    hide(spec_step);
    hide(ideal_transfer);
    reveal(cta_step_single_thread);
}

proof fn lemma_scalar_control(ctx: TcCtaCtx, a: ThreadState, b: ThreadState, t: int)
    requires
        spec_state_well_formed(a),
        spec_state_reg_counts_match(a, &ctx.p),
        a.pc < ctx.lines().len(),
        rescaling_scalar(ctx, ctx.lines()[a.pc as int]),
        spec_step(ctx.lines(), ctx.members()[t], a) == StepOutcome::Next(b),
    ensures
        scalar_control(ctx, a, b),
{
    hide(scalar::spec_scalar_word);
    lemma_step_result_well_formed(ctx.lines(), ctx.members()[t], a);
    let line = ctx.lines()[a.pc as int];
    if line is Inst {
        let inst = line->Inst_inst;
        if inst is AddU32 {
        } else if inst is SetpU32 {
        } else if inst is MovF32 {
        } else if inst is SelpF32 {
        } else {
            assert(scalar::spec_scalar_dst(inst) is Some);
        }
    }
}

pub proof fn lemma_scalar_effects(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        pre.threads[t].pc < ctx.plan.pcs.pack_pc,
        scalar_progress(ctx, pre, post, g, g2, t),
    ensures
        scalar_control(ctx, pre.threads[t], post.threads[t]),
        rescaling_scalar_frame(ctx, pre, post, g, g2, t),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
        active_scores_unchanged(ctx, post, g, g2),
{
    hide(spec_step);
    lemma_rescaling_line_scope(ctx, pre.threads[t].pc);
    reveal(tc_inv_shapes);
    lemma_scalar_operational(ctx, pre, post, t);
    lemma_scalar_control(ctx, pre.threads[t], post.threads[t], t);
    lemma_rescaling_shared_frame(ctx, pre, post, g, g2, t);
}

#[verifier::rlimit(20)]
proof fn lemma_exponent_thread(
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
        ctx.plan.pcs.ex2_pc <= pre.threads[t].pc < post.threads[t].pc <= ctx.plan.pcs.pack_pc,
        scalar_control(ctx, pre.threads[t], post.threads[t]),
        scalar_ghost_frame(ctx, g, g2, t),
        g2.slots == g.slots,
        g2.row_scores == g.row_scores,
    ensures
        tc_th_persist_ok(ctx, post, g2, t),
        tc_th_loop_ok(ctx, post, g2, t),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_threads);
    let a = pre.threads[t];
    let b = post.threads[t];
    let lp = &ctx.plan.lp;
    let regs = &ctx.plan.regs;
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
    touch((lp.lsc@[0], lp.lsc@[1], lp.lsc@[2], lp.lsc@[14], lp.lsc@[15]));
    assert forall|r: Reg32|
        persist_r_ids(regs).contains(r.id) || loop_state_r_ids(regs).contains(
            r.id,
        ) implies #[trigger] spec_current_r(b, r) == spec_current_r(a, r) by {}
    assert(tc_th_loop_ok(ctx, post, g2, t));
    assert(tc_th_persist_ok(ctx, post, g2, t));
}

pub proof fn lemma_exponent_cta(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        ctx.plan.pcs.ex2_pc <= pre.threads[t].pc < ctx.plan.pcs.pack_pc,
        post.threads[t].pc <= ctx.plan.pcs.pack_pc,
        scalar_progress(ctx, pre, post, g, g2, t),
    ensures
        tc_cta_inv(ctx, post, g2),
{
    lemma_scalar_effects(ctx, pre, post, g, g2, t);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let p = ctx.plan.pcs;
    assert(g2.row_scores == g.row_scores);
    lemma_exponent_thread(ctx, pre, post, g, g2, t);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[u]).pc;
        if pc < p.loop_hdr_pc {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if pc < p.loop_exit_pc {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        touch(pre.threads[u]);
        if u != t {
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
        }
    }
}

proof fn lemma_active_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, g2, t),
        pre.threads[t].pc < ctx.plan.pcs.pack_pc,
    ensures
        tc_rescaling_s1_ok(ctx, post, g2, t),
        tc_rescaling_max_ok(ctx, post, g2, t),
        tc_rescaling_ex2_ok(ctx, post, g2, t),
{
    lemma_rescaling_plan(ctx);
    let pc = post.threads[t].pc;
    let p = ctx.plan.pcs;
    if pc >= p.max_shfl0_pc {
        reveal(lane_s1_ok);
    }
    if pc < p.max_shfl0_pc || pc >= p.ex2_pc {
        reveal(lane_max_ok);
    }
    if pc < p.ex2_pc {
        reveal(lane_ex2_ok);
    }
}

pub proof fn lemma_scalar_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        pre.threads[t].pc < ctx.plan.pcs.pack_pc,
        active_scores_unchanged(ctx, post, g, g2),
        tc_cta_inv(ctx, post, g2),
        scalar_progress(ctx, pre, post, g, g2, t),
    ensures
        tc_rescaling_local_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let p = ctx.plan.pcs;
    lemma_active_lane(ctx, pre, post, g, g2, t);
    reveal(tc_rescaling_local_inv);
    assert(pre.threads.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    if pre.threads[t].pc < p.ex2_pc {
        lemma_early_history(ctx, pre, post, g, g2, t);
    } else {
        assert(g2.row_scores == g.row_scores);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies {
            let a = (#[trigger] pre.threads[u]).pc;
            let b = post.threads[u].pc;
            let x = g.th[u];
            let y = g2.th[u];
            &&& (p.rescale_pc + 1 < b < p.advance_pc ==> p.rescale_pc + 1 < a < p.advance_pc && (
            p.stage2_pc <= b ==> p.stage2_pc <= a) && (p.sum_shfl0_pc < b ==> p.sum_shfl0_pc < a
                && x.p_bf16 == y.p_bf16) && y.iter == x.iter && (y.o_tile == x.o_tile || (
            p.sum_shfl0_pc < b <= p.pack_pc && retained_weights(x, y))))
            &&& completed_tiles(p, a, x.iter) == completed_tiles(p, b, y.iter) && x.o_acc == y.o_acc
        } by {
            touch((post.threads[u], g2.th[u]));
        }
        lemma_history_frame(ctx, pre, post, g, g2);
    }
    assert(rescaling_history(ctx, post, g2));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_rescaling_s1_ok(
        ctx,
        post,
        g2,
        u,
    ) && tc_rescaling_max_ok(ctx, post, g2, u) && tc_rescaling_ex2_ok(ctx, post, g2, u) by {
        assert(tc_rescaling_s1_ok(ctx, pre, g, u));
        if u != t {
            touch((post.threads[u], g2.th[u]));
            let x = rescaling_lane(pre, g, u);
            let y = rescaling_lane(post, g2, u);
            if g2.row_scores == g.row_scores {
                assert(y == x);
            } else {
                lemma_idle_lane(ctx, pre, post, (g, g2), t, u);
                lemma_idle_s1(ctx, x, y, u);
                lemma_idle_max(ctx, x, y, u);
                lemma_idle_ex2(ctx, x, post, g2, u);
            }

        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies tc_warp_phase(
        p,
        g2.th[u].iter,
        (#[trigger] post.threads[u]).pc,
    ) == tc_warp_phase(p, g.th[u].iter, pre.threads[u].pc) by {
        touch(g2.th[u]);
    }
    assert forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_warp_phase(
        p,
        g2.th[32 * w + l].iter,
        (#[trigger] post.threads[32 * w + l]).pc,
    ) == tc_warp_phase(p, g2.th[32 * w].iter, post.threads[32 * w].pc) by {
        touch((pre.threads[32 * w + l], post.threads[32 * w], post.threads[32 * w + l]));
    }
    assert(tc_rescaling_local_inv(ctx, post, g2));
}

} // verus!
