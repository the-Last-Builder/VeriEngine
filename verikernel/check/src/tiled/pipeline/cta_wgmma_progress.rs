//! Well-founded finite progress (`cta_extension`) proof for warpgroup
//! (`PipelineKind::WgmmaSs`) multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_store::*;
use super::cta_sync_init::*;
use super::cta_sync_ring::*;
use super::cta_wf::*;
use super::cta_wgmma::*;
use super::cta_wgmma_issue::*;
use super::cta_wgmma_sync::*;
use super::plan::*;
use super::ring_complete::*;
use super::ring_state::*;
use crate::tiled::ctx::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Per-thread phase-1 sub-rank (stride 8 per PC, ordering spin-wait branches strictly downward
/// even when a polling predicate is `Some(false)` at `wait_*_pc + 1`).
#[verifier::opaque]
pub open spec fn wgmma_pc_sub_rank(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    th: ThreadState,
) -> nat {
    let r = plan.ret_pc as nat;
    let we = plan.wait_empty_pc as nat;
    let wf = plan.wait_full_pc as nat;
    let pc = th.pc;
    if pc >= r {
        0nat
    } else if pc + 1 == we {
        (8 * (r - we) - 2) as nat
    } else if pc == we {
        (8 * (r - we) - 3) as nat
    } else if pc == we + 1 {
        let wp = wait_pred_at(lines, plan.wait_empty_pc);
        if th.p[wp.id as int] == Some(true) {
            (8 * (r - we) - 4) as nat
        } else {
            (8 * (r - we) - 1) as nat
        }
    } else if pc + 1 == wf {
        (8 * (r - wf) - 2) as nat
    } else if pc == wf {
        (8 * (r - wf) - 3) as nat
    } else if pc == wf + 1 {
        let wp = wait_pred_at(lines, plan.wait_full_pc);
        if th.p[wp.id as int] == Some(true) {
            (8 * (r - wf) - 4) as nat
        } else {
            (8 * (r - wf) - 1) as nat
        }
    } else {
        8 * ((r - pc) as nat)
    }
}

/// Weight of one remaining loop iteration in the phase-1 progress rank.
pub open spec fn wgmma_iter_weight(plan: &PipelinePlan) -> nat {
    8 * (plan.ret_pc as nat) + 16
}

/// Sum of phase-0 remaining PC distances to `barsync_pc` over threads `0..k`.
#[verifier::opaque]
pub open spec fn wgmma_sum_p0_rem(plan: &PipelinePlan, st: CtaState, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0nat
    } else {
        let idx = (k - 1) as int;
        let pc = st.threads[idx].pc;
        let rem = if pc <= plan.barsync_pc as nat {
            ((plan.barsync_pc as nat) - pc) as nat
        } else {
            0nat
        };
        wgmma_sum_p0_rem(plan, st, (k - 1) as nat) + rem
    }
}

/// Sum of phase-1 thread ranks over threads `0..k`.
#[verifier::opaque]
pub open spec fn wgmma_sum_p1_rank(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
    k: nat,
) -> nat
    decreases k,
{
    if k == 0 {
        0nat
    } else {
        let idx = (k - 1) as int;
        let rem_it = if g.t_iter[idx] <= num_iters {
            (num_iters - g.t_iter[idx]) as nat
        } else {
            0nat
        };
        wgmma_sum_p1_rank(lines, plan, num_iters, st, g, (k - 1) as nat) + rem_it
            * wgmma_iter_weight(plan) + wgmma_pc_sub_rank(lines, plan, st.threads[idx])
    }
}

/// Single well-founded `nat` progress rank over Phase 0 and Phase 1.
pub open spec fn wgmma_progress_rank(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> nat {
    let base_p1 = (num_iters + 1) * (128 * wgmma_iter_weight(plan) + 16);
    if g.phase == 0 {
        base_p1 + 1 + wgmma_sum_p0_rem(plan, st, 128)
    } else {
        st.pending_loads.len() + wgmma_sum_p1_rank(lines, plan, num_iters, st, g, 128)
    }
}

/// Helper spec for single-thread phase-1 rank decrease across steps.
spec fn post_rank_check(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
) -> bool {
    let w = wgmma_iter_weight(plan);
    let old_t = ((num_iters - g.t_iter[t]) as nat) * w + wgmma_pc_sub_rank(
        lines,
        plan,
        pre.threads[t],
    );
    let new_t = ((num_iters - g2.t_iter[t]) as nat) * w + wgmma_pc_sub_rank(
        lines,
        plan,
        post.threads[t],
    );
    new_t < old_t
}

/// Updating thread `t` forward in Phase 0 strictly decreases `wgmma_sum_p0_rem`.
proof fn lemma_sum_p0_rem_step(plan: &PipelinePlan, pre: CtaState, post: CtaState, t: int, k: nat)
    requires
        0 <= t < k <= 128,
        pre.threads.len() == 128 && post.threads.len() == 128,
        pre.threads[t].pc < post.threads[t].pc <= plan.barsync_pc as nat,
        forall|u: int| 0 <= u < 128 && u != t ==> post.threads[u] == pre.threads[u],
    ensures
        wgmma_sum_p0_rem(plan, post, k) < wgmma_sum_p0_rem(plan, pre, k),
    decreases k,
{
    reveal(wgmma_sum_p0_rem);
    if k - 1 == t {
        lemma_sum_p0_rem_eq(plan, pre, post, (k - 1) as nat, t);
    } else {
        lemma_sum_p0_rem_step(plan, pre, post, t, (k - 1) as nat);
    }
}

proof fn lemma_sum_p0_rem_eq(
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    k: nat,
    skip_t: int,
)
    requires
        k <= skip_t && skip_t < 128,
        pre.threads.len() == 128 && post.threads.len() == 128,
        forall|u: int| 0 <= u < 128 && u != skip_t ==> post.threads[u] == pre.threads[u],
    ensures
        wgmma_sum_p0_rem(plan, post, k) == wgmma_sum_p0_rem(plan, pre, k),
    decreases k,
{
    reveal(wgmma_sum_p0_rem);
    if k > 0 {
        lemma_sum_p0_rem_eq(plan, pre, post, (k - 1) as nat, skip_t);
    }
}

/// Updating one thread `t` in Phase 1 changes `wgmma_sum_p1_rank` by the exact delta at `t`.
proof fn lemma_sum_p1_rank_single_delta(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
    k: nat,
)
    requires
        0 <= t < k <= 128,
        pre.threads.len() == 128 && post.threads.len() == 128,
        g.t_iter.len() == 128 && g2.t_iter.len() == 128,
        g.t_iter[t] <= num_iters && g2.t_iter[t] <= num_iters,
        forall|u: int|
            0 <= u < 128 && u != t ==> post.threads[u] == pre.threads[u] && g2.t_iter[u]
                == g.t_iter[u],
    ensures
        ({
            let w = wgmma_iter_weight(plan);
            let old_t = ((num_iters - g.t_iter[t]) as nat) * w + wgmma_pc_sub_rank(
                lines,
                plan,
                pre.threads[t],
            );
            let new_t = ((num_iters - g2.t_iter[t]) as nat) * w + wgmma_pc_sub_rank(
                lines,
                plan,
                post.threads[t],
            );
            wgmma_sum_p1_rank(lines, plan, num_iters, post, g2, k) + old_t == wgmma_sum_p1_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
                k,
            ) + new_t
        }),
    decreases k,
{
    reveal(wgmma_sum_p1_rank);
    if k - 1 == t {
        lemma_sum_p1_rank_eq_prefix(lines, plan, num_iters, pre, post, g, g2, (k - 1) as nat, t);
    } else {
        lemma_sum_p1_rank_single_delta(lines, plan, num_iters, pre, post, g, g2, t, (k - 1) as nat);
    }
}

proof fn lemma_sum_p1_rank_eq_prefix(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    k: nat,
    skip_t: int,
)
    requires
        k <= skip_t && skip_t <= 128,
        pre.threads.len() == 128 && post.threads.len() == 128,
        g.t_iter.len() == 128 && g2.t_iter.len() == 128,
        forall|u: int|
            0 <= u < 128 && u != skip_t ==> post.threads[u] == pre.threads[u] && g2.t_iter[u]
                == g.t_iter[u],
    ensures
        wgmma_sum_p1_rank(lines, plan, num_iters, post, g2, k) == wgmma_sum_p1_rank(
            lines,
            plan,
            num_iters,
            pre,
            g,
            k,
        ),
    decreases k,
{
    reveal(wgmma_sum_p1_rank);
    if k > 0 {
        lemma_sum_p1_rank_eq_prefix(
            lines,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
            (k - 1) as nat,
            skip_t,
        );
    }
}

/// Upper bound on `wgmma_sum_p1_rank` (used on Phase 0 -> Phase 1 `BarSync` transition)
/// and strict decrease when all 128 threads drop in sub-rank.
proof fn lemma_sum_p1_rank_bounds_and_drop(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    k: nat,
    is_drop: bool,
)
    requires
        0 < k <= 128,
        pre.threads.len() == 128 && post.threads.len() == 128,
        g.t_iter.len() == 128 && g2.t_iter.len() == 128,
        plan.wait_empty_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < plan.ret_pc,
        forall|u: int| 0 <= u < 128 ==> g2.t_iter[u] <= num_iters,
        is_drop ==> (g2.t_iter == g.t_iter && forall|u: int|
            0 <= u < 128 ==> wgmma_pc_sub_rank(lines, plan, post.threads[u]) < wgmma_pc_sub_rank(
                lines,
                plan,
                pre.threads[u],
            )),
    ensures
        wgmma_sum_p1_rank(lines, plan, num_iters, post, g2, k) <= k * ((num_iters + 1)
            * wgmma_iter_weight(plan)),
        is_drop ==> wgmma_sum_p1_rank(lines, plan, num_iters, post, g2, k) < wgmma_sum_p1_rank(
            lines,
            plan,
            num_iters,
            pre,
            g,
            k,
        ),
    decreases k,
{
    reveal_with_fuel(wgmma_sum_p1_rank, 2);
    reveal(wgmma_pc_sub_rank);
    let idx = (k - 1) as int;
    let w = wgmma_iter_weight(plan);
    assert(wgmma_pc_sub_rank(lines, plan, post.threads[idx]) <= w);
    let rem_it = (num_iters - g2.t_iter[idx]) as nat;
    assert(rem_it * w + wgmma_pc_sub_rank(lines, plan, post.threads[idx]) <= (num_iters + 1) * w)
        by (nonlinear_arith)
        requires
            rem_it <= num_iters,
            wgmma_pc_sub_rank(lines, plan, post.threads[idx]) <= w,
    ;
    if k > 1 {
        lemma_sum_p1_rank_bounds_and_drop(
            lines,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
            (k - 1) as nat,
            is_drop,
        );
        assert(((k - 1) as nat) * ((num_iters + 1) * w) + (num_iters + 1) * w == k * ((num_iters
            + 1) * w)) by (nonlinear_arith)
            requires
                k > 1,
        ;
    }
}

/// Phase-0 single progress step (either a thread advances toward `barsync_pc` or all 128
/// execute `BarSync` to enter Phase 1).
proof fn lemma_wgmma_progress_p0(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res: (
    CtaState,
    PipeGhost,
))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 0,
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let (fence_pc, step0_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, step_pcs, wait_pc, .. } => (
            *fence_pc,
            step_pcs@[0],
            *wait_pc,
        ),
        _ => (0usize, 0usize, 0usize),
    };
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_hdr_pc < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < fence_pc && fence_pc < step0_pc && step0_pc <= wait_pc && wait_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && cta_state_shapes(pre, 128)
        && g.t_iter.len() == 128 && pre.threads[0].pc <= plan.barsync_pc as nat) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        let _ = pre.threads[0];
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    lemma_wgmma_outside_no_pending(pc, pre, g, 0);
    if exists|t: int| 0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat {
        let t = choose|t: int|
            0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat;
        let t_pc = pre.threads[t].pc;
        let pcu = t_pc as usize;
        assert(pcu as nat == t_pc);
        let (post, g2) = if t_pc == plan.init_br_pc || t_pc == plan.init_join_pc {
            lemma_pipe_step_ctrl(pc, pre, g, t)
        } else if exists|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu {
            let i = choose|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu;
            assert(t == 0) by {
                reveal(PipelinePlan::sites_valid);
                reveal(pipe_phase0_threads_ok);
                let _ = plan.init_sites@[i];
                let _ = pre.threads[t];
            }
            lemma_pipe_step_init_bar(pc, pre, g, i)
        } else if t_pc == plan.init_fence_pc as nat {
            assert(t == 0) by {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
            lemma_pipe_step_init_fence(pc, pre, g)
        } else {
            assert(plan.is_pure_pc(pcu)) by {
                reveal(PipelinePlan::sites_valid);
                reveal(PipelinePlan::compute_valid);
                reveal(wgmma_pcs_sorted);
                assert(!is_compute_pc(&plan.compute, pcu));
                assert(!(exists|i: int|
                    0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc
                        == pcu));
            }
            lemma_wgmma_pure_inside(pc, pre, g, t);
            let p2 = lemma_pipe_step_pure(pc, pre, g, t);
            (p2, g)
        };
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(cta_step);
            reveal(pipe_ghost_ok);
            assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t));
        }
        assert(post.threads.len() == 128 && post.pending_wgmmas.len() == 0 && (forall|u: int|
            0 <= u < 128 ==> post.threads[u].pc <= plan.barsync_pc as nat)) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            let _ = post.threads[t];
            assert forall|u: int| 0 <= u < 128 implies post.threads[u].pc
                <= plan.barsync_pc as nat by {
                let _ = post.threads[u];
            }
        }
        lemma_wgmma_extra_preserve_outside(pc, pre, post, g, g2);
        lemma_sum_p0_rem_step(plan, pre, post, t, 128);
        (post, g2)
    } else {
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
            == plan.barsync_pc as nat by {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[u];
        }
        let (post, g2) = lemma_pipe_step_barsync(pc, pre, g);
        assert(post.threads.len() == 128 && post.pending_wgmmas.len() == 0
            && post.pending_loads.len() == 0 && g2.t_iter.len() == 128 && (forall|u: int|
            0 <= u < 128 ==> g2.t_iter[u] <= num_iters)) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_bars_ok);
            reveal(pipe_phase1_ok);
            assert forall|u: int| 0 <= u < 128 implies g2.t_iter[u] <= num_iters by {
                let _ = post.threads[u];
            }
        }
        lemma_wgmma_extra_preserve_outside(pc, pre, post, g, g2);
        lemma_sum_p1_rank_bounds_and_drop(lines, plan, num_iters, pre, post, g, g2, 128, false);
        let w = wgmma_iter_weight(plan);
        assert(128 * ((num_iters + 1) * w) <= (num_iters + 1) * (128 * w + 16))
            by (nonlinear_arith);
        (post, g2)
    }
}

/// Shared post-step completion for `lemma_wgmma_progress_p1_single`: packages `cta_step`,
/// preserves `wgmma_extra`, and converts single-thread rank drop into `wgmma_progress_rank` drop.
proof fn lemma_wgmma_progress_p1_single_finish(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
)
    requires
        ctx.valid_env(),
        ctx.plan.kind is WgmmaSs,
        0 <= t < 128,
        g.phase == 1 && g2.phase == 1,
        pre.pending_loads.len() == 0,
        pre.threads[t].pc < ctx.plan.ret_pc as nat,
        pre.threads[t].pc != ctx.plan.wait_full_pc as nat,
        !is_compute_pc(&ctx.plan.compute, pre.threads[t].pc as usize),
        ctx.common_inv(pre, g),
        ctx.common_inv(post, g2),
        wgmma_extra(ctx, pre, g),
        cta_step_single_thread(
            &ctx.vc.s,
            &ctx.vc.l,
            &ctx.vc.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            t,
        ),
        forall|u: int|
            0 <= u < 128 && u != t ==> post.threads[u] == pre.threads[u] && g2.t_iter[u]
                == g.t_iter[u] && g2.acc_steps[u] == g.acc_steps[u],
        g.t_iter.len() == 128 && g.t_iter[t] <= ctx.num_iters(),
        g2.t_iter.len() == 128 && g2.t_iter[t] <= ctx.num_iters(),
        post.pending_loads.len() + ((ctx.num_iters() - g2.t_iter[t]) as nat) * wgmma_iter_weight(
            &ctx.plan,
        ) + wgmma_pc_sub_rank(ctx.lines(), &ctx.plan, post.threads[t]) < pre.pending_loads.len() + (
        (ctx.num_iters() - g.t_iter[t]) as nat) * wgmma_iter_weight(&ctx.plan) + wgmma_pc_sub_rank(
            ctx.lines(),
            &ctx.plan,
            pre.threads[t],
        ),
        match &ctx.plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => if !(*fence_pc < pre.threads[t].pc
                && pre.threads[t].pc <= *wait_pc) {
                post.pending_wgmmas == pre.pending_wgmmas && !(*fence_pc < post.threads[t].pc
                    && post.threads[t].pc <= *wait_pc) && (post.threads[t].pc
                    <= ctx.plan.wait_full_pc + 1 || post.threads[t].pc > *wait_pc || (
                g2.acc_steps[t] == g.acc_steps[t] && g2.t_iter[t] == g.t_iter[t] && (
                post.threads[t].pc == pre.threads[t].pc || pre.threads[t].pc + 1
                    == post.threads[t].pc)))
            } else {
                g2 == g && ctx.plan.is_pure_pc(pre.threads[t].pc as usize) && post.threads[t].pc
                    == pre.threads[t].pc + 1 && post.pending_wgmmas == pre.pending_wgmmas
                    && post.next_wgmma_group == pre.next_wgmma_group && post.wgmma_seen_fence
                    == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
            },
            _ => false,
        },
    ensures
        ctx.cta_step(pre, post),
        wgmma_extra(ctx, post, g2),
        wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), post, g2)
            < wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), pre, g),
{
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let base = ctx.vc.base;
    let mem = ctx.vc.mem;
    let choices = ctx.vc.choices;
    let svc = ctx.vc.svc;
    let plan = &ctx.plan;
    let c = ctx.c;
    let lines = ctx.lines();
    let members = ctx.members();
    let place = ctx.place();
    let num_iters = ctx.num_iters();
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post) && pre.threads.len() == 128
        && post.threads.len() == 128) by {
        lemma_pipeline_ctx_elim(ctx);
        lemma_plan_rl_kind_valid(plan, s, p, l, lines);
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
        reveal(cta_step);
        reveal(pipe_ghost_ok);
        assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t));
    }
    let (fence_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, wait_pc, .. } => (*fence_pc, *wait_pc),
        _ => (0usize, 0usize),
    };
    let pc = pre.threads[t].pc;
    if !(fence_pc < pc && pc <= wait_pc) {
        assert(wgmma_extra(ctx, post, g2)) by {
            lemma_wgmma_outside_no_pending(ctx, pre, g, t);
            assert(post.pending_wgmmas.len() == 0 && !(fence_pc < post.threads[t].pc
                && post.threads[t].pc <= wait_pc));
            lemma_wgmma_extra_preserve_outside(ctx, pre, post, g, g2);
        }
    } else {
        assert(wgmma_extra(ctx, post, g2)) by {
            lemma_wgmma_extra_preserve_pure_inside(ctx, pre, post, g, t);
        }
    }
    lemma_sum_p1_rank_single_delta(lines, plan, num_iters, pre, post, g, g2, t, 128);
}

/// Tail branches (`arrive_empty`, `store_sites`, `pure`) of `lemma_wgmma_progress_p1_single`.
proof fn lemma_wgmma_progress_p1_tail(
    ctx: PipelineStepCtx,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, PipeGhost))
    requires
        ctx.valid_env(),
        ctx.plan.kind is WgmmaSs,
        0 <= t < 128,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        pre.threads[t].pc < ctx.plan.ret_pc as nat,
        pre.threads[t].pc != ctx.plan.wait_full_pc as nat,
        !is_compute_pc(&ctx.plan.compute, pre.threads[t].pc as usize),
        pre.threads[t].pc != ctx.plan.loop_hdr_pc as nat,
        pre.threads[t].pc != ctx.plan.loop_br_pc as nat,
        pre.threads[t].pc != ctx.plan.prod_br_pc as nat,
        pre.threads[t].pc != (ctx.plan.wait_empty_pc - 1) as nat,
        pre.threads[t].pc != ctx.plan.wait_empty_pc as nat,
        pre.threads[t].pc != (ctx.plan.wait_empty_pc + 1) as nat,
        pre.threads[t].pc != ctx.plan.prod_sites[0].pc as nat,
        pre.threads[t].pc != ctx.plan.prod_sites[1].pc as nat,
        pre.threads[t].pc != ctx.plan.prod_sites[2].pc as nat,
        pre.threads[t].pc != ctx.plan.prod_join_pc as nat,
        pre.threads[t].pc != (ctx.plan.wait_full_pc - 1) as nat,
        pre.threads[t].pc != (ctx.plan.wait_full_pc + 1) as nat,
        pre.threads[t].pc != ctx.plan.loop_back_pc as nat,
        pre.threads[t].pc != ctx.plan.loop_exit_pc as nat,
        ctx.common_inv(pre, g),
        wgmma_extra(ctx, pre, g),
    ensures
        ({
            let (post, g2) = res;
            &&& ctx.cta_step(pre, post)
            &&& ctx.common_inv(post, g2)
            &&& wgmma_extra(ctx, post, g2)
            &&& wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), post, g2)
                < wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), pre, g)
        }),
{
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let base = ctx.vc.base;
    let mem = ctx.vc.mem;
    let choices = ctx.vc.choices;
    let svc = ctx.vc.svc;
    let plan = &ctx.plan;
    let c = ctx.c;
    let lines = ctx.lines();
    let members = ctx.members();
    let num_iters = ctx.num_iters();
    let (fence_pc, step0_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, step_pcs, wait_pc, .. } => (
            *fence_pc,
            step_pcs@[0],
            *wait_pc,
        ),
        _ => (0usize, 0usize, 0usize),
    };
    assert(plan.rl.num_threads == 128 && members.len() == 128 && plan.init_br_pc
        < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc && plan.init_join_pc
        < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc
        < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1
        < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc
        && plan.prod_sites[0].pc < plan.prod_sites[1].pc && plan.prod_sites[1].pc
        < plan.prod_sites[2].pc && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc
        + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < fence_pc && fence_pc < step0_pc
        && step0_pc <= wait_pc && wait_pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && plan.store_sites@.len()
        == plan.kind.num_acc() && cta_state_shapes(pre, 128) && g.t_iter.len() == 128 && g.t_iter[t]
        <= num_iters && pre.threads[t].pc > plan.barsync_pc as nat) by {
        lemma_pipeline_ctx_elim(ctx);
        lemma_plan_rl_kind_valid(plan, s, p, l, lines);
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let pc = pre.threads[t].pc;
    let pcu = pc as usize;
    assert(pcu as nat == pc);
    if pc == plan.arrive_empty_pc as nat {
        assert(pre.pending_wgmmas.len() == 0) by {
            lemma_wgmma_outside_no_pending(ctx, pre, g, t);
        }
        let (p2, g2) = lemma_pipe_step_arrive_empty(ctx, pre, g, t);
        assert(wgmma_pc_sub_rank(lines, plan, p2.threads[t]) < wgmma_pc_sub_rank(
            lines,
            plan,
            pre.threads[t],
        )) by {
            reveal(wgmma_pc_sub_rank);
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p2, g, g2, t);
        (p2, g2)
    } else if exists|i: int|
        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu {
        let si = choose|i: int|
            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu;
        assert(plan.loop_exit_pc < plan.store_sites@[si].pc && pre.pending_wgmmas.len() == 0) by {
            lemma_pipeline_ctx_elim(ctx);
            reveal(PipelinePlan::sites_valid);
            let _ = plan.store_sites@[si];
            lemma_wgmma_outside_no_pending(ctx, pre, g, t);
        }
        let (p2, g2) = lemma_pipe_step_store(ctx, pre, g, t, si);
        assert(wgmma_pc_sub_rank(lines, plan, p2.threads[t]) < wgmma_pc_sub_rank(
            lines,
            plan,
            pre.threads[t],
        )) by {
            reveal(wgmma_pc_sub_rank);
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p2, g, g2, t);
        (p2, g2)
    } else {
        assert(plan.is_pure_pc(pcu)) by {
            lemma_pipeline_ctx_elim(ctx);
            reveal(PipelinePlan::sites_valid);
            assert(!(exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu));
        }
        lemma_wgmma_pure_inside(ctx, pre, g, t);
        let p2 = lemma_pipe_step_pure(ctx, pre, g, t);
        assert(wgmma_pc_sub_rank(lines, plan, p2.threads[t]) < wgmma_pc_sub_rank(
            lines,
            plan,
            pre.threads[t],
        )) by {
            reveal(wgmma_pc_sub_rank);
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p2, g, g, t);
        (p2, g)
    }
}

/// Phase-1 single-thread progress step when `pending_loads` is empty and thread `t` sits at
/// a non-`ret_pc`, non-`wait_full_pc`, non-compute PC.
proof fn lemma_wgmma_progress_p1_single(
    ctx: PipelineStepCtx,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, PipeGhost))
    requires
        ctx.valid_env(),
        ctx.plan.kind is WgmmaSs,
        0 <= t < 128,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        pre.threads[t].pc < ctx.plan.ret_pc as nat,
        pre.threads[t].pc != ctx.plan.wait_full_pc as nat,
        !is_compute_pc(&ctx.plan.compute, pre.threads[t].pc as usize),
        ctx.common_inv(pre, g),
        wgmma_extra(ctx, pre, g),
    ensures
        ({
            let (post, g2) = res;
            &&& ctx.cta_step(pre, post)
            &&& ctx.common_inv(post, g2)
            &&& wgmma_extra(ctx, post, g2)
            &&& wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), post, g2)
                < wgmma_progress_rank(ctx.lines(), &ctx.plan, ctx.num_iters(), pre, g)
        }),
{
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let base = ctx.vc.base;
    let mem = ctx.vc.mem;
    let choices = ctx.vc.choices;
    let svc = ctx.vc.svc;
    let plan = &ctx.plan;
    let c = ctx.c;
    let lines = ctx.lines();
    let members = ctx.members();
    let num_iters = ctx.num_iters();
    let (fence_pc, step0_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, step_pcs, wait_pc, .. } => (
            *fence_pc,
            step_pcs@[0],
            *wait_pc,
        ),
        _ => (0usize, 0usize, 0usize),
    };
    assert(plan.rl.num_threads == 128 && members.len() == 128 && plan.init_br_pc
        < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc && plan.init_join_pc
        < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc
        < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1
        < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc
        && plan.prod_sites[0].pc < plan.prod_sites[1].pc && plan.prod_sites[1].pc
        < plan.prod_sites[2].pc && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc
        + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < fence_pc && fence_pc < step0_pc
        && step0_pc <= wait_pc && wait_pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && plan.store_sites@.len()
        == plan.kind.num_acc() && cta_state_shapes(pre, 128) && g.t_iter.len() == 128 && g.t_iter[t]
        <= num_iters && pre.threads[t].pc > plan.barsync_pc as nat) by {
        lemma_pipeline_ctx_elim(ctx);
        lemma_plan_rl_kind_valid(plan, s, p, l, lines);
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let pc = pre.threads[t].pc;
    if pc == plan.loop_hdr_pc || pc == plan.loop_br_pc || pc == plan.prod_br_pc || pc
        == plan.wait_empty_pc - 1 || pc == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc
        == plan.wait_full_pc - 1 || pc == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc
        == plan.loop_exit_pc {
        let (p2, g2) = lemma_pipe_step_ctrl(ctx, pre, g, t);
        assert(post_rank_check(lines, plan, num_iters, pre, p2, g, g2, t) && g2.t_iter.len() == 128
            && g2.t_iter[t] <= num_iters) by {
            reveal(wgmma_pc_sub_rank);
            if pc == plan.loop_back_pc as nat {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
                assert(g.t_iter[t] < num_iters && g2.t_iter[t] == g.t_iter[t] + 1);
                let w = wgmma_iter_weight(plan);
                assert(((num_iters - g2.t_iter[t]) as nat) * w + w == ((num_iters
                    - g.t_iter[t]) as nat) * w) by (nonlinear_arith)
                    requires
                        g.t_iter[t] < num_iters,
                        g2.t_iter[t] == g.t_iter[t] + 1,
                ;
            }
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p2, g, g2, t);
        (p2, g2)
    } else if pc == plan.wait_empty_pc as nat {
        assert(t == 0 && pre.pending_wgmmas.len() == 0) by {
            reveal(pipe_phase1_ok);
            reveal(wgmma_extra_inv);
            let _ = pre.threads[t];
        }
        let (_, p_ready, g_ready) = lemma_pipe_step_wait_empty(ctx, pre, g);
        assert(wgmma_pc_sub_rank(lines, plan, p_ready.threads[t]) < wgmma_pc_sub_rank(
            lines,
            plan,
            pre.threads[t],
        )) by {
            reveal(wgmma_pc_sub_rank);
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p_ready, g, g_ready, t);
        (p_ready, g_ready)
    } else if pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat {
        let pidx: int = if pc == plan.prod_sites[0].pc as nat {
            0
        } else if pc == plan.prod_sites[1].pc as nat {
            1
        } else {
            2
        };
        assert(t == 0 && pre.pending_wgmmas.len() == 0) by {
            reveal(pipe_phase1_ok);
            reveal(wgmma_extra_inv);
            let _ = pre.threads[t];
        }
        let (p2, g2) = lemma_pipe_step_prod_site(ctx, pre, g, pidx);
        assert(p2.pending_loads.len() + wgmma_pc_sub_rank(lines, plan, p2.threads[t])
            < pre.pending_loads.len() + wgmma_pc_sub_rank(lines, plan, pre.threads[t])) by {
            reveal(wgmma_pc_sub_rank);
        }
        lemma_wgmma_progress_p1_single_finish(ctx, pre, p2, g, g2, t);
        (p2, g2)
    } else {
        lemma_wgmma_progress_p1_tail(ctx, pre, g, t)
    }
}

/// Phase-1 synchronous progress step when `pending_loads` is empty and every thread sits at
/// `ret_pc`, `wait_full_pc`, or a WGMMA collective PC (and `!cta_terminal`).
proof fn lemma_wgmma_progress_p1_sync(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res: (
    CtaState,
    PipeGhost,
))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        !cta_terminal(pc.lines(), pre),
        forall|t: int|
            0 <= t < 128 ==> pre.threads[t].pc == pc.plan.ret_pc as nat || pre.threads[t].pc
                == pc.plan.wait_full_pc as nat || is_compute_pc(
                &pc.plan.compute,
                pre.threads[t].pc as usize,
            ),
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let (fence_pc, step0_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, step_pcs, wait_pc, .. } => (
            *fence_pc,
            step_pcs@[0],
            *wait_pc,
        ),
        _ => (0usize, 0usize, 0usize),
    };
    assert(plan.wait_empty_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1 < fence_pc
        && fence_pc < step0_pc && step0_pc <= wait_pc && wait_pc < plan.ret_pc && plan.ret_pc + 1
        == lines.len() && plan.compute is Wgmma && cta_state_shapes(pre, 128) && g.t_iter.len()
        == 128) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        reveal(pipe_ghost_ok);
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    assert(!(forall|t: int| 0 <= t < 128 ==> pre.threads[t].pc == plan.ret_pc as nat)) by {
        lemma_wgmma_terminal_equiv(pc, pre, g);
    }
    assert(g.k_col < num_iters && tma_active_done(g.ta) && (forall|u: int|
        0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col) && (forall|u: int|
        0 <= u < 128 ==> (#[trigger] pre.threads[u]).pc == plan.wait_full_pc as nat
            || is_compute_pc(&plan.compute, pre.threads[u].pc as usize))) by {
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        let t0 = choose|t: int| 0 <= t < 128 && pre.threads[t].pc != plan.ret_pc as nat;
        let _ = pre.threads[t0];
        reveal(wgmma_extra_inv);
        assert(pre.threads[t0].pc <= plan.ret_pc as nat);
        assert((pre.threads[t0].pc as usize) as nat == pre.threads[t0].pc);
        if is_compute_pc(&plan.compute, pre.threads[t0].pc as usize) {
            match (plan.kind, &plan.compute) {
                (
                    PipelineKind::WgmmaSs { k_steps, .. },
                    ComputeSites::Wgmma { fence_pc: fpc, step_pcs, commit_pc, wait_pc: wpc },
                ) => {
                    let p0 = pre.threads[t0].pc as usize;
                    if p0 != *fpc && p0 != *commit_pc && p0 != *wpc {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == p0;
                        assert(*fpc < step_pcs@[ks] && step_pcs@[ks] < *commit_pc);
                    }
                },
                _ => {},
            }
        }
        assert(plan.wait_full_pc <= pre.threads[t0].pc && pre.threads[t0].pc <= wait_pc);
        assert(g.t_iter[t0] == g.k_col && g.k_col < num_iters);
        assert forall|u: int| 0 <= u < 128 implies #[trigger] g.t_iter[u] == g.k_col by {
            let _ = pre.threads[u];
            if pre.threads[u].pc == plan.ret_pc as nat {
                assert(g.t_iter[u] == num_iters);
                assert(false);
            }
        }
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
            == plan.wait_full_pc as nat || is_compute_pc(
            &plan.compute,
            pre.threads[u].pc as usize,
        ) by {
            let _ = pre.threads[u];
            if pre.threads[u].pc == plan.ret_pc as nat {
                assert(g.t_iter[u] == num_iters);
                assert(false);
            }
        }
        let _ = pre.threads[0];
        let _ = plan.prod_sites@[0];
        let _ = plan.prod_sites@[1];
        let _ = plan.prod_sites@[2];
        assert(g.ta.a_state == 2 && g.ta.b_state == 2 && g.ta.expect_done);
    }
    if exists|t: int| 0 <= t < 128 && (#[trigger] pre.threads[t]).pc == plan.wait_full_pc as nat {
        let t = choose|t: int|
            0 <= t < 128 && (#[trigger] pre.threads[t]).pc == plan.wait_full_pc as nat;
        lemma_wgmma_outside_no_pending(pc, pre, g, t);
        let (_, post) = lemma_pipe_step_wait_full(pc, pre, g, t);
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(cta_step);
            reveal(pipe_ghost_ok);
            assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t));
        }
        assert(post.threads.len() == 128) by {
            reveal(pipe_ghost_ok);
        }
        lemma_wgmma_extra_preserve_outside(pc, pre, post, g, g);
        lemma_sum_p1_rank_single_delta(lines, plan, num_iters, pre, post, g, g, t, 128);
        assert(wgmma_pc_sub_rank(lines, plan, post.threads[t]) < wgmma_pc_sub_rank(
            lines,
            plan,
            pre.threads[t],
        )) by {
            reveal(wgmma_pc_sub_rank);
        }
        (post, g)
    } else {
        assert forall|u: int| 0 <= u < 128 implies is_compute_pc(
            &plan.compute,
            (#[trigger] pre.threads[u]).pc as usize,
        ) by {
            let _ = pre.threads[u];
        }
        lemma_wgmma_progress_p1_wgmma(pc, pre, g)
    }
}

/// Finish any warpgroup collective progress step: derive `cta_step` and strict
/// `wgmma_progress_rank` drop from `cta_step_warpgroup(..., wpc)`.
proof fn lemma_wgmma_p1_wgmma_finish(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    wpc: nat,
)
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 1 && g2.phase == 1 && g2.t_iter == g.t_iter,
        pc.plan.wait_full_pc + 1 < wpc && wpc + 1 < pc.plan.ret_pc,
        g.k_col < pc.num_iters(),
        forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col,
        pc.common_inv(pre, g),
        pc.common_inv(post, g2),
        cta_step_warpgroup(&pc.vc.l, pc.vc.svc, pc.c, pc.place(), pc.lines(), pre, post, 0, wpc),
    ensures
        pc.cta_step(pre, post),
        wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2) < wgmma_progress_rank(
            pc.lines(),
            &pc.plan,
            pc.num_iters(),
            pre,
            g,
        ),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post) && plan.wait_empty_pc + 1
        < plan.wait_full_pc && plan.wait_full_pc + 1 < plan.ret_pc && pre.threads.len() == 128
        && post.threads.len() == 128 && g.t_iter.len() == 128 && g2.t_iter.len() == 128) by {
        reveal(cta_step);
        reveal(PipelinePlan::sites_valid);
        reveal(pipe_ghost_ok);
    }
    lemma_cta_step_warpgroup_pc_frame(l, svc, c, place, lines, pre, post, wpc);
    assert forall|u: int| 0 <= u < 128 implies wgmma_pc_sub_rank(lines, plan, post.threads[u])
        < wgmma_pc_sub_rank(lines, plan, pre.threads[u]) by {
        reveal(wgmma_pc_sub_rank);
        let _ = pre.threads[u];
        let _ = post.threads[u];
    }
    lemma_sum_p1_rank_bounds_and_drop(lines, plan, num_iters, pre, post, g, g2, 128, true);
}

/// Phase-1 warpgroup collective progress step (`WgmmaFence` or `WgmmaMmaAsyncSsBf16` when
/// `pending_wgmmas.len() < k_steps`).
proof fn lemma_wgmma_p1_wgmma_pre_commit(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res:
    (CtaState, PipeGhost))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        match pc.plan.kind {
            PipelineKind::WgmmaSs { k_steps, .. } => pre.pending_wgmmas.len() < k_steps as nat,
            _ => false,
        },
        g.k_col < pc.num_iters(),
        tma_active_done(g.ta),
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
        forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col,
        forall|u: int|
            0 <= u < 128 ==> is_compute_pc(
                &pc.plan.compute,
                (#[trigger] pre.threads[u]).pc as usize,
            ),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(plan.compute is Wgmma) by {
        reveal(PipelinePlan::compute_valid);
    }
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { k_steps, .. },
            ComputeSites::Wgmma { fence_pc: fpc, step_pcs, .. },
        ) => {
            let m = pre.pending_wgmmas.len();
            if m == 0 && !(exists|u: int|
                0 <= u < 128 && *fpc < (#[trigger] pre.threads[u]).pc && pre.threads[u].pc
                    <= step_pcs@[0] as nat) {
                assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
                    == *fpc as nat by {
                    reveal(wgmma_extra_inv);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                    let _ = pre.threads[u];
                    assert(is_compute_pc(&plan.compute, pre.threads[u].pc as usize));
                }
                let post = lemma_wgmma_step_fence(pc, pre, g);
                assert(plan.wait_full_pc + 1 < *fpc && *fpc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(pc, pre, post, g, g, *fpc as nat);
                (post, g)
            } else {
                assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
                    == step_pcs@[m as int] as nat by {
                    reveal(wgmma_extra_inv);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                    let _ = pre.threads[u];
                    assert(is_compute_pc(&plan.compute, pre.threads[u].pc as usize));
                    let pcu = pre.threads[u].pc as usize;
                    if m == 0 {
                        assert(*fpc < pcu && pcu <= step_pcs@[0]);
                    } else {
                        assert(step_pcs@[(m - 1) as int] < pcu && pcu <= step_pcs@[m as int]);
                    }
                    if pcu != step_pcs@[m as int] {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                        assert(ks < m as int || ks > m as int);
                        assert(false);
                    }
                }
                let post = lemma_wgmma_step_issue_exists(pc, pre, g, m as int);
                assert(plan.wait_full_pc + 1 < step_pcs@[m as int] && step_pcs@[m as int] + 1
                    < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(pc, pre, post, g, g, step_pcs@[m as int] as nat);
                (post, g)
            }
        },
        _ => {
            assert(false);
            (pre, g)
        },
    }
}

/// Phase-1 warpgroup collective progress step (`WgmmaCommitGroup` or `WgmmaWaitGroup(0)` when
/// `pending_wgmmas.len() == k_steps`).
proof fn lemma_wgmma_p1_wgmma_post_commit(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res:
    (CtaState, PipeGhost))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        match pc.plan.kind {
            PipelineKind::WgmmaSs { k_steps, .. } => pre.pending_wgmmas.len() == k_steps as nat,
            _ => false,
        },
        g.k_col < pc.num_iters(),
        tma_active_done(g.ta),
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
        forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col,
        forall|u: int|
            0 <= u < 128 ==> is_compute_pc(
                &pc.plan.compute,
                (#[trigger] pre.threads[u]).pc as usize,
            ),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(plan.compute is Wgmma) by {
        reveal(PipelinePlan::compute_valid);
    }
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { k_steps, .. },
            ComputeSites::Wgmma { step_pcs, commit_pc, wait_pc: wtpc, .. },
        ) => {
            if pre.pending_wgmmas[0].group_id is None {
                assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
                    == *commit_pc as nat by {
                    reveal(wgmma_extra_inv);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                    let _ = pre.threads[u];
                    let pcu = pre.threads[u].pc as usize;
                    assert(is_compute_pc(&plan.compute, pcu));
                    assert(step_pcs@[(k_steps - 1) as int] < pcu && pcu <= *commit_pc);
                    if pcu != *commit_pc {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                        assert(ks <= (k_steps - 1) as int);
                        assert(false);
                    }
                }
                let post = lemma_wgmma_step_commit(pc, pre, g);
                assert(plan.wait_full_pc + 1 < *commit_pc && *commit_pc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(pc, pre, post, g, g, *commit_pc as nat);
                (post, g)
            } else {
                assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
                    == *wtpc as nat by {
                    reveal(wgmma_extra_inv);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                    let _ = pre.threads[u];
                    let pcu = pre.threads[u].pc as usize;
                    assert(is_compute_pc(&plan.compute, pcu));
                    assert(*commit_pc < pcu && pcu <= *wtpc);
                    if pcu != *wtpc {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                        assert(step_pcs@[ks] < *commit_pc);
                        assert(false);
                    }
                }
                let (post, g2) = lemma_wgmma_step_wait(pc, pre, g);
                assert(plan.wait_full_pc + 1 < *wtpc && *wtpc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(pc, pre, post, g, g2, *wtpc as nat);
                (post, g2)
            }
        },
        _ => {
            assert(false);
            (pre, g)
        },
    }
}

/// Phase-1 warpgroup collective progress step when all 128 threads sit at WGMMA compute PCs
/// in the current `k_col` iteration with `tma_active_done(g.ta)`.
proof fn lemma_wgmma_progress_p1_wgmma(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res: (
    CtaState,
    PipeGhost,
))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        g.k_col < pc.num_iters(),
        tma_active_done(g.ta),
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
        forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col,
        forall|u: int|
            0 <= u < 128 ==> is_compute_pc(
                &pc.plan.compute,
                (#[trigger] pre.threads[u]).pc as usize,
            ),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    match pc.plan.kind {
        PipelineKind::WgmmaSs { k_steps, .. } => {
            assert(pre.pending_wgmmas.len() <= k_steps as nat) by {
                reveal(wgmma_extra_inv);
            }
            if pre.pending_wgmmas.len() < k_steps as nat {
                lemma_wgmma_p1_wgmma_pre_commit(pc, pre, g)
            } else {
                lemma_wgmma_p1_wgmma_post_commit(pc, pre, g)
            }
        },
        _ => {
            assert(false);
            (pre, g)
        },
    }
}

/// Progress step: every non-terminal invariant state admits a `cta_step` preserving the
/// invariant and strictly decreasing `wgmma_progress_rank`.
proof fn lemma_wgmma_progress_step(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost) -> (res: (
    CtaState,
    PipeGhost,
))
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        pc.common_inv(pre, g),
        wgmma_extra(pc, pre, g),
        !cta_terminal(pc.lines(), pre),
    ensures
        ({
            let (post, g2) = res;
            &&& pc.cta_step(pre, post)
            &&& pc.common_inv(post, g2)
            &&& wgmma_extra(pc, post, g2)
            &&& wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), post, g2)
                < wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), pre, g)
        }),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 128) && g.t_iter.len() == 128 && (g.phase == 0 || g.phase == 1)
        && (forall|u: int| 0 <= u < 128 ==> (#[trigger] pre.threads[u]).pc <= plan.ret_pc as nat))
        by {
        reveal(pipe_ghost_ok);
        reveal(wgmma_extra_inv);
    }
    if g.phase == 0 {
        lemma_wgmma_progress_p0(pc, pre, g)
    } else if pre.pending_loads.len() > 0 {
        assert((num_iters as int) * (plan.rl.tile_k as int) <= plan.cs.k_dim.eval(inp)
            && pre.threads[0].mem == mem && plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s)) by {
            reveal(PipelinePlan::geo_valid);
            reveal(PipelinePlan::sites_valid);
            reveal(binding);
            reveal(pipe_ghost_ok);
            reveal(pipe_phase1_ok);
            reveal(ring_active_tiles);
            let _ = pre.threads[0];
            assert(g.k_col < num_iters && pre.threads[0].pc <= plan.loop_exit_pc as nat);
            let k_total = plan.cs.k_dim.eval(inp);
            let tk = plan.rl.tile_k as int;
            assert(tk > 0 && k_total >= 0);
            lemma_fundamental_div_mod(k_total, tk);
            lemma_mod_bound(k_total, tk);
            assert(0 <= k_total / tk && (k_total / tk) * tk <= k_total) by (nonlinear_arith)
                requires
                    tk > 0,
                    k_total >= 0,
                    k_total == tk * (k_total / tk) + k_total % tk,
                    0 <= k_total % tk < tk,
            ;
        }
        let (post, chunk, reads) = {
            reveal(pipe_phase1_ok);
            lemma_tma_service_complete_exists(
                s,
                l,
                &plan.cs,
                inp,
                place,
                members,
                mem,
                pre,
                plan.rl,
                num_iters,
                g.k_col,
                g.ta,
                g.rem_arrive,
                g.col_end_vc,
            )
        };
        let g2 = lemma_pipe_step_tma_service(pc, pre, post, g, 0, chunk, reads);
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(cta_step);
            reveal(pipe_ghost_ok);
            assert(cta_step_tma_service(s, l, inp, members, pre, post, 0, chunk, reads));
        }
        assert(post.threads.len() == 128 && post.pending_wgmmas.len() == 0 && match &plan.compute {
            ComputeSites::Wgmma { fence_pc: fpc, wait_pc: wpc, .. } => forall|u: int|
                0 <= u < 128 ==> !(*fpc < (#[trigger] post.threads[u]).pc && post.threads[u].pc
                    <= *wpc),
            _ => false,
        }) by {
            reveal(pipe_ghost_ok);
            reveal(wgmma_extra_inv);
            reveal(pipe_phase1_ok);
            reveal(ring_active_tiles);
            assert(!tma_active_done(g.ta));
        }
        lemma_wgmma_extra_preserve_outside(pc, pre, post, g, g2);
        lemma_sum_p1_rank_eq_prefix(lines, plan, num_iters, pre, post, g, g2, 128, 128);
        (post, g2)
    } else if exists|t: int|
        0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.ret_pc as nat && pre.threads[t].pc
            != plan.wait_full_pc as nat && !is_compute_pc(
            &plan.compute,
            pre.threads[t].pc as usize,
        ) {
        let t = choose|t: int|
            0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.ret_pc as nat && pre.threads[t].pc
                != plan.wait_full_pc as nat && !is_compute_pc(
                &plan.compute,
                pre.threads[t].pc as usize,
            );
        lemma_wgmma_progress_p1_single(pc, pre, g, t)
    } else {
        lemma_wgmma_progress_p1_sync(pc, pre, g)
    }
}

/// Inductive finite terminal continuation (`cta_extension`) by well-founded induction on
/// `wgmma_progress_rank`.
pub(super) proof fn lemma_wgmma_progress(pc: PipelineStepCtx, st: CtaState, g: PipeGhost) -> (ext:
    Seq<CtaState>)
    requires
        pc.valid_env(),
        pc.plan.kind is WgmmaSs,
        pc.common_inv(st, g),
        wgmma_extra(pc, st, g),
    ensures
        pc.cta_ext(st, ext),
    decreases wgmma_progress_rank(pc.lines(), &pc.plan, pc.num_iters(), st, g),
{
    if cta_terminal(pc.lines(), st) {
        seq![st]
    } else {
        let (next, g2) = lemma_wgmma_progress_step(pc, st, g);
        let tail = lemma_wgmma_progress(pc, next, g2);
        let ext = seq![st] + tail;
        assert(ext[0] == st && ext.last() == tail.last());
        assert forall|k: int| 0 <= k && k + 1 < ext.len() implies pc.cta_step(
            #[trigger] ext[k],
            ext[k + 1],
        ) by {
            if k == 0 {
                assert(ext[0] == st && ext[1] == next);
            } else {
                assert(ext[k] == tail[k - 1] && ext[k + 1] == tail[k]);
            }
        }
        ext
    }
}

} // verus!
