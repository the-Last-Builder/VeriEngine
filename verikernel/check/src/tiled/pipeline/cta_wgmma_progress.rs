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
proof fn lemma_wgmma_progress_p0(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 0,
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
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
    lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, 0);
    if exists|t: int| 0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat {
        let t = choose|t: int|
            0 <= t < 128 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat;
        let pc = pre.threads[t].pc;
        let pcu = pc as usize;
        assert(pcu as nat == pc);
        let (post, g2) = if pc == plan.init_br_pc || pc == plan.init_join_pc {
            lemma_pipe_step_ctrl(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t)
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
            lemma_pipe_step_init_bar(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, i)
        } else if pc == plan.init_fence_pc as nat {
            assert(t == 0) by {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
            lemma_pipe_step_init_fence(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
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
            lemma_wgmma_pure_inside(
                s,
                p,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
                t,
            );
            let p2 = lemma_pipe_step_pure(
                s,
                p,
                l,
                inp,
                base,
                mem,
                choices,
                svc,
                plan,
                c,
                pre,
                g,
                t,
            );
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
        lemma_wgmma_extra_preserve_outside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
        );
        lemma_sum_p0_rem_step(plan, pre, post, t, 128);
        (post, g2)
    } else {
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] pre.threads[u]).pc
            == plan.barsync_pc as nat by {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[u];
        }
        let (post, g2) = lemma_pipe_step_barsync(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            pre,
            g,
        );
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
        lemma_wgmma_extra_preserve_outside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
        );
        lemma_sum_p1_rank_bounds_and_drop(lines, plan, num_iters, pre, post, g, g2, 128, false);
        let w = wgmma_iter_weight(plan);
        assert(128 * ((num_iters + 1) * w) <= (num_iters + 1) * (128 * w + 16))
            by (nonlinear_arith);
        (post, g2)
    }
}

/// Phase-1 single-thread progress step when `pending_loads` is empty and thread `t` sits at
/// a non-`ret_pc`, non-`wait_full_pc`, non-compute PC.
proof fn lemma_wgmma_progress_p1_single(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    t: int,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 128,
        g.phase == 1,
        pre.pending_loads.len() == 0,
        pre.threads[t].pc < plan.ret_pc as nat,
        pre.threads[t].pc != plan.wait_full_pc as nat,
        !is_compute_pc(&plan.compute, pre.threads[t].pc as usize),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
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
        && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < fence_pc && fence_pc < step0_pc && step0_pc <= wait_pc && wait_pc < plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc() && cta_state_shapes(pre, 128)
        && g.t_iter.len() == 128 && g.t_iter[t] <= num_iters && pre.threads[t].pc
        > plan.barsync_pc as nat) by {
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
    let (post, g2) = if pc == plan.loop_hdr_pc || pc == plan.loop_br_pc || pc == plan.prod_br_pc
        || pc == plan.wait_empty_pc - 1 || pc == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc
        || pc == plan.wait_full_pc - 1 || pc == plan.wait_full_pc + 1 || pc == plan.loop_back_pc
        || pc == plan.loop_exit_pc {
        let (p2, g2) = lemma_pipe_step_ctrl(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            pre,
            g,
            t,
        );
        assert(post_rank_check(lines, plan, num_iters, pre, p2, g, g2, t)) by {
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
        (p2, g2)
    } else if pc == plan.wait_empty_pc as nat {
        assert(t == 0 && pre.pending_wgmmas.len() == 0) by {
            reveal(pipe_phase1_ok);
            reveal(wgmma_extra_inv);
            let _ = pre.threads[t];
        }
        let (_, p_ready, g_ready) = lemma_pipe_step_wait_empty(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            pre,
            g,
        );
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
        lemma_pipe_step_prod_site(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, pidx)
    } else if pc == plan.arrive_empty_pc as nat {
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, t);
        lemma_pipe_step_arrive_empty(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t)
    } else if exists|i: int|
        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu {
        let si = choose|i: int|
            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu;
        assert(plan.loop_exit_pc < plan.store_sites@[si].pc) by {
            reveal(PipelinePlan::sites_valid);
            let _ = plan.store_sites@[si];
        }
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, t);
        lemma_pipe_step_store(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t, si)
    } else {
        assert(plan.is_pure_pc(pcu)) by {
            reveal(PipelinePlan::sites_valid);
            assert(!(exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu));
        }
        lemma_wgmma_pure_inside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            g,
            t,
        );
        let p2 = lemma_pipe_step_pure(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t);
        (p2, g)
    };
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
        reveal(cta_step);
        reveal(pipe_ghost_ok);
        assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t));
    }
    if !(fence_pc < pc && pc <= wait_pc) {
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, t);
        assert(post.pending_wgmmas.len() == 0 && !(fence_pc < post.threads[t].pc
            && post.threads[t].pc <= wait_pc));
        lemma_wgmma_extra_preserve_outside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
        );
    } else {
        assert(g2 == g && plan.is_pure_pc(pcu));
        lemma_wgmma_extra_preserve_pure_inside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            t,
        );
    }
    assert(post.threads.len() == 128 && g2.phase == 1 && g2.t_iter.len() == 128 && g2.t_iter[t]
        <= num_iters) by {
        reveal(pipe_ghost_ok);
        let _ = post.threads[t];
    }
    lemma_sum_p1_rank_single_delta(lines, plan, num_iters, pre, post, g, g2, t, 128);
    (post, g2)
}

/// Phase-1 synchronous progress step when `pending_loads` is empty and every thread sits at
/// `ret_pc`, `wait_full_pc`, or a WGMMA collective PC (and `!cta_terminal`).
proof fn lemma_wgmma_progress_p1_sync(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 1,
        pre.pending_loads.len() == 0,
        !cta_terminal(kernel_lines(p), pre),
        forall|t: int|
            0 <= t < 128 ==> pre.threads[t].pc == plan.ret_pc as nat || pre.threads[t].pc
                == plan.wait_full_pc as nat || is_compute_pc(
                &plan.compute,
                pre.threads[t].pc as usize,
            ),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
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
        lemma_wgmma_terminal_equiv(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g);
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
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, t);
        let (_, post) = lemma_pipe_step_wait_full(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            pre,
            g,
            t,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(cta_step);
            reveal(pipe_ghost_ok);
            assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t));
        }
        assert(post.threads.len() == 128) by {
            reveal(pipe_ghost_ok);
        }
        lemma_wgmma_extra_preserve_outside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g,
        );
        lemma_sum_p1_rank_single_delta(lines, plan, num_iters, pre, post, g, g, t, 128);
        (post, g)
    } else {
        assert forall|u: int| 0 <= u < 128 implies is_compute_pc(
            &plan.compute,
            (#[trigger] pre.threads[u]).pc as usize,
        ) by {
            let _ = pre.threads[u];
        }
        lemma_wgmma_progress_p1_wgmma(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
    }
}

/// Finish any warpgroup collective progress step: derive `cta_step` and strict
/// `wgmma_progress_rank` drop from `cta_step_warpgroup(..., wpc)`.
proof fn lemma_wgmma_p1_wgmma_finish(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    wpc: nat,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 1 && g2.phase == 1 && g2.t_iter == g.t_iter,
        plan.wait_full_pc + 1 < wpc && wpc + 1 < plan.ret_pc,
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& g.k_col < num_iters
            &&& (forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, wpc)
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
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
    lemma_sum_p1_rank_bounds_and_drop(lines, plan, num_iters, pre, post, g, g2, 128, true);
}

/// Phase-1 warpgroup collective progress step (`WgmmaFence` or `WgmmaMmaAsyncSsBf16` when
/// `pending_wgmmas.len() < k_steps`).
proof fn lemma_wgmma_p1_wgmma_pre_commit(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 1,
        pre.pending_loads.len() == 0,
        match plan.kind {
            PipelineKind::WgmmaSs { k_steps, .. } => pre.pending_wgmmas.len() < k_steps as nat,
            _ => false,
        },
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& g.k_col < num_iters
            &&& tma_active_done(g.ta)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& (forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col)
            &&& (forall|u: int|
                0 <= u < 128 ==> is_compute_pc(
                    &plan.compute,
                    (#[trigger] pre.threads[u]).pc as usize,
                ))
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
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
                let post = lemma_wgmma_step_fence(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                );
                assert(plan.wait_full_pc + 1 < *fpc && *fpc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    post,
                    g,
                    g,
                    *fpc as nat,
                );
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
                let post = lemma_wgmma_step_issue_exists(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                    m as int,
                );
                assert(plan.wait_full_pc + 1 < step_pcs@[m as int] && step_pcs@[m as int] + 1
                    < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    post,
                    g,
                    g,
                    step_pcs@[m as int] as nat,
                );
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
proof fn lemma_wgmma_p1_wgmma_post_commit(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 1,
        pre.pending_loads.len() == 0,
        match plan.kind {
            PipelineKind::WgmmaSs { k_steps, .. } => pre.pending_wgmmas.len() == k_steps as nat,
            _ => false,
        },
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& g.k_col < num_iters
            &&& tma_active_done(g.ta)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& (forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col)
            &&& (forall|u: int|
                0 <= u < 128 ==> is_compute_pc(
                    &plan.compute,
                    (#[trigger] pre.threads[u]).pc as usize,
                ))
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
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
                let post = lemma_wgmma_step_commit(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                );
                assert(plan.wait_full_pc + 1 < *commit_pc && *commit_pc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    post,
                    g,
                    g,
                    *commit_pc as nat,
                );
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
                let (post, g2) = lemma_wgmma_step_wait(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                );
                assert(plan.wait_full_pc + 1 < *wtpc && *wtpc + 1 < plan.ret_pc) by {
                    reveal(PipelinePlan::sites_valid);
                    reveal(PipelinePlan::compute_valid);
                    reveal(wgmma_pcs_sorted);
                }
                lemma_wgmma_p1_wgmma_finish(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    post,
                    g,
                    g2,
                    *wtpc as nat,
                );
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
proof fn lemma_wgmma_progress_p1_wgmma(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        g.phase == 1,
        pre.pending_loads.len() == 0,
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& g.k_col < num_iters
            &&& tma_active_done(g.ta)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& (forall|u: int| 0 <= u < 128 ==> #[trigger] g.t_iter[u] == g.k_col)
            &&& (forall|u: int|
                0 <= u < 128 ==> is_compute_pc(
                    &plan.compute,
                    (#[trigger] pre.threads[u]).pc as usize,
                ))
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    match plan.kind {
        PipelineKind::WgmmaSs { k_steps, .. } => {
            assert(pre.pending_wgmmas.len() <= k_steps as nat) by {
                reveal(wgmma_extra_inv);
            }
            if pre.pending_wgmmas.len() < k_steps as nat {
                lemma_wgmma_p1_wgmma_pre_commit(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                )
            } else {
                lemma_wgmma_p1_wgmma_post_commit(
                    s,
                    p,
                    l,
                    inp,
                    base,
                    mem,
                    choices,
                    svc,
                    plan,
                    c,
                    pre,
                    g,
                )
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
proof fn lemma_wgmma_progress_step(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& !cta_terminal(lines, pre)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
            &&& wgmma_progress_rank(lines, plan, num_iters, post, g2) < wgmma_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 128) && g.t_iter.len() == 128 && (g.phase == 0 || g.phase == 1)
        && (forall|u: int| 0 <= u < 128 ==> (#[trigger] pre.threads[u]).pc <= plan.ret_pc as nat))
        by {
        reveal(pipe_ghost_ok);
        reveal(wgmma_extra_inv);
    }
    if g.phase == 0 {
        lemma_wgmma_progress_p0(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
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
        let g2 = lemma_pipe_step_tma_service(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            pre,
            post,
            g,
            0,
            chunk,
            reads,
        );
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
        lemma_wgmma_extra_preserve_outside(
            s,
            p,
            l,
            inp,
            base,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
        );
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
        lemma_wgmma_progress_p1_single(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t)
    } else {
        lemma_wgmma_progress_p1_sync(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
    }
}

/// Inductive finite terminal continuation (`cta_extension`) by well-founded induction on
/// `wgmma_progress_rank`.
pub(super) proof fn lemma_wgmma_progress(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    st: CtaState,
    g: PipeGhost,
) -> (ext: Seq<CtaState>)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, st, g)
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, st, g)
        }),
    ensures
        cta_extension(
            s,
            l,
            inp,
            svc,
            c,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            st,
            ext,
        ),
    decreases
            wgmma_progress_rank(
                kernel_lines(p),
                plan,
                (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
                st,
                g,
            ),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    if cta_terminal(lines, st) {
        seq![st]
    } else {
        let (next, g2) = lemma_wgmma_progress_step(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            st,
            g,
        );
        let tail = lemma_wgmma_progress(s, p, l, inp, base, mem, choices, svc, plan, c, next, g2);
        let ext = seq![st] + tail;
        assert(ext[0] == st && ext.last() == tail.last());
        assert forall|k: int| 0 <= k && k + 1 < ext.len() implies cta_step(
            s,
            l,
            inp,
            svc,
            c,
            place,
            lines,
            members,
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
