//! Progress-rank termination metric, single-thread and warp rank-decrease lemmas,
//! and single-thread progress steps (sync, pure, control, store) for `MmaSync`.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_ctrl::*;
use super::cta_mma_inv::*;
use super::cta_store::*;
use super::cta_sync_init::*;
use super::cta_sync_ring::*;
use super::cta_wf::*;
use super::plan::*;
use super::ring_state::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Strictly decreasing per-thread remaining work rank (handles spin-wait `Some(false)` as
/// `base + 7 -> base + 6 -> base + 5 -> base + 4 -> base - 4`, and `TmaLoadG2S` as `-4 + 1`).
pub open spec fn thread_rem_rank(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
    t: int,
) -> nat {
    let pc = st.threads[t].pc;
    let l_len = lines.len();
    let iter_w = 4 * l_len + 20;
    if pc >= plan.loop_exit_pc as nat {
        if pc <= plan.ret_pc as nat {
            (plan.ret_pc as nat - pc) as nat
        } else {
            0nat
        }
    } else {
        let rem_iters = if num_iters >= g.t_iter[t] {
            (num_iters - g.t_iter[t]) as nat
        } else {
            0nat
        };
        let pc_rem: nat = if pc == (plan.wait_empty_pc + 1) as nat {
            let b: nat = (4 * (plan.loop_back_pc as nat - plan.wait_empty_pc as nat)) as nat;
            if st.threads[t].p[wait_pred_at(lines, plan.wait_empty_pc).id as int] == Some(true) {
                b + 4
            } else {
                b + 7
            }
        } else if pc == plan.wait_empty_pc as nat {
            ((4 * (plan.loop_back_pc as nat - plan.wait_empty_pc as nat)) as nat) + 5
        } else if pc == (plan.wait_empty_pc - 1) as nat {
            ((4 * (plan.loop_back_pc as nat - plan.wait_empty_pc as nat)) as nat) + 6
        } else if pc == (plan.wait_full_pc + 1) as nat {
            let b: nat = (4 * (plan.loop_back_pc as nat - plan.wait_full_pc as nat)) as nat;
            if st.threads[t].p[wait_pred_at(lines, plan.wait_full_pc).id as int] == Some(true) {
                b + 4
            } else {
                b + 7
            }
        } else if pc == plan.wait_full_pc as nat {
            ((4 * (plan.loop_back_pc as nat - plan.wait_full_pc as nat)) as nat) + 5
        } else if pc == (plan.wait_full_pc - 1) as nat {
            ((4 * (plan.loop_back_pc as nat - plan.wait_full_pc as nat)) as nat) + 6
        } else {
            (4 * (plan.loop_back_pc as nat + 1 - pc)) as nat
        };
        l_len + rem_iters * iter_w + pc_rem
    }
}

pub open spec fn sum_thread_ranks(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
    n: nat,
) -> nat
    decreases n,
{
    if n == 0 {
        0nat
    } else {
        sum_thread_ranks(lines, plan, num_iters, st, g, (n - 1) as nat) + thread_rem_rank(
            lines,
            plan,
            num_iters,
            st,
            g,
            (n - 1) as int,
        )
    }
}

/// Combined single-`nat` progress rank for `cta_extension` termination induction.
pub open spec fn cta_progress_rank(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> nat {
    sum_thread_ranks(lines, plan, num_iters, st, g, 32) + st.pending_loads.len()
}

pub proof fn lemma_sum_thread_ranks_delta(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    st1: CtaState,
    g1: PipeGhost,
    st2: CtaState,
    g2: PipeGhost,
    n: nat,
    t: int,
    delta: nat,
)
    requires
        n <= 32,
        -1 <= t < n as int,
        t >= 0 ==> thread_rem_rank(lines, plan, num_iters, st2, g2, t) + delta <= thread_rem_rank(
            lines,
            plan,
            num_iters,
            st1,
            g1,
            t,
        ),
        t >= 0 ==> forall|u: int|
            0 <= u < n as int && u != t ==> thread_rem_rank(lines, plan, num_iters, st2, g2, u)
                == thread_rem_rank(lines, plan, num_iters, st1, g1, u),
        t == -1 ==> forall|u: int|
            0 <= u < n as int ==> thread_rem_rank(lines, plan, num_iters, st2, g2, u) + delta
                <= thread_rem_rank(lines, plan, num_iters, st1, g1, u),
    ensures
        t >= 0 ==> sum_thread_ranks(lines, plan, num_iters, st2, g2, n) + delta <= sum_thread_ranks(
            lines,
            plan,
            num_iters,
            st1,
            g1,
            n,
        ),
        t == -1 ==> sum_thread_ranks(lines, plan, num_iters, st2, g2, n) + n * delta
            <= sum_thread_ranks(lines, plan, num_iters, st1, g1, n),
    decreases n,
{
    if n > 0 {
        if t == -1 {
            lemma_sum_thread_ranks_delta(
                lines,
                plan,
                num_iters,
                st1,
                g1,
                st2,
                g2,
                (n - 1) as nat,
                -1,
                delta,
            );
            assert(((n - 1) as nat) * delta + delta == n * delta) by (nonlinear_arith)
                requires
                    n > 0,
            ;
        } else if t == (n - 1) as int {
            lemma_sum_thread_ranks_delta(
                lines,
                plan,
                num_iters,
                st1,
                g1,
                st2,
                g2,
                (n - 1) as nat,
                -1,
                0,
            );
        } else {
            lemma_sum_thread_ranks_delta(
                lines,
                plan,
                num_iters,
                st1,
                g1,
                st2,
                g2,
                (n - 1) as nat,
                t,
                delta,
            );
        }
    }
}

pub proof fn lemma_mma_single_rank_dec(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
)
    requires
        0 <= t < 32,
        pre.threads.len() == 32 && post.threads.len() == 32,
        g.t_iter.len() == 32 && g2.t_iter.len() == 32,
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_br_pc == plan.loop_hdr_pc + 2
            && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
            && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
            < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
            && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1
            < plan.wait_full_pc && plan.wait_full_pc + 1 < plan.arrive_empty_pc
            && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc == plan.loop_back_pc
            + 1 && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len(),
        forall|u: int|
            0 <= u < 32 && u != t ==> post.threads[u] == pre.threads[u] && g2.t_iter[u]
                == g.t_iter[u],
        ({
            let pc = pre.threads[t].pc;
            let pc2 = post.threads[t].pc;
            let is_prod = pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat
                || pc == plan.prod_sites[2].pc as nat;
            &&& pc < plan.ret_pc as nat && pc2 <= plan.ret_pc as nat
            &&& g.t_iter[t] <= num_iters && g2.t_iter[t] <= num_iters
            &&& (is_prod ==> post.pending_loads.len() <= pre.pending_loads.len() + 1)
            &&& (!is_prod ==> post.pending_loads == pre.pending_loads)
            &&& ((pc == plan.loop_back_pc as nat && pc2 == plan.loop_hdr_pc as nat && g.t_iter[t]
                < num_iters && g2.t_iter[t] == g.t_iter[t] + 1) || (pc != plan.loop_back_pc as nat
                && g2.t_iter[t] == g.t_iter[t] && ((pc == plan.wait_empty_pc as nat && pc2 == pc + 1
                && post.threads[t].p[wait_pred_at(lines, plan.wait_empty_pc).id as int] == Some(
                true,
            )) || (pc == (plan.wait_empty_pc + 1) as nat && pc2 == (
            if pre.threads[t].p[wait_pred_at(lines, plan.wait_empty_pc).id as int] == Some(true) {
                pc + 1
            } else {
                (plan.wait_empty_pc - 1) as nat
            })) || (pc == plan.wait_full_pc as nat && pc2 == pc + 1
                && post.threads[t].p[wait_pred_at(lines, plan.wait_full_pc).id as int] == Some(
                true,
            )) || (pc == (plan.wait_full_pc + 1) as nat && pc2 == (if pre.threads[t].p[wait_pred_at(
                lines,
                plan.wait_full_pc,
            ).id as int] == Some(true) {
                pc + 1
            } else {
                (plan.wait_full_pc - 1) as nat
            })) || (pc != plan.wait_empty_pc as nat && pc != (plan.wait_empty_pc + 1) as nat && pc
                != plan.wait_full_pc as nat && pc != (plan.wait_full_pc + 1) as nat && pc2 > pc
                && pc2 != (plan.wait_empty_pc + 1) as nat && pc2 != (plan.wait_full_pc + 1) as nat
                && (pc2 == plan.wait_empty_pc as nat ==> pc == (plan.wait_empty_pc - 1) as nat) && (
            pc2 == plan.wait_full_pc as nat ==> pc == (plan.wait_full_pc - 1) as nat)))))
        }),
    ensures
        cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
            lines,
            plan,
            num_iters,
            pre,
            g,
        ),
{
    let pc = pre.threads[t].pc;
    let is_prod = pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat;
    let delta: nat = if is_prod {
        4nat
    } else {
        1nat
    };
    if pc == plan.loop_back_pc as nat {
        let r1 = (num_iters - g.t_iter[t]) as nat;
        let r2 = (num_iters - g2.t_iter[t]) as nat;
        assert(r1 == r2 + 1);
        let iw = 4 * lines.len() + 20;
        assert(r1 * iw == r2 * iw + iw) by (nonlinear_arith)
            requires
                r1 == r2 + 1,
        ;
    }
    assert(thread_rem_rank(lines, plan, num_iters, post, g2, t) + delta <= thread_rem_rank(
        lines,
        plan,
        num_iters,
        pre,
        g,
        t,
    ));
    lemma_sum_thread_ranks_delta(lines, plan, num_iters, pre, g, post, g2, 32, t, delta);
}

pub proof fn lemma_mma_warp_rank_dec(
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    is_tma: bool,
)
    requires
        pre.threads.len() == 32 && post.threads.len() == 32,
        g.t_iter.len() == 32 && g2.t_iter.len() == 32,
        plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc
            < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
            && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
            && plan.ret_pc + 1 == lines.len(),
        g2.t_iter == g.t_iter,
        is_tma ==> post.threads == pre.threads && post.pending_loads.len()
            < pre.pending_loads.len(),
        !is_tma ==> post.pending_loads == pre.pending_loads && (forall|u: int|
            0 <= u < 32 ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc + 1 && (
            pre.threads[u].pc == plan.barsync_pc as nat || ((plan.wait_full_pc as nat + 1)
                < pre.threads[u].pc < (plan.arrive_empty_pc as nat)))),
    ensures
        cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
            lines,
            plan,
            num_iters,
            pre,
            g,
        ),
{
    if is_tma {
        lemma_sum_thread_ranks_delta(lines, plan, num_iters, pre, g, post, g2, 32, -1, 0);
    } else {
        assert forall|u: int| 0 <= u < 32 implies thread_rem_rank(
            lines,
            plan,
            num_iters,
            post,
            g2,
            u,
        ) + 4 <= thread_rem_rank(lines, plan, num_iters, pre, g, u) by {
            let _ = post.threads[u];
        }
        lemma_sum_thread_ranks_delta(lines, plan, num_iters, pre, g, post, g2, 32, -1, 4);
    }
}

/// Phase-0 single-thread sync progress (`MbarrierInit` and `FenceMbarrierInitReleaseCluster`).
proof fn lemma_mma_progress_sync_init(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
        cta_threads_well_formed(pre),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let pc = pre.threads[t].pc;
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& (pc == plan.init_fence_pc as nat || exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc as nat == pc)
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    hide(thread_rem_rank);
    hide(sum_thread_ranks);
    hide(cta_progress_rank);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32 && g.t_iter[t] <= num_iters && pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc
        == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1
        == lines.len()) by {
        reveal(PipelinePlan::sites_valid);
    }
    if pc == plan.init_fence_pc as nat {
        assert(g.phase == 0 && t == 0) by {
            if g.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        let (post, g_raw) = lemma_pipe_step_init_fence(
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0] == spec_with_pc(pre.threads[0], pc + 1) && sym_subsumes(
            plan.sym_at@[pc as int],
            plan.sym_at@[(pc + 1) as int],
        ) && post.threads.len() == 32 && g_raw.phase == 0) by {
            reveal(cta_step_single_thread);
            reveal(pipe_ghost_ok);
            reveal(PipelinePlan::sites_valid);
            if g_raw.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = post.threads[0];
            }
        }
        let g2 = lemma_mma_keep_acc_ghost(
            s,
            p,
            l,
            inp,
            base,
            place,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g_raw,
            0,
        );
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            0,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, 0);
        (post, g2)
    } else {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc;
        assert(g.phase == 0 && t == 0) by {
            reveal(PipelinePlan::sites_valid);
            let _ = plan.init_sites@[i];
            if g.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        let (post, g_raw) = lemma_pipe_step_init_bar(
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
            i,
        );
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0] == spec_with_pc(pre.threads[0], pc + 1) && sym_subsumes(
            plan.sym_at@[pc as int],
            plan.sym_at@[(pc + 1) as int],
        ) && pc < plan.init_join_pc as nat && post.threads.len() == 32 && g_raw.phase == 0) by {
            reveal(cta_step_single_thread);
            reveal(pipe_ghost_ok);
            reveal(PipelinePlan::sites_valid);
            let _ = plan.init_sites@[i];
            if g_raw.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = post.threads[0];
            }
        }
        let g2 = lemma_mma_keep_acc_ghost(
            s,
            p,
            l,
            inp,
            base,
            place,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g_raw,
            0,
        );
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            0,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, 0);
        (post, g2)
    }
}

/// Phase-1 producer sync progress (`wait_empty_pc` and `prod_sites[0..3]`).
proof fn lemma_mma_progress_sync_prod(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
        cta_threads_well_formed(pre),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let pc = pre.threads[t].pc;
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& (pc == plan.wait_empty_pc as nat || pc == plan.prod_sites[0].pc as nat || pc
                == plan.prod_sites[1].pc as nat || pc == plan.prod_sites[2].pc as nat)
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    hide(thread_rem_rank);
    hide(sum_thread_ranks);
    hide(cta_progress_rank);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32 && g.t_iter[t] <= num_iters && pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_br_pc == plan.loop_hdr_pc + 2
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
        && plan.ret_pc + 1 == lines.len()) by {
        reveal(PipelinePlan::sites_valid);
    }
    assert(g.phase == 1 && t == 0) by {
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        reveal(pipe_phase1_ok);
        let _ = pre.threads[t];
    }
    if pc == plan.wait_empty_pc as nat {
        let (_, post, g2) = lemma_pipe_step_wait_empty(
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            0,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, 0);
        (post, g2)
    } else {
        let pidx: int = if pc == plan.prod_sites[0].pc as nat {
            0
        } else if pc == plan.prod_sites[1].pc as nat {
            1
        } else {
            2
        };
        let (post, g_raw) = lemma_pipe_step_prod_site(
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
            pidx,
        );
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, 0);
        assert(g_raw.phase == 1 && post.threads.len() == 32 && post.threads[0] == spec_with_pc(
            pre.threads[0],
            pc + 1,
        ) && sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[(pc + 1) as int])
            && post.pending_loads.len() <= pre.pending_loads.len() + 1) by {
            reveal(cta_step_single_thread);
            reveal(PipelinePlan::sites_valid);
            let _ = plan.prod_sites@[pidx];
            reveal(pipe_ghost_ok);
            if g_raw.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = post.threads[0];
            }
        }
        let g2 = lemma_mma_keep_acc_ghost(
            s,
            p,
            l,
            inp,
            base,
            place,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g_raw,
            0,
        );
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            0,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, 0);
        (post, g2)
    }
}

/// Phase-1 consumer sync progress (`wait_full_pc` and `arrive_empty_pc`).
proof fn lemma_mma_progress_sync_cons(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
        cta_threads_well_formed(pre),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let pc = pre.threads[t].pc;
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& (pc == plan.wait_full_pc as nat || pc == plan.arrive_empty_pc as nat)
            &&& (pc == plan.wait_full_pc as nat ==> tma_active_done(g.ta))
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    hide(thread_rem_rank);
    hide(sum_thread_ranks);
    hide(cta_progress_rank);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32 && g.t_iter[t] <= num_iters && pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_br_pc == plan.loop_hdr_pc + 2
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.compute->Mma_loads@[0].pc && plan.compute->Mma_loads@[0].pc
        < plan.compute->Mma_steps@.last().pc && plan.compute->Mma_steps@.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc
        == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1
        == lines.len()) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let last_st = plan.compute->Mma_steps@.last();
        let _ = plan.compute->Mma_loads@[last_st.a_load_idx as int];
    }
    assert(g.phase == 1) by {
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
    }
    if pc == plan.wait_full_pc as nat {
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
        assert(post.threads[t].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g,
            t,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g, t);
        (post, g)
    } else {
        let (post, g2) = lemma_pipe_step_arrive_empty(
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
        assert(post.threads[t].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            t,
        );
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
            reveal(pipe_ghost_ok);
            reveal(cta_step);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, t);
        (post, g2)
    }
}

/// Progress step for any non-collective, non-`Ret` single-thread instruction on thread `t`.
pub proof fn lemma_mma_progress_step_single(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
        cta_threads_well_formed(pre),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let pc = pre.threads[t].pc;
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& pc != plan.barsync_pc as nat
            &&& pc != plan.ret_pc as nat
            &&& !is_compute_pc(&plan.compute, pc as usize)
            &&& (pc == plan.wait_full_pc as nat ==> tma_active_done(g.ta))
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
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
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32 && g.t_iter[t] <= num_iters && pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    let pcu = pc as usize;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    if pc == plan.init_fence_pc as nat || exists|i: int|
        0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc {
        return lemma_mma_progress_sync_init(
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
    }
    if pc == plan.wait_empty_pc as nat || pc == plan.prod_sites[0].pc as nat || pc
        == plan.prod_sites[1].pc as nat || pc == plan.prod_sites[2].pc as nat {
        return lemma_mma_progress_sync_prod(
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
    }
    if pc == plan.wait_full_pc as nat || pc == plan.arrive_empty_pc as nat {
        return lemma_mma_progress_sync_cons(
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
    }
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < plan.compute->Mma_loads@[0].pc && plan.compute->Mma_loads@[0].pc
        < plan.compute->Mma_steps@.last().pc && plan.compute->Mma_steps@.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc
        == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1
        == lines.len()) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let last_st = plan.compute->Mma_steps@.last();
        let _ = plan.compute->Mma_loads@[last_st.a_load_idx as int];
    }
    let (post, g2): (CtaState, PipeGhost) = if plan.is_pure_pc(pcu) {
        let post = lemma_pipe_step_pure(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t);
        assert(post.threads.len() == 32 && g.t_iter.len() == 32 && post.threads[t].r.len()
            == pre.threads[t].r.len()) by {
            reveal(pipe_ghost_ok);
            reveal(super::sym_val::SymRegFile::agrees);
            reveal(PipelinePlan::sites_valid);
            let _ = pre.threads[t];
            let _ = post.threads[t];
            let _ = plan.sym_at@[pc as int];
            let _ = plan.sym_at@[(pc + 1) as int];
        }
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g,
            t,
        );
        (post, g)
    } else if is_ctrl_pc(plan, pc) {
        let (post, g_raw) = lemma_pipe_step_ctrl(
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
        lemma_ctrl_step_frame(s, p, l, inp, place, members, plan, pre, post, t);
        assert(g_raw.phase == g.phase && post.threads.len() == 32) by {
            reveal(cta_step_single_thread);
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
            let _ = post.threads[t];
        }
        let g2 = lemma_mma_keep_acc_ghost(
            s,
            p,
            l,
            inp,
            base,
            place,
            members,
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g_raw,
            t,
        );
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            t,
        );
        (post, g2)
    } else {
        let si = choose|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
        let (post, g2) = lemma_pipe_step_store(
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
            si,
        );
        lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
        assert(post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.pending_loads
            == pre.pending_loads && g2.t_iter.len() == 32 && pc > plan.loop_exit_pc as nat && pc
            < plan.ret_pc as nat && !is_compute_pc(&plan.compute, pcu)) by {
            reveal(cta_step_single_thread);
            reveal(pipe_ghost_ok);
            reveal(PipelinePlan::sites_valid);
            reveal(mma_compute_sites_ok);
            let _ = plan.store_sites@[si];
        }
        lemma_mma_extra_preserve_single(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            pre,
            post,
            g,
            g2,
            t,
        );
        (post, g2)
    };
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
        reveal(pipe_ghost_ok);
        reveal(cta_step);
    }
    assert(g2.t_iter[t] <= num_iters && post.threads.len() == 32) by {
        reveal(pipe_ghost_ok);
        let _ = post.threads[t];
    }
    lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
    lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
    if pc == plan.loop_back_pc as nat {
        assert(g.phase == 1 && g.t_iter[t] < num_iters) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
    }
    lemma_mma_single_rank_dec(lines, plan, num_iters, pre, post, g, g2, t);
    (post, g2)
}

} // verus!
