//! End-to-end per-CTA execution proof (`cta_prefix` invariant, `cta_state_safe`,
//! finite `cta_extension` progress, and terminal convergence) for warpgroup
//! (`PipelineKind::WgmmaSs`) multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_store::*;
use super::cta_sync_init::*;
use super::cta_sync_ring::*;
use super::cta_wf::*;
use super::cta_wgmma_issue::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_progress::*;
use super::cta_wgmma_sync::*;
use super::plan::*;
use super::ring_complete::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Pure model helper: any `cta_step_warpgroup` advances all 128 threads from `pc` to `pc + 1`
/// and leaves `pending_loads` unchanged.
pub(super) proof fn lemma_cta_step_warpgroup_pc_frame(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    pc: nat,
)
    requires
        pre.threads.len() == 128,
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, pc),
    ensures
        post.threads.len() == 128,
        post.pending_loads == pre.pending_loads,
        forall|t: int|
            0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == pc && post.threads[t].pc == pc + 1,
{
    reveal(cta_step_warpgroup);
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] pre.threads[t]).pc == pc
        && post.threads[t].pc == pc + 1 by {
        let wg_pre = pre.threads.subrange(0, 128);
        assert(wg_pre[t] == pre.threads[t]);
        match lines[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } => {
                let cutoff = if pre.next_wgmma_group[0] > max_pending as nat {
                    (pre.next_wgmma_group[0] - max_pending as nat) as nat
                } else {
                    0nat
                };
                lemma_wgmma_retire_threads_len_only(pre.pending_wgmmas, 0, cutoff, pre.threads);
            },
            _ => {},
        }
    }
}

proof fn lemma_wgmma_retire_threads_len_only(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
)
    ensures
        wgmma_retire_threads(pending, g, cutoff, threads).len() == threads.len(),
    decreases pending.len(),
{
    if pending.len() > 0 {
        lemma_wgmma_retire_threads_len_only(pending.drop_last(), g, cutoff, threads);
    }
}

/// Pure model helper: `cta_step_single_thread` cannot fire on `Ret`, `BarSync`, or WGMMA
/// collective instructions, and a valid `WgmmaSs` program has zero `CollectiveScope::Warp` lines.
proof fn lemma_wgmma_line_kinds(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    t: int,
    pc: nat,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        pc < lines.len(),
    ensures
        !line_in_scope(lines[pc as int], CollectiveScope::Warp),
        (pc == plan.ret_pc || pc == plan.barsync_pc || is_compute_pc(&plan.compute, pc as usize))
            && 0 <= t < members.len() && pre.threads.len() == members.len() && pre.threads[t].pc
            == pc ==> !cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t),
        !(pc == plan.ret_pc || pc == plan.barsync_pc || is_compute_pc(&plan.compute, pc as usize))
            ==> !line_in_scope(lines[pc as int], CollectiveScope::Block) && !line_in_scope(
            lines[pc as int],
            CollectiveScope::Warpgroup,
        ),
        line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) ==> is_compute_pc(
            &plan.compute,
            pc as usize,
        ),
        lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) ==> pc
            == plan.barsync_pc as nat,
        lines[pc as int] is Ret ==> pc == plan.ret_pc as nat,
        !(pc == plan.ret_pc || pc == plan.barsync_pc || is_compute_pc(&plan.compute, pc as usize))
            ==> !(lines[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::pure_lines_valid);
    reveal(cta_step_single_thread);
    reveal(wgmma_pcs_sorted);
    let pcu = pc as usize;
    assert(pcu as nat == pc);
    if pc == plan.ret_pc as nat {
        assert(lines[pc as int] is Ret);
    } else if pc == plan.barsync_pc as nat {
        assert(lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }));
    } else if is_compute_pc(&plan.compute, pcu) {
        match (plan.kind, &plan.compute) {
            (
                PipelineKind::WgmmaSs { k_steps, .. },
                ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
            ) => {
                if pcu == *fence_pc {
                    assert(lines[pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaFence,
                    }));
                } else if pcu == *commit_pc {
                    assert(lines[pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaCommitGroup,
                    }));
                } else if pcu == *wait_pc {
                    assert(lines[pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
                    }));
                } else {
                    let ks = choose|i: int|
                        0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                    assert(0 <= ks < k_steps as int);
                    assert(lines[pc as int] matches FlatPtxLine::Inst {
                        inst: KernelInst::WgmmaMmaAsyncSsBf16 { .. },
                    });
                }
            },
            _ => {},
        }
    } else if pc == plan.init_br_pc || pc == plan.init_join_pc || pc == plan.loop_hdr_pc || pc
        == plan.loop_br_pc || pc == plan.prod_br_pc || pc == plan.wait_empty_pc - 1 || pc
        == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc == plan.wait_full_pc - 1 || pc
        == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc == plan.loop_exit_pc {
        assert(lines[pc as int] !is Inst && lines[pc as int] !is Ret);
    } else if pc == plan.init_fence_pc as nat || pc == plan.wait_empty_pc as nat || pc
        == plan.wait_full_pc as nat || pc == plan.arrive_empty_pc as nat || pc
        == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat {
        let _ = plan.prod_sites@[0];
        let _ = plan.prod_sites@[1];
        let _ = plan.prod_sites@[2];
    } else if exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu;
        let _ = plan.init_sites@[i];
    } else if exists|i: int|
        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu {
        let i = choose|i: int|
            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu;
        let _ = plan.store_sites@[i];
    } else {
        assert(plan.is_pure_pc(pcu));
        assert(pure_line_at(
            l,
            plan.env,
            lines[pc as int],
            plan.sym_at@[pc as int],
            plan.next_sym_after(pcu),
            (pcu as int) >= (plan.loop_exit_pc as int),
        ));
        reveal(pure_line_at);
    }
}

/// Preserve `wgmma_extra_inv` when a pure instruction advances one thread `t` strictly
/// inside `(fence_pc, wait_pc)` (leaving all collective/pending state intact).
pub(super) proof fn lemma_wgmma_extra_preserve_pure_inside(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        0 <= t < 128,
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, post, g),
        wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g),
        plan.is_pure_pc(pre.threads[t].pc as usize),
        match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => *fence_pc < pre.threads[t].pc
                && pre.threads[t].pc < *wait_pc,
            _ => false,
        },
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int| 0 <= u < 128 && u != t ==> post.threads[u] == pre.threads[u],
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
            && post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f,
    ensures
        wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g),
{
    hide(wgmma_pending_entry_ok);
    hide(pipe_common_inv);
    assert(plan.compute is Wgmma && pre.threads.len() == 128 && post.threads.len() == 128) by {
        reveal(PipelinePlan::compute_valid);
        reveal(pipe_common_inv);
        reveal(pipe_ghost_ok);
    }
    reveal(wgmma_extra_inv);
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            let pc = pre.threads[t].pc;
            let pcu = pc as usize;
            assert(k_steps >= 1 && step_pcs@.len() == k_steps as nat && pc < plan.ret_pc as nat
                && pcu as nat == pc && !is_compute_pc(&plan.compute, pcu) && pc != *fence_pc as nat
                && pc != *commit_pc as nat && pc != *wait_pc as nat && (forall|ks: int|
                0 <= ks < k_steps as int ==> pc != (#[trigger] step_pcs@[ks]) as nat)) by {
                reveal(PipelinePlan::compute_valid);
                reveal(PipelinePlan::sites_valid);
                reveal(wgmma_pcs_sorted);
                assert forall|ks: int| 0 <= ks < k_steps as int implies pc != (
                #[trigger] step_pcs@[ks]) as nat by {
                    if pc == step_pcs@[ks] as nat {
                        assert(step_pcs@[ks] == pcu);
                        assert(is_compute_pc(&plan.compute, pcu));
                    }
                }
            }
            let m = pre.pending_wgmmas.len();
            assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]).pc
                <= plan.ret_pc as nat by {
                let _ = pre.threads[u];
            }
            assert forall|u: int, ai: int|
                0 <= u < 128 && 0 <= ai < (n_dim / 2) as nat && (#[trigger] post.threads[u]).pc
                    <= *wait_pc as nat implies (#[trigger] g.acc_steps[u][ai]) == g.t_iter[u] * (
            k_steps as nat) by {
                let _ = pre.threads[u];
                assert(pre.threads[u].pc <= *wait_pc as nat);
            }
            if m == 0 {
                let _ = pre.threads[t];
                assert(pc < (*step_pcs)[0] as nat && (*step_pcs)[0] == step_pcs@[0]);
                assert(exists|u: int|
                    0 <= u < 128 && *fence_pc < (#[trigger] pre.threads[u]).pc && pre.threads[u].pc
                        <= (*step_pcs)[0]);
                assert(g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta)
                    && post.wgmma_seen_fence[0] && post.wgmma_unfenced_f[0] == Set::<u32>::empty());
                assert(*fence_pc < post.threads[t].pc && post.threads[t].pc <= (*step_pcs)[0]);
                assert forall|u: int| 0 <= u < 128 implies #[trigger] g.t_iter[u] == g.k_col by {
                    let _ = pre.threads[u];
                }
                assert forall|u: int| 0 <= u < 128 implies *fence_pc < (
                #[trigger] post.threads[u]).pc && post.threads[u].pc <= (*step_pcs)[0] by {
                    let _ = pre.threads[u];
                }
            } else {
                let committed = post.pending_wgmmas[0].group_id is Some;
                let _ = pre.threads[t];
                assert(pre.pending_wgmmas[0].group_id is Some == committed);
                assert forall|u: int| 0 <= u < 128 implies #[trigger] g.t_iter[u] == g.k_col by {
                    let _ = pre.threads[u];
                }
                assert forall|pi: int| 0 <= pi < m implies #[trigger] wgmma_pending_entry_ok(
                    l,
                    inp,
                    place,
                    members[0],
                    plan,
                    g,
                    n_dim,
                    k_steps,
                    committed,
                    post,
                    pi,
                ) by {
                    assert(wgmma_pending_entry_ok(
                        l,
                        inp,
                        place,
                        members[0],
                        plan,
                        g,
                        n_dim,
                        k_steps,
                        committed,
                        pre,
                        pi,
                    ));
                    reveal(wgmma_pending_entry_ok);
                }
                assert forall|u: int| 0 <= u < 128 implies {
                    let pcu = (#[trigger] post.threads[u]).pc;
                    &&& if m < k_steps as nat {
                        (*step_pcs)[(m - 1) as int] < pcu && pcu <= (*step_pcs)[m as int]
                    } else if !committed {
                        (*step_pcs)[(k_steps - 1) as int] < pcu && pcu <= *commit_pc
                    } else {
                        *commit_pc < pcu && pcu <= *wait_pc
                    }
                } by {
                    let _ = pre.threads[u];
                    if u == t {
                        if m < k_steps as nat {
                            assert(pc != step_pcs@[m as int] as nat);
                        }
                    }
                }
            }
        },
        _ => {
            assert(false);
        },
    }
}

/// If ANY thread `t` lies outside `(fence_pc, wait_pc]`, then `pending_wgmmas` is empty and
/// EVERY thread lies outside `(fence_pc, wait_pc]`.
pub(super) proof fn lemma_wgmma_outside_no_pending(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
    t: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        0 <= t < 128,
        st.threads.len() == 128,
        wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, st, g),
        match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => !(*fence_pc < st.threads[t].pc
                && st.threads[t].pc <= *wait_pc),
            _ => false,
        },
    ensures
        st.pending_wgmmas.len() == 0,
        match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => forall|u: int|
                0 <= u < 128 ==> !(*fence_pc < (#[trigger] st.threads[u]).pc && st.threads[u].pc
                    <= *wait_pc),
            _ => false,
        },
{
    reveal(PipelinePlan::compute_valid);
    reveal(wgmma_extra_inv);
    reveal(wgmma_pcs_sorted);
    let _ = st.threads[t];
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { k_steps, .. },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            let m = st.pending_wgmmas.len();
            if m > 0 {
                let _ = step_pcs@[0];
                if m < k_steps as nat {
                    let _ = step_pcs@[(m - 1) as int];
                    let _ = step_pcs@[m as int];
                    assert(step_pcs@[0] <= step_pcs@[(m - 1) as int]);
                    assert(step_pcs@[m as int] <= *commit_pc);
                } else {
                    let _ = step_pcs@[(k_steps - 1) as int];
                    assert(step_pcs@[0] <= step_pcs@[(k_steps - 1) as int]);
                }
                assert(false);
            }
            assert forall|u: int| 0 <= u < 128 implies !(*fence_pc < (#[trigger] st.threads[u]).pc
                && st.threads[u].pc <= *wait_pc) by {
                let _ = st.threads[u];
                if *fence_pc < st.threads[u].pc && st.threads[u].pc <= *wait_pc {
                    assert(st.threads[u].pc <= step_pcs@[0] as nat);
                    assert(*fence_pc < st.threads[t].pc && st.threads[t].pc <= step_pcs@[0] as nat);
                    assert(false);
                }
            }
        },
        _ => {},
    }
}

/// Preservation of `pipe_common_inv && wgmma_extra_inv` across any `cta_step_single_thread`.
proof fn lemma_wgmma_step_single_preserves(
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
    t: int,
) -> (g2: PipeGhost)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 128,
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
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t)
        }),
    ensures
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
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(pre.threads.len() == 128 && pre.threads[t].pc < lines.len() && lines.len()
        == plan.sym_at@.len() && plan.ret_pc + 1 == lines.len()) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    let pcu = pc as usize;
    assert(pcu as nat == pc);
    lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, pre, post, t, pc);
    assert(pc != plan.ret_pc && pc != plan.barsync_pc && !is_compute_pc(&plan.compute, pcu));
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
        && plan.loop_exit_pc < plan.ret_pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let outside_region = !(fence_pc < pc && pc <= wait_pc);
    if outside_region {
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, t);
    }
    assert(g.phase == 0 || g.phase == 1) by {
        reveal(pipe_ghost_ok);
    }
    if pc == plan.init_br_pc || pc == plan.init_join_pc || pc == plan.loop_hdr_pc || pc
        == plan.loop_br_pc || pc == plan.prod_br_pc || pc == plan.wait_empty_pc - 1 || pc
        == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc == plan.wait_full_pc - 1 || pc
        == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc == plan.loop_exit_pc {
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
        assert(post == p2);
        assert(!(fence_pc < post.threads[t].pc && post.threads[t].pc <= wait_pc));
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
        g2
    } else if exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu;
        assert(g.phase == 0 && t == 0 && pc < plan.init_fence_pc as nat && outside_region) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = plan.init_sites@[i];
            let _ = pre.threads[t];
        }
        let (p2, g2) = lemma_pipe_step_init_bar(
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
        assert(post == p2);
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
        g2
    } else if pc == plan.init_fence_pc as nat {
        assert(g.phase == 0 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
        let (p2, g2) = lemma_pipe_step_init_fence(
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
        assert(post == p2);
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
        g2
    } else if pc == plan.wait_empty_pc as nat {
        assert(g.phase == 1 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
        let (p_spin, p_ready, g_ready) = lemma_pipe_step_wait_empty(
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
        let g2 = if post == p_ready {
            g_ready
        } else {
            g
        };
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
        g2
    } else if pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat {
        let pidx: int = if pc == plan.prod_sites[0].pc as nat {
            0
        } else if pc == plan.prod_sites[1].pc as nat {
            1
        } else {
            2
        };
        assert(g.phase == 1 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
        let (p2, g2) = lemma_pipe_step_prod_site(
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
        assert(post == p2);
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
        g2
    } else if pc == plan.wait_full_pc as nat {
        assert(g.phase == 1) by {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        let (p_spin, p_ready) = lemma_pipe_step_wait_full(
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
        assert(post == p_spin || (tma_active_done(g.ta) && post == p_ready));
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
        g
    } else if pc == plan.arrive_empty_pc as nat {
        assert(g.phase == 1) by {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        let (p2, g2) = lemma_pipe_step_arrive_empty(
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
        assert(post == p2);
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
        g2
    } else if exists|i: int|
        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu {
        let si = choose|i: int|
            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu;
        assert(plan.store_sites@.len() == plan.kind.num_acc() && plan.loop_exit_pc
            < plan.store_sites@[si].pc && pre.pending_wgmmas.len() == 0) by {
            reveal(PipelinePlan::sites_valid);
            let _ = plan.store_sites@[si];
            assert(pc > wait_pc && outside_region);
        }
        let (p2, g2) = lemma_pipe_step_store(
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
        assert(post == p2);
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
        g2
    } else {
        assert(plan.is_pure_pc(pcu));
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
        assert(post == p2);
        if outside_region {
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
        } else {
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
        g
    }
}

/// Preservation of `pipe_common_inv && wgmma_extra_inv` across any `cta_step`.
proof fn lemma_wgmma_step_preserves(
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
) -> (g2: PipeGhost)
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
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
        }),
    ensures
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
                post,
                g2,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(pre.threads.len() == 128 && pre.pending_stores.len() == 0 && (g.phase == 0 || g.phase
        == 1)) by {
        reveal(pipe_ghost_ok);
    }
    reveal(cta_step);
    if exists|t: int|
        0 <= t < 128 && #[trigger] cta_step_single_thread(
            s,
            l,
            inp,
            place,
            lines,
            members,
            pre,
            post,
            t,
        ) {
        let t = choose|t: int|
            0 <= t < 128 && #[trigger] cta_step_single_thread(
                s,
                l,
                inp,
                place,
                lines,
                members,
                pre,
                post,
                t,
            );
        lemma_wgmma_step_single_preserves(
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
            t,
        )
    } else if exists|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(s, l, inp, members, pre, post, idx, chunk, reads) {
        let (idx, chunk, reads) = choose|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_service(s, l, inp, members, pre, post, idx, chunk, reads);
        assert(g.phase == 1 && pre.pending_loads.len() > 0) by {
            reveal(cta_step_tma_service);
            if g.phase == 0 {
                reveal(pipe_phase0_bars_ok);
                assert(pre.pending_loads.len() == 0);
            }
        }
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
            idx,
            chunk,
            reads,
        );
        assert(post.pending_wgmmas.len() == 0 && match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => forall|u: int|
                0 <= u < 128 ==> !(*fence_pc < (#[trigger] post.threads[u]).pc && post.threads[u].pc
                    <= *wait_pc),
            _ => false,
        }) by {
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
        g2
    } else if exists|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(s, l, pre, post, idx, snap_b, snap_i) {
        reveal(cta_step_tma_store_read);
        assert(false);
        g
    } else if exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(s, l, inp, members, pre, post, idx, written) {
        reveal(cta_step_tma_retire);
        assert(false);
        g
    } else if exists|wg_i: int, pc: nat| #[trigger]
        cta_step_warp(l, svc, c, place, lines, members, pre, post, wg_i, pc) {
        let (wg_i, pc) = choose|wg_i: int, pc: nat| #[trigger]
            cta_step_warp(l, svc, c, place, lines, members, pre, post, wg_i, pc);
        assert(pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp)) by {
            reveal(cta_step_warp);
        }
        lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, pre, post, 0, pc);
        assert(false);
        g
    } else if exists|wg_i: int, pc: nat| #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, wg_i, pc) {
        let (wg_i, pc) = choose|wg_i: int, pc: nat| #[trigger]
            cta_step_warpgroup(l, svc, c, place, lines, pre, post, wg_i, pc);
        assert(wg_i == 0 && pc < lines.len() && plan.ret_pc + 1 == lines.len() && line_in_scope(
            lines[pc as int],
            CollectiveScope::Warpgroup,
        )) by {
            reveal(cta_step_warpgroup);
            reveal(PipelinePlan::sites_valid);
        }
        let pcu = pc as usize;
        assert(pcu as nat == pc);
        lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, pre, post, 0, pc);
        assert(is_compute_pc(&plan.compute, pcu));
        lemma_cta_step_warpgroup_pc_frame(l, svc, c, place, lines, pre, post, pc);
        assert(plan.compute is Wgmma) by {
            reveal(PipelinePlan::compute_valid);
        }
        match (plan.kind, &plan.compute) {
            (
                PipelineKind::WgmmaSs { k_steps, .. },
                ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
            ) => {
                if pc == *fence_pc as nat {
                    let p2 = lemma_wgmma_step_fence(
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
                    let fpc_m = match &plan.compute {
                        ComputeSites::Wgmma { fence_pc: f, .. } => *f,
                        _ => 0usize,
                    };
                    assert(fpc_m == *fence_pc && cta_step_warpgroup(
                        l,
                        svc,
                        c,
                        (svc.placements)(c),
                        kernel_lines(p),
                        pre,
                        post,
                        0,
                        fpc_m as nat,
                    ));
                    assert(post == p2);
                    g
                } else if pc == *commit_pc as nat {
                    let p2 = lemma_wgmma_step_commit(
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
                    let cpc_m = match &plan.compute {
                        ComputeSites::Wgmma { commit_pc: cp, .. } => *cp,
                        _ => 0usize,
                    };
                    assert(cpc_m == *commit_pc && cta_step_warpgroup(
                        l,
                        svc,
                        c,
                        (svc.placements)(c),
                        kernel_lines(p),
                        pre,
                        post,
                        0,
                        cpc_m as nat,
                    ));
                    assert(post == p2);
                    g
                } else if pc == *wait_pc as nat {
                    let (p2, g2) = lemma_wgmma_step_wait(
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
                    let wpc_m = match &plan.compute {
                        ComputeSites::Wgmma { wait_pc: wp, .. } => *wp,
                        _ => 0usize,
                    };
                    assert(wpc_m == *wait_pc && cta_step_warpgroup(
                        l,
                        svc,
                        c,
                        (svc.placements)(c),
                        kernel_lines(p),
                        pre,
                        post,
                        0,
                        wpc_m as nat,
                    ));
                    assert(post == p2);
                    g2
                } else {
                    let ks = choose|i: int|
                        0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                    assert(0 <= ks < k_steps as int && pre.pending_wgmmas.len() == ks as nat) by {
                        reveal(PipelinePlan::compute_valid);
                        reveal(wgmma_extra_inv);
                        reveal(wgmma_pcs_sorted);
                        let _ = pre.threads[0];
                        let m = pre.pending_wgmmas.len();
                        if m == 0 {
                            assert(ks == 0);
                        } else if m < k_steps as nat {
                            assert(step_pcs@[(m - 1) as int] < step_pcs@[ks] && step_pcs@[ks]
                                <= step_pcs@[m as int]);
                            assert(ks == m as int);
                        } else {
                            assert(step_pcs@[(k_steps - 1) as int] < step_pcs@[ks]);
                            assert(false);
                        }
                    }
                    assert(cta_step_warpgroup(
                        l,
                        svc,
                        c,
                        place,
                        lines,
                        pre,
                        post,
                        0,
                        step_pcs@[ks] as nat,
                    ));
                    lemma_wgmma_step_issue_post(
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
                        ks,
                    );
                    g
                }
            },
            _ => {
                assert(false);
                g
            },
        }
    } else {
        let pc = choose|pc: nat|
            pc < lines.len() && (#[trigger] lines[pc as int]) == (FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            }) && (forall|u: int| 0 <= u < 128 ==> (#[trigger] pre.threads[u]).pc == pc);
        lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, pre, post, 0, pc);
        assert(pc == plan.barsync_pc as nat && g.phase == 0) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[0];
        }
        assert(match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => !(*fence_pc < pre.threads[0].pc
                && pre.threads[0].pc <= *wait_pc),
            _ => false,
        }) by {
            reveal(PipelinePlan::sites_valid);
            reveal(PipelinePlan::compute_valid);
        }
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, pre, g, 0);
        let (p2, g2) = lemma_pipe_step_barsync(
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
        assert(post == p2);
        assert(post.pending_wgmmas.len() == 0 && match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => forall|u: int|
                0 <= u < 128 ==> !(*fence_pc < (#[trigger] post.threads[u]).pc && post.threads[u].pc
                    <= *wait_pc),
            _ => false,
        }) by {
            reveal(PipelinePlan::sites_valid);
            reveal(PipelinePlan::compute_valid);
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
        g2
    }
}

/// Induction over `cta_prefix` establishing `pipe_common_inv`, `wgmma_extra_inv`, and
/// `cta_threads_well_formed` at `run.last()`.
proof fn lemma_wgmma_prefix_inv(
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
    run: Seq<CtaState>,
) -> (g: PipeGhost)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            run,
        ),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& run.len() >= 1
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
                run.last(),
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, run.last(), g)
            &&& cta_threads_well_formed(run.last())
        }),
    decreases run.len(),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(cta_prefix);
    if run.len() == 1 {
        assert(run[0] == cta_initial(p, mem, 128) && run.last() == run[0]);
        let g = lemma_pipe_init_inv(s, p, l, inp, base, mem, choices, svc, plan, c);
        lemma_wgmma_extra_init(s, p, l, inp, base, mem, choices, svc, plan, c, g);
        assert(spec_mem_well_formed(mem)) by {
            reveal(binding);
        }
        lemma_cta_initial_well_formed(p, mem, 128);
        g
    } else {
        let prev = run.drop_last();
        assert(cta_prefix(s, p, l, inp, svc, c, members, mem, prev)) by {
            assert forall|k: int| 0 <= k && k + 1 < prev.len() implies cta_step(
                s,
                l,
                inp,
                svc,
                c,
                place,
                lines,
                members,
                #[trigger] prev[k],
                prev[k + 1],
            ) by {
                assert(prev[k] == run[k] && prev[k + 1] == run[k + 1]);
            }
        }
        let g_prev = lemma_wgmma_prefix_inv(s, p, l, inp, base, mem, choices, svc, plan, c, prev);
        let pre = prev.last();
        let post = run.last();
        assert(pre == run[run.len() - 2] && post == run[run.len() - 1]);
        assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post));
        let g2 = lemma_wgmma_step_preserves(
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
            g_prev,
        );
        assert(cta_state_shapes(pre, 128) && pre.pending_stores.len() == 0) by {
            reveal(pipe_ghost_ok);
        }
        lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
        g2
    }
}

/// Per-thread safety helper extracted from `lemma_wgmma_state_safe`.
proof fn lemma_wgmma_thread_safe_one(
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
    t: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 128,
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, st, g)
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, st, g)
            &&& cta_threads_well_formed(st)
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let th = st.threads[t];
            &&& th.pc < lines.len()
            &&& spec_state_well_formed(th)
            &&& match lines[th.pc as int] {
                FlatPtxLine::Ret => true,
                line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                    line,
                    CollectiveScope::Warp,
                ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                    max_pending <= 7
                },
                _ => exists|next: CtaState| #[trigger]
                    cta_step_single_thread(s, l, inp, place, lines, members, st, next, t),
            }
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(st, 128) && st.threads[t].pc < lines.len() && lines.len()
        == plan.sym_at@.len() && plan.ret_pc + 1 == lines.len() && (g.phase == 0 || g.phase == 1))
        by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
        let _ = st.threads[t];
    }
    let (fence_pc, wait_pc) = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, wait_pc, .. } => (*fence_pc, *wait_pc),
        _ => (0usize, 0usize),
    };
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < fence_pc && fence_pc <= wait_pc && wait_pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(wgmma_pcs_sorted);
        match (plan.kind, &plan.compute) {
            (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let pc = st.threads[t].pc;
    let pcu = pc as usize;
    assert(pcu as nat == pc);
    if !(fence_pc < pc && pc <= wait_pc) {
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, st, g, t);
    }
    lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, st, st, t, pc);
    if pc == plan.ret_pc as nat {
        assert(lines[pc as int] is Ret) by {
            reveal(PipelinePlan::sites_valid);
        }
    } else if pc == plan.barsync_pc as nat {
        assert(lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })) by {
            reveal(PipelinePlan::sites_valid);
        }
    } else if is_compute_pc(&plan.compute, pcu) {
        assert(line_in_scope(lines[pc as int], CollectiveScope::Warpgroup)) by {
            reveal(PipelinePlan::compute_valid);
            reveal(wgmma_pcs_sorted);
            match (plan.kind, &plan.compute) {
                (
                    PipelineKind::WgmmaSs { k_steps, .. },
                    ComputeSites::Wgmma { fence_pc: fpc, step_pcs, commit_pc, wait_pc: wpc },
                ) => {
                    if pcu != *fpc && pcu != *commit_pc && pcu != *wpc {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pcu;
                        assert(0 <= ks < k_steps as int);
                    }
                },
                _ => {},
            }
        }
    } else if pc == plan.init_br_pc || pc == plan.init_join_pc || pc == plan.loop_hdr_pc || pc
        == plan.loop_br_pc || pc == plan.prod_br_pc || pc == plan.wait_empty_pc - 1 || pc
        == plan.wait_empty_pc + 1 || pc == plan.prod_join_pc || pc == plan.wait_full_pc - 1 || pc
        == plan.wait_full_pc + 1 || pc == plan.loop_back_pc || pc == plan.loop_exit_pc {
        let _ = lemma_pipe_step_ctrl(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
    } else if exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc == pcu;
        assert(g.phase == 0 && t == 0) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = plan.init_sites@[i];
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_init_bar(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, i);
    } else if pc == plan.init_fence_pc as nat {
        assert(g.phase == 0 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_init_fence(s, p, l, inp, base, mem, choices, svc, plan, c, st, g);
    } else if pc == plan.wait_empty_pc as nat {
        assert(g.phase == 1 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_wait_empty(s, p, l, inp, base, mem, choices, svc, plan, c, st, g);
    } else if pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat {
        let pidx: int = if pc == plan.prod_sites[0].pc as nat {
            0
        } else if pc == plan.prod_sites[1].pc as nat {
            1
        } else {
            2
        };
        assert(g.phase == 1 && t == 0) by {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_prod_site(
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
            pidx,
        );
    } else if pc == plan.wait_full_pc as nat {
        assert(g.phase == 1) by {
            reveal(pipe_phase0_threads_ok);
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_wait_full(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
    } else if pc == plan.arrive_empty_pc as nat {
        assert(g.phase == 1) by {
            reveal(pipe_phase0_threads_ok);
            let _ = st.threads[t];
        }
        let _ = lemma_pipe_step_arrive_empty(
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
            t,
        );
    } else if exists|i: int|
        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu {
        let si = choose|i: int|
            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc == pcu;
        assert(plan.store_sites@.len() == plan.kind.num_acc() && plan.loop_exit_pc
            < plan.store_sites@[si].pc) by {
            reveal(PipelinePlan::sites_valid);
            let _ = plan.store_sites@[si];
        }
        lemma_wgmma_outside_no_pending(s, p, l, inp, place, members[0], plan, num_iters, st, g, t);
        let _ = lemma_pipe_step_store(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t, si);
    } else {
        assert(plan.is_pure_pc(pcu));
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
            st,
            g,
            t,
        );
        let _ = lemma_pipe_step_pure(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
    }
}

/// Prove `cta_state_safe` at any reachable state satisfying `pipe_common_inv`,
/// `wgmma_extra_inv`, and `cta_threads_well_formed`.
proof fn lemma_wgmma_state_safe(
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
)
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
            &&& cta_threads_well_formed(st)
        }),
    ensures
        cta_state_safe(
            s,
            l,
            inp,
            svc,
            c,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            st,
        ),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(st, 128) && plan.ret_pc + 1 == lines.len()) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
    }
    reveal(cta_state_safe);
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] st.threads[t];
        &&& th.pc < lines.len()
        &&& spec_state_well_formed(th)
        &&& match lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => {
                max_pending <= 7
            },
            _ => exists|next: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, st, next, t),
        }
    } by {
        lemma_wgmma_thread_safe_one(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
    }
    assert forall|wg_i: int| 0 <= wg_i && 32 * wg_i + 32 <= 128 implies {
        let pc = (#[trigger] st.threads[32 * wg_i]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
            lane: int,
        |
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * wg_i + lane]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warp(l, svc, c, place, lines, members, st, next, wg_i, pc)
    } by {
        let pc = st.threads[32 * wg_i].pc;
        if pc < lines.len() {
            lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, st, st, 0, pc);
        }
    }
    assert forall|wg_i: int| 0 <= wg_i && 128 * wg_i + 128 <= 128 implies {
        let pc = (#[trigger] st.threads[128 * wg_i]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (forall|
            t: int,
        |
            0 <= t < 128 ==> (#[trigger] st.threads[128 * wg_i + t]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warpgroup(l, svc, c, place, lines, st, next, wg_i, pc)
    } by {
        assert(wg_i == 0);
        let pc = st.threads[128 * wg_i].pc;
        if pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (
        forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[128 * wg_i + t]).pc == pc) {
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] st.threads[t]).pc == pc by {
                assert(128 * wg_i + t == t);
            }
            let pcu = pc as usize;
            assert(pcu as nat == pc);
            lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, st, st, 0, pc);
            assert(is_compute_pc(&plan.compute, pcu));
            assert(plan.compute is Wgmma) by {
                reveal(PipelinePlan::compute_valid);
            }
            match (plan.kind, &plan.compute) {
                (
                    PipelineKind::WgmmaSs { k_steps, .. },
                    ComputeSites::Wgmma { fence_pc: fpc, step_pcs, commit_pc, wait_pc: wpc },
                ) => {
                    if pc == *fpc as nat {
                        let next = lemma_wgmma_step_fence(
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
                        assert(cta_step_warpgroup(l, svc, c, place, lines, st, next, wg_i, pc));
                    } else if pc == *commit_pc as nat {
                        let next = lemma_wgmma_step_commit(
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
                        assert(cta_step_warpgroup(l, svc, c, place, lines, st, next, wg_i, pc));
                    } else if pc == *wpc as nat {
                        let (next, _) = lemma_wgmma_step_wait(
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
                        assert(cta_step_warpgroup(l, svc, c, place, lines, st, next, wg_i, pc));
                    } else {
                        let ks = choose|i: int|
                            0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i]) == pc as usize;
                        assert(0 <= ks < k_steps as int && st.pending_wgmmas.len() == ks as nat)
                            by {
                            reveal(PipelinePlan::compute_valid);
                            reveal(wgmma_extra_inv);
                            reveal(wgmma_pcs_sorted);
                            let _ = st.threads[0];
                            let m = st.pending_wgmmas.len();
                            if m == 0 {
                                assert(ks == 0);
                            } else if m < k_steps as nat {
                                assert(step_pcs@[(m - 1) as int] < step_pcs@[ks] && step_pcs@[ks]
                                    <= step_pcs@[m as int]);
                                assert(ks == m as int);
                            } else {
                                assert(step_pcs@[(k_steps - 1) as int] < step_pcs@[ks]);
                                assert(false);
                            }
                        }
                        let next = lemma_wgmma_step_issue_exists(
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
                            ks,
                        );
                        assert(cta_step_warpgroup(l, svc, c, place, lines, st, next, wg_i, pc));
                    }
                },
                _ => {
                    assert(false);
                },
            }
        }
    }
    let pc0 = st.threads[0].pc;
    if pc0 < lines.len() && lines[pc0 as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
        && (forall|t: int| 0 <= t < 128 ==> (#[trigger] st.threads[t]).pc == pc0) {
        lemma_wgmma_line_kinds(s, p, l, inp, place, lines, members, plan, st, st, 0, pc0);
        assert(pc0 == plan.barsync_pc as nat && g.phase == 0) by {
            reveal(PipelinePlan::sites_valid);
            reveal(pipe_ghost_ok);
            reveal(pipe_phase1_ok);
            let _ = st.threads[0];
        }
        reveal(pipe_phase0_threads_ok);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
            && st.block_branch_history[t] == st.block_branch_history[0] by {
            let _ = st.threads[t];
            let _ = st.threads[0];
        }
    }
}

/// Terminal characterization: all threads at `ret_pc` with empty `pending_loads` implies
/// `cta_terminal`, and conversely `cta_terminal` implies all threads are at `ret_pc`.
pub(super) proof fn lemma_wgmma_terminal_equiv(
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
)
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
        cta_terminal(kernel_lines(p), st) ==> (forall|t: int|
            0 <= t < 128 ==> st.threads[t].pc == plan.ret_pc as nat),
        (g.phase == 1 && st.pending_loads.len() == 0 && forall|t: int|
            0 <= t < 128 ==> st.threads[t].pc == plan.ret_pc as nat) ==> cta_terminal(
            kernel_lines(p),
            st,
        ),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(st.threads.len() == 128) by {
        reveal(pipe_ghost_ok);
    }
    if cta_terminal(lines, st) {
        assert forall|t: int| 0 <= t < 128 implies st.threads[t].pc == plan.ret_pc as nat by {
            let th = st.threads[t];
            assert(th.pc < lines.len() && lines[th.pc as int] is Ret);
            if th.pc != plan.ret_pc as nat {
                reveal(PipelinePlan::sites_valid);
                reveal(PipelinePlan::compute_valid);
                reveal(PipelinePlan::pure_lines_valid);
                reveal(wgmma_pcs_sorted);
                let pcu = th.pc as usize;
                assert(pcu as nat == th.pc);
                if plan.is_pure_pc(pcu) {
                    reveal(pure_line_at);
                    assert(lines[th.pc as int] is Inst);
                } else {
                    if is_compute_pc(&plan.compute, pcu) {
                        match (plan.kind, &plan.compute) {
                            (
                                PipelineKind::WgmmaSs { k_steps, .. },
                                ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
                            ) => {
                                if pcu != *fence_pc && pcu != *commit_pc && pcu != *wait_pc {
                                    let ks = choose|i: int|
                                        0 <= i < step_pcs@.len() && (#[trigger] step_pcs@[i])
                                            == pcu;
                                    assert(0 <= ks < k_steps as int);
                                }
                            },
                            _ => {},
                        }
                    } else if exists|i: int|
                        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc
                            == pcu {
                        let i = choose|i: int|
                            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc
                                == pcu;
                        let _ = plan.init_sites@[i];
                    } else if exists|i: int|
                        0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc
                            == pcu {
                        let i = choose|i: int|
                            0 <= i < plan.store_sites@.len() && (#[trigger] plan.store_sites@[i]).pc
                                == pcu;
                        let _ = plan.store_sites@[i];
                    } else {
                        let _ = plan.prod_sites@[0];
                        let _ = plan.prod_sites@[1];
                        let _ = plan.prod_sites@[2];
                    }
                }
                assert(false);
            }
        }
    }
    if g.phase == 1 && st.pending_loads.len() == 0 && (forall|t: int|
        0 <= t < 128 ==> st.threads[t].pc == plan.ret_pc as nat) {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        reveal(wgmma_extra_inv);
        reveal(ring_bar_vis);
        reveal(ring_full_bars);
        reveal(ring_empty_bars);
        reveal(ring_active_tiles);
        let _ = st.threads[0];
        assert(st.pending_stores.len() == 0 && st.pending_wgmmas.len() == 0);
        assert(g.t_iter[0] == num_iters && g.k_col == num_iters);
        assert(g.rem_arrive == 0) by {
            if g.k_col > 0 {
                assert forall|t: int| 0 <= t < 128 implies g.t_arrived[t] by {
                    let _ = st.threads[t];
                }
                lemma_count_unarrived_all_true(g.t_arrived, 128);
            }
        }
        assert forall|addr: int| #[trigger] st.barriers.dom().contains(addr) implies {
            let b = st.barriers[addr];
            b.debt == 0 && b.pending == b.expected
        } by {
            let si = choose|si: nat|
                si < plan.rl.stages as nat && (addr == full_bar_addr(l, place, plan.rl, si) || addr
                    == empty_bar_addr(l, place, plan.rl, si));
            if addr == full_bar_addr(l, place, plan.rl, si) {
                let _ = full_bar_addr(l, place, plan.rl, si);
            } else {
                let _ = empty_bar_addr(l, place, plan.rl, si);
            }
        }
    }
}

/// Top-level per-CTA verification theorem for `PipelineKind::WgmmaSs` pipelines.
pub proof fn lemma_wgmma_cta_prefix_ok(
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
    run: Seq<CtaState>,
) -> (g: PipeGhost)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            run,
        ),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& run.len() >= 1
            &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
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
                run.last(),
                g,
            )
            &&& cta_state_safe(s, l, inp, svc, c, place, lines, members, run.last())
            &&& (cta_terminal(lines, run.last()) ==> forall|t: int|
                0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                    == plan.ret_pc as nat)
            &&& exists|ext: Seq<CtaState>| #[trigger]
                cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext)
        }),
{
    let lines = kernel_lines(p);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    let g = lemma_wgmma_prefix_inv(s, p, l, inp, base, mem, choices, svc, plan, c, run);
    assert(cta_state_shapes(run.last(), 128)) by {
        reveal(pipe_ghost_ok);
    }
    lemma_wgmma_state_safe(s, p, l, inp, base, mem, choices, svc, plan, c, run.last(), g);
    lemma_wgmma_terminal_equiv(s, p, l, inp, base, mem, choices, svc, plan, c, run.last(), g);
    let _ext = lemma_wgmma_progress(s, p, l, inp, base, mem, choices, svc, plan, c, run.last(), g);
    g
}

} // verus!
