//! Warpgroup-level (`WgmmaSs`) auxiliary CTA invariant and synchronous collective
//! transitions (`WgmmaFence`, `WgmmaCommitGroup`, `WgmmaWaitGroup(0)`) plus
//! preservation across pure and non-WGMMA steps.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_wf::*;
use super::cta_wgmma_model::*;
use super::plan::*;
use super::pure_step_cta::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Per-entry invariant for an in-flight `WgmmaMmaAsyncSsBf16` pending record.
pub open spec fn wgmma_pending_entry_ok(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    g: PipeGhost,
    n_dim: u32,
    k_steps: u32,
    committed: bool,
    st: CtaState,
    pi: int,
) -> bool {
    let s_cur = g.k_col % (plan.rl.stages as nat);
    let sa = slot_a_addr(l, place, plan.rl, s_cur);
    let sb = slot_b_addr(l, place, plan.rl, s_cur);
    let d_id_set = regf32_seq_set(plan.acc_regs@);
    let pw = st.pending_wgmmas[pi];
    let num_acc = (n_dim / 2) as nat;
    &&& pw.warpgroup == 0nat
    &&& pw.n_dim == n_dim
    &&& pw.d_reg_ids == d_id_set
    &&& pw.a_reg_ids == Set::<u32>::empty()
    &&& pw.group_id == (if committed {
        Some((st.next_wgmma_group[0] - 1) as nat)
    } else {
        None
    })
    &&& pw.result_words.len() == 128
    &&& pw.result_ideals.len() == 128
    &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
    &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
    &&& (forall|r: int| #[trigger]
        pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (plan.rl.a_bytes as int)) || (sb
            <= r && r + 16 <= sb + (plan.rl.b_bytes as int)))
    &&& (forall|lt: int, ai: int|
        0 <= lt < 128 && 0 <= ai < num_acc ==> {
            let rid = (#[trigger] plan.acc_regs@[ai]).id;
            let w = (#[trigger] pw.result_words[lt])[rid];
            let idl = pw.result_ideals[lt][rid];
            let stp = (g.k_col * (k_steps as nat) + (pi as nat) + 1) as nat;
            let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
            let row = plan.rl.m_axis.eval(ctx0) * 64 + r_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (n_dim as int) + c_loc;
            let exact = contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                row,
                col,
                16 * stp,
            );
            &&& 0 <= w < 4294967296
            &&& Storage::F32.finite(w)
            &&& abs(exact) <= (stp as real) * real_dy(plan.err.block_mag)
            &&& abs(Storage::F32.decode(w) - exact) <= (stp as real) * real_dy(plan.err.eps_step)
            &&& idl == Cut::point(exact)
        })
}

/// WGMMA-specific CTA invariant complementing `pipe_common_inv`.
#[verifier::opaque]
pub open spec fn wgmma_extra_inv(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            let m = st.pending_wgmmas.len();
            let num_acc = (n_dim / 2) as nat;
            &&& m <= k_steps as nat
            &&& (forall|t: int|
                0 <= t < 128 ==> (#[trigger] st.threads[t]).pc <= plan.ret_pc as nat)
            &&& (forall|t: int, ai: int|
                0 <= t < 128 && 0 <= ai < num_acc && (#[trigger] st.threads[t]).pc
                    <= *wait_pc as nat ==> (#[trigger] g.acc_steps[t][ai]) == g.t_iter[t] * (
                k_steps as nat))
            &&& if m == 0 {
                &&& (forall|t: int|
                    0 <= t < 128 ==> !((*step_pcs)[0] < (#[trigger] st.threads[t]).pc
                        && st.threads[t].pc <= *wait_pc))
                &&& ((exists|t: int|
                    0 <= t < 128 && *fence_pc < (#[trigger] st.threads[t]).pc && st.threads[t].pc
                        <= (*step_pcs)[0]) ==> {
                    &&& g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta)
                    &&& st.wgmma_seen_fence[0]
                    &&& st.wgmma_unfenced_f[0] == Set::<u32>::empty()
                    &&& (forall|u: int|
                        0 <= u < 128 ==> g.t_iter[u] == g.k_col && *fence_pc < (
                        #[trigger] st.threads[u]).pc && st.threads[u].pc <= (*step_pcs)[0])
                })
            } else {
                let committed = st.pending_wgmmas[0].group_id is Some;
                &&& g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta)
                &&& st.wgmma_seen_fence[0]
                &&& st.wgmma_unfenced_f[0] == Set::<u32>::empty()
                &&& (committed ==> m == k_steps as nat && st.next_wgmma_group[0] >= 1)
                &&& (forall|pi: int|
                    0 <= pi < m ==> #[trigger] wgmma_pending_entry_ok(
                        l,
                        inp,
                        place,
                        ctx0,
                        plan,
                        g,
                        n_dim,
                        k_steps,
                        committed,
                        st,
                        pi,
                    ))
                &&& (forall|u: int|
                    0 <= u < 128 ==> {
                        let pc = (#[trigger] st.threads[u]).pc;
                        &&& g.t_iter[u] == g.k_col
                        &&& if m < k_steps as nat {
                            (*step_pcs)[(m - 1) as int] < pc && pc <= (*step_pcs)[m as int]
                        } else if !committed {
                            (*step_pcs)[(k_steps - 1) as int] < pc && pc <= *commit_pc
                        } else {
                            *commit_pc < pc && pc <= *wait_pc
                        }
                    })
            }
        },
        _ => false,
    }
}

/// Initial state satisfies `wgmma_extra_inv`.
pub proof fn lemma_wgmma_extra_init(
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
            let st = cta_initial(p, mem, members.len());
            pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, st, g)
                && g.phase == 0
        }),
    ensures
        ({
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let st = cta_initial(p, mem, members.len());
            wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, st, g)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let st = cta_initial(p, mem, members.len());
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(pipe_ghost_ok);
    reveal(wgmma_extra_inv);
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            assert(st.pending_wgmmas.len() == 0);
            assert forall|t: int, ai: int|
                0 <= t < 128 && 0 <= ai < (n_dim / 2) as nat && (#[trigger] st.threads[t]).pc
                    <= *wait_pc as nat implies (#[trigger] g.acc_steps[t][ai]) == g.t_iter[t] * (
            k_steps as nat) by {
                let _ = st.threads[t];
                assert(st.threads[t].pc == 0 && 0 <= plan.wait_full_pc + 1);
                assert(g.acc_steps[t][ai] == g.t_iter[t] * (k_steps as nat));
            }
        },
        _ => {},
    }
}

/// Preserve `wgmma_extra_inv` across any step where `pending_wgmmas` is empty and no thread
/// is inside `(fence_pc ..= wait_pc]` in `post` (covers all non-WGMMA steps outside the region).
pub proof fn lemma_wgmma_extra_preserve_outside(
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
    g2: PipeGhost,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, post, g2),
        wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g),
        post.pending_wgmmas.len() == 0,
        match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => forall|t: int|
                0 <= t < 128 ==> !(*fence_pc < (#[trigger] post.threads[t]).pc && post.threads[t].pc
                    <= *wait_pc),
            _ => false,
        },
        forall|t: int|
            0 <= t < 128 ==> post.threads[t].pc <= plan.wait_full_pc + 1 || match &plan.compute {
                ComputeSites::Wgmma { wait_pc, .. } => post.threads[t].pc > *wait_pc,
                _ => false,
            } || (g2.acc_steps[t] == g.acc_steps[t] && g2.t_iter[t] == g.t_iter[t] && (
            post.threads[t].pc == pre.threads[t].pc || pre.threads[t].pc + 1
                == post.threads[t].pc)),
    ensures
        wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g2),
{
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(pipe_ghost_ok);
    reveal(wgmma_extra_inv);
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t]).pc
                <= plan.ret_pc as nat by {
                let _ = post.threads[t];
            }
            assert forall|t: int, ai: int|
                0 <= t < 128 && 0 <= ai < (n_dim / 2) as nat && (#[trigger] post.threads[t]).pc
                    <= *wait_pc as nat implies (#[trigger] g2.acc_steps[t][ai]) == g2.t_iter[t] * (
            k_steps as nat) by {
                let _ = post.threads[t];
                let _ = pre.threads[t];
                assert(post.threads[t].pc <= *fence_pc as nat);
                if post.threads[t].pc <= plan.wait_full_pc + 1 {
                    assert(g2.acc_steps[t][ai] == g2.t_iter[t] * (k_steps as nat));
                } else {
                    assert(pre.threads[t].pc <= *wait_pc as nat);
                    assert(g.acc_steps[t][ai] == g.t_iter[t] * (k_steps as nat));
                    assert(g2.acc_steps[t][ai] == g2.t_iter[t] * (k_steps as nat));
                }
            }
        },
        _ => {},
    }
}

/// Establish `wgmma_reg_hazard_free` and `mark_unfenced_f` invariance for a pure step.
pub proof fn lemma_wgmma_pure_inside(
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
    g: PipeGhost,
    t: int,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        0 <= t < 128,
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g),
        plan.is_pure_pc(pre.threads[t].pc as usize),
    ensures
        lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, lines[pre.threads[t].pc as int]->Inst_inst),
        match &plan.compute {
            ComputeSites::Wgmma { fence_pc, wait_pc, .. } => *fence_pc < pre.threads[t].pc
                && pre.threads[t].pc < *wait_pc ==> mark_unfenced_f(
                pre.wgmma_unfenced_f,
                t,
                lines[pre.threads[t].pc as int]->Inst_inst,
            ) =~= pre.wgmma_unfenced_f,
            _ => false,
        },
{
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::pure_lines_valid);
    reveal(pipe_ghost_ok);
    reveal(wgmma_extra_inv);
    let _ = pre.threads[t];
    let pc = pre.threads[t].pc as usize;
    assert(pure_line_at(
        l,
        plan.env,
        lines[pc as int],
        plan.sym_at@[pc as int],
        plan.next_sym_after(pc),
        (pc as int) >= (plan.loop_exit_pc as int),
    ));
    assert(lines[pc as int] is Inst) by {
        reveal(pure_line_at);
    }
    let inst = lines[pc as int]->Inst_inst;
    match (plan.kind, &plan.compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            if *fence_pc < pc && pc < *wait_pc {
                assert((pc as int) < (plan.loop_exit_pc as int));
                assert(!is_compute_pc(&plan.compute, pc));
                assert(!line_is_mov_f32(lines[pc as int]));
                lemma_pure_line_no_touch_f(
                    l,
                    plan.env,
                    lines[pc as int],
                    plan.sym_at@[pc as int],
                    plan.next_sym_after(pc),
                );
                assert(all_u32_set().filter(|id: u32| inst_touches_f(inst, id)) =~= Set::empty());
                assert(pre.wgmma_unfenced_f[0].union(
                    all_u32_set().filter(|id: u32| inst_touches_f(inst, id)),
                ) =~= pre.wgmma_unfenced_f[0]);
                assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst)) by {
                    assert forall|pi: int|
                        0 <= pi < pre.pending_wgmmas.len() && (
                        #[trigger] pre.pending_wgmmas[pi]).warpgroup == (t / 128) as nat implies (
                    forall|id: u32| #[trigger]
                        pre.pending_wgmmas[pi].d_reg_ids.contains(id) ==> !inst_touches_f(inst, id))
                        && (forall|id: u32| #[trigger]
                        pre.pending_wgmmas[pi].a_reg_ids.contains(id) ==> !inst_writes_r(
                            inst,
                            id,
                        )) by {
                        assert(wgmma_pending_entry_ok(
                            l,
                            inp,
                            place,
                            members[0],
                            plan,
                            g,
                            n_dim,
                            k_steps,
                            pre.pending_wgmmas[0].group_id is Some,
                            pre,
                            pi,
                        ));
                    }
                }
            } else {
                assert(pre.pending_wgmmas.len() == 0) by {
                    reveal(wgmma_pcs_sorted);
                    if pre.pending_wgmmas.len() > 0 {
                        assert(pc <= *wait_pc && pc != *wait_pc);
                        assert(*fence_pc < (*step_pcs)[0]);
                        assert(*fence_pc < pc && pc < *wait_pc);
                    }
                }
            }
        },
        _ => {},
    }
}

/// Shared preservation of `pipe_common_inv` across any warpgroup collective step that advances
/// all 128 threads from `pc` to `pc + 1` with `sym_subsumes(sym_at[pc], sym_at[pc + 1])`
/// without altering `smem`, `barriers`, `events`, or thread registers (`WgmmaFence`, `MmaAsync`, `Commit`).
pub proof fn lemma_wgmma_adv_common_inv(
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
    pc: usize,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        plan.wait_full_pc + 1 < pc && pc < col_advance_pc(plan),
        sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[(pc + 1) as int]),
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta),
        cta_state_shapes(post, 128),
        forall|t: int|
            0 <= t < 128 ==> pre.threads[t].pc == pc as nat && g.t_iter[t] == g.k_col
                && post.threads[t] == spec_with_pc(pre.threads[t], (pc + 1) as nat),
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        forall|u: int, r: int|
            0 <= u < 128 && 0 <= r < 128 ==> post.vclock[u][r] >= pre.vclock[u][r],
        forall|u: int, mb: int|
            0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                >= pre.tma_acquired[u][mb],
    ensures
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, post, g),
{
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g)) by {
        reveal(pipe_ghost_ok);
        assert forall|t: int| 0 <= t < 128 implies pipe_ghost_thread_ok(
            s,
            l,
            inp,
            place,
            lines,
            members,
            mem,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[t],
            g,
            t,
        ) by {
            let _ = pre.threads[t];
            let ec = thread_eval_ctx(l, inp, plan, g, t);
            let iv = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            lemma_sym_agrees_with_pc(
                plan.sym_at@[pc as int],
                s,
                l,
                inp,
                place,
                members[t],
                ec,
                pre.threads[t],
                (pc + 1) as nat,
                iv,
            );
            lemma_sym_subsumes_agrees(
                plan.sym_at@[pc as int],
                plan.sym_at@[(pc + 1) as int],
                s,
                l,
                inp,
                place,
                members[t],
                ec,
                post.threads[t],
                iv,
            );
        }
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g)) by {
        reveal(pipe_phase1_ok);
        assert(cta_state_shapes(pre, 128)) by {
            reveal(pipe_ghost_ok);
        }
        assert(forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
                == 128) by {
            reveal(ring_bar_vis);
        }
        lemma_ring_bar_vis_preserve(l, place, plan.rl, pre, post);
        lemma_ring_full_bars_frame(l, place, plan.rl, num_iters, g.k_col, g.ta, pre, post);
        lemma_ring_empty_bars_frame(
            l,
            place,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            pre,
            post,
        );
        lemma_ring_active_tiles_mono(
            s,
            l,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            pre,
            post,
        );
        lemma_ring_slot_tracking_frame(
            l,
            place,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            pre,
            post,
        );
        assert forall|t: int| 0 <= t < 128 implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[t],
            g,
            t,
        ) by {
            let _ = pre.threads[t];
            let s_cur = g.k_col % (plan.rl.stages as nat);
            let lap = g.k_col / (plan.rl.stages as nat);
            let mf = full_bar_addr(l, place, plan.rl, s_cur);
            assert(tma_has_acquired(pre.tma_acquired[t], mf, lap));
            assert(tma_has_acquired(post.tma_acquired[t], mf, lap));
        }
    }
    assert(pre.threads.len() == 128) by {
        reveal(pipe_ghost_ok);
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g);
}

/// Warpgroup `WgmmaFence` transition at `fence_pc`: existence, determinism, and invariant preservation.
pub proof fn lemma_wgmma_step_fence(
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
) -> (post: CtaState)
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
            &&& match &plan.compute {
                ComputeSites::Wgmma { fence_pc, .. } => forall|t: int|
                    0 <= t < 128 ==> pre.threads[t].pc == *fence_pc as nat,
                _ => false,
            }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let fence_pc = match &plan.compute {
                ComputeSites::Wgmma { fence_pc, .. } => *fence_pc,
                _ => 0usize,
            };
            &&& cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, fence_pc as nat)
            &&& (forall|p2: CtaState, pc_any: nat|
                pc_any == fence_pc as nat && #[trigger] cta_step_warpgroup(
                    l,
                    svc,
                    c,
                    place,
                    lines,
                    pre,
                    p2,
                    0,
                    pc_any,
                ) ==> p2 == post)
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
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    let fence_pc = match &plan.compute {
        ComputeSites::Wgmma { fence_pc, .. } => *fence_pc,
        _ => 0usize,
    };
    assert(cta_state_shapes(pre, 128) && g.phase == 1 && g.k_col < num_iters && tma_active_done(
        g.ta,
    ) && pre.pending_wgmmas.len() == 0 && (forall|t: int| 0 <= t < 128 ==> g.t_iter[t] == g.k_col)
        && (forall|t: int|
        0 <= t < 128 ==> #[trigger] pre.wg_branch_history[t] == pre.wg_branch_history[0])) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        reveal(pipe_phase1_ok);
        reveal(wgmma_extra_inv);
        reveal(wgmma_pcs_sorted);
        let _ = pre.threads[0];
        assert(pre.threads[0].pc == fence_pc as nat);
        assert(plan.barsync_pc < fence_pc && plan.loop_br_pc < fence_pc && fence_pc
            < col_advance_pc(plan) && fence_pc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc);
        assert(pre.threads[0].pc > plan.barsync_pc && g.phase == 1);
        assert(pre.pending_wgmmas.len() == 0) by {
            if pre.pending_wgmmas.len() > 0 {
                match &plan.compute {
                    ComputeSites::Wgmma { step_pcs, .. } => {
                        let m = pre.pending_wgmmas.len();
                        let _ = step_pcs@[0];
                        let _ = step_pcs@[(m - 1) as int];
                        assert(fence_pc < step_pcs@[0] <= step_pcs@[(m - 1) as int]
                            < pre.threads[0].pc);
                    },
                    _ => {},
                }
            }
        }
        assert forall|t: int| 0 <= t < 128 implies g.t_iter[t] == g.k_col by {
            let _ = pre.threads[t];
            assert(pre.threads[t].pc == fence_pc as nat && pre.threads[t].pc <= col_advance_pc(
                plan,
            ));
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] pre.wg_branch_history[t]
            == pre.wg_branch_history[0] by {
            let _ = pre.threads[t];
            assert(g.t_iter[t] == g.k_col && g.t_iter[0] == g.k_col);
        }
        assert(g.t_iter[0] == g.k_col && thread_passed_wait_full(lines, plan, pre, 0));
    }
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    let clk_wg = vc_wg[0] + 1;
    let vc_after = vc_wg.update(0, clk_wg);
    let next_vclock = Seq::new(
        128,
        |t: int|
            if 0 <= t < 128 {
                vc_after
            } else {
                pre.vclock[t]
            },
    );
    let next_acq = Seq::new(
        128,
        |t: int|
            if 0 <= t < 128 {
                acq_wg
            } else {
                pre.tma_acquired[t]
            },
    );
    let adv_threads = Seq::new(
        128,
        |t: int|
            if 0 <= t < 128 {
                spec_with_pc(pre.threads[t], (fence_pc + 1) as nat)
            } else {
                pre.threads[t]
            },
    );
    let post = CtaState {
        threads: adv_threads,
        vclock: next_vclock,
        tma_acquired: next_acq,
        wgmma_seen_fence: pre.wgmma_seen_fence.update(0, true),
        wgmma_unfenced_f: pre.wgmma_unfenced_f.update(0, Set::empty()),
        wgmma_unfenced_r: pre.wgmma_unfenced_r.update(0, Set::empty()),
        ..pre
    };
    assert(cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, fence_pc as nat) && (forall|
        p2: CtaState,
    | #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, p2, 0, fence_pc as nat) ==> p2 == post))
        by {
        reveal(cta_step_warpgroup);
        reveal(pipe_ghost_ok);
    }
    assert forall|u: int, r: int| 0 <= u < 128 && 0 <= r < 128 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, u, r);
    }
    assert(vc_after.len() == 128) by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.vclock[u]).len() == 128 by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int, mb: int|
        0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, 128, u, mb);
    }
    lemma_wgmma_adv_common_inv(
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
        fence_pc,
    );
    assert(wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)) by {
        reveal(wgmma_extra_inv);
        reveal(wgmma_pcs_sorted);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t]).pc == (fence_pc
            + 1) as nat by {
            let _ = pre.threads[t];
        }
        assert forall|t: int, ai: int|
            0 <= t < 128 && 0 <= ai < (plan.kind.num_acc() as int) && (
            #[trigger] post.threads[t]).pc <= col_advance_pc(plan) as nat implies (
        #[trigger] g.acc_steps[t][ai]) == g.t_iter[t] * plan.kind.k_steps() by {
            let _ = pre.threads[t];
        }
    }
    post
}

/// Warpgroup `WgmmaCommitGroup` transition at `commit_pc`: existence, determinism, and preservation.
pub proof fn lemma_wgmma_step_commit(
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
) -> (post: CtaState)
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
            &&& match &plan.compute {
                ComputeSites::Wgmma { commit_pc, .. } => forall|t: int|
                    0 <= t < 128 ==> pre.threads[t].pc == *commit_pc as nat,
                _ => false,
            }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let commit_pc = match &plan.compute {
                ComputeSites::Wgmma { commit_pc, .. } => *commit_pc,
                _ => 0usize,
            };
            &&& cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, commit_pc as nat)
            &&& (forall|p2: CtaState, pc_any: nat|
                pc_any == commit_pc as nat && #[trigger] cta_step_warpgroup(
                    l,
                    svc,
                    c,
                    place,
                    lines,
                    pre,
                    p2,
                    0,
                    pc_any,
                ) ==> p2 == post)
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
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    let (n_dim, k_steps, commit_pc) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { commit_pc, .. }) => (
            n_dim,
            k_steps,
            *commit_pc,
        ),
        _ => (0u32, 0u32, 0usize),
    };
    assert(cta_state_shapes(pre, 128) && g.phase == 1 && g.k_col < num_iters && tma_active_done(
        g.ta,
    ) && pre.pending_wgmmas.len() == k_steps as nat && pre.pending_wgmmas[0].group_id is None && (
    forall|t: int| 0 <= t < 128 ==> g.t_iter[t] == g.k_col) && (forall|t: int|
        0 <= t < 128 ==> #[trigger] pre.wg_branch_history[t] == pre.wg_branch_history[0])) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        reveal(wgmma_extra_inv);
        reveal(pipe_phase1_ok);
        reveal(wgmma_pcs_sorted);
        let _ = pre.threads[0];
        assert(pre.threads[0].pc == commit_pc as nat);
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, wait_pc, .. } => {
                let m = pre.pending_wgmmas.len();
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
                assert(step_pcs@[0] <= step_pcs@[(k_steps - 1) as int] < commit_pc < *wait_pc);
                if 0 < m < k_steps as nat {
                    let _ = step_pcs@[m as int];
                    assert(step_pcs@[m as int] <= step_pcs@[(k_steps - 1) as int] < commit_pc);
                }
                assert(m == k_steps as nat && pre.pending_wgmmas[0].group_id is None);
            },
            _ => {},
        }
        assert(plan.loop_br_pc < commit_pc && commit_pc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc);
        assert forall|t: int| 0 <= t < 128 implies g.t_iter[t] == g.k_col by {
            let _ = pre.threads[t];
            assert(pre.threads[t].pc == commit_pc as nat);
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] pre.wg_branch_history[t]
            == pre.wg_branch_history[0] by {
            let _ = pre.threads[t];
            assert(g.t_iter[t] == g.k_col && g.t_iter[0] == g.k_col);
        }
    }
    let gid = pre.next_wgmma_group[0];
    let committed_seq = Seq::new(
        pre.pending_wgmmas.len(),
        |i: int|
            if pre.pending_wgmmas[i].warpgroup == 0nat && pre.pending_wgmmas[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
            } else {
                pre.pending_wgmmas[i]
            },
    );
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    let clk_wg = vc_wg[0] + 1;
    let vc_after = vc_wg.update(0, clk_wg);
    let post = CtaState {
        threads: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    spec_with_pc(pre.threads[t], (commit_pc + 1) as nat)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: committed_seq,
        next_wgmma_group: pre.next_wgmma_group.update(0, gid + 1),
        ..pre
    };
    assert(cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, commit_pc as nat) && (forall|
        p2: CtaState,
    | #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, p2, 0, commit_pc as nat) ==> p2 == post))
        by {
        reveal(cta_step_warpgroup);
        reveal(pipe_ghost_ok);
    }
    assert forall|u: int, r: int| 0 <= u < 128 && 0 <= r < 128 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, u, r);
    }
    assert(vc_after.len() == 128) by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.vclock[u]).len() == 128 by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int, mb: int|
        0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, 128, u, mb);
    }
    lemma_wgmma_adv_common_inv(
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
        commit_pc,
    );
    assert(wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)) by {
        reveal(wgmma_extra_inv);
        reveal(wgmma_pcs_sorted);
        let wait_pc = match &plan.compute {
            ComputeSites::Wgmma { wait_pc, .. } => *wait_pc,
            _ => 0usize,
        };
        assert(commit_pc < wait_pc && wait_pc <= plan.arrive_empty_pc && plan.arrive_empty_pc
            < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
            < plan.ret_pc);
        assert(wgmma_pending_entry_ok(
            l,
            inp,
            place,
            members[0],
            plan,
            g,
            n_dim,
            k_steps,
            false,
            pre,
            0,
        ));
        assert(post.pending_wgmmas.len() == k_steps as nat && k_steps >= 1
            && post.pending_wgmmas[0].group_id == Some(gid) && post.next_wgmma_group[0] == gid + 1);
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]).pc == (commit_pc
            + 1) as nat by {
            let _ = pre.threads[u];
        }
        assert forall|t: int, ai: int|
            0 <= t < 128 && 0 <= ai < (n_dim / 2) as int && (#[trigger] post.threads[t]).pc
                <= wait_pc as nat implies (#[trigger] g.acc_steps[t][ai]) == g.t_iter[t] * (
        k_steps as nat) by {
            let _ = pre.threads[t];
        }
        assert forall|pi: int| 0 <= pi < k_steps as int implies #[trigger] wgmma_pending_entry_ok(
            l,
            inp,
            place,
            members[0],
            plan,
            g,
            n_dim,
            k_steps,
            true,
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
                false,
                pre,
                pi,
            ));
        }
    }
    post
}

/// Isolated per-thread `sym_at[wait_pc + 1].agrees` proof after `WgmmaWaitGroup(0)`.
proof fn lemma_wgmma_wait_agrees_one(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    plan: &PipelinePlan,
    pre_ec: SymEvalCtx,
    post_ec: SymEvalCtx,
    pre_th: ThreadState,
    post_th: ThreadState,
    pre_iv: IdealValues,
    post_iv: IdealValues,
    wait_pc: usize,
)
    requires
        (wait_pc as int) + 1 < plan.sym_at@.len(),
        f_slots_exact_acc(plan.sym_at@[wait_pc as int], plan.acc_regs@),
        sym_subsumes(plan.sym_at@[wait_pc as int], plan.sym_at@[(wait_pc + 1) as int]),
        plan.sym_at@[wait_pc as int].agrees(s, l, inp, place, ctx, pre_ec, pre_th, pre_iv),
        post_ec.stages == pre_ec.stages && post_ec.tile_k == pre_ec.tile_k && post_ec.k_limit
            == pre_ec.k_limit && post_ec.iter == pre_ec.iter && post_ec.scale_bits
            == pre_ec.scale_bits,
        post_ec.acc_words.len() == plan.acc_regs@.len(),
        post_ec.acc_ideals.len() == plan.acc_regs@.len(),
        post_ec.acc_has_override.len() == plan.acc_regs@.len(),
        forall|ai: int| 0 <= ai < plan.acc_regs@.len() ==> post_ec.acc_has_override[ai],
        post_th.pc == (wait_pc + 1) as nat,
        post_th.mem == pre_th.mem && post_th.r == pre_th.r && post_th.rd == pre_th.rd && post_th.p
            == pre_th.p && post_th.h == pre_th.h && post_th.f.len() == pre_th.f.len(),
        post_iv.words == pre_iv.words,
        forall|ai: int|
            0 <= ai < plan.acc_regs@.len() ==> {
                let rid = (#[trigger] plan.acc_regs@[ai]).id;
                &&& 0 <= post_ec.acc_words[ai] < 4294967296
                &&& Storage::F32.finite(post_ec.acc_words[ai])
                &&& post_th.f[rid as int] == Some(post_ec.acc_words[ai])
                &&& post_iv.regs.get(rid) == Some(post_ec.acc_ideals[ai])
            },
    ensures
        plan.sym_at@[(wait_pc + 1) as int].agrees(s, l, inp, place, ctx, post_ec, post_th, post_iv),
{
    let sym = plan.sym_at@[wait_pc as int];
    assert(sym.agrees(s, l, inp, place, ctx, post_ec, post_th, post_iv)) by {
        reveal(SymRegFile::agrees);
        assert forall|i: int| 0 <= i < sym.r@.len() implies match eval_sym_u32(
            s,
            l,
            inp,
            place,
            ctx,
            post_ec,
            #[trigger] sym.r@[i],
        ) {
            Some(v) => 0 <= v < 4294967296 && post_th.r[i] == Some(v),
            None => true,
        } by {
            assert(eval_sym_u32(s, l, inp, place, ctx, post_ec, sym.r@[i]) == eval_sym_u32(
                s,
                l,
                inp,
                place,
                ctx,
                pre_ec,
                sym.r@[i],
            ));
        }
        assert forall|i: int| 0 <= i < sym.rd@.len() implies match eval_sym_u64(
            l,
            inp,
            place,
            ctx,
            post_ec,
            #[trigger] sym.rd@[i],
        ) {
            Some(v) => 0 <= v < 18446744073709551616 && post_th.rd[i] == Some(v),
            None => true,
        } by {
            assert(eval_sym_u64(l, inp, place, ctx, post_ec, sym.rd@[i]) == eval_sym_u64(
                l,
                inp,
                place,
                ctx,
                pre_ec,
                sym.rd@[i],
            ));
        }
        assert forall|i: int| 0 <= i < sym.p@.len() implies match eval_sym_pred(
            ctx,
            post_ec,
            #[trigger] sym.p@[i],
        ) {
            Some(b) => post_th.p[i] == Some(b),
            None => true,
        } by {
            assert(eval_sym_pred(ctx, post_ec, sym.p@[i]) == eval_sym_pred(ctx, pre_ec, sym.p@[i]));
        }
        assert forall|i: int| 0 <= i < sym.f@.len() implies match eval_sym_f32(
            post_ec,
            #[trigger] sym.f@[i],
        ) {
            Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && post_th.f[i]
                == Some(bits) && ideal_reg(post_th, post_iv, RegF32 { id: i as u32 }) == Some(cut)
                && (sym_f32_needs_override(post_ec, sym.f@[i]) ==> post_iv.regs.get(i as u32)
                == Some(cut)),
            None => true,
        } by {
            match sym.f@[i] {
                SymF32::Unknown => {},
                SymF32::Acc(ai) => {
                    assert((ai as int) < plan.acc_regs@.len() && plan.acc_regs@[ai as int].id as int
                        == i);
                    assert(post_ec.acc_has_override[ai as int]);
                    assert(post_th.f[i] == Some(post_ec.acc_words[ai as int]));
                    assert(post_iv.regs.get(i as u32) == Some(post_ec.acc_ideals[ai as int]));
                },
                _ => {},
            }
        }
    }
    lemma_sym_subsumes_agrees(
        sym,
        plan.sym_at@[(wait_pc + 1) as int],
        s,
        l,
        inp,
        place,
        ctx,
        post_ec,
        post_th,
        post_iv,
    );
}

/// Warpgroup `WgmmaWaitGroup { max_pending: 0 }` transition at `wait_pc`: retires all `k_steps`
/// pending WGMMA records, updates `g.acc_words`/`g.acc_ideals`/`g.acc_steps`, advances
/// `g.k_col -> g.k_col + 1` via `cta_common::lemma_ring_advance_col`, and clears `pending_wgmmas`.
pub proof fn lemma_wgmma_step_wait(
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
            &&& match &plan.compute {
                ComputeSites::Wgmma { wait_pc, .. } => forall|t: int|
                    0 <= t < 128 ==> pre.threads[t].pc == *wait_pc as nat,
                _ => false,
            }
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let wait_pc = match &plan.compute {
                ComputeSites::Wgmma { wait_pc, .. } => *wait_pc,
                _ => 0usize,
            };
            &&& cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, wait_pc as nat)
            &&& (forall|p2: CtaState, pc_any: nat|
                pc_any == wait_pc as nat && #[trigger] cta_step_warpgroup(
                    l,
                    svc,
                    c,
                    place,
                    lines,
                    pre,
                    p2,
                    0,
                    pc_any,
                ) ==> p2 == post)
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
            &&& g2.phase == 1 && g2.t_iter == g.t_iter
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let ctx0 = members[0];
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::geo_valid);
    let (n_dim, k_steps, wait_pc) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { wait_pc, .. }) => (
            n_dim,
            k_steps,
            *wait_pc,
        ),
        _ => (0u32, 0u32, 0usize),
    };
    let num_acc = (n_dim / 2) as nat;
    let d_id_set = regf32_seq_set(plan.acc_regs@);
    let s_cur = g.k_col % (plan.rl.stages as nat);
    let sa = slot_a_addr(l, place, plan.rl, s_cur);
    let sb = slot_b_addr(l, place, plan.rl, s_cur);
    assert(cta_state_shapes(pre, 128) && g.phase == 1 && g.k_col < num_iters && tma_active_done(
        g.ta,
    ) && pre.pending_wgmmas.len() == k_steps as nat && pre.pending_wgmmas[0].group_id is Some
        && pre.next_wgmma_group[0] >= 1 && (forall|t: int| 0 <= t < 128 ==> g.t_iter[t] == g.k_col)
        && (forall|t: int|
        0 <= t < 128 ==> #[trigger] pre.wg_branch_history[t] == pre.wg_branch_history[0])) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        reveal(wgmma_extra_inv);
        reveal(pipe_phase1_ok);
        reveal(wgmma_pcs_sorted);
        let _ = pre.threads[0];
        assert(pre.threads[0].pc == wait_pc as nat);
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, commit_pc, .. } => {
                let m = pre.pending_wgmmas.len();
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
                assert(step_pcs@[0] <= step_pcs@[(k_steps - 1) as int] < *commit_pc < wait_pc);
                if 0 < m < k_steps as nat {
                    let _ = step_pcs@[m as int];
                    assert(step_pcs@[m as int] <= step_pcs@[(k_steps - 1) as int] < *commit_pc
                        < wait_pc);
                }
                assert(m == k_steps as nat && pre.pending_wgmmas[0].group_id is Some);
            },
            _ => {},
        }
        assert(plan.loop_br_pc < wait_pc && wait_pc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc);
        assert forall|t: int| 0 <= t < 128 implies g.t_iter[t] == g.k_col by {
            let _ = pre.threads[t];
            assert(pre.threads[t].pc == wait_pc as nat);
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] pre.wg_branch_history[t]
            == pre.wg_branch_history[0] by {
            let _ = pre.threads[t];
            assert(g.t_iter[t] == g.k_col && g.t_iter[0] == g.k_col);
        }
    }
    let cutoff = pre.next_wgmma_group[0];
    assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() implies {
        let pw = #[trigger] pre.pending_wgmmas[pi];
        &&& wgmma_is_retired(pw, 0, cutoff)
        &&& pw.d_reg_ids == d_id_set
        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
        &&& (forall|r: int| #[trigger]
            pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (plan.rl.a_bytes as int)) || (sb
                <= r && r + 16 <= sb + (plan.rl.b_bytes as int)))
    } by {
        reveal(wgmma_extra_inv);
        assert(wgmma_pending_entry_ok(l, inp, place, ctx0, plan, g, n_dim, k_steps, true, pre, pi));
    }
    lemma_wgmma_retire_all_facts(
        pre.pending_wgmmas,
        cutoff,
        d_id_set,
        sa,
        plan.rl.a_bytes as int,
        sb,
        plan.rl.b_bytes as int,
        pre.threads,
        pre.ideal_regs,
    );
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    let clk_wg = vc_wg[0] + 1;
    let vc_after = vc_wg.update(0, clk_wg);
    let rt0 = wgmma_retire_threads(pre.pending_wgmmas, 0, cutoff, pre.threads);
    let rt = Seq::new(
        128,
        |t: int|
            if 0 <= t < 128 {
                spec_with_pc(rt0[t], (wait_pc + 1) as nat)
            } else {
                rt0[t]
            },
    );
    let ri = wgmma_retire_ideals(pre.pending_wgmmas, 0, cutoff, pre.ideal_regs);
    let rows = retired_wgmma_rows(pre.pending_wgmmas, 0, cutoff);
    let post = CtaState {
        threads: rt,
        ideal_regs: ri,
        smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, rows, 0nat, clk_wg),
        vclock: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: Seq::empty(),
        ..pre
    };
    assert(cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, wait_pc as nat) && (forall|
        p2: CtaState,
    | #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, p2, 0, wait_pc as nat) ==> p2 == post))
        by {
        reveal(cta_step_warpgroup);
        reveal(pipe_ghost_ok);
        let pred = |pw: PendingWgmma| !wgmma_is_retired(pw, 0, cutoff);
        assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() implies !pred(
            #[trigger] pre.pending_wgmmas[pi],
        ) by {}
        lemma_pending_filter_empty(pre.pending_wgmmas, pred);
    }
    let last_pw = pre.pending_wgmmas.last();
    assert(last_pw == pre.pending_wgmmas[(k_steps - 1) as int]);
    assert(wgmma_pending_entry_ok(
        l,
        inp,
        place,
        ctx0,
        plan,
        g,
        n_dim,
        k_steps,
        true,
        pre,
        (k_steps - 1) as int,
    )) by {
        reveal(wgmma_extra_inv);
    }
    let new_stp = ((g.k_col + 1) * (k_steps as nat)) as nat;
    assert(new_stp == g.k_col * (k_steps as nat) + ((k_steps - 1) as nat) + 1 && new_stp
        <= plan.err.steps_max as nat) by {
        assert(new_stp == g.k_col * (k_steps as nat) + ((k_steps - 1) as nat) + 1)
            by (nonlinear_arith)
            requires
                k_steps >= 1,
                new_stp == (g.k_col + 1) * (k_steps as nat),
        ;
        let k_total = plan.cs.k_dim.eval(inp);
        lemma_fundamental_div_mod(k_total, plan.rl.tile_k as int);
        assert(0 <= k_total && k_total <= plan.cs.k_dim.max_val() as int) by {
            reveal(binding);
        }
        assert(0 <= k_total / (plan.rl.tile_k as int) && num_iters as int == k_total / (
        plan.rl.tile_k as int));
        assert(16 * (plan.err.steps_max as int) == plan.cs.k_dim.max_val() as int);
        assert(16 * (new_stp as int) <= 16 * (plan.err.steps_max as int)) by (nonlinear_arith)
            requires
                0 <= g.k_col < (k_total / (plan.rl.tile_k as int)),
                plan.rl.tile_k > 0 && plan.rl.tile_k as int == 16 * (k_steps as int),
                k_total == (plan.rl.tile_k as int) * (k_total / (plan.rl.tile_k as int)) + (k_total
                    % (plan.rl.tile_k as int)),
                0 <= k_total % (plan.rl.tile_k as int),
                k_total <= 16 * (plan.err.steps_max as int),
                new_stp == (g.k_col + 1) * (k_steps as nat),
        ;
    }
    let g2 = PipeGhost {
        k_col: g.k_col + 1,
        ta: tma_active_idle(),
        rem_arrive: 128nat,
        col_end_vc: vc_after,
        t_arrived: Seq::new(128, |_: int| false),
        acc_words: Seq::new(
            128,
            |lt: int| Seq::new(num_acc, |ai: int| last_pw.result_words[lt][plan.acc_regs@[ai].id]),
        ),
        acc_ideals: Seq::new(
            128,
            |lt: int| Seq::new(num_acc, |ai: int| last_pw.result_ideals[lt][plan.acc_regs@[ai].id]),
        ),
        acc_steps: Seq::new(128, |_: int| Seq::new(num_acc, |_: int| new_stp)),
        ..g
    };
    assert(vc_after.len() == 128) by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.vclock[u]).len() == 128 by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|t: int| 0 <= t < 128 implies {
        &&& pre.threads[t].pc == wait_pc as nat && g.t_iter[t] == g.k_col
        &&& (#[trigger] post.threads[t]).pc == (wait_pc + 1) as nat
        &&& post.threads[t].mem == pre.threads[t].mem
        &&& post.threads[t].r == pre.threads[t].r
        &&& post.threads[t].rd == pre.threads[t].rd
        &&& post.threads[t].p == pre.threads[t].p
        &&& post.threads[t].h == pre.threads[t].h
        &&& post.threads[t].f.len() == pre.threads[t].f.len()
    } by {
        let _ = rt0[t];
    }
    assert forall|t: int, id: int| 0 <= t < 128 && 0 <= id < pre.threads[t].f.len() implies (
    #[trigger] post.threads[t].f[id]) == (if d_id_set.contains(id as u32) {
        Some(last_pw.result_words[t][id as u32])
    } else {
        pre.threads[t].f[id]
    }) by {
        let _ = rt0[t];
        let _ = rt0[t].f[id];
        assert(post.threads[t] == spec_with_pc(rt0[t], (wait_pc + 1) as nat));
    }
    lemma_wgmma_wait_ghost(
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
        last_pw,
        n_dim,
        k_steps,
        wait_pc,
        new_stp,
    );
    lemma_wgmma_wait_phase1(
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
        rows,
        vc_after,
        clk_wg,
        wait_pc,
    );
    assert(pre.threads.len() == 128) by {
        reveal(pipe_ghost_ok);
    }
    lemma_pipe_events_frame(s, l, inp, base, ctx0, plan, pre, post, g, g2);
    assert(wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, post, g2)) by {
        reveal(wgmma_extra_inv);
        reveal(wgmma_pcs_sorted);
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, .. } => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
                assert(step_pcs@[0] < wait_pc && wait_pc <= plan.arrive_empty_pc
                    && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
                    < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc);
            },
            _ => {},
        }
        assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]).pc == (wait_pc
            + 1) as nat by {
            let _ = rt0[u];
        }
    }
    (post, g2)
}

/// Isolated `pipe_ghost_ok` post-state proof for `WgmmaWaitGroup(0)`.
proof fn lemma_wgmma_wait_ghost(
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
    g2: PipeGhost,
    last_pw: PendingWgmma,
    n_dim: u32,
    k_steps: u32,
    wait_pc: usize,
    new_stp: nat,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind == (PipelineKind::WgmmaSs { n_dim, k_steps }),
        lines == kernel_lines(p),
        members.len() == 128,
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        g.phase == 1 && g.k_col < num_iters,
        wait_pc == col_advance_pc(plan),
        new_stp == (g.k_col + 1) * (k_steps as nat) && new_stp <= plan.err.steps_max as nat,
        pre.pending_wgmmas.len() == k_steps as nat && last_pw == pre.pending_wgmmas[(k_steps
            - 1) as int],
        wgmma_pending_entry_ok(
            l,
            inp,
            place,
            members[0],
            plan,
            g,
            n_dim,
            k_steps,
            true,
            pre,
            (k_steps - 1) as int,
        ),
        post.threads.len() == 128 && post.ideal_regs.len() == 128 && post.packed_regs
            == pre.packed_regs,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.vclock.len() == 128 && post.tma_acquired.len() == 128 && post.consumer_cursor
            == pre.consumer_cursor && post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
            && post.next_wgmma_group == pre.next_wgmma_group && post.wgmma_ordinal
            == pre.wgmma_ordinal && post.mma_ordinal == pre.mma_ordinal,
        post.pending_stores == pre.pending_stores,
        forall|u: int| 0 <= u < 128 ==> (#[trigger] post.vclock[u]).len() == 128,
        forall|t: int|
            0 <= t < 128 ==> {
                &&& pre.threads[t].pc == wait_pc as nat && g.t_iter[t] == g.k_col
                &&& (#[trigger] post.threads[t]).pc == (wait_pc + 1) as nat
                &&& post.threads[t].mem == pre.threads[t].mem
                &&& post.threads[t].r == pre.threads[t].r
                &&& post.threads[t].rd == pre.threads[t].rd
                &&& post.threads[t].p == pre.threads[t].p
                &&& post.threads[t].h == pre.threads[t].h
                &&& post.threads[t].f.len() == pre.threads[t].f.len()
            },
        forall|t: int, id: int|
            0 <= t < 128 && 0 <= id < pre.threads[t].f.len() ==> (#[trigger] post.threads[t].f[id])
                == (if regf32_seq_set(plan.acc_regs@).contains(id as u32) {
                Some(last_pw.result_words[t][id as u32])
            } else {
                pre.threads[t].f[id]
            }),
        forall|t: int, id: u32|
            0 <= t < 128 ==> #[trigger] post.ideal_regs[t].get(id) == (if regf32_seq_set(
                plan.acc_regs@,
            ).contains(id) {
                Some(last_pw.result_ideals[t][id])
            } else {
                pre.ideal_regs[t].get(id)
            }),
        g2.phase == 1 && g2.k_col == g.k_col + 1 && g2.col_end_vc.len() == 128 && g2.t_iter
            == g.t_iter && g2.t_arrived.len() == 128 && g2.store_done == g.store_done
            && g2.store_ev_idx == g.store_ev_idx && g2.acc_words.len() == 128 && g2.acc_ideals.len()
            == 128 && g2.acc_steps.len() == 128 && (forall|lt: int|
            0 <= lt < 128 ==> g2.acc_words[lt].len() == (n_dim / 2) as nat
                && g2.acc_ideals[lt].len() == (n_dim / 2) as nat && g2.acc_steps[lt].len() == (n_dim
                / 2) as nat) && (forall|lt: int, ai: int|
            0 <= lt < 128 && 0 <= ai < (n_dim / 2) as int ==> g2.acc_words[lt][ai]
                == last_pw.result_words[lt][plan.acc_regs@[ai].id] && g2.acc_ideals[lt][ai]
                == last_pw.result_ideals[lt][plan.acc_regs@[ai].id] && g2.acc_steps[lt][ai]
                == new_stp),
    ensures
        pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2),
{
    let num_acc = (n_dim / 2) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(pipe_ghost_ok);
    assert(cta_state_shapes(post, 128));
    assert(wait_pc == compute_last_pc(plan) && plan.wait_full_pc + 1 < wait_pc && wait_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len());
    assert forall|t: int| 0 <= t < 128 implies pipe_ghost_thread_ok(
        s,
        l,
        inp,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        post,
        #[trigger] post.threads[t],
        g2,
        t,
    ) by {
        let _ = pre.threads[t];
        let pre_ec = thread_eval_ctx(l, inp, plan, g, t);
        let post_ec = thread_eval_ctx(l, inp, plan, g2, t);
        assert(new_stp >= 1) by (nonlinear_arith)
            requires
                k_steps >= 1,
                new_stp == (g.k_col + 1) * (k_steps as nat),
        ;
        assert forall|ai: int| 0 <= ai < num_acc implies post_ec.acc_has_override[ai] by {
            assert(g2.acc_steps[t][ai] == new_stp);
        }
        assert forall|ai: int| 0 <= ai < num_acc implies {
            let rid = (#[trigger] plan.acc_regs@[ai]).id;
            &&& 0 <= post_ec.acc_words[ai] < 4294967296
            &&& Storage::F32.finite(post_ec.acc_words[ai])
            &&& post.threads[t].f[rid as int] == Some(post_ec.acc_words[ai])
            &&& post.ideal_regs[t].get(rid) == Some(post_ec.acc_ideals[ai])
        } by {
            let _ = last_pw.result_words[t];
            lemma_regf32_seq_set_contains(plan.acc_regs@, ai);
            assert((plan.acc_regs@[ai].id as int) < pre.threads[t].f.len()) by {
                lemma_agrees_shapes(
                    &plan.sym_at@[wait_pc as int],
                    s,
                    l,
                    inp,
                    place,
                    members[t],
                    pre_ec,
                    pre.threads[t],
                    IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                );
            }
        }
        lemma_wgmma_wait_agrees_one(
            s,
            l,
            inp,
            place,
            members[t],
            plan,
            pre_ec,
            post_ec,
            pre.threads[t],
            post.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
            IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
            wait_pc,
        );
        assert forall|ai: int| 0 <= ai < num_acc implies #[trigger] acc_elem_ok(
            plan,
            inp,
            members[0],
            g2,
            t,
            ai,
        ) by {
            let _ = plan.acc_regs@[ai];
            let _ = last_pw.result_words[t];
            assert(g2.acc_steps[t][ai] == (g.k_col * (k_steps as nat) + ((k_steps - 1) as nat)
                + 1) as nat) by (nonlinear_arith)
                requires
                    k_steps >= 1,
                    g2.acc_steps[t][ai] == (g.k_col + 1) * (k_steps as nat),
            ;
        }
    }
}

/// Isolated `pipe_phase1_ok` post-state proof for `WgmmaWaitGroup(0)`.
proof fn lemma_wgmma_wait_phase1(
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
    g2: PipeGhost,
    rows: Set<int>,
    vc_after: Seq<nat>,
    clk_wg: nat,
    wait_pc: usize,
)
    requires
        plan.valid(s, p, l, lines),
        plan.kind is WgmmaSs,
        lines == kernel_lines(p),
        binding(s, l, inp, base, mem),
        placement::general_admissible(l, place),
        members.len() == 128,
        pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, pre, g),
        pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2),
        g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta),
        wait_pc == col_advance_pc(plan),
        forall|t: int|
            0 <= t < 128 ==> pre.threads[t].pc == wait_pc as nat && g.t_iter[t] == g.k_col
                && post.threads[t].pc == (wait_pc + 1) as nat,
        vc_after == vclock_join_range(pre.vclock, 0, 128, 128).update(0, clk_wg),
        clk_wg == vclock_join_range(pre.vclock, 0, 128, 128)[0] + 1,
        forall|u: int|
            0 <= u < 128 ==> post.vclock[u] == vc_after && post.tma_acquired[u]
                == tma_acq_join_range(pre.tma_acquired, 0, 128),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write,
        post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, rows, 0nat, clk_wg),
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == Seq::<PendingWgmma>::empty(),
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        ({
            let s_cur = g.k_col % (plan.rl.stages as nat);
            let sa = slot_a_addr(l, place, plan.rl, s_cur);
            let sb = slot_b_addr(l, place, plan.rl, s_cur);
            forall|r: int| #[trigger]
                rows.contains(r) ==> (sa <= r && r + 16 <= sa + (plan.rl.a_bytes as int)) || (sb
                    <= r && r + 16 <= sb + (plan.rl.b_bytes as int))
        }),
        g2.phase == 1 && g2.k_col == g.k_col + 1 && g2.ta == tma_active_idle() && g2.rem_arrive
            == 128nat && g2.col_end_vc == vc_after && g2.t_arrived == Seq::new(128, |_: int| false)
            && g2.t_iter == g.t_iter,
    ensures
        pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2),
{
    let ctx0 = members[0];
    let s_cur = g.k_col % (plan.rl.stages as nat);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(pipe_phase1_ok);
    assert(cta_state_shapes(pre, 128) && cta_state_shapes(post, 128)) by {
        reveal(pipe_ghost_ok);
    }
    assert forall|u: int, r: int| 0 <= u < 128 && 0 <= r < 128 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge(pre.vclock, 0, 128, 128, u, r);
    }
    assert(pre.barriers[full_bar_addr(l, place, plan.rl, s_cur)].observed) by {
        let _ = pre.threads[0];
        assert(thread_passed_wait_full(lines, plan, pre, 0));
    }
    assert(g.rem_arrive == 0) by {
        reveal(pipe_ghost_ok);
        if g.k_col > 0 {
            assert forall|t: int| 0 <= t < 128 implies g.t_arrived[t] by {
                let _ = pre.threads[t];
            }
            lemma_count_unarrived_all_true(g.t_arrived, 128);
        }
    }
    lemma_ring_advance_col(
        s,
        l,
        &plan.cs,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        num_iters,
        g.k_col,
        g.ta,
        g.col_end_vc,
        pre,
        post,
        rows,
        vc_after,
        clk_wg,
    );
    lemma_count_unarrived_all_false(g2.t_arrived, 128);
    assert forall|t: int| 0 <= t < 128 implies pipe_phase1_thread_ok(
        l,
        place,
        lines,
        plan,
        num_iters,
        post,
        #[trigger] post.threads[t],
        g2,
        t,
    ) by {
        let _ = pre.threads[t];
        let mf = full_bar_addr(l, place, plan.rl, s_cur);
        let lap = g.k_col / (plan.rl.stages as nat);
        assert(tma_has_acquired(pre.tma_acquired[t], mf, lap));
        lemma_tma_acq_join_ge(pre.tma_acquired, 0, 128, t, mf, lap);
        assert(tma_has_acquired(post.tma_acquired[t], mf, lap));
    }
}

} // verus!
