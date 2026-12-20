//! Complete single-warp (`32`-thread) `MmaSync` CTA execution prefix safety,
//! invariant preservation, terminal-PC characterization, and finite progress
//! (`cta_extension`) theorem for multi-stage TMA + `MbarrierRing` + tensor-core
//! contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_ctrl::*;
use super::cta_mma_inv::*;
use super::cta_mma_load::*;
use super::cta_mma_progress::*;
use super::cta_mma_sync::*;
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

// ============================================================================
// Step Preservation (`lemma_mma_step_preserves`)
// ============================================================================
proof fn lemma_mma_step_preserves_sync(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& is_sync_pc(plan, pre.threads[t].pc)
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < plan.compute->Mma_loads@[0].pc && plan.compute->Mma_loads@[0].pc
        < plan.compute->Mma_steps@.last().pc && plan.compute->Mma_steps@.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let last_st = plan.compute->Mma_steps@.last();
        let _ = plan.compute->Mma_loads@[last_st.a_load_idx as int];
    }
    if exists|i: int| 0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc {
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
        let (p_det, g_raw) = lemma_pipe_step_init_bar(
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
        assert(post == p_det);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0] == spec_with_pc(pre.threads[0], pc + 1) && sym_subsumes(
            plan.sym_at@[pc as int],
            plan.sym_at@[(pc + 1) as int],
        ) && pc < plan.init_join_pc as nat && g_raw.phase == 0) by {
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
        g2
    } else if pc == plan.init_fence_pc as nat {
        assert(g.phase == 0 && t == 0) by {
            if g.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[t];
        }
        let (p_det, g_raw) = lemma_pipe_step_init_fence(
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
        assert(post == p_det);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0] == spec_with_pc(pre.threads[0], pc + 1) && sym_subsumes(
            plan.sym_at@[pc as int],
            plan.sym_at@[(pc + 1) as int],
        ) && g_raw.phase == 0) by {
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
        g2
    } else if pc == plan.wait_empty_pc as nat {
        assert(g.phase == 1 && t == 0) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        let g2 = if post == p_spin {
            g
        } else {
            g_ready
        };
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
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
        }
        let (p_det, g_raw) = lemma_pipe_step_prod_site(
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
        assert(post == p_det);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        assert(g_raw.phase == 1 && post.threads[0] == spec_with_pc(pre.threads[0], pc + 1)
            && sym_subsumes(plan.sym_at@[pc as int], plan.sym_at@[(pc + 1) as int])) by {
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
        g2
    } else if pc == plan.wait_full_pc as nat {
        assert(g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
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
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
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
        g
    } else {
        assert(pc == plan.arrive_empty_pc as nat && g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
        }
        let (p_det, g2) = lemma_pipe_step_arrive_empty(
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
        assert(post == p_det);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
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
        g2
    }
}

proof fn lemma_mma_step_preserves_single(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= t < 32,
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
    assert(cta_state_shapes(pre, 32) && pre.threads[t].pc < lines.len() && g.phase <= 1
        && g.t_iter.len() == 32) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
    }
    let pc = pre.threads[t].pc;
    let pcu = pc as usize;
    lemma_mma_classify_pc(plan, s, p, l, pc);
    lemma_single_thread_step_frame(s, l, inp, place, lines, members, pre, post, t);
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < plan.compute->Mma_loads@[0].pc && plan.compute->Mma_loads@[0].pc
        < plan.compute->Mma_steps@.last().pc && plan.compute->Mma_steps@.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let last_st = plan.compute->Mma_steps@.last();
        let _ = plan.compute->Mma_loads@[last_st.a_load_idx as int];
    }
    if plan.is_pure_pc(pcu) {
        let p_det = lemma_pipe_step_pure(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t);
        assert(post == p_det);
        assert(post.threads[t].r.len() == pre.threads[t].r.len()) by {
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
        g
    } else if is_ctrl_pc(plan, pc) {
        let (p_det, g_raw) = lemma_pipe_step_ctrl(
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
        assert(post == p_det);
        lemma_ctrl_step_frame(s, p, l, inp, place, members, plan, pre, post, t);
        assert(g_raw.phase == g.phase) by {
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
        g2
    } else if is_sync_pc(plan, pc) {
        lemma_mma_step_preserves_sync(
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
    } else if exists|si: int|
        0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc {
        let si = choose|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
        let (p_det, g2) = lemma_pipe_step_store(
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
        assert(post == p_det);
        assert(post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && pc
            > plan.loop_exit_pc as nat && !is_compute_pc(&plan.compute, pcu)) by {
            reveal(cta_step_single_thread);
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
        g2
    } else {
        lemma_mma_single_thread_forbidden(s, l, inp, place, lines, members, pre, post, t);
        g
    }
}

/// Full `cta_step` preservation of `pipe_common_inv && mma_extra_inv && cta_threads_well_formed`.
proof fn lemma_mma_step_preserves(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(pre),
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& cta_threads_well_formed(post)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(pre.pending_stores.len() == 0 && g.phase <= 1) by {
        reveal(pipe_ghost_ok);
    }
    lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
    reveal(cta_step);
    if exists|t: int|
        0 <= t < 32 && #[trigger] cta_step_single_thread(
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
            0 <= t < 32 && #[trigger] cta_step_single_thread(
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
        lemma_mma_step_preserves_single(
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
        assert(pre.pending_loads.len() > 0 && post.warp_branch_history == pre.warp_branch_history
            && post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal) by {
            reveal(cta_step_tma_service);
        }
        lemma_tma_service_step_frame(s, l, inp, members, pre, post, idx, chunk, reads);
        assert(g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_bars_ok);
            }
        }
        let g_raw = lemma_pipe_step_tma_service(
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
            -1,
        );
        lemma_mma_extra_preserve_tma(
            s,
            p,
            l,
            inp,
            place,
            members[0],
            mem,
            plan,
            num_iters,
            pre,
            post,
            g,
            g2,
        );
        g2
    } else if exists|idx: int, snap_b: Seq<Seq<int>>, snap_i: Seq<verimath_model::analysis::Cut>|
     #[trigger]
        cta_step_tma_store_read(s, l, pre, post, idx, snap_b, snap_i) {
        let (idx, snap_b, snap_i) = choose|
            idx: int,
            snap_b: Seq<Seq<int>>,
            snap_i: Seq<verimath_model::analysis::Cut>,
        | #[trigger]
            cta_step_tma_store_read(s, l, pre, post, idx, snap_b, snap_i);
        reveal(cta_step_tma_store_read);
        assert(false);
        g
    } else if exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(s, l, inp, members, pre, post, idx, written) {
        let (idx, written) = choose|idx: int, written: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_retire(s, l, inp, members, pre, post, idx, written);
        reveal(cta_step_tma_retire);
        assert(false);
        g
    } else if exists|gw: int, pc: nat| #[trigger]
        cta_step_warp(l, svc, c, place, lines, members, pre, post, gw, pc) {
        let (gw, pc) = choose|gw: int, pc: nat| #[trigger]
            cta_step_warp(l, svc, c, place, lines, members, pre, post, gw, pc);
        assert(gw == 0 && pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp)
            && forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == pc) by {
            reveal(cta_step_warp);
            assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[lane]).pc
                == pc by {
                assert(pre.threads.subrange(0, 32)[lane] == pre.threads[lane]);
            }
        }
        lemma_mma_classify_pc(plan, s, p, l, pc);
        let loads = plan.compute->Mma_loads@;
        let steps = plan.compute->Mma_steps@;
        if exists|li: int| 0 <= li < loads.len() && loads[li].pc == pc as usize {
            let li = choose|li: int| 0 <= li < loads.len() && loads[li].pc == pc as usize;
            lemma_mma_step_load_preserve(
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
                li,
            )
        } else {
            let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == pc as usize;
            let (p_det, g2) = lemma_mma_step_sync(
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
                si,
            );
            assert(post == p_det);
            g2
        }
    } else if exists|gw: int, pc: nat| #[trigger]
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, gw, pc) {
        let (gw, pc) = choose|gw: int, pc: nat| #[trigger]
            cta_step_warpgroup(l, svc, c, place, lines, pre, post, gw, pc);
        reveal(cta_step_warpgroup);
        assert(false);
        g
    } else {
        let pc = pre.threads[0].pc;
        assert(pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && forall|t: int| 0 <= t < 32 ==> (#[trigger] pre.threads[t]).pc == pc);
        lemma_mma_classify_pc(plan, s, p, l, pc);
        assert(pc == plan.barsync_pc as nat && g.phase == 0) by {
            if g.phase == 1 {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[0];
            }
        }
        let (p_det, g2) = lemma_pipe_step_barsync(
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
        assert(post == p_det);
        assert(post.pending_wgmmas.len() == 0 && post.threads.len() == 32 && g2.t_iter.len() == 32
            && g2.acc_steps.len() == 32) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
        }
        assert forall|t: int| 0 <= t < 32 implies (#[trigger] post.threads[t]).pc
            == plan.barsync_pc as nat + 1 && g2.t_iter[t] == 0 && g2.acc_steps[t].len()
            == plan.kind.num_acc() && (forall|ai: int|
            0 <= ai < plan.kind.num_acc() ==> g2.acc_steps[t][ai] == 0) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            reveal(PipelinePlan::sites_valid);
            let _ = post.threads[t];
            let _ = pre.threads[t];
            assert(g.t_iter[t] == 0 && g2.t_iter[t] == g.t_iter[t]);
            assert(g2.acc_steps[t] == g.acc_steps[t] && g2.acc_steps[t].len()
                == plan.kind.num_acc());
            assert forall|ai: int|
                0 <= ai < plan.kind.num_acc() implies #[trigger] g2.acc_steps[t][ai] == 0 by {
                let _ = g.acc_steps[t][ai];
            }
        }
        lemma_mma_extra_barsync(s, p, l, inp, place, members[0], mem, plan, pre, post, g, g2);
        g2
    }
}

// ============================================================================
// State Safety
// ============================================================================
proof fn lemma_mma_safe(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(st),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, st, g)
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, st, g)
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            cta_state_safe(s, l, inp, svc, c, place, lines, members, st)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(st, 32) && g.phase <= 1) by {
        reveal(pipe_ghost_ok);
    }
    assert(plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
        && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc
        && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_sites[0].pc && plan.prod_sites[0].pc < plan.prod_sites[1].pc
        && plan.prod_sites[1].pc < plan.prod_sites[2].pc && plan.prod_sites[2].pc
        < plan.prod_join_pc && plan.prod_join_pc < plan.wait_full_pc && plan.wait_full_pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_exit_pc) by {
        reveal(PipelinePlan::sites_valid);
    }
    assert(members.len() == 32);
    assert forall|t: int| 0 <= t < members.len() implies {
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
        assert(st.threads[t].pc < lines.len()) by {
            reveal(pipe_ghost_ok);
            let _ = st.threads[t];
        }
        let pc = st.threads[t].pc;
        let pcu = pc as usize;
        lemma_mma_classify_pc(plan, s, p, l, pc);
        if plan.is_pure_pc(pcu) {
            let _ = lemma_pipe_step_pure(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
        } else if is_ctrl_pc(plan, pc) {
            let _ = lemma_pipe_step_ctrl(s, p, l, inp, base, mem, choices, svc, plan, c, st, g, t);
        } else if exists|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc {
            let i = choose|i: int|
                0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc;
            assert(g.phase == 0 && t == 0) by {
                reveal(PipelinePlan::sites_valid);
                let _ = plan.init_sites@[i];
                if g.phase == 1 {
                    reveal(pipe_phase1_ok);
                    let _ = st.threads[t];
                }
                reveal(pipe_phase0_threads_ok);
                let _ = st.threads[t];
            }
            let _ = lemma_pipe_step_init_bar(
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
                i,
            );
        } else if pc == plan.init_fence_pc as nat {
            assert(g.phase == 0 && t == 0) by {
                if g.phase == 1 {
                    reveal(pipe_phase1_ok);
                    let _ = st.threads[t];
                }
                reveal(pipe_phase0_threads_ok);
                let _ = st.threads[t];
            }
            let _ = lemma_pipe_step_init_fence(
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
        } else if pc == plan.wait_empty_pc as nat {
            assert(g.phase == 1 && t == 0) by {
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
                reveal(pipe_phase1_ok);
                let _ = st.threads[t];
            }
            let _ = lemma_pipe_step_wait_empty(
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
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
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
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
            }
            let _ = lemma_pipe_step_wait_full(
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
        } else if pc == plan.arrive_empty_pc as nat {
            assert(g.phase == 1) by {
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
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
        } else if exists|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc {
            let si = choose|si: int|
                0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
            let _ = lemma_pipe_step_store(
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
                si,
            );
        }
    }
    assert forall|gw: int| 0 <= gw && 32 * gw + 32 <= members.len() implies {
        let pc = (#[trigger] st.threads[32 * gw]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
            lane: int,
        |
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warp(l, svc, c, place, lines, members, st, next, gw, pc)
    } by {
        assert(gw == 0);
        let pc = st.threads[32 * gw].pc;
        if pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
            lane: int,
        |
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc) {
            assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] st.threads[lane]).pc
                == pc by {
                assert(32 * gw + lane == lane);
            }
            lemma_mma_classify_pc(plan, s, p, l, pc);
            let loads = plan.compute->Mma_loads@;
            let steps = plan.compute->Mma_steps@;
            if exists|li: int| 0 <= li < loads.len() && loads[li].pc == pc as usize {
                let li = choose|li: int| 0 <= li < loads.len() && loads[li].pc == pc as usize;
                let post = lemma_mma_step_load_exists(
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
                    li,
                );
                assert(cta_step_warp(l, svc, c, place, lines, members, st, post, gw, pc));
            } else {
                let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == pc as usize;
                let (post, _) = lemma_mma_step_sync(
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
                    si,
                );
                assert(cta_step_warp(l, svc, c, place, lines, members, st, post, gw, pc));
            }
        }
    }
    assert forall|wg: int| 0 <= wg && 128 * wg + 128 <= members.len() implies {
        let pc = (#[trigger] st.threads[128 * wg]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (forall|
            t: int,
        |
            0 <= t < 128 ==> (#[trigger] st.threads[128 * wg + t]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warpgroup(l, svc, c, place, lines, st, next, wg, pc)
    } by {
        assert(false);
    }
    assert(members.len() > 0 ==> {
        let pc = st.threads[0].pc;
        (pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            && (forall|t: int| 0 <= t < members.len() ==> (#[trigger] st.threads[t]).pc == pc))
            ==> forall|t: int|
            0 <= t < members.len() ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                && st.block_branch_history[t] == st.block_branch_history[0]
    }) by {
        let pc0 = st.threads[0].pc;
        if pc0 < lines.len() && lines[pc0 as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && (forall|t: int| 0 <= t < members.len() ==> (#[trigger] st.threads[t]).pc == pc0) {
            lemma_mma_classify_pc(plan, s, p, l, pc0);
            assert(g.phase == 0) by {
                if g.phase == 1 {
                    reveal(pipe_phase1_ok);
                    let _ = st.threads[0];
                }
            }
            reveal(pipe_phase0_threads_ok);
            assert forall|t: int| 0 <= t < members.len() implies (#[trigger] st.bar_epoch[t])
                == st.bar_epoch[0] && st.block_branch_history[t] == st.block_branch_history[0] by {
                let _ = st.threads[t];
                let _ = st.threads[0];
            }
        }
    }
    reveal(cta_state_safe);
}

// ============================================================================
// Prefix Induction & Public Export
// ============================================================================
proof fn lemma_mma_prefix_ind(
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
        plan.kind is MmaSync,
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
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, run.last(), g)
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
        let g = lemma_pipe_init_inv(s, p, l, inp, base, mem, choices, svc, plan, c);
        assert(spec_mem_well_formed(mem)) by {
            reveal(binding);
        }
        lemma_cta_initial_well_formed(p, mem, 32);
        assert(g.t_iter.len() == 32 && g.acc_steps.len() == 32 && forall|t: int|
            0 <= t < 32 ==> g.t_iter[t] == 0 && g.acc_steps[t].len() == plan.kind.num_acc() && (
            forall|ai: int| 0 <= ai < plan.kind.num_acc() ==> g.acc_steps[t][ai] == 0)) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            assert forall|t: int| 0 <= t < 32 implies g.t_iter[t] == 0 && g.acc_steps[t].len()
                == plan.kind.num_acc() && (forall|ai: int|
                0 <= ai < plan.kind.num_acc() ==> g.acc_steps[t][ai] == 0) by {
                let _ = run[0].threads[t];
            }
        }
        lemma_mma_extra_init(s, p, l, inp, place, members[0], mem, plan, run[0], g);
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
        let g_prev = lemma_mma_prefix_ind(s, p, l, inp, base, mem, choices, svc, plan, c, prev);
        let idx = (run.len() - 2) as int;
        assert(run[idx] == prev.last() && run[idx + 1] == run.last());
        lemma_mma_step_preserves(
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
            prev.last(),
            run.last(),
            g_prev,
        )
    }
}

/// Complete CTA prefix invariant, safety, terminal PC, and progress theorem for `MmaSync`.
pub proof fn lemma_mma_cta_prefix_ok(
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
        plan.kind is MmaSync,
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
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    let g = lemma_mma_prefix_ind(s, p, l, inp, base, mem, choices, svc, plan, c, run);
    assert(cta_state_shapes(run.last(), plan.rl.num_threads as nat)) by {
        reveal(pipe_ghost_ok);
    }
    lemma_mma_safe(s, p, l, inp, base, mem, choices, svc, plan, c, run.last(), g);
    lemma_mma_terminal_equiv(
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
        run.last(),
        g,
    );
    lemma_mma_progress(s, p, l, inp, base, mem, choices, svc, plan, c, run.last(), g);
    g
}

} // verus!
