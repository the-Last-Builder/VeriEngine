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
use crate::tiled::ctx::*;
use crate::tiled::tc_step::*;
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
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
) -> (g2: PipeGhost)
    requires
        ctx.valid_env(),
        ctx.plan.kind is MmaSync,
        0 <= t < 32,
        ctx.common_inv(pre, g),
        mma_extra(ctx, pre, g),
        is_sync_pc(&ctx.plan, pre.threads[t].pc),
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
    ensures
        ctx.common_inv(post, g2),
        mma_extra(ctx, post, g2),
{
    lemma_pipeline_ctx_elim(ctx);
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
        let (p_det, g_raw) = lemma_pipe_step_init_bar(ctx, pre, g, i);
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
        let g2 = lemma_mma_keep_acc_ghost(ctx, pre, post, g, g_raw, 0);
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, 0);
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
        let (p_det, g_raw) = lemma_pipe_step_init_fence(ctx, pre, g);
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
        let g2 = lemma_mma_keep_acc_ghost(ctx, pre, post, g, g_raw, 0);
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, 0);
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
        let (p_spin, p_ready, g_ready) = lemma_pipe_step_wait_empty(ctx, pre, g);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
        assert(post.threads[0].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        let g2 = if post == p_spin {
            g
        } else {
            g_ready
        };
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, 0);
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
        let (p_det, g_raw) = lemma_pipe_step_prod_site(ctx, pre, g, pidx);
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
        let g2 = lemma_mma_keep_acc_ghost(ctx, pre, post, g, g_raw, 0);
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, 0);
        g2
    } else if pc == plan.wait_full_pc as nat {
        assert(g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
        }
        let (p_spin, p_ready) = lemma_pipe_step_wait_full(ctx, pre, g, t);
        assert(post == p_spin || (tma_active_done(g.ta) && post == p_ready));
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
        assert(post.threads[t].pc == pc + 1) by {
            reveal(cta_step_single_thread);
        }
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g, t);
        g
    } else {
        assert(pc == plan.arrive_empty_pc as nat && g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = pre.threads[t];
            }
        }
        let (p_det, g2) = lemma_pipe_step_arrive_empty(ctx, pre, g, t);
        assert(post == p_det);
        lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, t);
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, t);
        g2
    }
}

proof fn lemma_mma_step_preserves_single(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    t: int,
) -> (g2: PipeGhost)
    requires
        ctx.valid_env(),
        ctx.plan.kind is MmaSync,
        0 <= t < 32,
        ctx.common_inv(pre, g),
        mma_extra(ctx, pre, g),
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
    ensures
        ctx.common_inv(post, g2),
        mma_extra(ctx, post, g2),
{
    lemma_pipeline_ctx_elim(ctx);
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
        let p_det = lemma_pipe_step_pure(ctx, pre, g, t);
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
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g, t);
        g
    } else if is_ctrl_pc(plan, pc) {
        let (p_det, g_raw) = lemma_pipe_step_ctrl(ctx, pre, g, t);
        assert(post == p_det);
        lemma_ctrl_step_frame(ctx, pre, post, t);
        assert(g_raw.phase == g.phase) by {
            reveal(cta_step_single_thread);
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
            let _ = post.threads[t];
        }
        let g2 = lemma_mma_keep_acc_ghost(ctx, pre, post, g, g_raw, t);
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, t);
        g2
    } else if is_sync_pc(plan, pc) {
        lemma_mma_step_preserves_sync(ctx, pre, post, g, t)
    } else if exists|si: int|
        0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc {
        let si = choose|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
        let (p_det, g2) = lemma_pipe_step_store(ctx, pre, g, t, si);
        assert(post == p_det);
        assert(post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && pc
            > plan.loop_exit_pc as nat && !is_compute_pc(&plan.compute, pcu)) by {
            reveal(cta_step_single_thread);
            reveal(PipelinePlan::sites_valid);
            reveal(mma_compute_sites_ok);
            let _ = plan.store_sites@[si];
        }
        lemma_mma_extra_preserve_single(ctx, pre, post, g, g2, t);
        g2
    } else {
        lemma_mma_single_thread_forbidden(s, l, inp, place, lines, members, pre, post, t);
        g
    }
}

/// Full `cta_step` preservation of `pipe_common_inv && mma_extra_inv && cta_threads_well_formed`.
proof fn lemma_mma_step_preserves(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
) -> (g2: PipeGhost)
    requires
        ctx.valid_env(),
        ctx.plan.kind is MmaSync,
        cta_threads_well_formed(pre),
        ctx.common_inv(pre, g),
        mma_extra(ctx, pre, g),
        ctx.cta_step(pre, post),
    ensures
        ctx.common_inv(post, g2),
        mma_extra(ctx, post, g2),
        cta_threads_well_formed(post),
{
    lemma_pipeline_ctx_elim(ctx);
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
        lemma_mma_step_preserves_single(ctx, pre, post, g, t)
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
        let g_raw = lemma_pipe_step_tma_service(ctx, pre, post, g, idx, chunk, reads);
        let g2 = lemma_mma_keep_acc_ghost(ctx, pre, post, g, g_raw, -1);
        lemma_mma_extra_preserve_tma(ctx, pre, post, g, g2);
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
            lemma_mma_step_load_preserve(ctx, pre, post, g, li)
        } else {
            let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == pc as usize;
            let (p_det, g2) = lemma_mma_step_sync(ctx, pre, g, si);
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
        let (p_det, g2) = lemma_pipe_step_barsync(ctx, pre, g);
        assert(post == p_det);
        assert(post.pending_wgmmas.len() == 0 && post.threads.len() == 32 && g2.t_iter.len() == 32
            && g2.acc_steps.len() == 32) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase1_ok);
        }
        assert forall|t: int|
            #![trigger post.threads[t]]
            #![trigger g2.t_iter[t]]
            #![trigger g2.acc_steps[t]]
            0 <= t < 32 implies post.threads[t].pc == plan.barsync_pc as nat + 1 && g2.t_iter[t]
            == 0 && g2.acc_steps[t].len() == plan.kind.num_acc() && (forall|ai: int|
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
        lemma_mma_extra_barsync(ctx, pre, post, g, g2);
        g2
    }
}

// ============================================================================
// State Safety
// ============================================================================
proof fn lemma_mma_safe(ctx: PipelineStepCtx, st: CtaState, g: PipeGhost)
    requires
        ctx.valid_env(),
        ctx.plan.kind is MmaSync,
        cta_threads_well_formed(st),
        ctx.common_inv(st, g),
        mma_extra(ctx, st, g),
    ensures
        ctx.cta_safe(st),
{
    lemma_pipeline_ctx_elim(ctx);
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
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && plan.store_sites@.len()
        == plan.kind.num_acc()) by {
        reveal(PipelinePlan::sites_valid);
    }
    assert(members.len() == 32);
    reveal(cta_state_safe);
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
            let _ = lemma_pipe_step_pure(ctx, st, g, t);
        } else if is_ctrl_pc(plan, pc) {
            let _ = lemma_pipe_step_ctrl(ctx, st, g, t);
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
            let _ = lemma_pipe_step_init_bar(ctx, st, g, i);
        } else if pc == plan.init_fence_pc as nat {
            assert(g.phase == 0 && t == 0) by {
                if g.phase == 1 {
                    reveal(pipe_phase1_ok);
                    let _ = st.threads[t];
                }
                reveal(pipe_phase0_threads_ok);
                let _ = st.threads[t];
            }
            let _ = lemma_pipe_step_init_fence(ctx, st, g);
        } else if pc == plan.wait_empty_pc as nat {
            assert(g.phase == 1 && t == 0) by {
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
                reveal(pipe_phase1_ok);
                let _ = st.threads[t];
            }
            let _ = lemma_pipe_step_wait_empty(ctx, st, g);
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
            let _ = lemma_pipe_step_prod_site(ctx, st, g, pidx);
        } else if pc == plan.wait_full_pc as nat {
            assert(g.phase == 1) by {
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
            }
            let _ = lemma_pipe_step_wait_full(ctx, st, g, t);
        } else if pc == plan.arrive_empty_pc as nat {
            assert(g.phase == 1) by {
                if g.phase == 0 {
                    reveal(pipe_phase0_threads_ok);
                    let _ = st.threads[t];
                }
            }
            let _ = lemma_pipe_step_arrive_empty(ctx, st, g, t);
        } else if exists|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc {
            let si = choose|si: int|
                0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
            let _ = lemma_pipe_step_store(ctx, st, g, t, si);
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
                let post = lemma_mma_step_load_exists(ctx, st, g, li);
                assert(cta_step_warp(l, svc, c, place, lines, members, st, post, gw, pc));
            } else {
                let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == pc as usize;
                let (post, _) = lemma_mma_step_sync(ctx, st, g, si);
                assert(cta_step_warp(l, svc, c, place, lines, members, st, post, gw, pc));
            }
        }
    }
    lemma_mma_safe_barsync(ctx, st, g);
    lemma_mma_safe_pack(ctx, st);
}

/// Isolated `cta_state_safe` pack for `lemma_mma_safe` (prevents multi-quantifier Z3 incompleteness).
proof fn lemma_mma_safe_pack(ctx: PipelineStepCtx, st: CtaState)
    requires
        ({
            let s = &ctx.vc.s;
            let l = &ctx.vc.l;
            let inp = &ctx.vc.inp;
            let svc = ctx.vc.svc;
            let c = ctx.c;
            let place = ctx.place();
            let lines = ctx.lines();
            let members = ctx.members();
            let n = members.len();
            &&& n == 32
            &&& cta_state_shapes(st, n)
            &&& (forall|t: int|
                0 <= t < n ==> {
                    let th = #[trigger] st.threads[t];
                    &&& th.pc < lines.len()
                    &&& spec_state_well_formed(th)
                    &&& match lines[th.pc as int] {
                        FlatPtxLine::Ret => true,
                        line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                            line,
                            CollectiveScope::Warp,
                        ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
                        FlatPtxLine::Inst {
                            inst: KernelInst::BulkWaitGroup { max_pending, .. },
                        } => max_pending <= 7,
                        _ => exists|next: CtaState| #[trigger]
                            cta_step_single_thread(s, l, inp, place, lines, members, st, next, t),
                    }
                })
            &&& (forall|gw: int|
                0 <= gw && 32 * gw + 32 <= n ==> {
                    let pc = (#[trigger] st.threads[32 * gw]).pc;
                    (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (
                    forall|lane: int|
                        0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc))
                        ==> exists|next: CtaState| #[trigger]
                        cta_step_warp(l, svc, c, place, lines, members, st, next, gw, pc)
                })
            &&& (n > 0 ==> {
                let pc = st.threads[0].pc;
                (pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::BarSync,
                }) && (forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc == pc))
                    ==> forall|t: int|
                    0 <= t < n ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                        && st.block_branch_history[t] == st.block_branch_history[0]
            })
        }),
    ensures
        ctx.cta_safe(st),
{
    reveal(cta_state_safe);
}

/// Isolated `BarSync` safety conjunct for `lemma_mma_safe` (avoids outer quantifier flakiness).
proof fn lemma_mma_safe_barsync(ctx: PipelineStepCtx, st: CtaState, g: PipeGhost)
    requires
        ctx.valid_env(),
        ctx.plan.kind is MmaSync,
        ctx.common_inv(st, g),
        ctx.members().len() == 32,
    ensures
        ({
            let lines = ctx.lines();
            let members = ctx.members();
            members.len() > 0 ==> {
                let pc = st.threads[0].pc;
                (pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::BarSync,
                }) && (forall|t: int|
                    0 <= t < members.len() ==> (#[trigger] st.threads[t]).pc == pc)) ==> forall|
                    t: int,
                |
                    0 <= t < members.len() ==> (#[trigger] st.bar_epoch[t]) == st.bar_epoch[0]
                        && st.block_branch_history[t] == st.block_branch_history[0]
            }
        }),
{
    lemma_pipeline_ctx_elim(ctx);
    reveal(pipe_ghost_ok);
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let plan = &ctx.plan;
    let lines = ctx.lines();
    let members = ctx.members();
    assert(members.len() == plan.rl.num_threads as nat);
    if members.len() > 0 {
        let pc = st.threads[0].pc;
        if pc < lines.len() && lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            && (forall|t: int| 0 <= t < members.len() ==> (#[trigger] st.threads[t]).pc == pc) {
            lemma_mma_classify_pc(plan, s, p, l, pc);
            assert(pc == plan.barsync_pc as nat);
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
                assert(st.block_branch_history[t] =~= st.block_branch_history[0]);
            }
        }
    }
}

// ============================================================================
// Prefix Induction & Public Export
// ============================================================================
/// Complete CTA prefix invariant, safety, terminal PC, and progress theorem for `MmaSync`,
/// instantiated directly over `crate::tiled::tc_step::lemma_tc_cta_prefix_induction`.
pub proof fn lemma_mma_cta_prefix_ok(pc: PipelineStepCtx, run: Seq<CtaState>) -> (g: PipeGhost)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        pc.cta_prefix(run),
    ensures
        run.len() >= 1,
        cta_state_shapes(run.last(), pc.plan.rl.num_threads as nat),
        pc.common_inv(run.last(), g),
        pc.cta_safe(run.last()),
        cta_terminal(pc.lines(), run.last()) ==> forall|t: int|
            0 <= t < pc.plan.rl.num_threads as int ==> run.last().threads[t].pc
                == pc.plan.ret_pc as nat,
        exists|ext: Seq<CtaState>| #[trigger] pc.cta_ext(run.last(), ext),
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
    lemma_plan_rl_kind_valid(plan, s, p, l, pc.lines());
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let extra_inv = |st: CtaState, g: PipeGhost|
        mma_extra(pc, st, g) && cta_threads_well_formed(st);
    let init_st = cta_initial(p, mem, pc.members().len());
    assert(pc.members().len() == 32 && init_st == cta_initial(p, mem, 32));
    let g0 = lemma_pipe_init_inv(pc);
    assert(spec_mem_well_formed(mem)) by {
        reveal(binding);
    }
    lemma_cta_initial_well_formed(p, mem, 32);
    assert(g0.t_iter.len() == 32 && g0.acc_steps.len() == 32 && forall|t: int|
        0 <= t < 32 ==> g0.t_iter[t] == 0 && g0.acc_steps[t].len() == plan.kind.num_acc() && (
        forall|ai: int| 0 <= ai < plan.kind.num_acc() ==> g0.acc_steps[t][ai] == 0)) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        assert forall|t: int| 0 <= t < 32 implies g0.t_iter[t] == 0 && g0.acc_steps[t].len()
            == plan.kind.num_acc() && (forall|ai: int|
            0 <= ai < plan.kind.num_acc() ==> g0.acc_steps[t][ai] == 0) by {
            let _ = init_st.threads[t];
        }
    }
    lemma_mma_extra_init(pc, init_st, g0);
    assert(pc.common_inv(init_st, g0) && extra_inv(init_st, g0));
    assert forall|pre: CtaState, post: CtaState, g1: PipeGhost|
        pc.common_inv(pre, g1) && #[trigger] extra_inv(pre, g1) && #[trigger] pc.cta_step(
            pre,
            post,
        ) implies exists|g2: PipeGhost|
        pc.common_inv(post, g2) && #[trigger] extra_inv(post, g2) by {
        let g2 = lemma_mma_step_preserves(pc, pre, post, g1);
        assert(pc.common_inv(post, g2) && extra_inv(post, g2));
    }
    assert forall|st: CtaState, g1: PipeGhost|
        pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) implies pc.cta_safe(st) by {
        lemma_mma_safe(pc, st, g1);
    }
    assert forall|st: CtaState, g1: PipeGhost|
        pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) && cta_terminal(
            pc.lines(),
            st,
        ) implies forall|t: int|
        0 <= t < pc.plan.rl.num_threads as int ==> st.threads[t].pc == pc.plan.ret_pc as nat by {
        lemma_mma_terminal_equiv(pc, st, g1);
    }
    assert forall|st: CtaState, g1: PipeGhost|
        pc.common_inv(st, g1) && #[trigger] extra_inv(st, g1) implies exists|ext: Seq<CtaState>|
     #[trigger]
        pc.cta_ext(st, ext) by {
        lemma_mma_progress(pc, st, g1);
    }
    lemma_tc_cta_prefix_induction(pc, extra_inv, run)
}

} // verus!
