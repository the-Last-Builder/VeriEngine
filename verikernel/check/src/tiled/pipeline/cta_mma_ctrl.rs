//! PC classification, control-flow/single-thread/TMA frame lemmas, and
//! accumulator-ghost recovery for `MmaSync` multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_inv::*;
use super::plan::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::tiled::ctx::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// True iff `pc` is one of the 12 control-flow (`Label`/`Branch`/`BranchIf`) landmarks.
pub open spec fn is_ctrl_pc(plan: &PipelinePlan, pc: nat) -> bool {
    pc == plan.init_br_pc as nat || pc == plan.init_join_pc as nat || pc == plan.loop_hdr_pc as nat
        || pc == plan.loop_br_pc as nat || pc == plan.prod_br_pc as nat || pc == (plan.wait_empty_pc
        - 1) as nat || pc == (plan.wait_empty_pc + 1) as nat || pc == plan.prod_join_pc as nat || pc
        == (plan.wait_full_pc - 1) as nat || pc == (plan.wait_full_pc + 1) as nat || pc
        == plan.loop_back_pc as nat || pc == plan.loop_exit_pc as nat
}

/// True iff `pc` is one of the single-thread barrier/TMA sync landmarks.
pub open spec fn is_sync_pc(plan: &PipelinePlan, pc: nat) -> bool {
    pc == plan.init_fence_pc as nat || pc == plan.wait_empty_pc as nat || pc
        == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat || pc == plan.wait_full_pc as nat || pc
        == plan.arrive_empty_pc as nat || (exists|i: int|
        0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc as nat == pc)
}

/// Classify any PC `< lines.len()` of a valid `MmaSync` pipeline plan.
pub proof fn lemma_mma_classify_pc(
    plan: &PipelinePlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    pc: nat,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        pc < kernel_lines(p).len(),
    ensures
        ({
            let lines = kernel_lines(p);
            let pcu = pc as usize;
            &&& plan.compute is Mma
            &&& pc <= plan.ret_pc as nat && (pcu as nat) == pc
            &&& (plan.is_pure_pc(pcu) ==> lines[pc as int] is Inst)
            &&& ((is_ctrl_pc(plan, pc) || is_sync_pc(plan, pc)) ==> !is_compute_pc(
                &plan.compute,
                pcu,
            ))
            &&& ((pc == plan.init_fence_pc as nat || pc == plan.wait_empty_pc as nat || pc
                == plan.wait_full_pc as nat || pc == plan.arrive_empty_pc as nat || (exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc as nat
                    == pc)) ==> match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit { .. }
                    | KernelInst::MbarrierWaitParity { .. }
                    | KernelInst::MbarrierArrive { .. }
                    | KernelInst::FenceMbarrierInitReleaseCluster,
                } => true,
                _ => false,
            })
            &&& ((pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
                == plan.prod_sites[2].pc as nat) ==> match lines[pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArriveExpectTx { .. }
                    | KernelInst::TmaLoadG2S { .. },
                } => true,
                _ => false,
            })
            &&& (lines[pc as int] is Ret <==> pc == plan.ret_pc as nat)
            &&& (line_in_scope(lines[pc as int], CollectiveScope::Block) <==> pc
                == plan.barsync_pc as nat)
            &&& (line_in_scope(lines[pc as int], CollectiveScope::Warp) <==> is_compute_pc(
                &plan.compute,
                pcu,
            ))
            &&& !line_in_scope(lines[pc as int], CollectiveScope::Warpgroup)
            &&& match lines[pc as int] {
                FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { .. } } => false,
                _ => true,
            }
            &&& (plan.is_pure_pc(pcu) || is_ctrl_pc(plan, pc) || pc == plan.init_fence_pc as nat
                || pc == plan.barsync_pc as nat || pc == plan.wait_empty_pc as nat || pc
                == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
                == plan.prod_sites[2].pc as nat || pc == plan.wait_full_pc as nat || is_compute_pc(
                &plan.compute,
                pcu,
            ) || pc == plan.arrive_empty_pc as nat || pc == plan.ret_pc as nat || (exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc as nat == pc)
                || (exists|si: int|
                0 <= si < plan.kind.num_acc() && (#[trigger] plan.store_sites@[si]).pc as nat
                    == pc))
        }),
{
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(PipelinePlan::pure_lines_valid);
    let lines = kernel_lines(p);
    let pcu = pc as usize;
    if plan.is_pure_pc(pcu) {
        let mid = lemma_pure_line_at_elim(
            l,
            plan.env,
            lines[pc as int],
            plan.sym_at@[pc as int],
            plan.next_sym_after(pcu),
            (pc as int) >= (plan.loop_exit_pc as int),
        );
        let _ = mid;
        assert(lines[pc as int] is Inst);
    } else if exists|i: int|
        0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc {
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc as nat == pc;
        let _ = plan.init_sites@[i];
    } else if exists|si: int|
        0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc {
        let si = choose|si: int|
            0 <= si < plan.kind.num_acc() && plan.store_sites@[si].pc as nat == pc;
        let _ = plan.store_sites@[si];
    } else if is_compute_pc(&plan.compute, pcu) {
        let loads = plan.compute->Mma_loads@;
        let steps = plan.compute->Mma_steps@;
        if exists|i: int| 0 <= i < loads.len() && loads[i].pc == pcu {
            let i = choose|i: int| 0 <= i < loads.len() && loads[i].pc == pcu;
            let _ = loads[i];
        } else {
            let i = choose|i: int| 0 <= i < steps.len() && steps[i].pc == pcu;
            let _ = steps[i];
        }
    } else if pc == plan.prod_sites[0].pc as nat || pc == plan.prod_sites[1].pc as nat || pc
        == plan.prod_sites[2].pc as nat {
        let _ = plan.prod_sites@[0];
        let _ = plan.prod_sites@[1];
        let _ = plan.prod_sites@[2];
    }
}

/// No single-thread step can fire at `Ret`, `Block`-scope, or `Warp`-scope lines.
pub proof fn lemma_mma_single_thread_forbidden(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        0 <= t < members.len(),
        cta_state_shapes(pre, members.len()),
        pre.threads[t].pc < lines.len(),
        lines[pre.threads[t].pc as int] is Ret || line_in_scope(
            lines[pre.threads[t].pc as int],
            CollectiveScope::Block,
        ) || line_in_scope(lines[pre.threads[t].pc as int], CollectiveScope::Warp),
        cta_step_single_thread(s, l, inp, place, lines, members, pre, post, t),
    ensures
        false,
{
    reveal(cta_step_single_thread);
}

/// Frame and branch-target characterization for any control-flow landmark step.
pub proof fn lemma_ctrl_step_frame(ctx: PipelineStepCtx, pre: CtaState, post: CtaState, t: int)
    requires
        ctx.plan.valid(&ctx.vc.s, &ctx.vc.p, &ctx.vc.l, ctx.lines()),
        ctx.plan.kind is MmaSync,
        0 <= t < 32 && ctx.members().len() == 32,
        cta_state_shapes(pre, 32),
        is_ctrl_pc(&ctx.plan, pre.threads[t].pc),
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
        ({
            let plan = &ctx.plan;
            let lines = ctx.lines();
            let pc = pre.threads[t].pc;
            let pc2 = post.threads[t].pc;
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pc2)
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& (forall|u: int|
                0 <= u < 32 && u != t ==> post.threads[u] == pre.threads[u]
                    && post.warp_branch_history[u] == pre.warp_branch_history[u])
            &&& (pc == plan.loop_br_pc as nat ==> post.warp_branch_history[t].len()
                == pre.warp_branch_history[t].len() + 1 && (pc2 == pc + 1 || pc2
                == plan.loop_exit_pc as nat))
            &&& (pc != plan.loop_br_pc as nat ==> post.warp_branch_history[t]
                == pre.warp_branch_history[t])
            &&& (pc == plan.loop_back_pc as nat ==> pc2 == plan.loop_hdr_pc as nat)
            &&& (pc == plan.init_br_pc as nat ==> pc2 == pc + 1 || pc2 == plan.init_join_pc as nat)
            &&& (pc == plan.prod_br_pc as nat ==> pc2 == pc + 1 || pc2 == plan.prod_join_pc as nat)
            &&& (pc == (plan.wait_empty_pc + 1) as nat ==> {
                let wp = wait_pred_at(lines, plan.wait_empty_pc);
                pc2 == (if pre.threads[t].p[wp.id as int] == Some(true) {
                    pc + 1
                } else {
                    (plan.wait_empty_pc - 1) as nat
                })
            })
            &&& (pc == (plan.wait_full_pc + 1) as nat ==> {
                let wp = wait_pred_at(lines, plan.wait_full_pc);
                pc2 == (if pre.threads[t].p[wp.id as int] == Some(true) {
                    pc + 1
                } else {
                    (plan.wait_full_pc - 1) as nat
                })
            })
            &&& ((pc == plan.init_join_pc as nat || pc == plan.loop_hdr_pc as nat || pc == (
            plan.wait_empty_pc - 1) as nat || pc == plan.prod_join_pc as nat || pc == (
            plan.wait_full_pc - 1) as nat || pc == plan.loop_exit_pc as nat) ==> pc2 == pc + 1)
            &&& (pc != plan.loop_back_pc as nat ==> sym_subsumes(
                plan.sym_at@[pc as int],
                plan.sym_at@[pc2 as int],
            ))
        }),
{
    reveal(cta_step_single_thread);
    reveal(PipelinePlan::sites_valid);
    let lines = ctx.lines();
    let pc = pre.threads[t].pc;
    if lines[pc as int] is BranchIf {
        lemma_plan_branch_controls(
            &ctx.plan,
            &ctx.vc.s,
            &ctx.vc.p,
            &ctx.vc.l,
            lines,
            pc as int,
            CollectiveScope::Warp,
        );
    }
}

/// Preserve `mma_extra_inv` across any single-thread non-compute transition on thread `t`.
pub proof fn lemma_mma_extra_preserve_single(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    t: int,
)
    requires
        ctx.plan.valid(&ctx.vc.s, &ctx.vc.p, &ctx.vc.l, ctx.lines()),
        ctx.plan.kind is MmaSync,
        0 <= t < 32,
        pre.threads.len() == 32 && post.threads.len() == 32,
        g.t_iter.len() == 32 && g2.t_iter.len() == 32,
        mma_extra(ctx, pre, g),
        post.pending_wgmmas.len() == 0,
        g2.phase == g.phase && g2.k_col == g.k_col && g2.acc_steps == g.acc_steps,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        forall|u: int|
            0 <= u < 32 && u != t ==> post.threads[u] == pre.threads[u] && post.packed_regs[u]
                == pre.packed_regs[u] && g2.t_iter[u] == g.t_iter[u],
        ({
            let plan = &ctx.plan;
            let pc = pre.threads[t].pc;
            let pc2 = post.threads[t].pc;
            let lines = ctx.lines();
            (pc == plan.loop_back_pc as nat && pc2 == plan.loop_hdr_pc as nat && g2.t_iter[t]
                == g.t_iter[t] + 1) || (pc != plan.loop_back_pc as nat && g2.t_iter[t]
                == g.t_iter[t] && pc < lines.len() && !is_compute_pc(&plan.compute, pc as usize)
                && ((pc2 == pc + 1 && (pc2 <= (plan.compute->Mma_steps@.last().pc as nat) && pc2 > (
            plan.compute->Mma_loads@[0].pc as nat) ==> (post.threads[t].r.len()
                == pre.threads[t].r.len() && (forall|rid: u32|
                (rid as int) < pre.threads[t].r.len() && !line_writes_r(lines[pc as int], rid)
                    ==> post.threads[t].r[rid as int] == pre.threads[t].r[rid as int] && (forall|
                    h: int,
                | #[trigger]
                    post.packed_regs[t].get((rid, h)) == pre.packed_regs[t].get((rid, h))))))) || (
            pc <= plan.wait_full_pc as nat + 1 && pc2 <= plan.wait_full_pc as nat + 1) || (pc
                == plan.loop_br_pc as nat && pc2 == plan.loop_exit_pc as nat)))
        }),
    ensures
        mma_extra(ctx, post, g2),
{
    let s = &ctx.vc.s;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let place = ctx.place();
    let ctx0 = ctx.ctx0();
    let mem = ctx.vc.mem;
    let plan = &ctx.plan;
    let lines = ctx.lines();
    let (m_panels, n_panels, k_steps) = (
        plan.kind->MmaSync_m_panels,
        plan.kind->MmaSync_n_panels,
        plan.kind->MmaSync_k_steps,
    );
    assert(plan.compute is Mma) by {
        reveal(PipelinePlan::compute_valid);
    }
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let pc = pre.threads[t].pc;
    let pc2 = post.threads[t].pc;
    assert(plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.wait_full_pc
        && plan.wait_full_pc + 1 < loads[0].pc && plan.wait_full_pc + 1 < steps.last().pc
        && steps.last().pc < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
        && plan.ret_pc + 1 == lines.len() && mma_loads_sorted(loads) && mma_steps_sorted(steps)
        && mma_steps_ks_ordered(steps) && (forall|i: int|
        0 <= i < loads.len() ==> plan.wait_full_pc + 1 < (#[trigger] loads[i]).pc
            < plan.arrive_empty_pc) && (forall|i: int|
        0 <= i < steps.len() ==> plan.wait_full_pc + 1 < (#[trigger] steps[i]).pc
            < plan.arrive_empty_pc && (steps[i].ks as nat) < k_steps as nat) && (forall|
        mp: int,
        np: int,
        ks: int,
    |
        0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < k_steps as int
            ==> #[trigger] has_mma_step(steps, mp as u32, np as u32, ks as u32))) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    assert(mma_lockstep_ok(plan, post, g2)) by {
        reveal(mma_lockstep_ok);
        assert forall|li: int, lane: int|
            0 <= li < loads.len() && 0 <= lane < 32 implies #[trigger] lane_site_count(
            plan,
            post,
            g2,
            lane,
            loads[li].pc,
        ) == lane_site_count(plan, post, g2, 0, loads[li].pc) by {
            assert(lane_site_count(plan, post, g2, lane, loads[li].pc) == lane_site_count(
                plan,
                pre,
                g,
                lane,
                loads[li].pc,
            ));
            assert(lane_site_count(plan, post, g2, 0, loads[li].pc) == lane_site_count(
                plan,
                pre,
                g,
                0,
                loads[li].pc,
            ));
        }
        assert forall|si: int, lane: int|
            0 <= si < steps.len() && 0 <= lane < 32 implies #[trigger] lane_site_count(
            plan,
            post,
            g2,
            lane,
            steps[si].pc,
        ) == lane_site_count(plan, post, g2, 0, steps[si].pc) by {
            assert(lane_site_count(plan, post, g2, lane, steps[si].pc) == lane_site_count(
                plan,
                pre,
                g,
                lane,
                steps[si].pc,
            ));
            assert(lane_site_count(plan, post, g2, 0, steps[si].pc) == lane_site_count(
                plan,
                pre,
                g,
                0,
                steps[si].pc,
            ));
        }
    }
    assert(g2.phase == 1 && g2.k_col > 0 && g2.t_iter[0] < g2.k_col ==> prev_tiles_data_ok(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        (g2.k_col - 1) as nat,
        post,
    )) by {
        reveal(prev_tiles_data_ok);
    }
    assert(mma_regs_ok(inp, lines, ctx0, plan, post, g2)) by {
        reveal(mma_regs_ok);
        if g2.phase == 1 && g2.k_col > 0 {
            assert forall|lane: int, li: int, j: int|
                0 <= lane < 32 && 0 <= li < loads.len() && 0 <= j
                    < 4 implies #[trigger] mma_reg_slot_ok(
                inp,
                lines,
                ctx0,
                plan,
                post,
                g2,
                lane,
                li,
                j,
            ) by {
                assert(mma_reg_slot_ok(inp, lines, ctx0, plan, pre, g, lane, li, j));
                if lane == t && g2.t_iter[t] == (g2.k_col - 1) as nat && (loads[0].pc as nat) < pc2
                    <= (steps.last().pc as nat) && mma_load_reg_live(
                    lines,
                    loads[li].pc,
                    pc2,
                    loads[li].dst_r4[j].id,
                ) {
                    assert(pc2 == pc + 1 && (loads[0].pc as nat) < pc);
                    assert((loads[li].pc as nat) != pc);
                    assert((loads[li].pc as nat) < pc);
                    let rid = loads[li].dst_r4[j].id;
                    assert(!line_writes_r(lines[pc as int], rid));
                    assert(mma_load_reg_live(lines, loads[li].pc, pc, rid));
                    assert(post.packed_regs[t].get((rid, 0int)) == pre.packed_regs[t].get(
                        (rid, 0int),
                    ));
                    assert(post.packed_regs[t].get((rid, 1int)) == pre.packed_regs[t].get(
                        (rid, 1int),
                    ));
                }
            }
        }
    }
    assert(mma_acc_steps_ok(plan, post, g2)) by {
        reveal(mma_acc_steps_ok);
        assert forall|lane: int, mp: int, np: int, j: int|
            0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
                < 4 implies #[trigger] mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j) by {
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, mp, np, j));
            if lane == t && pc2 < plan.loop_exit_pc as nat {
                if pc == plan.loop_back_pc as nat {
                    assert forall|ks: int|
                        0 <= ks < k_steps as int implies #[trigger] has_panel_step_before(
                        steps,
                        steps.len() as int,
                        pc,
                        mp as u32,
                        np as u32,
                        ks,
                    ) by {
                        assert(has_mma_step(steps, mp as u32, np as u32, ks as u32));
                        reveal(has_mma_step);
                        let k = choose|k: int|
                            0 <= k < steps.len() && (#[trigger] steps[k]).mp == mp as u32
                                && steps[k].np == np as u32 && steps[k].ks == ks as u32;
                        assert(steps[k].pc < plan.arrive_empty_pc);
                    }
                    lemma_panel_steps_count_exact(
                        steps,
                        k_steps,
                        mp as u32,
                        np as u32,
                        k_steps as nat,
                        pc,
                        steps.len() as int,
                    );
                    lemma_panel_steps_step_pc(
                        steps,
                        steps.len() as int,
                        pc2,
                        mp as u32,
                        np as u32,
                        None,
                    );
                    assert(g.t_iter[t] * (k_steps as nat) + (k_steps as nat) == (g.t_iter[t] + 1)
                        * (k_steps as nat)) by (nonlinear_arith);
                } else if pc <= plan.wait_full_pc as nat + 1 && pc2 <= plan.wait_full_pc as nat
                    + 1 {
                    lemma_panel_steps_step_pc(
                        steps,
                        steps.len() as int,
                        pc,
                        mp as u32,
                        np as u32,
                        None,
                    );
                    lemma_panel_steps_step_pc(
                        steps,
                        steps.len() as int,
                        pc2,
                        mp as u32,
                        np as u32,
                        None,
                    );
                } else {
                    assert(pc2 == pc + 1);
                    assert forall|i: int| 0 <= i < steps.len() implies (
                    #[trigger] steps[i]).pc as nat != pc by {
                        if steps[i].pc as nat == pc {
                            assert(is_compute_pc(&plan.compute, pc as usize));
                        }
                    }
                    lemma_panel_steps_step_pc(
                        steps,
                        steps.len() as int,
                        pc,
                        mp as u32,
                        np as u32,
                        None,
                    );
                }
            }
        }
    }
}

/// Preserve `mma_extra_inv` across `cta_step_tma_service`.
pub proof fn lemma_mma_extra_preserve_tma(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
)
    requires
        ctx.plan.valid(&ctx.vc.s, &ctx.vc.p, &ctx.vc.l, ctx.lines()),
        ctx.plan.kind is MmaSync,
        g.phase == 1 && g2.phase == 1 && g2.k_col == g.k_col && g2.t_iter == g.t_iter
            && g2.acc_steps == g.acc_steps,
        pre.pending_loads.len() > 0,
        pipe_phase1_ok(
            &ctx.vc.s,
            &ctx.vc.l,
            &ctx.vc.inp,
            ctx.place(),
            ctx.lines(),
            ctx.ctx0(),
            ctx.vc.mem,
            &ctx.plan,
            ctx.num_iters(),
            pre,
            g,
        ),
        mma_extra(ctx, pre, g),
        post.threads == pre.threads && post.packed_regs == pre.packed_regs && post.pending_wgmmas
            == pre.pending_wgmmas,
    ensures
        mma_extra(ctx, post, g2),
{
    let inp = &ctx.vc.inp;
    let ctx0 = ctx.ctx0();
    let plan = &ctx.plan;
    let lines = ctx.lines();
    assert(!(g.t_iter[0] < g.k_col)) by {
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
    }
    assert(plan.compute is Mma) by {
        reveal(PipelinePlan::compute_valid);
    }
    let (m_panels, n_panels) = (plan.kind->MmaSync_m_panels, plan.kind->MmaSync_n_panels);
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    assert(mma_lockstep_ok(plan, post, g2)) by {
        reveal(mma_lockstep_ok);
        assert forall|li: int, lane: int|
            0 <= li < loads.len() && 0 <= lane < 32 implies #[trigger] lane_site_count(
            plan,
            post,
            g2,
            lane,
            loads[li].pc,
        ) == lane_site_count(plan, post, g2, 0, loads[li].pc) by {
            assert(lane_site_count(plan, post, g2, lane, loads[li].pc) == lane_site_count(
                plan,
                pre,
                g,
                lane,
                loads[li].pc,
            ));
            assert(lane_site_count(plan, post, g2, 0, loads[li].pc) == lane_site_count(
                plan,
                pre,
                g,
                0,
                loads[li].pc,
            ));
        }
        assert forall|si: int, lane: int|
            0 <= si < steps.len() && 0 <= lane < 32 implies #[trigger] lane_site_count(
            plan,
            post,
            g2,
            lane,
            steps[si].pc,
        ) == lane_site_count(plan, post, g2, 0, steps[si].pc) by {
            assert(lane_site_count(plan, post, g2, lane, steps[si].pc) == lane_site_count(
                plan,
                pre,
                g,
                lane,
                steps[si].pc,
            ));
            assert(lane_site_count(plan, post, g2, 0, steps[si].pc) == lane_site_count(
                plan,
                pre,
                g,
                0,
                steps[si].pc,
            ));
        }
    }
    assert(mma_regs_ok(inp, lines, ctx0, plan, post, g2)) by {
        reveal(mma_regs_ok);
        if g2.phase == 1 && g2.k_col > 0 {
            assert forall|lane: int, li: int, j: int|
                0 <= lane < 32 && 0 <= li < loads.len() && 0 <= j
                    < 4 implies #[trigger] mma_reg_slot_ok(
                inp,
                lines,
                ctx0,
                plan,
                post,
                g2,
                lane,
                li,
                j,
            ) by {
                assert(mma_reg_slot_ok(inp, lines, ctx0, plan, pre, g, lane, li, j));
            }
        }
    }
    assert(mma_acc_steps_ok(plan, post, g2)) by {
        reveal(mma_acc_steps_ok);
        assert forall|lane: int, mp: int, np: int, j: int|
            0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
                < 4 implies #[trigger] mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j) by {
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, mp, np, j));
        }
    }
}

/// Isolated `pipe_ghost_ok` transfer helper for `lemma_mma_keep_acc_ghost`.
proof fn lemma_mma_keep_acc_ghost_ok(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    g_out: PipeGhost,
    changed_t: int,
)
    requires
        ctx.plan.valid(&ctx.vc.s, &ctx.vc.p, &ctx.vc.l, ctx.lines()),
        ctx.plan.kind is MmaSync,
        ctx.members().len() == 32,
        -1 <= changed_t < 32,
        ctx.common_inv(pre, g),
        ctx.common_inv(post, g2),
        g2.phase == g.phase,
        g_out == (PipeGhost {
            acc_words: g.acc_words,
            acc_ideals: g.acc_ideals,
            acc_steps: g.acc_steps,
            ..g2
        }),
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal,
        g_out.k_col == g.k_col && g_out.t_iter.len() == 32 && g.t_iter.len() == 32,
        forall|u: int|
            0 <= u < 32 ==> g_out.t_iter[u] == (if u == changed_t && pre.threads[u].pc
                == ctx.plan.loop_back_pc as nat {
                g.t_iter[u] + 1
            } else {
                g.t_iter[u]
            }),
        forall|u: int| 0 <= u < 32 && u != changed_t ==> post.threads[u] == pre.threads[u],
        changed_t >= 0 ==> {
            let plan = &ctx.plan;
            let pc = pre.threads[changed_t].pc;
            let pc2 = post.threads[changed_t].pc;
            &&& post.threads[changed_t] == spec_with_pc(pre.threads[changed_t], pc2)
            &&& ((pc == plan.loop_back_pc as nat && pc2 == plan.loop_hdr_pc as nat) || (pc
                == plan.loop_br_pc as nat && (pc2 == pc + 1 || pc2 == plan.loop_exit_pc as nat))
                || (pc != plan.loop_back_pc as nat && pc != plan.loop_br_pc as nat && ((pc
                <= plan.wait_full_pc as nat + 1 && pc2 <= plan.wait_full_pc as nat + 2) || (pc
                == plan.loop_exit_pc as nat && pc2 == pc + 1)) && sym_subsumes(
                plan.sym_at@[pc as int],
                plan.sym_at@[pc2 as int],
            )))
        },
    ensures
        pipe_ghost_ok(
            &ctx.vc.s,
            &ctx.vc.l,
            &ctx.vc.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            ctx.vc.mem,
            &ctx.plan,
            ctx.num_iters(),
            post,
            g_out,
        ),
{
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let place = ctx.place();
    let members = ctx.members();
    let mem = ctx.vc.mem;
    let plan = &ctx.plan;
    let num_iters = ctx.num_iters();
    let lines = ctx.lines();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.rl.stages >= 2 && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc
        < plan.loop_br_pc && plan.loop_br_pc < plan.wait_full_pc && plan.compute is Mma
        && plan.compute->Mma_loads@.len() > 0 && plan.compute->Mma_steps@.len() > 0
        && plan.wait_full_pc + 2 <= plan.compute->Mma_loads@[0].pc && plan.compute->Mma_loads@[0].pc
        < plan.compute->Mma_steps@.last().pc && plan.compute->Mma_steps@.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && sym_backedge_compat(
        plan.sym_at@[plan.loop_back_pc as int],
        plan.sym_at@[plan.loop_hdr_pc as int],
    ) && sym_subsumes(
        plan.sym_at@[plan.loop_br_pc as int],
        plan.sym_at@[(plan.loop_br_pc + 1) as int],
    ) && sym_subsumes(plan.sym_at@[plan.loop_br_pc as int], plan.sym_at@[plan.loop_exit_pc as int]))
        by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let loads = plan.compute->Mma_loads@;
        let last_st = plan.compute->Mma_steps@.last();
        if last_st.a_load_idx > 0 {
            assert(loads[0].pc < loads[last_st.a_load_idx as int].pc);
        }
        assert(loads[0].pc <= loads[last_st.a_load_idx as int].pc < last_st.pc);
    }
    reveal(pipe_ghost_ok);
    let num_acc = plan.kind.num_acc();
    let k_steps = plan.kind.k_steps();
    assert forall|u: int| 0 <= u < 32 implies pipe_ghost_thread_ok(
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
        #[trigger] post.threads[u],
        g_out,
        u,
    ) by {
        let _ = pre.threads[u];
        let ec_pre = thread_eval_ctx(l, inp, plan, g, u);
        let ec_out = thread_eval_ctx(l, inp, plan, g_out, u);
        let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
        assert(ec_out.scaled_words =~= ec_pre.scaled_words && ec_out.scaled_ideals
            =~= ec_pre.scaled_ideals && ec_out.acc_has_override =~= ec_pre.acc_has_override);
        assert forall|ai: int| 0 <= ai < num_acc implies #[trigger] acc_elem_ok(
            plan,
            inp,
            members[0],
            g_out,
            u,
            ai,
        ) by {
            assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
        }
        if u != changed_t {
            assert(ec_out == ec_pre);
        } else {
            let pc = pre.threads[u].pc;
            let pc2 = post.threads[u].pc;
            lemma_sym_agrees_with_pc(
                plan.sym_at@[pc as int],
                s,
                l,
                inp,
                place,
                members[u],
                ec_pre,
                pre.threads[u],
                pc2,
                iv,
            );
            if pc == plan.loop_back_pc as nat {
                assert(ec_out == SymEvalCtx { iter: ec_pre.iter + 1, ..ec_pre });
                lemma_sym_backedge_agrees(
                    plan.sym_at@[plan.loop_back_pc as int],
                    plan.sym_at@[plan.loop_hdr_pc as int],
                    s,
                    l,
                    inp,
                    place,
                    members[u],
                    ec_pre,
                    post.threads[u],
                    iv,
                );
            } else {
                assert(ec_out == ec_pre);
                lemma_sym_subsumes_agrees(
                    plan.sym_at@[pc as int],
                    plan.sym_at@[pc2 as int],
                    s,
                    l,
                    inp,
                    place,
                    members[u],
                    ec_pre,
                    post.threads[u],
                    iv,
                );
            }
        }
        assert forall|ai: int| 0 <= ai < num_acc implies {
            let stp = #[trigger] g_out.acc_steps[u][ai];
            if post.threads[u].pc >= plan.loop_exit_pc {
                stp == num_iters * k_steps
            } else if post.threads[u].pc <= plan.wait_full_pc + 1 {
                stp == g_out.t_iter[u] * k_steps
            } else if post.threads[u].pc > compute_last_pc(plan) {
                stp == (g_out.t_iter[u] + 1) * k_steps
            } else {
                g_out.t_iter[u] * k_steps <= stp <= (g_out.t_iter[u] + 1) * k_steps
            }
        } by {
            let _ = g.acc_steps[u][ai];
            let _ = g2.acc_steps[u][ai];
            if u == changed_t && pre.threads[u].pc == plan.loop_back_pc as nat {
                assert(pre.threads[u].pc > compute_last_pc(plan));
            }
            if u == changed_t && pre.threads[u].pc == plan.loop_br_pc as nat && post.threads[u].pc
                == plan.loop_exit_pc as nat {
                assert(g.phase == 1 && g_out.t_iter[u] == num_iters) by {
                    if g.phase == 0 {
                        reveal(pipe_phase0_threads_ok);
                        let _ = pre.threads[u];
                    }
                    reveal(pipe_phase1_ok);
                    let _ = post.threads[u];
                }
            }
        }
    }
}

/// Assemble `ctx.common_inv(post, g_out)` after `lemma_mma_keep_acc_ghost_ok` has established
/// `pipe_ghost_ok` for `g_out` (sharing `acc_*` from `g` and all other fields from `g2`).
proof fn lemma_mma_keep_acc_ghost_post(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    g_out: PipeGhost,
)
    requires
        ctx.plan.rl.num_threads == 32,
        ctx.plan.rl.stages >= 2,
        ctx.members().len() == 32,
        ctx.common_inv(pre, g),
        ctx.common_inv(post, g2),
        g2.phase == g.phase,
        g_out == (PipeGhost {
            acc_words: g.acc_words,
            acc_ideals: g.acc_ideals,
            acc_steps: g.acc_steps,
            ..g2
        }),
        pipe_ghost_ok(
            &ctx.vc.s,
            &ctx.vc.l,
            &ctx.vc.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            ctx.vc.mem,
            &ctx.plan,
            ctx.num_iters(),
            post,
            g_out,
        ),
    ensures
        ctx.common_inv(post, g_out),
{
    hide(pipe_ghost_thread_ok);
    hide(verimath_model::analysis::Cut::point);
    hide(acc_global_pos);
    let s = &ctx.vc.s;
    let l = &ctx.vc.l;
    let inp = &ctx.vc.inp;
    let base = ctx.vc.base;
    let place = ctx.place();
    let members = ctx.members();
    let mem = ctx.vc.mem;
    let plan = &ctx.plan;
    let num_iters = ctx.num_iters();
    let lines = ctx.lines();
    assert(pre.threads.len() == 32 && post.threads.len() == 32 && g.acc_steps.len() == 32
        && g.acc_words.len() == 32 && g.acc_ideals.len() == 32 && g.phase <= 1) by {
        reveal(pipe_ghost_ok);
    }
    if g.phase == 0 {
        assert(pipe_phase0_threads_ok(plan, post, g_out)) by {
            reveal(pipe_phase0_threads_ok);
            assert forall|u: int| 0 <= u < 32 implies pipe_phase0_thread_ok(
                plan,
                post,
                #[trigger] post.threads[u],
                g_out,
                u,
            ) by {
                let _ = pre.threads[u];
                let _ = post.threads[u];
                assert(g_out.acc_steps[u] == g.acc_steps[u] && g_out.acc_words[u] == g.acc_words[u]
                    && g_out.acc_ideals[u] == g.acc_ideals[u]);
                assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies (
                #[trigger] g_out.acc_steps[u][ai]) == 0 && g_out.acc_words[u][ai] == 0
                    && g_out.acc_ideals[u][ai] == verimath_model::analysis::Cut::point(0real) by {
                    let _ = g.acc_steps[u][ai];
                }
            }
            assert forall|si: nat|
                si < plan.rl.stages as nat implies #[trigger] phase0_init_full_ok(
                plan,
                post.threads[0].pc,
                g_out,
                si,
            ) by {
                assert(phase0_init_full_ok(plan, post.threads[0].pc, g2, si));
            }
            assert forall|si: nat|
                si < plan.rl.stages as nat implies #[trigger] phase0_init_empty_ok(
                plan,
                post.threads[0].pc,
                g_out,
                si,
            ) by {
                assert(phase0_init_empty_ok(plan, post.threads[0].pc, g2, si));
            }
        }
        assert(pipe_phase0_bars_ok(l, place, plan, post, g_out)) by {
            reveal(pipe_phase0_bars_ok);
            let stgs = plan.rl.stages as nat;
            assert(g_out.init_full == g2.init_full && g_out.init_empty == g2.init_empty
                && g_out.init_fenced == g2.init_fenced && g_out.k_col == g2.k_col && g_out.ta
                == g2.ta && g_out.rem_arrive == g2.rem_arrive);
            assert forall|addr: int| #[trigger]
                post.barriers.dom().contains(addr) <==> exists|si: nat|
                    si < stgs && ((g_out.init_full.contains(si) && addr == full_bar_addr(
                        l,
                        place,
                        plan.rl,
                        si,
                    )) || (g_out.init_empty.contains(si) && addr == empty_bar_addr(
                        l,
                        place,
                        plan.rl,
                        si,
                    ))) by {
                if post.barriers.dom().contains(addr) {
                    let si = choose|si: nat|
                        si < stgs && ((g2.init_full.contains(si) && addr == full_bar_addr(
                            l,
                            place,
                            plan.rl,
                            si,
                        )) || (g2.init_empty.contains(si) && addr == empty_bar_addr(
                            l,
                            place,
                            plan.rl,
                            si,
                        )));
                    assert(si < stgs && ((g_out.init_full.contains(si) && addr == full_bar_addr(
                        l,
                        place,
                        plan.rl,
                        si,
                    )) || (g_out.init_empty.contains(si) && addr == empty_bar_addr(
                        l,
                        place,
                        plan.rl,
                        si,
                    ))));
                }
            }
        }
        assert(pipe_phase0_ok(l, place, plan, post, g_out));
    } else {
        assert(pipe_phase1_ok(
            s,
            l,
            inp,
            place,
            lines,
            members[0],
            mem,
            plan,
            num_iters,
            post,
            g_out,
        )) by {
            reveal(pipe_phase1_ok);
            assert forall|u: int| 0 <= u < 32 implies pipe_phase1_thread_ok(
                l,
                place,
                lines,
                plan,
                num_iters,
                post,
                #[trigger] post.threads[u],
                g_out,
                u,
            ) by {
                let _ = post.threads[u];
            }
        }
    }
    assert(pipe_events_ok(s, l, inp, base, members[0], plan, post, g_out)) by {
        reveal(pipe_events_list_ok);
        reveal(pipe_stores_ok);
        reveal(pipe_global_ideal_dom_ok);
        reveal(pipe_store_tail_ok);
    }
}

/// Recover exact `k_col`, `t_iter`, and unchanged accumulator ghost fields from `pipe_common_inv`
/// after any register-preserving step (`ctrl`, `prod_site`, `init_bar`, `init_fence`, or `tma_service`).
pub proof fn lemma_mma_keep_acc_ghost(
    ctx: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    changed_t: int,
) -> (g_out: PipeGhost)
    requires
        ctx.plan.valid(&ctx.vc.s, &ctx.vc.p, &ctx.vc.l, ctx.lines()),
        ctx.plan.kind is MmaSync,
        ctx.members().len() == 32,
        -1 <= changed_t < 32,
        ctx.common_inv(pre, g),
        ctx.common_inv(post, g2),
        g2.phase == g.phase,
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal,
        forall|u: int|
            0 <= u < 32 && u != changed_t ==> post.threads[u] == pre.threads[u]
                && post.warp_branch_history[u] == pre.warp_branch_history[u],
        changed_t >= 0 ==> {
            let plan = &ctx.plan;
            let pc = pre.threads[changed_t].pc;
            let pc2 = post.threads[changed_t].pc;
            &&& post.threads[changed_t] == spec_with_pc(pre.threads[changed_t], pc2)
            &&& ((pc == plan.loop_back_pc as nat && pc2 == plan.loop_hdr_pc as nat
                && post.warp_branch_history[changed_t] == pre.warp_branch_history[changed_t]) || (pc
                == plan.loop_br_pc as nat && (pc2 == pc + 1 || pc2 == plan.loop_exit_pc as nat)
                && post.warp_branch_history[changed_t].len()
                == pre.warp_branch_history[changed_t].len() + 1) || (pc != plan.loop_back_pc as nat
                && pc != plan.loop_br_pc as nat && post.warp_branch_history[changed_t]
                == pre.warp_branch_history[changed_t] && ((pc <= plan.wait_full_pc as nat + 1 && pc2
                <= plan.wait_full_pc as nat + 2) || (pc == plan.loop_exit_pc as nat && pc2 == pc
                + 1)) && ((plan.loop_br_pc as nat) < pc <= (plan.loop_back_pc as nat)) == ((
            plan.loop_br_pc as nat) < pc2 <= (plan.loop_back_pc as nat)) && (pc
                >= plan.loop_exit_pc as nat) == (pc2 >= plan.loop_exit_pc as nat) && sym_subsumes(
                plan.sym_at@[pc as int],
                plan.sym_at@[pc2 as int],
            )))
        },
    ensures
        ctx.common_inv(post, g_out),
        g_out.t_iter.len() == 32,
        changed_t == -1 ==> g_out.t_iter == g.t_iter,
        g_out.phase == g.phase && g_out.k_col == g.k_col && g_out.acc_steps == g.acc_steps
            && g_out.acc_words == g.acc_words && g_out.acc_ideals == g.acc_ideals && g_out.ta
            == g2.ta && g_out.rem_arrive == g2.rem_arrive && g_out.col_end_vc == g2.col_end_vc
            && g_out.t_arrived == g2.t_arrived,
        forall|u: int|
            0 <= u < 32 ==> g_out.t_iter[u] == (if u == changed_t && pre.threads[u].pc
                == ctx.plan.loop_back_pc as nat {
                g.t_iter[u] + 1
            } else {
                g.t_iter[u]
            }),
{
    let s = &ctx.vc.s;
    let p = &ctx.vc.p;
    let l = &ctx.vc.l;
    let plan = &ctx.plan;
    let lines = ctx.lines();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.compute is Mma) by {
        reveal(PipelinePlan::compute_valid);
    }
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    assert(plan.rl.stages >= 2 && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc
        < plan.loop_br_pc && plan.loop_br_pc < plan.wait_full_pc && loads.len() > 0 && steps.len()
        > 0 && plan.wait_full_pc + 1 < loads[0].pc && plan.wait_full_pc + 2 <= loads[0].pc
        && col_advance_pc(plan) == loads[0].pc && loads[0].pc < steps.last().pc && steps.last().pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && sym_backedge_compat(
        plan.sym_at@[plan.loop_back_pc as int],
        plan.sym_at@[plan.loop_hdr_pc as int],
    ) && sym_subsumes(
        plan.sym_at@[plan.loop_br_pc as int],
        plan.sym_at@[(plan.loop_br_pc + 1) as int],
    ) && sym_subsumes(plan.sym_at@[plan.loop_br_pc as int], plan.sym_at@[plan.loop_exit_pc as int]))
        by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let last_st = steps.last();
        if last_st.a_load_idx > 0 {
            assert(loads[0].pc < loads[last_st.a_load_idx as int].pc);
        }
        assert(loads[0].pc <= loads[last_st.a_load_idx as int].pc < last_st.pc);
    }
    let g_out = PipeGhost {
        acc_words: g.acc_words,
        acc_ideals: g.acc_ideals,
        acc_steps: g.acc_steps,
        ..g2
    };
    assert(g.phase <= 1 && g_out.t_iter.len() == 32 && g.t_iter.len() == 32) by {
        reveal(pipe_ghost_ok);
    }
    assert(g_out.k_col == g.k_col && forall|u: int|
        0 <= u < 32 ==> g_out.t_iter[u] == (if u == changed_t && pre.threads[u].pc
            == plan.loop_back_pc as nat {
            g.t_iter[u] + 1
        } else {
            g.t_iter[u]
        })) by {
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            reveal(pipe_phase0_bars_ok);
            assert forall|u: int| 0 <= u < 32 implies g_out.t_iter[u] == 0 && g.t_iter[u] == 0
                && pre.threads[u].pc <= plan.barsync_pc as nat by {
                let _ = pre.threads[u];
                let _ = post.threads[u];
            }
        } else {
            reveal(pipe_phase1_ok);
            assert forall|u: int| 0 <= u < 32 implies g_out.t_iter[u] == (if u == changed_t
                && pre.threads[u].pc == plan.loop_back_pc as nat {
                g.t_iter[u] + 1
            } else {
                g.t_iter[u]
            }) by {
                let _ = pre.threads[u];
                let _ = post.threads[u];
                let pc_pre = pre.threads[u].pc;
                let pc_post = post.threads[u].pc;
                let ib_pre = (plan.loop_br_pc as nat) < pc_pre && pc_pre <= (
                plan.loop_back_pc as nat);
                let ex_pre = pc_pre >= (plan.loop_exit_pc as nat);
                let ib_post = (plan.loop_br_pc as nat) < pc_post && pc_post <= (
                plan.loop_back_pc as nat);
                let ex_post = pc_post >= (plan.loop_exit_pc as nat);
                lemma_expected_branch_hist_len(plan.loop_br_pc, g.t_iter[u], ib_pre, ex_pre, true);
                lemma_expected_branch_hist_len(
                    plan.loop_br_pc,
                    g_out.t_iter[u],
                    ib_post,
                    ex_post,
                    true,
                );
                assert(pre.warp_branch_history[u].len() == g.t_iter[u] + (if ib_pre {
                    1nat
                } else {
                    0nat
                }) + (if ex_pre {
                    1nat
                } else {
                    0nat
                }));
                assert(post.warp_branch_history[u].len() == g_out.t_iter[u] + (if ib_post {
                    1nat
                } else {
                    0nat
                }) + (if ex_post {
                    1nat
                } else {
                    0nat
                }));
            }
            let _ = pre.threads[0];
            let _ = post.threads[0];
        }
    }
    if changed_t == -1 {
        assert(g_out.t_iter =~= g.t_iter) by {
            reveal(pipe_ghost_ok);
        }
    }
    lemma_mma_keep_acc_ghost_ok(ctx, pre, post, g, g2, g_out, changed_t);
    lemma_mma_keep_acc_ghost_post(ctx, pre, post, g, g2, g_out);
    g_out
}

} // verus!
