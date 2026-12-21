//! Symbolic execution, control flow and single-thread frames for prologue steps.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
pub use super::cta_prologue_layout::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use crate::model_proofs::counted_loop::core::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::guards;
use verikernel_model::*;
use vstd::prelude::*;

verus! {

/// Extract one step `pc -> pc + 1` inside a valid `tc_sym_run_spec(start..end)` segment.
pub proof fn lemma_tc_sym_run_step(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    start: int,
    pc: int,
    end: int,
    sf0: TcSymView,
) -> (out: (TcSymView, TcSymView))
    requires
        0 <= start <= pc < end <= lines.len(),
        tc_sym_run_spec(geo, lines, start, end, sf0) is Some,
    ensures
        tc_sym_run_spec(geo, lines, start, pc, sf0) == Some(out.0),
        tc_sym_run_spec(geo, lines, start, pc + 1, sf0) == Some(out.1),
        lines[pc] is Inst && tc_sym_step_spec(geo, out.0, lines[pc]->Inst_inst) == Some(out.1),
    decreases pc - start,
{
    let inst = lines[start]->Inst_inst;
    let sf1 = tc_sym_step_spec(geo, sf0, inst)->Some_0;
    if pc == start {
        (sf0, sf1)
    } else {
        lemma_tc_sym_run_step(geo, lines, start + 1, pc, end, sf1)
    }
}

/// Any backward or collective-free forward `BranchIf` has `!branch_controls_scope`.
pub proof fn lemma_branch_non_controlling(
    ctx: TcCtaCtx,
    bpc: int,
    target_pc: int,
    scope: CollectiveScope,
)
    requires
        ctx.wf(),
        0 <= bpc < ctx.lines().len() && 0 <= target_pc < ctx.lines().len(),
        ctx.lines()[bpc] is BranchIf,
        ctx.lines()[target_pc] == (FlatPtxLine::Label {
            id: ctx.lines()[bpc]->BranchIf_target_label,
        }),
        target_pc <= bpc || (!(ctx.lines()[target_pc - 1] is Branch) && forall|i: int|
            bpc < i < target_pc ==> !line_in_scope(#[trigger] ctx.lines()[i], scope)),
    ensures
        !branch_controls_scope(ctx.lines(), bpc, scope),
{
    reveal(TcCtaCtx::wf);
    let lbl = ctx.lines()[bpc]->BranchIf_target_label;
    lemma_label_pc(ctx.lines(), lbl, target_pc as nat);
    assert(spec_find_label(ctx.lines(), lbl) == Some(target_pc as nat));
    if target_pc <= bpc {
        assert(guards::join(ctx.lines(), bpc) == bpc);
    } else {
        assert(guards::join(ctx.lines(), bpc) == target_pc);
    }
}

/// `vclock_join_range` dominates every participant `k in lo..hi`.
pub proof fn lemma_vclock_join_ge(vc: Seq<Seq<nat>>, lo: int, hi: int, n: nat, k: int)
    requires
        0 <= lo <= k < hi <= vc.len(),
        forall|i: int| lo <= i < hi ==> (#[trigger] vc[i]).len() == n,
    ensures
        vclock_join_range(vc, lo, hi, n).len() == n,
        forall|u: int| 0 <= u < n ==> (#[trigger] vclock_join_range(vc, lo, hi, n)[u]) >= vc[k][u],
    decreases hi - lo,
{
    if lo + 1 < hi {
        if k < hi - 1 {
            lemma_vclock_join_ge(vc, lo, hi - 1, n, k);
        } else {
            lemma_vclock_join_ge(vc, lo, hi - 1, n, lo);
        }
    }
}

/// Common hypothesis for a pure single-thread prologue register/pc update on thread `t`.
pub open spec fn tc_prologue_single_delta(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    &&& 0 <= t < ctx.n_threads()
    &&& pre.threads.len() == ctx.n_threads() && cta_nonbranch_frame(pre, post, t)
    &&& spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(
        post.threads[t],
        &ctx.p,
    )
    &&& post.threads[t].mem == pre.threads[t].mem
    &&& pre.threads[t].pc < ctx.pm.loop_hdr_pc as nat && post.threads[t].pc
        <= ctx.pm.loop_hdr_pc as nat
    &&& (pre.threads[t].pc <= ctx.pm.bar0_pc as nat) == (post.threads[t].pc
        <= ctx.pm.bar0_pc as nat)
    &&& (t == 0 ==> (pre.threads[0].pc > (ctx.pm.bar0_pc - 2) as nat) == (post.threads[0].pc > (
    ctx.pm.bar0_pc - 2) as nat))
    &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi
        && g2.row_scores == g.row_scores
    &&& g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads()
    &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u])
    &&& g2.th[t].iter == 0 && g2.th[t].q_waited == g.th[t].q_waited
    &&& g2.th[t].slot_laps == g.th[t].slot_laps && g2.th[t].empty_laps == g.th[t].empty_laps
    &&& g2.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g2.th[t].s_scaled.len()
        == ctx.geo().s_reg_count()
    &&& g2.th[t].p_f32.len() == ctx.geo().s_reg_count() && g2.th[t].p_bf16.len()
        == ctx.geo().s_reg_count()
    &&& g2.th[t].o_acc.len() == ctx.geo().o_reg_count() && g2.th[t].o_tile.len()
        == ctx.geo().o_reg_count()
    &&& g2.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g2.th[t].o_out_bf16.len()
        == ctx.geo().o_reg_count()
}

proof fn lemma_frame_shapes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_prologue_single_delta(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_shapes(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    assert(g.th[t].iter == 0) by {
        reveal(tc_inv_threads);
        let _ = pre.threads[t];
    }
    reveal(tc_inv_shapes);
}

/// Combined single-thread prologue frame for clauses 1..5 via `cta_inv_frame`.
pub proof fn lemma_prologue_single_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_prologue_single_delta(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_frame_shapes(ctx, pre, post, g, g2, t);
    lemma_tc_barriers_cong(ctx, pre, post, g, g2);
    lemma_tc_smem_cong(ctx, pre, post, g, g2);
    lemma_tc_pending_cong(ctx, pre, post, g, g2);
    lemma_tc_events_cong(ctx, pre, post, g, g2);
}

/// Raw-step extractor for `KernelInst::MbarrierInit`.
pub proof fn lemma_exec_mbar_init(
    env: CtaStepEnv,
    pre: CtaState,
    post: CtaState,
    t: int,
    addr: int,
    expected: u32,
)
    requires
        0 <= t < env.contexts.len() && cta_state_shapes(pre, env.contexts.len()),
        (pre.threads[t].pc as int) < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Inst
            && env.lines[pre.threads[t].pc as int]->Inst_inst is MbarrierInit,
        env.lines[pre.threads[t].pc as int]->Inst_inst->MbarrierInit_expected_arrivals == expected,
        match env.lines[pre.threads[t].pc as int]->Inst_inst->MbarrierInit_target {
            MbarTarget::StaticRegion { region_id } => placement::general_binding(
                &env.l,
                env.place,
                region_id,
            ) is Some && placement::general_binding(
                &env.l,
                env.place,
                region_id,
            )->Some_0.base as int == addr,
            MbarTarget::AddrReg { addr: r } => spec_current_r(pre.threads[t], r) == Ok(addr),
        },
        env.step_single(pre, post, t),
    ensures
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
            barriers: pre.barriers.insert(addr, phase::start(addr, expected as nat)),
            barrier_init_owner: pre.barrier_init_owner.insert(addr, t as nat),
            barrier_released: pre.barrier_released.insert(addr, false),
            wgmma_unfenced_r: mark_unfenced_r(
                pre.wgmma_unfenced_r,
                t,
                env.lines[pre.threads[t].pc as int]->Inst_inst,
            ),
            ..pre
        }),
{
    reveal(cta_step_single_thread);
}

/// Raw-step extractor for `KernelInst::FenceMbarrierInitReleaseCluster`.
pub proof fn lemma_exec_fence_mbar_init(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < env.contexts.len() && cta_state_shapes(pre, env.contexts.len()),
        (pre.threads[t].pc as int) < env.lines.len(),
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        }),
        env.step_single(pre, post, t),
    ensures
        ({
            let clk = pre.vclock[t][t] + 1;
            post == (CtaState {
                threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
                barrier_released: next_barrier_released(pre, t),
                barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                ..pre
            })
        }),
{
    reveal(cta_step_single_thread);
}

/// Tiny projection: static binding of `q_bar_region` without dragging full region layout.
pub proof fn lemma_qbar_binding(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region)->Some_0.base as int
            == ctx.q_bar_addr(),
{
    lemma_cta_regions_valid(ctx);
}

/// Extract init-block plan facts from `tc_prologue_valid` (single reveal).
pub proof fn lemma_init_block_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        if_block_bounds(
            ctx.lines(),
            ctx.pm.init_if_pc as int,
            ctx.pm.bar0_pc as int - 1,
            ctx.plan.regs.is_leader,
        ),
        ctx.lines()[ctx.pm.init_if_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::StaticRegion { region_id: ctx.geo().q_bar_region },
                expected_arrivals: 1,
            },
        }),
        init_ring_bars_at(
            ctx.lines(),
            ctx.pm.init_if_pc as int + 2,
            ctx.geo().stages,
            ctx.pm.init_addr_r,
            ctx.plan.regs.full_base,
            ctx.plan.regs.empty_base,
            1,
            ctx.geo().num_threads,
        ),
        ctx.pm.init_if_pc as int + 2 + init_ring_bars_len(ctx.geo().stages) == ctx.pm.bar0_pc as int
            - 1,
        !persist_r_ids(&ctx.plan.regs).contains(ctx.pm.init_addr_r.id),
        (ctx.pm.init_addr_r.id as int) < ctx.p.reg_r_count as int,
        ({
            let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
            &&& tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some
            &&& sym_p_eq(sf1, ctx.plan.regs.is_leader, TcSymPred::IsLeader)
            &&& sym_r_eq(
                sf1,
                ctx.plan.regs.full_base,
                TcSymU32::SmemOff { region: ctx.geo().full_region, off: 0 },
            )
            &&& sym_r_eq(
                sf1,
                ctx.plan.regs.empty_base,
                TcSymU32::SmemOff { region: ctx.geo().empty_region, off: 0 },
            )
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    reveal(tc_prologue_valid);
    reveal(tc_prologue_sf_at);
}

/// Init block body `init_if_pc + 1 .. bar0_pc - 1` has no collective ops or `Branch`.
pub proof fn lemma_init_block_non_collective(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        init_ring_bars_at(
            ctx.lines(),
            ctx.pm.init_if_pc as int + 2,
            ctx.geo().stages,
            ctx.pm.init_addr_r,
            ctx.plan.regs.full_base,
            ctx.plan.regs.empty_base,
            1,
            ctx.geo().num_threads,
        ),
        ctx.pm.init_if_pc as int + 2 + init_ring_bars_len(ctx.geo().stages) == ctx.pm.bar0_pc as int
            - 1,
        ctx.lines()[ctx.pm.init_if_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::StaticRegion { region_id: ctx.geo().q_bar_region },
                expected_arrivals: 1,
            },
        }),
    ensures
        !(ctx.lines()[ctx.pm.bar0_pc as int - 2] is Branch),
        forall|i: int|
            (ctx.pm.init_if_pc as int) < i && i < (ctx.pm.bar0_pc as int - 1) ==> !line_in_scope(
                #[trigger] ctx.lines()[i],
                CollectiveScope::Block,
            ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
                ctx.lines()[i],
                CollectiveScope::Warpgroup,
            ),
{
    lemma_prologue_pc_order(ctx);
    let p_ring = ctx.pm.init_if_pc as int + 2;
    let b_pc = ctx.pm.bar0_pc as int;
    reveal(init_ring_bars_at);
    assert forall|i: int| (ctx.pm.init_if_pc as int) < i && i < (b_pc - 1) implies !line_in_scope(
        #[trigger] ctx.lines()[i],
        CollectiveScope::Block,
    ) && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp) && !line_in_scope(
        ctx.lines()[i],
        CollectiveScope::Warpgroup,
    ) by {
        if i >= p_ring + 2 && i < b_pc - 2 {
            let s = 1 + (i - (p_ring + 2)) / 4;
            let _ = ctx.lines()[p_ring + 2 + 4 * (s - 1)];
        }
    }
}

} // verus!
