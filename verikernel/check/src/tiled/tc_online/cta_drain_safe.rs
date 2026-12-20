//! Safety at mixed prologue, loop and output program counters.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_drain_prologue::*;
use super::cta_drain_scope::*;
use super::cta_epi::*;
use super::cta_epi_inv::*;
use super::cta_epi_norm::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_safe::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_rows::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_prologue_enabled(ctx: TcCtaCtx, st: CtaState) -> bool {
    forall|t: int|
        0 <= t < ctx.n_threads() && (#[trigger] st.threads[t]).pc < ctx.plan.pcs.loop_hdr_pc
            && st.threads[t].pc != ctx.pm.bar0_pc ==> exists|next: CtaState| #[trigger]
            tc_step_env(ctx).step_single(st, next, t)
}

pub proof fn lemma_mixed_pc(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        !epi_active(ctx, st),
        0 <= t < ctx.n_threads(),
    ensures
        st.threads[t].pc <= ctx.plan.pcs.epi_bar0_pc,
{
    if st.threads[t].pc > ctx.plan.pcs.epi_bar0_pc {
        lemma_epi_layout(ctx);
        reveal(tc_inv_threads);
        reveal(tc_epi_local_inv);
        assert(tc_th_epi_ok(ctx, st, g, t));
        assert(g.q_phase is ReusedForO);
        lemma_tc_epi_active(ctx, st, g);
    }
}

proof fn lemma_scalar_enabled(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        !epi_active(ctx, st),
        tc_prologue_enabled(ctx, st),
        0 <= t < ctx.n_threads(),
        tc_scalar_line(ctx.lines()[st.threads[t].pc as int]),
    ensures
        exists|next: CtaState| #[trigger] tc_step_env(ctx).step_single(st, next, t),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    let pc = st.threads[t].pc;
    let p = ctx.plan.pcs;
    lemma_tc_collective_scope(ctx, pc);
    if pc < p.loop_hdr_pc {
        lemma_tc_prologue_scope(ctx, pc);
    } else if pc >= p.loop_exit_pc {
        lemma_mixed_pc(ctx, st, g, t);
        lemma_epi_live(ctx);
        lemma_epi_line_scope(ctx, pc);
        lemma_tc_idle_group(ctx, st, g, t);
        let (next, _) = lemma_epi_norm_next(ctx, st, g, t);
        assert(tc_step_env(ctx).step_single(st, next, t));
    } else if tc_ring_pc(p, pc) {
        lemma_ring_state_safe(ctx, st, g);
    } else if rescaling_in_range(p, pc) {
        lemma_rescaling_state_safe(ctx, st, g);
    } else if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
        lemma_mma_state_safe(ctx, st, g);
    } else {
        lemma_hopper_state_safe(ctx, st, g);
        let next = choose|next: CtaState| #[trigger] hopper_step_env(ctx).step_single(st, next, t);
        assert(tc_step_env(ctx).step_single(st, next, t));
    }
}

proof fn lemma_warp_enabled(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, w: int, pc: nat)
    requires
        tc_full_cta_inv(ctx, st, g),
        !epi_active(ctx, st),
        0 <= w && 32 * w + 32 <= ctx.n_threads(),
        pc == st.threads[32 * w].pc,
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc,
    ensures
        exists|next: CtaState| #[trigger]
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                st,
                next,
                w,
                pc,
            ),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_mixed_pc(ctx, st, g, 32 * w);
    lemma_tc_collective_scope(ctx, pc);
    if rescaling_in_range(ctx.plan.pcs, pc) {
        lemma_rescaling_state_safe(ctx, st, g);
    } else if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
        lemma_mma_state_safe(ctx, st, g);
    } else {
        lemma_hopper_state_safe(ctx, st, g);
        let next = choose|next: CtaState| #[trigger] hopper_vt_env(ctx).step_warp(st, next, w, pc);
        assert(cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
            next,
            w,
            pc,
        ));
    }
}

proof fn lemma_group_enabled(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, w: int, pc: nat)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= w && 128 * w + 128 <= ctx.n_threads(),
        pc == st.threads[128 * w].pc,
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        forall|l: int| 0 <= l < 128 ==> (#[trigger] st.threads[128 * w + l]).pc == pc,
    ensures
        exists|next: CtaState| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), st, next, w, pc),
{
    reveal(tc_inv_shapes);
    lemma_tc_collective_scope(ctx, pc);
    lemma_hopper_state_safe(ctx, st, g);
    let next = choose|next: CtaState| #[trigger] hopper_wg_env(ctx).step_wg(st, next, w, pc);
    assert(cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), st, next, w, pc));
}

pub proof fn lemma_tc_bar_agree(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, pc: nat)
    requires
        tc_full_cta_inv(ctx, st, g),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc == pc,
    ensures
        forall|t: int|
            #![trigger st.bar_epoch[t]]
            #![trigger st.block_branch_history[t]]
            0 <= t < ctx.n_threads() ==> st.bar_epoch[t] == st.bar_epoch[0]
                && st.block_branch_history[t] == st.block_branch_history[0],
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_classify_barsync_pc(ctx, pc);
    reveal(tc_inv_shapes);
    assert(st.threads[0].pc == pc);
    reveal(tc_inv_threads);
    assert forall|t: int|
        #![trigger st.bar_epoch[t]]
        #![trigger st.block_branch_history[t]]
        0 <= t < ctx.n_threads() implies st.bar_epoch[t] == st.bar_epoch[0]
        && st.block_branch_history[t] == st.block_branch_history[0] by {
        assert(st.threads[t].pc == pc);
        assert(st.bar_epoch[t] == st.bar_epoch[0]);
        if pc != ctx.pm.bar0_pc && pc < ctx.plan.pcs.loop_exit_pc {
            lemma_hopper_pcs_order(ctx);
            let b = tc_loop_bars_per_iter(ctx.geo());
            assert(ctx.pm.bar0_pc < pc);
            assert(tc_bar_epoch_of(ctx, g.th[t].iter, pc) == tc_bar_epoch_of(
                ctx,
                g.th[0].iter,
                pc,
            ));
            assert(g.th[t].iter * b == g.th[0].iter * b);
            assert(g.th[t].iter == g.th[0].iter) by (nonlinear_arith)
                requires
                    g.th[t].iter * b == g.th[0].iter * b,
                    b > 0,
            ;
        }
        assert(g.th[t].iter == g.th[0].iter);
    }
}

pub open spec fn tc_safe(ctx: TcCtaCtx, st: CtaState) -> bool {
    cta_state_safe(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members(),
        st,
    )
}

pub proof fn lemma_tc_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
    ensures
        tc_safe(ctx, st),
{
    lemma_tc_prologue_enabled(ctx, st, g);
    lemma_epi_live(ctx);
    if epi_active(ctx, st) {
        lemma_epi_state_safe(ctx, st, g);
        return;
    }
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let lines = ctx.lines();
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] st.threads[t];
        &&& th.pc < lines.len()
        &&& spec_state_well_formed(th)
        &&& match lines[th.pc as int] {
            FlatPtxLine::Ret => true,
            line if line_in_scope(line, CollectiveScope::Block) || line_in_scope(
                line,
                CollectiveScope::Warp,
            ) || line_in_scope(line, CollectiveScope::Warpgroup) => true,
            FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => max_pending
                <= 7,
            _ => exists|next: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    lines,
                    ctx.members(),
                    st,
                    next,
                    t,
                ),
        }
    } by {
        let line = lines[st.threads[t].pc as int];
        if tc_scalar_line(line) {
            lemma_scalar_enabled(ctx, st, g, t);
            let next = choose|next: CtaState| #[trigger] tc_step_env(ctx).step_single(st, next, t);
            assert(cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                lines,
                ctx.members(),
                st,
                next,
                t,
            ));
            if let FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } =
                line {
                reveal(cta_step_single_thread);
                assert(max_pending <= 7);
            }
        }
    }
    assert forall|w: int| 0 <= w && 32 * w + 32 <= n implies {
        let pc = (#[trigger] st.threads[32 * w]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|
            l: int,
        |
            0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                lines,
                ctx.members(),
                st,
                next,
                w,
                pc,
            )
    } by {
        let pc = st.threads[32 * w].pc;
        if line_in_scope(lines[pc as int], CollectiveScope::Warp) && (forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc) {
            lemma_warp_enabled(ctx, st, g, w, pc);
        }
    }
    assert forall|w: int| 0 <= w && 128 * w + 128 <= n implies {
        let pc = (#[trigger] st.threads[128 * w]).pc;
        (pc < lines.len() && line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (forall|
            l: int,
        |
            0 <= l < 128 ==> (#[trigger] st.threads[128 * w + l]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), lines, st, next, w, pc)
    } by {
        let pc = st.threads[128 * w].pc;
        if line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) && (forall|l: int|
            0 <= l < 128 ==> (#[trigger] st.threads[128 * w + l]).pc == pc) {
            lemma_group_enabled(ctx, st, g, w, pc);
        }
    }
    let pc = st.threads[0].pc;
    if lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) && (forall|t: int|
        0 <= t < n ==> (#[trigger] st.threads[t]).pc == pc) {
        lemma_tc_bar_agree(ctx, st, g, pc);
    }
    reveal(cta_state_safe);
}

} // verus!
