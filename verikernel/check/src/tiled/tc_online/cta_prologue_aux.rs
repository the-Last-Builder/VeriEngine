//! Small single-reveal prologue geometry/PC facts, branch-control helper,
//! `vclock_join_range` monotonicity, raw barrier-init extractors, and
//! single-thread prologue frame dispatcher.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::plan_disjoint::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::plan_wgmma::*;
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

/// Register-count bounds from `tc_regs_disjoint` (single reveal).
proof fn lemma_plan_regs_in_bounds(p: &KernelProgram, geo: TcGeo, regs: &TcRegs, lp: &TcLoopPlan, epi: &TcEpiPlan)
    requires
        tc_regs_disjoint(p, &geo, regs, lp, epi),
        geo.feat_dim == 64 || geo.feat_dim == 128,
    ensures
        regs.o_regs@.len() == geo.o_reg_count(),
        forall|oi: int| 0 <= oi < regs.o_regs@.len() ==> (#[trigger] regs.o_regs@[oi]).id < p.reg_f_count,
{
    reveal(tc_regs_disjoint);
}

/// Geometry, coordinate, register-count, and label-uniqueness facts (single reveal).
pub proof fn lemma_prologue_geo_facts(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.n_threads() >= 128,
        ctx.n_threads() == 128 * (ctx.geo().n_wgs as nat),
        ctx.members().len() == ctx.n_threads(),
        spec_labels_unique(ctx.lines()),
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
        ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2,
        ctx.geo().br == 64 * ctx.geo().n_wgs && (ctx.geo().bc == 32 || ctx.geo().bc == 64),
        ctx.geo().n_q_tiles() as int == ctx.q_blocks(),
        ctx.geo().feat_dim == 64 * ctx.geo().d_halves,
        ctx.geo().o_reg_count() == (ctx.geo().feat_dim / 2) as nat,
        ctx.plan.regs.o_regs@.len() == ctx.geo().o_reg_count(),
        tc_regs_disjoint(&ctx.p, &ctx.plan.geo, &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi),
        program_valid(&ctx.p, &ctx.l),
        forall|oi: int| 0 <= oi < ctx.plan.regs.o_regs@.len() ==>
            (#[trigger] ctx.plan.regs.o_regs@[oi]).id < ctx.p.reg_f_count,
        2 <= ctx.geo().stages <= 8,
        ctx.full_bar_addr(0) + (ctx.geo().stages as int) * 8 <= 4294967296,
        ctx.empty_bar_addr(0) + (ctx.geo().stages as int) * 8 <= 4294967296,
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    assert(tc_regs_disjoint(&ctx.p, &ctx.plan.geo, &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi)
        && ctx.geo().feat_dim == 64 * ctx.geo().d_halves
        && (ctx.geo().bc == 32 || ctx.geo().bc == 64)
        && (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2)
        && 2 <= ctx.geo().stages <= 8
        && spec_labels_unique(ctx.lines())
        && program_valid(&ctx.p, &ctx.l)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    lemma_plan_regs_in_bounds(&ctx.p, ctx.geo(), &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi);
    let _ = ctx.full_bar_addr((ctx.geo().stages - 1) as nat);
    let _ = ctx.empty_bar_addr((ctx.geo().stages - 1) as nat);
    assert(ctx.full_bar_addr((ctx.geo().stages - 1) as nat) + 8 <= 4294967296
        && ctx.empty_bar_addr((ctx.geo().stages - 1) as nat) + 8 <= 4294967296) by {
        reveal(TcCtaCtx::wf);
        reveal(placement::general_shared);
        reveal(async_service_configured);
    }
}

/// Pure helper: `q_tma_loads_valid` implies `start_pc < end_pc`.
proof fn lemma_qload_span_pos(lines: Seq<FlatPtxLine>, geo: TcGeo, regs: &TcRegs, pm: &TcPrologueMeta, start_pc: int, end_pc: int)
    requires q_tma_loads_valid(lines, geo, regs, pm, start_pc, end_pc),
    ensures start_pc < end_pc,
{ reveal(q_tma_loads_valid); }

/// Pure helper: one `kv_pref_slot_valid` implies `pc < end_pc`.
proof fn lemma_kvpref_one_pos(lines: Seq<FlatPtxLine>, geo: TcGeo, regs: &TcRegs, pm: &TcPrologueMeta, s: u32, pc: int, end_pc: int)
    requires kv_pref_slot_valid(lines, geo, regs, pm, s, pc, end_pc),
    ensures pc < end_pc,
{ reveal(kv_pref_slot_valid); }

/// Pure arithmetic chain: strictly increasing adjacent `[pcs[s], ends[s]]` intervals.
proof fn lemma_chain_inc(pcs: Seq<usize>, ends: Seq<usize>, start: int, k: int)
    requires
        1 <= k <= pcs.len() && pcs.len() == ends.len(),
        pcs[0] as int == start + 1,
        forall|s: int| 0 <= s < k ==> (#[trigger] pcs[s] as int) < (ends[s] as int)
            && (s + 1 < k ==> (pcs[s + 1] as int) == (ends[s] as int) + 1),
    ensures
        start < (ends[k - 1] as int),
    decreases k,
{
    if k > 1 {
        let prev = k - 2;
        assert((pcs[prev] as int) < (ends[prev] as int) && (pcs[k - 1] as int) == (ends[prev] as int) + 1);
        lemma_chain_inc(pcs, ends, start, k - 1);
    }
    assert((pcs[k - 1] as int) < (ends[k - 1] as int));
}

/// Extract `tc_prologue_valid` from `TcCtaCtx::wf` without revealing `tc_prologue_valid`.
pub proof fn lemma_plan_extract_prologue(ctx: TcCtaCtx)
    requires ctx.wf(),
    ensures
        tc_prologue_valid(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm),
        ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc,
        ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc,
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
}

/// Prologue PC ordering facts (reveals `tc_prologue_valid` only, zero `tc_plan_valid`).
pub proof fn lemma_prologue_pc_order(ctx: TcCtaCtx)
    requires ctx.wf(),
    ensures
        0 < ctx.pm.init_if_pc && ctx.pm.init_if_pc + 9 <= ctx.pm.bar0_pc,
        ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.load_if_pc < ctx.pm.q_load_end_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
        ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc,
        ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc,
{
    lemma_prologue_geo_facts(ctx);
    lemma_plan_extract_prologue(ctx);
    let pref = (ctx.geo().stages as int) - 1;
    assert(0 < ctx.pm.init_if_pc && ctx.pm.init_if_pc + 2 + init_ring_bars_len(ctx.geo().stages) == ctx.pm.bar0_pc as int - 1
        && ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc
        && ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len()
        && q_tma_loads_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm, ctx.pm.load_if_pc as int + 1, ctx.pm.q_load_end_pc as int)
        && ctx.pm.kv_pref_pcs@.len() == pref as nat
        && ctx.pm.kv_pref_ends@.len() == pref as nat
        && ctx.pm.kv_pref_pcs@[0] as int == ctx.pm.q_load_end_pc as int + 1
        && ctx.pm.kv_pref_ends@[pref - 1] as int + 1 == ctx.pm.q_wait_pc as int - 1
        && (forall|s: int| 0 <= s < pref ==>
            kv_pref_slot_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm, s as u32,
                (#[trigger] ctx.pm.kv_pref_pcs@[s]) as int, ctx.pm.kv_pref_ends@[s] as int)
            && (s + 1 < pref ==> ctx.pm.kv_pref_pcs@[s + 1] as int == ctx.pm.kv_pref_ends@[s] as int + 1))) by {
        reveal(tc_prologue_valid);
    }
    lemma_qload_span_pos(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm, ctx.pm.load_if_pc as int + 1, ctx.pm.q_load_end_pc as int);
    assert forall|s: int| 0 <= s < pref implies (#[trigger] ctx.pm.kv_pref_pcs@[s] as int) < (ctx.pm.kv_pref_ends@[s] as int) by {
        lemma_kvpref_one_pos(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm, s as u32,
            ctx.pm.kv_pref_pcs@[s] as int, ctx.pm.kv_pref_ends@[s] as int);
    }
    lemma_chain_inc(ctx.pm.kv_pref_pcs@, ctx.pm.kv_pref_ends@, ctx.pm.q_load_end_pc as int, pref);
}

/// Pure Hopper loop PC ordering from `tc_wgmma_loop_valid` (zero `TcCtaCtx`).
proof fn lemma_wgmma_loop_pcs_raw(lines: Seq<FlatPtxLine>, geo: TcGeo, regs: &TcRegs, pcs: &TcPcs, lp: &TcLoopPlan)
    requires
        tc_wgmma_loop_valid(lines, geo, regs, pcs, lp),
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        pcs.loop_hdr_pc < pcs.loop_body_pc < pcs.wait_full_pc < pcs.stage1_pc,
        pcs.stage1_pc < pcs.after_s1_pc <= lp.vt_start_pc < lp.vt_bar_post_pc < pcs.arrive_ce_pc < pcs.scale_pc,
        pcs.scale_pc < pcs.max_shfl0_pc < pcs.stage2_pc < pcs.advance_pc < pcs.loop_latch_pc < pcs.loop_exit_pc,
        geo.n_wgs == 2 ==> lp.vt_bar_pre_pc is Some && pcs.after_s1_pc <= lp.vt_bar_pre_pc->Some_0,
{
    reveal(tc_wgmma_loop_valid);
    reveal(tc_loop_bounds_valid);
    reveal(tc_loop_prefetch_valid);
    reveal(wgmma_vt_block_valid);
    reveal(tc_loop_advance_valid);
}

/// Pure Blackwell loop PC ordering from `tc_mma_loop_valid` (zero `TcCtaCtx`).
proof fn lemma_mma_loop_pcs_raw(lines: Seq<FlatPtxLine>, geo: TcGeo, regs: &TcRegs, pcs: &TcPcs, lp: &TcLoopPlan)
    requires
        tc_mma_loop_valid(lines, geo, regs, pcs, lp),
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        pcs.loop_hdr_pc < pcs.loop_body_pc < pcs.wait_full_pc < pcs.stage1_pc,
        pcs.stage1_pc < pcs.scale_pc < pcs.max_shfl0_pc < pcs.stage2_pc < pcs.arrive_ce_pc < pcs.advance_pc,
        pcs.advance_pc < pcs.loop_latch_pc < pcs.loop_exit_pc,
{
    reveal(tc_mma_loop_valid);
    reveal(tc_loop_bounds_valid);
    reveal(tc_loop_prefetch_valid);
    reveal(tc_loop_advance_valid);
}

/// Loop PC ordering facts relative to `loop_hdr_pc` (zero multi-reveal).
pub proof fn lemma_prologue_loop_pcs(ctx: TcCtaCtx)
    requires ctx.wf(),
    ensures
        ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.loop_body_pc < ctx.plan.pcs.wait_full_pc < ctx.plan.pcs.stage1_pc,
        ctx.plan.pcs.stage1_pc < ctx.plan.pcs.scale_pc < ctx.plan.pcs.max_shfl0_pc < ctx.plan.pcs.stage2_pc,
        ctx.plan.pcs.stage2_pc < ctx.plan.pcs.advance_pc < ctx.plan.pcs.loop_latch_pc < ctx.plan.pcs.loop_exit_pc,
        ctx.geo().backend == TcBackend::Wgmma ==> {
            &&& ctx.plan.pcs.loop_hdr_pc < ctx.plan.lp.vt_start_pc < ctx.plan.lp.vt_bar_post_pc
            &&& ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.arrive_ce_pc < ctx.plan.pcs.scale_pc
            &&& (ctx.geo().n_wgs == 2 ==> ctx.plan.lp.vt_bar_pre_pc is Some
                && ctx.plan.pcs.loop_hdr_pc < ctx.plan.lp.vt_bar_pre_pc->Some_0)
        },
        ctx.geo().backend == TcBackend::MmaSync ==> ctx.plan.pcs.stage2_pc < ctx.plan.pcs.arrive_ce_pc < ctx.plan.pcs.advance_pc,
{
    lemma_prologue_geo_facts(ctx);
    assert(match ctx.geo().backend {
        TcBackend::Wgmma => tc_wgmma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp),
        TcBackend::MmaSync => tc_mma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp),
    }) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
    }
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_wgmma_loop_pcs_raw(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp);
    } else {
        lemma_mma_loop_pcs_raw(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp);
    }
}

/// Extract one step `pc -> pc + 1` inside a valid `tc_sym_run_spec(start..end)` segment.
pub proof fn lemma_tc_sym_run_step(geo: TcGeo, lines: Seq<FlatPtxLine>, start: int, pc: int, end: int, sf0: TcSymView) -> (out: (TcSymView, TcSymView))
    requires 0 <= start <= pc < end <= lines.len(), tc_sym_run_spec(geo, lines, start, end, sf0) is Some,
    ensures
        tc_sym_run_spec(geo, lines, start, pc, sf0) == Some(out.0),
        tc_sym_run_spec(geo, lines, start, pc + 1, sf0) == Some(out.1),
        lines[pc] is Inst && tc_sym_step_spec(geo, out.0, lines[pc]->Inst_inst) == Some(out.1),
    decreases pc - start,
{
    let inst = lines[start]->Inst_inst;
    let sf1 = tc_sym_step_spec(geo, sf0, inst)->Some_0;
    if pc == start { (sf0, sf1) } else { lemma_tc_sym_run_step(geo, lines, start + 1, pc, end, sf1) }
}

/// Any backward or collective-free forward `BranchIf` has `!branch_controls_scope`.
pub proof fn lemma_branch_non_controlling(ctx: TcCtaCtx, bpc: int, target_pc: int, scope: CollectiveScope)
    requires
        ctx.wf(),
        0 <= bpc < ctx.lines().len() && 0 <= target_pc < ctx.lines().len(),
        ctx.lines()[bpc] is BranchIf,
        ctx.lines()[target_pc] == (FlatPtxLine::Label { id: ctx.lines()[bpc]->BranchIf_target_label }),
        target_pc <= bpc || (!(ctx.lines()[target_pc - 1] is Branch)
            && forall|i: int| bpc < i < target_pc ==> !line_in_scope(#[trigger] ctx.lines()[i], scope)),
    ensures !branch_controls_scope(ctx.lines(), bpc, scope),
{
    reveal(TcCtaCtx::wf);
    let lbl = ctx.lines()[bpc]->BranchIf_target_label;
    lemma_label_pc(ctx.lines(), lbl, target_pc as nat);
    assert(spec_find_label(ctx.lines(), lbl) == Some(target_pc as nat));
    if target_pc <= bpc { assert(guards::join(ctx.lines(), bpc) == bpc); }
    else { assert(guards::join(ctx.lines(), bpc) == target_pc); }
}

/// `vclock_join_range` dominates every participant `k in lo..hi`.
pub proof fn lemma_vclock_join_ge(vc: Seq<Seq<nat>>, lo: int, hi: int, n: nat, k: int)
    requires 0 <= lo <= k < hi <= vc.len(), forall|i: int| lo <= i < hi ==> (#[trigger] vc[i]).len() == n,
    ensures
        vclock_join_range(vc, lo, hi, n).len() == n,
        forall|u: int| 0 <= u < n ==> (#[trigger] vclock_join_range(vc, lo, hi, n)[u]) >= vc[k][u],
    decreases hi - lo,
{
    if lo + 1 < hi {
        if k < hi - 1 { lemma_vclock_join_ge(vc, lo, hi - 1, n, k); }
        else { lemma_vclock_join_ge(vc, lo, hi - 1, n, lo); }
    }
}

/// Common hypothesis for a pure single-thread prologue register/pc update on thread `t`.
pub open spec fn tc_prologue_single_delta(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int,
) -> bool {
    &&& 0 <= t < ctx.n_threads()
    &&& pre.threads.len() == ctx.n_threads() && cta_nonbranch_frame(pre, post, t)
    &&& spec_state_well_formed(post.threads[t]) && spec_state_reg_counts_match(post.threads[t], &ctx.p)
    &&& post.threads[t].mem == pre.threads[t].mem
    &&& pre.threads[t].pc < ctx.pm.loop_hdr_pc as nat && post.threads[t].pc <= ctx.pm.loop_hdr_pc as nat
    &&& (pre.threads[t].pc <= ctx.pm.bar0_pc as nat) == (post.threads[t].pc <= ctx.pm.bar0_pc as nat)
    &&& (t == 0 ==> (pre.threads[0].pc > (ctx.pm.bar0_pc - 2) as nat) == (post.threads[0].pc > (ctx.pm.bar0_pc - 2) as nat))
    &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi && g2.row_scores == g.row_scores
    &&& g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads()
    &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> g2.th[u] == g.th[u])
    &&& g2.th[t].iter == 0 && g2.th[t].q_waited == g.th[t].q_waited
    &&& g2.th[t].slot_laps == g.th[t].slot_laps && g2.th[t].empty_laps == g.th[t].empty_laps
    &&& g2.th[t].s1_dots.len() == ctx.geo().s_reg_count() && g2.th[t].s_scaled.len() == ctx.geo().s_reg_count()
    &&& g2.th[t].p_f32.len() == ctx.geo().s_reg_count() && g2.th[t].p_bf16.len() == ctx.geo().s_reg_count()
    &&& g2.th[t].o_acc.len() == ctx.geo().o_reg_count() && g2.th[t].o_tile.len() == ctx.geo().o_reg_count()
    &&& g2.th[t].o_norm_f32.len() == ctx.geo().o_reg_count() && g2.th[t].o_out_bf16.len() == ctx.geo().o_reg_count()
}

proof fn lemma_frame_shapes(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires ctx.wf(), tc_inv_shapes(ctx, pre, g), tc_inv_threads(ctx, pre, g), tc_prologue_single_delta(ctx, pre, post, g, g2, t),
    ensures tc_inv_shapes(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    assert(g.th[t].iter == 0) by { reveal(tc_inv_threads); let _ = pre.threads[t]; }
    reveal(tc_inv_shapes);
}

/// Combined single-thread prologue frame for clauses 1..5 via `cta_inv_frame`.
pub proof fn lemma_prologue_single_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires ctx.wf(), tc_cta_inv(ctx, pre, g), tc_prologue_single_delta(ctx, pre, post, g, g2, t),
    ensures
        tc_inv_shapes(ctx, post, g2), tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2), tc_inv_pending(ctx, post, g2), tc_inv_events(ctx, post, g2),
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
pub proof fn lemma_exec_mbar_init(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int, addr: int, expected: u32)
    requires
        0 <= t < env.contexts.len() && cta_state_shapes(pre, env.contexts.len()),
        (pre.threads[t].pc as int) < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Inst && env.lines[pre.threads[t].pc as int]->Inst_inst is MbarrierInit,
        env.lines[pre.threads[t].pc as int]->Inst_inst->MbarrierInit_expected_arrivals == expected,
        match env.lines[pre.threads[t].pc as int]->Inst_inst->MbarrierInit_target {
            MbarTarget::StaticRegion { region_id } =>
                placement::general_binding(&env.l, env.place, region_id) is Some
                && placement::general_binding(&env.l, env.place, region_id)->Some_0.base as int == addr,
            MbarTarget::AddrReg { addr: r } => spec_current_r(pre.threads[t], r) == Ok(addr),
        },
        env.step_single(pre, post, t),
    ensures
        post == (CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
            barriers: pre.barriers.insert(addr, phase::start(addr, expected as nat)),
            barrier_init_owner: pre.barrier_init_owner.insert(addr, t as nat),
            barrier_released: pre.barrier_released.insert(addr, false),
            wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, env.lines[pre.threads[t].pc as int]->Inst_inst),
            ..pre
        }),
{ reveal(cta_step_single_thread); }

/// Raw-step extractor for `KernelInst::FenceMbarrierInitReleaseCluster`.
pub proof fn lemma_exec_fence_mbar_init(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < env.contexts.len() && cta_state_shapes(pre, env.contexts.len()),
        (pre.threads[t].pc as int) < env.lines.len(),
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster }),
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
{ reveal(cta_step_single_thread); }

/// Tiny projection: static binding of `q_bar_region` without dragging full region layout.
pub proof fn lemma_qbar_binding(ctx: TcCtaCtx)
    requires ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region)->Some_0.base as int == ctx.q_bar_addr(),
{
    lemma_cta_regions_valid(ctx);
}

/// Extract init-block plan facts from `tc_prologue_valid` (single reveal).
pub proof fn lemma_init_block_plan(ctx: TcCtaCtx)
    requires ctx.wf(),
    ensures
        if_block_bounds(ctx.lines(), ctx.pm.init_if_pc as int, ctx.pm.bar0_pc as int - 1, ctx.plan.regs.is_leader),
        ctx.lines()[ctx.pm.init_if_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target: MbarTarget::StaticRegion { region_id: ctx.geo().q_bar_region }, expected_arrivals: 1 },
        }),
        init_ring_bars_at(ctx.lines(), ctx.pm.init_if_pc as int + 2, ctx.geo().stages,
            ctx.pm.init_addr_r, ctx.plan.regs.full_base, ctx.plan.regs.empty_base, 1, ctx.geo().num_threads),
        ctx.pm.init_if_pc as int + 2 + init_ring_bars_len(ctx.geo().stages) == ctx.pm.bar0_pc as int - 1,
        !persist_r_ids(&ctx.plan.regs).contains(ctx.pm.init_addr_r.id),
        (ctx.pm.init_addr_r.id as int) < ctx.p.reg_r_count as int,
        ({
            let sf1 = tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat)->Some_0;
            &&& tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some
            &&& sym_p_eq(sf1, ctx.plan.regs.is_leader, TcSymPred::IsLeader)
            &&& sym_r_eq(sf1, ctx.plan.regs.full_base, TcSymU32::SmemOff { region: ctx.geo().full_region, off: 0 })
            &&& sym_r_eq(sf1, ctx.plan.regs.empty_base, TcSymU32::SmemOff { region: ctx.geo().empty_region, off: 0 })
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
        init_ring_bars_at(ctx.lines(), ctx.pm.init_if_pc as int + 2, ctx.geo().stages,
            ctx.pm.init_addr_r, ctx.plan.regs.full_base, ctx.plan.regs.empty_base, 1, ctx.geo().num_threads),
        ctx.pm.init_if_pc as int + 2 + init_ring_bars_len(ctx.geo().stages) == ctx.pm.bar0_pc as int - 1,
        ctx.lines()[ctx.pm.init_if_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target: MbarTarget::StaticRegion { region_id: ctx.geo().q_bar_region }, expected_arrivals: 1 },
        }),
    ensures
        !(ctx.lines()[ctx.pm.bar0_pc as int - 2] is Branch),
        forall|i: int| (ctx.pm.init_if_pc as int) < i && i < (ctx.pm.bar0_pc as int - 1) ==>
            !line_in_scope(#[trigger] ctx.lines()[i], CollectiveScope::Block)
            && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp)
            && !line_in_scope(ctx.lines()[i], CollectiveScope::Warpgroup),
{
    lemma_prologue_pc_order(ctx);
    let p_ring = ctx.pm.init_if_pc as int + 2;
    let b_pc = ctx.pm.bar0_pc as int;
    reveal(init_ring_bars_at);
    assert forall|i: int| (ctx.pm.init_if_pc as int) < i && i < (b_pc - 1) implies
        !line_in_scope(#[trigger] ctx.lines()[i], CollectiveScope::Block)
        && !line_in_scope(ctx.lines()[i], CollectiveScope::Warp)
        && !line_in_scope(ctx.lines()[i], CollectiveScope::Warpgroup) by {
        if i >= p_ring + 2 && i < b_pc - 2 {
            let s = 1 + (i - (p_ring + 2)) / 4;
            let _ = ctx.lines()[p_ring + 2 + 4 * (s - 1)];
        }
    }
}

} // verus!
