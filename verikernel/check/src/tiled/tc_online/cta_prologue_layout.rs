//! Geometry, register bounds and program counter ordering for the prologue and loop.
use super::cta_ctx::*;
use super::plan_disjoint::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::*;
use vstd::prelude::*;

verus! {

/// Register-count bounds from `tc_regs_disjoint` (single reveal).
proof fn lemma_plan_regs_in_bounds(
    p: &KernelProgram,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    epi: &TcEpiPlan,
)
    requires
        tc_regs_disjoint(p, &geo, regs, lp, epi),
        geo.feat_dim == 64 || geo.feat_dim == 128,
    ensures
        regs.o_regs@.len() == geo.o_reg_count(),
        forall|oi: int|
            0 <= oi < regs.o_regs@.len() ==> (#[trigger] regs.o_regs@[oi]).id < p.reg_f_count,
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
        forall|oi: int|
            0 <= oi < ctx.plan.regs.o_regs@.len() ==> (#[trigger] ctx.plan.regs.o_regs@[oi]).id
                < ctx.p.reg_f_count,
        2 <= ctx.geo().stages <= 8,
        ctx.full_bar_addr(0) + (ctx.geo().stages as int) * 8 <= 4294967296,
        ctx.empty_bar_addr(0) + (ctx.geo().stages as int) * 8 <= 4294967296,
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    assert(tc_regs_disjoint(&ctx.p, &ctx.plan.geo, &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi)
        && ctx.geo().feat_dim == 64 * ctx.geo().d_halves && (ctx.geo().bc == 32 || ctx.geo().bc
        == 64) && (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2) && 2 <= ctx.geo().stages <= 8
        && spec_labels_unique(ctx.lines()) && program_valid(&ctx.p, &ctx.l)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    lemma_plan_regs_in_bounds(&ctx.p, ctx.geo(), &ctx.plan.regs, &ctx.plan.lp, &ctx.plan.epi);
    let _ = ctx.full_bar_addr((ctx.geo().stages - 1) as nat);
    let _ = ctx.empty_bar_addr((ctx.geo().stages - 1) as nat);
    assert(ctx.full_bar_addr((ctx.geo().stages - 1) as nat) + 8 <= 4294967296 && ctx.empty_bar_addr(
        (ctx.geo().stages - 1) as nat,
    ) + 8 <= 4294967296) by {
        reveal(TcCtaCtx::wf);
        reveal(placement::general_shared);
        reveal(async_service_configured);
    }
}

/// A valid Q load occupies a nonempty instruction range.
proof fn lemma_qload_span_pos(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    start_pc: int,
    end_pc: int,
)
    requires
        q_tma_loads_valid(lines, geo, regs, pm, start_pc, end_pc),
    ensures
        start_pc < end_pc,
{
    reveal(q_tma_loads_valid);
}

/// A valid prefetch slot occupies a nonempty instruction range.
proof fn lemma_kvpref_one_pos(ctx: TcCtaCtx, s: int)
    requires
        0 <= s < ctx.pm.kv_pref_pcs@.len(),
        0 <= s < ctx.pm.kv_pref_ends@.len(),
        kv_pref_slot_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            s as u32,
            ctx.pm.kv_pref_pcs@[s] as int,
            ctx.pm.kv_pref_ends@[s] as int,
        ),
    ensures
        (ctx.pm.kv_pref_pcs@[s] as int) < ctx.pm.kv_pref_ends@[s] as int,
{
    reveal(kv_pref_slot_valid);
}

/// Adjacent prefetch ranges advance the program counter.
proof fn lemma_chain_inc(pcs: Seq<usize>, ends: Seq<usize>, start: int, k: int)
    requires
        1 <= k <= pcs.len() && pcs.len() == ends.len(),
        pcs[0] as int == start + 1,
        forall|s: int|
            0 <= s < k ==> (#[trigger] pcs[s] as int) < (ends[s] as int) && (s + 1 < k ==> (pcs[s
                + 1] as int) == (ends[s] as int) + 1),
    ensures
        start < (ends[k - 1] as int),
    decreases k,
{
    if k > 1 {
        let prev = k - 2;
        assert((pcs[prev] as int) < (ends[prev] as int) && (pcs[k - 1] as int) == (
        ends[prev] as int) + 1);
        lemma_chain_inc(pcs, ends, start, k - 1);
    }
    assert((pcs[k - 1] as int) < (ends[k - 1] as int));
}

/// Extract `tc_prologue_valid` from `TcCtaCtx::wf` without revealing `tc_prologue_valid`.
pub proof fn lemma_plan_extract_prologue(ctx: TcCtaCtx)
    requires
        ctx.wf(),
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
    requires
        ctx.wf(),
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
    assert(0 < ctx.pm.init_if_pc && ctx.pm.init_if_pc + 2 + init_ring_bars_len(ctx.geo().stages)
        == ctx.pm.bar0_pc as int - 1 && ctx.pm.bar0_pc < ctx.pm.load_if_pc < ctx.pm.q_wait_pc
        && ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len() && q_tma_loads_valid(
        ctx.lines(),
        ctx.geo(),
        &ctx.plan.regs,
        &ctx.pm,
        ctx.pm.load_if_pc as int + 1,
        ctx.pm.q_load_end_pc as int,
    ) && ctx.pm.kv_pref_pcs@.len() == pref as nat && ctx.pm.kv_pref_ends@.len() == pref as nat
        && ctx.pm.kv_pref_pcs@[0] as int == ctx.pm.q_load_end_pc as int + 1
        && ctx.pm.kv_pref_ends@[pref - 1] as int + 1 == ctx.pm.q_wait_pc as int - 1 && (forall|
        s: int,
    |
        0 <= s < pref ==> kv_pref_slot_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.pm,
            s as u32,
            (#[trigger] ctx.pm.kv_pref_pcs@[s]) as int,
            ctx.pm.kv_pref_ends@[s] as int,
        ) && (s + 1 < pref ==> ctx.pm.kv_pref_pcs@[s + 1] as int == ctx.pm.kv_pref_ends@[s] as int
            + 1))) by {
        reveal(tc_prologue_valid);
    }
    lemma_qload_span_pos(
        ctx.lines(),
        ctx.geo(),
        &ctx.plan.regs,
        &ctx.pm,
        ctx.pm.load_if_pc as int + 1,
        ctx.pm.q_load_end_pc as int,
    );
    assert forall|s: int| 0 <= s < pref implies (#[trigger] ctx.pm.kv_pref_pcs@[s] as int) < (
    ctx.pm.kv_pref_ends@[s] as int) by {
        lemma_kvpref_one_pos(ctx, s);
    }
    lemma_chain_inc(ctx.pm.kv_pref_pcs@, ctx.pm.kv_pref_ends@, ctx.pm.q_load_end_pc as int, pref);
}

/// Pure Hopper loop PC ordering from `tc_wgmma_loop_valid` (zero `TcCtaCtx`).
proof fn lemma_wgmma_loop_pcs_raw(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
)
    requires
        tc_wgmma_loop_valid(lines, geo, regs, pcs, lp),
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        pcs.loop_hdr_pc < pcs.loop_body_pc < pcs.wait_full_pc < pcs.stage1_pc,
        pcs.stage1_pc < pcs.after_s1_pc <= lp.vt_start_pc < lp.vt_bar_post_pc < pcs.arrive_ce_pc
            < pcs.scale_pc,
        pcs.scale_pc < pcs.max_shfl0_pc < pcs.stage2_pc < pcs.advance_pc < pcs.loop_latch_pc
            < pcs.loop_exit_pc,
        geo.n_wgs == 2 ==> lp.vt_bar_pre_pc is Some && pcs.after_s1_pc <= lp.vt_bar_pre_pc->Some_0,
{
    reveal(tc_wgmma_loop_valid);
    reveal(tc_loop_bounds_valid);
    reveal(tc_loop_prefetch_valid);
    reveal(wgmma_vt_block_valid);
    reveal(tc_loop_advance_valid);
}

/// Pure Blackwell loop PC ordering from `tc_mma_loop_valid` (zero `TcCtaCtx`).
proof fn lemma_mma_loop_pcs_raw(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
)
    requires
        tc_mma_loop_valid(lines, geo, regs, pcs, lp),
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        pcs.loop_hdr_pc < pcs.loop_body_pc < pcs.wait_full_pc < pcs.stage1_pc,
        pcs.stage1_pc < pcs.scale_pc < pcs.max_shfl0_pc < pcs.stage2_pc < pcs.arrive_ce_pc
            < pcs.advance_pc,
        pcs.advance_pc < pcs.loop_latch_pc < pcs.loop_exit_pc,
{
    reveal(tc_mma_loop_valid);
    reveal(tc_loop_bounds_valid);
    reveal(tc_loop_prefetch_valid);
    reveal(tc_loop_advance_valid);
}

/// Loop PC ordering facts relative to `loop_hdr_pc` (zero multi-reveal).
pub proof fn lemma_prologue_loop_pcs(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.loop_body_pc < ctx.plan.pcs.wait_full_pc
            < ctx.plan.pcs.stage1_pc,
        ctx.plan.pcs.stage1_pc < ctx.plan.pcs.scale_pc < ctx.plan.pcs.max_shfl0_pc
            < ctx.plan.pcs.stage2_pc,
        ctx.plan.pcs.stage2_pc < ctx.plan.pcs.advance_pc < ctx.plan.pcs.loop_latch_pc
            < ctx.plan.pcs.loop_exit_pc,
        ctx.geo().backend == TcBackend::Wgmma ==> {
            &&& ctx.plan.pcs.loop_hdr_pc < ctx.plan.lp.vt_start_pc < ctx.plan.lp.vt_bar_post_pc
            &&& ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.arrive_ce_pc < ctx.plan.pcs.scale_pc
            &&& (ctx.geo().n_wgs == 2 ==> ctx.plan.lp.vt_bar_pre_pc is Some
                && ctx.plan.pcs.loop_hdr_pc < ctx.plan.lp.vt_bar_pre_pc->Some_0)
        },
        ctx.geo().backend == TcBackend::MmaSync ==> ctx.plan.pcs.stage2_pc
            < ctx.plan.pcs.arrive_ce_pc < ctx.plan.pcs.advance_pc,
{
    lemma_prologue_geo_facts(ctx);
    assert(match ctx.geo().backend {
        TcBackend::Wgmma => tc_wgmma_loop_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.pcs,
            &ctx.plan.lp,
        ),
        TcBackend::MmaSync => tc_mma_loop_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.pcs,
            &ctx.plan.lp,
        ),
    }) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
    }
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_wgmma_loop_pcs_raw(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.pcs,
            &ctx.plan.lp,
        );
    } else {
        lemma_mma_loop_pcs_raw(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp);
    }
}

} // verus!
