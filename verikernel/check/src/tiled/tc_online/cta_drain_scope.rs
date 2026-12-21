//! Collective instruction sites of the extracted program.
use super::cta_ctx::*;
use super::cta_epi::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_load::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use super::cta_wgmma::*;
use super::plan_loop_shared::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_scalar_line(line: FlatPtxLine) -> bool {
    &&& !line_in_scope(line, CollectiveScope::Block)
    &&& !line_in_scope(line, CollectiveScope::Warp)
    &&& !line_in_scope(line, CollectiveScope::Warpgroup)
}

proof fn lemma_symbolic_scope(ctx: TcCtaCtx, lo: int, pc: int, hi: int)
    requires
        ctx.wf(),
        0 <= lo <= pc < hi,
        (lo == 0 && hi == ctx.pm.init_if_pc) || (lo == ctx.pm.bar0_pc + 1 && hi
            == ctx.pm.load_if_pc) || (lo == ctx.pm.q_wait_pc + 3 && hi == ctx.pm.loop_hdr_pc),
    ensures
        tc_scalar_line(ctx.lines()[pc]),
{
    lemma_prologue_pc_order(ctx);
    lemma_plan_extract_prologue(ctx);
    let sf = tc_prologue_sf_at(ctx, lo as nat)->Some_0;
    assert(tc_sym_run_spec(ctx.geo(), ctx.lines(), lo, hi, sf) is Some) by {
        reveal(tc_prologue_valid);
        reveal(tc_prologue_sf_at);
    }
    let _ = lemma_tc_sym_run_step(ctx.geo(), ctx.lines(), lo, pc, hi, sf);
}

pub proof fn lemma_tc_prologue_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        pc < ctx.plan.pcs.loop_hdr_pc,
    ensures
        pc == ctx.pm.bar0_pc ==> ctx.lines()[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }),
        pc != ctx.pm.bar0_pc ==> tc_scalar_line(ctx.lines()[pc as int]),
{
    lemma_prologue_pc_order(ctx);
    let pm = &ctx.pm;
    if pc < pm.init_if_pc {
        lemma_symbolic_scope(ctx, 0, pc as int, pm.init_if_pc as int);
    } else if pc < pm.bar0_pc {
        lemma_init_block_plan(ctx);
        lemma_init_block_non_collective(ctx);
    } else if pc == pm.bar0_pc {
        lemma_plan_extract_prologue(ctx);
        reveal(tc_prologue_valid);
    } else if pc < pm.load_if_pc {
        lemma_symbolic_scope(ctx, pm.bar0_pc + 1, pc as int, pm.load_if_pc as int);
    } else if pc < pm.q_wait_pc + 3 {
        lemma_load_block_plan(ctx);
        lemma_load_block_non_collective(ctx);
    } else {
        lemma_symbolic_scope(ctx, pm.q_wait_pc + 3, pc as int, pm.loop_hdr_pc as int);
    }
}

proof fn lemma_tc_prefetch_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.loop_body_pc <= pc < ctx.plan.pcs.wait_full_pc,
    ensures
        tc_scalar_line(ctx.lines()[pc as int]),
{
    hide(tc_loop_bounds_valid);
    hide(tc_loop_wait_full_valid);
    hide(tc_loop_advance_valid);
    lemma_ring_program(ctx);
    lemma_prologue_geo_facts(ctx);
    let b = ctx.plan.pcs.loop_body_pc as int;
    let o = pc - b;
    if o < 9 {
        assert(o == 0 || o == 1 || o == 2 || o == 3 || o == 4 || o == 5 || o == 6 || o == 7 || o
            == 8);
    } else if o < 14 {
        assert(o == 9 || o == 10 || o == 11 || o == 12 || o == 13);
    } else if ctx.geo().d_halves == 2 {
        assert(o == 14 || o == 15 || o == 16 || o == 17 || o == 18 || o == 19 || o == 20);
    } else {
        assert(o == 14 || o == 15 || o == 16);
    }
}

/// Header and latch branches, producer and consumer polls, and address arithmetic.
pub proof fn lemma_tc_ring_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        tc_ring_pc(ctx.plan.pcs, pc),
    ensures
        tc_scalar_line(ctx.lines()[pc as int]),
{
    hide(tc_loop_prefetch_valid);
    lemma_ring_program(ctx);
    lemma_ring_layout(ctx);
    let p = ctx.plan.pcs;
    if pc < p.loop_body_pc {
        let h = p.loop_hdr_pc as int;
        assert(pc == h || pc == h + 1 || pc == h + 2);
    } else if pc < p.wait_full_pc {
        lemma_tc_prefetch_scope(ctx, pc);
    } else if pc < p.stage1_pc {
        let o = pc - p.wait_full_pc;
        assert(o == 0 || o == 1 || o == 2 || o == 3 || o == 4 || o == 5 || o == 6 || o == 7 || o
            == 8);
    } else {
        let o = pc - p.advance_pc;
        if o < 5 {
            assert(o == 0 || o == 1 || o == 2 || o == 3 || o == 4);
        } else if o < 10 {
            assert(o == 5 || o == 6 || o == 7 || o == 8 || o == 9);
        } else {
            assert(o == 10 || o == 11 || o == 12);
        }
    }
}

pub open spec fn tc_matrix_pc(ctx: TcCtaCtx, pc: nat) -> bool {
    match ctx.geo().backend {
        TcBackend::Wgmma => hopper_pc(ctx, pc),
        TcBackend::MmaSync => mma_in_range(ctx.plan.pcs, pc),
    }
}

/// Outside the loop there are no warpgroup sites. Only the output staging
/// stores can be warp collectives there.
pub proof fn lemma_tc_collective_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        pc < ctx.lines().len(),
    ensures
        ({
            let line = ctx.lines()[pc as int];
            let p = ctx.plan.pcs;
            &&& pc <= p.ret_pc
            &&& (p.stage1_pc <= pc < p.scale_pc || p.stage2_pc <= pc < p.advance_pc)
                == tc_matrix_pc(ctx, pc)
            &&& (line_in_scope(line, CollectiveScope::Warpgroup) ==> ctx.geo().backend
                == TcBackend::Wgmma && hopper_pc(ctx, pc))
            &&& (line_in_scope(line, CollectiveScope::Warp) ==> tc_matrix_pc(ctx, pc)
                || rescaling_in_range(p, pc) || (p.loop_exit_pc <= pc && epi_pc_is_warp(ctx, pc)))
            &&& (line_in_scope(line, CollectiveScope::Block) ==> pc == ctx.pm.bar0_pc || (
            ctx.geo().backend == TcBackend::Wgmma && hopper_pc(ctx, pc)) || (p.loop_exit_pc <= pc
                && epi_pc_is_block(ctx, pc)))
        }),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_epi_layout(ctx);
    let p = ctx.plan.pcs;
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_pcs_order(ctx);
    } else {
        lemma_mma_ctx_facts(ctx);
    }
    if pc < p.loop_hdr_pc {
        lemma_tc_prologue_scope(ctx, pc);
    } else if tc_ring_pc(p, pc) {
        lemma_tc_ring_scope(ctx, pc);
    } else if rescaling_in_range(p, pc) {
        lemma_rescaling_line_scope(ctx, pc);
    } else if p.loop_exit_pc <= pc {
        lemma_epi_line_scope(ctx, pc);
    } else if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_line_scope(ctx, pc);
    }
}

pub proof fn lemma_classify_barsync_pc(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
    ensures
        pc == ctx.pm.bar0_pc || (ctx.geo().backend == TcBackend::Wgmma && hopper_pc(ctx, pc) && (
        ctx.plan.lp.vt_bar_pre_pc == Some(pc as usize) || pc == ctx.plan.lp.vt_bar_post_pc)) || (
        ctx.plan.pcs.loop_exit_pc <= pc && epi_pc_is_block(ctx, pc)),
{
    lemma_tc_collective_scope(ctx, pc);
    assert(line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block));
    if ctx.geo().backend == TcBackend::Wgmma && hopper_pc(ctx, pc) {
        lemma_hopper_pc_classify(ctx, pc);
        lemma_hopper_pcs_order(ctx);
    }
}

} // verus!
