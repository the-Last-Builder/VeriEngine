//! Common loop layout and register bounds for the producer and consumer instructions.
use super::cta_ctx::*;
use super::cta_mma_plan::*;
use super::cta_prologue_aux::*;
use super::cta_wgmma_order::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_ring_lowered_registers(
    body: Seq<KernelStmt>,
    start: nat,
    p: &KernelProgram,
    hw: HwNumericProfile,
)
    requires
        spec_body_regs_and_arch_ok(body, p, hw),
    ensures
        forall|i: int|
            0 <= i < spec_lower_body(body, start).len() ==> match #[trigger] spec_lower_body(
                body,
                start,
            )[i] {
                FlatPtxLine::Inst { inst } => spec_inst_regs_and_arch_ok(inst, p, hw),
                _ => true,
            },
    decreases body,
{
    if body.len() > 0 {
        let rest = body.skip(1);
        match body[0] {
            KernelStmt::Inst { inst, .. } => {
                let need = match inst {
                    KernelInst::MbarrierWaitParity { .. } => 1nat,
                    _ => 0nat,
                };
                lemma_ring_lowered_registers(rest, start + need, p, hw);
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let t_need = spec_label_need(then_body@);
                if else_body@.len() == 0 {
                    lemma_ring_lowered_registers(then_body@, start + 1, p, hw);
                    lemma_ring_lowered_registers(rest, start + 1 + t_need, p, hw);
                } else {
                    let e_need = spec_label_need(else_body@);
                    lemma_ring_lowered_registers(then_body@, start + 2, p, hw);
                    lemma_ring_lowered_registers(else_body@, start + 2 + t_need, p, hw);
                    lemma_ring_lowered_registers(rest, start + 2 + t_need + e_need, p, hw);
                }
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => {
                let b_need = spec_label_need(loop_body@);
                lemma_ring_lowered_registers(loop_body@, start + 2, p, hw);
                lemma_ring_lowered_registers(rest, start + 2 + b_need, p, hw);
            },
        }
    }
}

pub(super) proof fn lemma_ring_program(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let p = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let geo = ctx.geo();
            let r = &ctx.plan.regs;
            &&& p.loop_body_pc == p.loop_hdr_pc + 3
            &&& p.wait_full_pc == lp.pref_if_end + 1
            &&& p.stage1_pc == p.wait_full_pc + 9
            &&& p.rescale_pc + 8 < p.ex2_pc
            &&& tc_loop_bounds_valid(
                ctx.lines(),
                geo,
                r,
                lp,
                p.loop_hdr_pc as int,
                p.loop_latch_pc as int,
                p.loop_exit_pc as int,
            )
            &&& tc_loop_advance_valid(
                ctx.lines(),
                geo,
                r,
                lp,
                p.advance_pc as int,
                p.loop_latch_pc as int,
            )
            &&& tc_loop_prefetch_valid(ctx.lines(), geo, r, lp, p.loop_body_pc as int)
            &&& tc_loop_wait_full_valid(
                ctx.lines(),
                geo,
                r,
                lp,
                p.wait_full_pc as int,
                if geo.backend == TcBackend::Wgmma {
                    lp.lsc@[2]
                } else {
                    lp.lsc@[13]
                },
            )
        }),
{
    hide(tc_loop_prefetch_valid);
    hide(tc_loop_advance_valid);
    hide(tc_loop_wait_full_valid);
    hide(tc_loop_bounds_valid);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

pub(super) proof fn lemma_ring_exit_layout(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let p = ctx.plan.pcs;
            &&& p.loop_exit_pc < p.epi_rcp_pc < p.epi_bar0_pc < p.epi_st_pc
            &&& p.epi_st_pc < p.epi_fence_pc < p.epi_bar1_pc < p.epi_store_if_pc
            &&& p.epi_store_if_pc < ctx.plan.epi.store_end_pc
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_epilogue_valid);
}

pub(super) proof fn lemma_ring_layout(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let p = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let b = p.loop_body_pc as int;
            &&& p.loop_hdr_pc + 3 == p.loop_body_pc
            &&& lp.pref_if_end as int == b + (if ctx.geo().d_halves == 1 {
                16int
            } else {
                20int
            })
            &&& lp.pref_inner_end + 1 == lp.pref_if_end
            &&& p.wait_full_pc == lp.pref_if_end + 1
            &&& p.wait_full_pc + 9 == p.stage1_pc
            &&& p.stage1_pc < p.arrive_ce_pc < p.advance_pc
            &&& p.stage1_pc < p.after_s1_pc < p.advance_pc
            &&& p.stage1_pc < p.scale_pc < p.max_shfl0_pc < p.rescale_pc
            &&& p.rescale_pc + 8 < p.ex2_pc < p.stage2_pc < p.advance_pc
            &&& p.advance_pc + 11 == p.loop_latch_pc
            &&& p.loop_latch_pc + 2 == p.loop_exit_pc < p.epi_bar0_pc
            &&& p.loop_exit_pc < ctx.lines().len()
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> p.stage1_pc < lp.vt_start_pc
                < lp.vt_fence_pc < lp.vt_bar_post_pc < p.arrive_ce_pc && (ctx.geo().n_wgs == 2
                ==> p.stage1_pc < lp.vt_bar_pre_pc->Some_0 < lp.vt_start_pc))
        }),
{
    lemma_ring_program(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_pcs_order(ctx);
    } else {
        lemma_mma_ctx_facts(ctx);
    }
}

proof fn lemma_ring_inst(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        0 <= pc < ctx.lines().len() - 1,
        ctx.lines()[pc] is Inst,
    ensures
        spec_inst_regs_and_arch_ok(
            ctx.lines()[pc]->Inst_inst,
            &ctx.p,
            spec_hw_profile(ctx.l.target_arch),
        ),
{
    lemma_prologue_geo_facts(ctx);
    let hw = spec_hw_profile(ctx.l.target_arch);
    lemma_ring_lowered_registers(ctx.p.body@, 1nat, &ctx.p, hw);
    let lb = spec_lower_body(ctx.p.body@, 1nat);
    assert(ctx.lines() == lb.push(FlatPtxLine::Ret));
    assert(lb[pc] == ctx.lines()[pc]);
}

/// The plan fixes the predicate destinations. The lowered program bounds both IDs.
#[verifier::rlimit(25)]
pub(super) proof fn lemma_ring_reg_bounds(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let r = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& lp.cond_pred.id < ctx.p.reg_p_count && lp.loop_p.id < ctx.p.reg_p_count
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    let p = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    lemma_ring_program(ctx);
    let a = p.advance_pc as int;
    let h = p.loop_hdr_pc as int;
    lemma_ring_inst(ctx, h + 1);
    assert(lp.cond_pred.id < ctx.p.reg_p_count);
    lemma_ring_inst(ctx, a + 1);
}

/// Iteration and register arithmetic use the exact multiple of the tile width.
pub(super) proof fn lemma_ring_limit(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.kv_limit() == ctx.num_iters() * (ctx.geo().bc as nat),
        0 < ctx.kv_limit() <= 4096,
{
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    if ctx.geo().bc == 32 {
        assert(ctx.kv_limit() % 32 == 0);
    } else {
        assert(ctx.kv_limit() % 64 == 0);
    }
}

} // verus!
