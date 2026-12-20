//! Instruction ranges and control flow of the Hopper loop.
use super::cta_ctx::*;
use super::cta_wgmma_spec::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

proof fn lemma_hopper_pcs_order_raw(
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    plan: &TcOnlinePlan,
    pm: &TcPrologueMeta,
)
    requires
        geo.backend == TcBackend::Wgmma,
        (geo.n_wgs == 1 || geo.n_wgs == 2) && (geo.d_halves == 1 || geo.d_halves == 2),
        geo.bc == 64 && geo.kv_half_bytes == 8192,
        tc_prologue_valid(p, lines, geo, &plan.regs, pm),
        plan.pcs.bar0_pc == pm.bar0_pc && plan.pcs.loop_hdr_pc == pm.loop_hdr_pc,
        tc_wgmma_loop_valid(lines, geo, &plan.regs, &plan.pcs, &plan.lp),
        tc_epilogue_valid(lines, geo, &plan.regs, &plan.pcs, &plan.epi),
    ensures
        ({
            let pcs = plan.pcs;
            let lp = &plan.lp;
            let pf = wgmma_s1_fence_pc(geo, pcs.stage1_pc as int);
            let pc_c = pf + (if geo.d_halves == 1 {
                11int
            } else {
                21int
            });
            let s2 = pcs.stage2_pc as int;
            &&& !(geo.n_wgs == 2 && geo.feat_dim == 64)
            &&& 2 <= pcs.bar0_pc < pcs.loop_hdr_pc && pcs.loop_hdr_pc + 2 < pcs.wait_full_pc
            &&& lp.pref_if_end + 1 == pcs.wait_full_pc && pcs.wait_full_pc + 9 == pcs.stage1_pc && (
            pcs.stage1_pc as int) < pf
            &&& pf + 11 <= pc_c && pc_c + 1 == pcs.after_s1_pc as int
            &&& (if geo.n_wgs == 2 {
                lp.vt_bar_pre_pc == Some(pcs.after_s1_pc) && lp.vt_start_pc == pcs.after_s1_pc + 1
            } else {
                lp.vt_bar_pre_pc is None && lp.vt_start_pc == pcs.after_s1_pc
            })
            &&& lp.vt_start_pc < lp.vt_fence_pc && lp.vt_fence_pc + 1 == lp.vt_bar_post_pc
            &&& lp.vt_bar_post_pc + 1 == lp.wgmma_wait_s1_pc && lp.wgmma_wait_s1_pc + 1
                == pcs.arrive_ce_pc
            &&& pcs.arrive_ce_pc + 1 == pcs.scale_pc && pcs.scale_pc + 163 == pcs.max_shfl0_pc
            &&& pcs.max_shfl0_pc + 8 == pcs.rescale_pc && pcs.rescale_pc + 12 < pcs.ex2_pc
            &&& pcs.ex2_pc + 228 == pcs.sum_shfl0_pc && pcs.sum_shfl0_pc + 26 == s2
            &&& s2 + 9 == lp.wgmma_wait_s2_pc as int && s2 + 10 == pcs.advance_pc as int
            &&& pcs.advance_pc + 11 == pcs.loop_latch_pc && pcs.loop_latch_pc + 2
                == pcs.loop_exit_pc
            &&& pcs.loop_exit_pc < pcs.epi_bar0_pc && pcs.epi_bar0_pc < pcs.ret_pc && pcs.ret_pc + 1
                == lines.len()
        }),
{
    reveal(tc_prologue_valid);
    reveal(tc_wgmma_loop_valid);
    reveal(tc_epilogue_valid);
}

/// Exact Hopper PC ordering and register/geometry facts extracted once from `ctx.wf()`.
pub proof fn lemma_hopper_pcs_order(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        ({
            let geo = ctx.geo();
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let pf = s1_fence_pc(ctx);
            let pc_c = s1_commit_pc(ctx);
            let s2 = pcs.stage2_pc as int;
            &&& (geo.n_wgs == 1 || geo.n_wgs == 2) && (geo.d_halves == 1 || geo.d_halves == 2)
            &&& !(geo.n_wgs == 2 && geo.feat_dim == 64) && geo.bc == 64 && geo.kv_half_bytes == 8192
            &&& 2 <= geo.stages <= 8 && geo.feat_dim == 64 * geo.d_halves
            &&& geo.kv_tile_bytes == geo.d_halves * 8192 && 2 * geo.kv_tile_bytes <= geo.slot_stride
            &&& ctx.l.target_arch.spec_supports_wgmma()
            &&& 2 <= pcs.bar0_pc < pcs.loop_hdr_pc && pcs.loop_hdr_pc + 2 < pcs.wait_full_pc
            &&& lp.pref_if_end + 1 == pcs.wait_full_pc && pcs.wait_full_pc + 9 == pcs.stage1_pc && (
            pcs.stage1_pc as int) < pf
            &&& pf + 11 <= pc_c && pc_c + 1 == pcs.after_s1_pc as int
            &&& (if geo.n_wgs == 2 {
                lp.vt_bar_pre_pc == Some(pcs.after_s1_pc) && lp.vt_start_pc == pcs.after_s1_pc + 1
            } else {
                lp.vt_bar_pre_pc is None && lp.vt_start_pc == pcs.after_s1_pc
            })
            &&& lp.vt_start_pc < lp.vt_fence_pc && lp.vt_fence_pc + 1 == lp.vt_bar_post_pc
            &&& lp.vt_bar_post_pc + 1 == lp.wgmma_wait_s1_pc && lp.wgmma_wait_s1_pc + 1
                == pcs.arrive_ce_pc
            &&& pcs.arrive_ce_pc + 1 == pcs.scale_pc && pcs.scale_pc + 163 == pcs.max_shfl0_pc
            &&& pcs.max_shfl0_pc + 8 == pcs.rescale_pc && pcs.rescale_pc + 12 < pcs.ex2_pc
            &&& pcs.ex2_pc + 228 == pcs.sum_shfl0_pc && pcs.sum_shfl0_pc + 26 == s2
            &&& s2 + 9 == lp.wgmma_wait_s2_pc as int && s2 + 10 == pcs.advance_pc as int
            &&& pcs.advance_pc + 11 == pcs.loop_latch_pc && pcs.loop_latch_pc + 2
                == pcs.loop_exit_pc
            &&& pcs.loop_exit_pc < pcs.epi_bar0_pc && pcs.epi_bar0_pc < pcs.ret_pc && pcs.ret_pc + 1
                == ctx.lines().len()
        }),
{
    assert(tc_prologue_valid(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.pm)
        && ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc && ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc
        && tc_wgmma_loop_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.lp)
        && tc_epilogue_valid(ctx.lines(), ctx.geo(), &ctx.plan.regs, &ctx.plan.pcs, &ctx.plan.epi)
        && (ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2) && (ctx.geo().d_halves == 1
        || ctx.geo().d_halves == 2) && ctx.geo().bc == 64 && ctx.geo().kv_half_bytes == 8192 && 2
        <= ctx.geo().stages <= 8 && ctx.geo().feat_dim == 64 * ctx.geo().d_halves
        && ctx.geo().kv_tile_bytes == ctx.geo().d_halves * 8192 && 2 * ctx.geo().kv_tile_bytes
        <= ctx.geo().slot_stride && ctx.l.target_arch.spec_supports_wgmma()) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    lemma_hopper_pcs_order_raw(&ctx.p, ctx.lines(), ctx.geo(), &ctx.plan, &ctx.pm);
}

} // verus!
