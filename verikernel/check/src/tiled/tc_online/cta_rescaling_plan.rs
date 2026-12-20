//! PC order and instruction classes for the shared row reductions.
use super::cta_ctx::*;
use super::cta_prologue_layout::*;
use super::plan_extract::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// The shared interval ends at the first Stage-2 instruction.
pub open spec fn rescaling_in_range(pcs: TcPcs, pc: nat) -> bool {
    pcs.scale_pc as nat <= pc < pcs.stage2_pc as nat
}

/// Two butterfly shuffles per row for the maximum and two per row for the sum.
pub open spec fn rescaling_pc_is_warp(pcs: TcPcs, pc: nat) -> bool {
    ||| pc == pcs.max_shfl0_pc as nat || pc == pcs.max_shfl0_pc as nat + 2
    ||| pc == pcs.max_shfl1_pc as nat || pc == pcs.max_shfl1_pc as nat + 2
    ||| pc == pcs.sum_shfl0_pc as nat || pc == pcs.sum_shfl0_pc as nat + 2
    ||| pc == pcs.sum_shfl1_pc as nat || pc == pcs.sum_shfl1_pc as nat + 2
}

pub proof fn lemma_rescaling_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let pcs = ctx.plan.pcs;
            let geo = ctx.geo();
            let lp = &ctx.plan.lp;
            let regs = &ctx.plan.regs;
            &&& lp.s_regs@.len() == geo.s_reg_count() == (geo.bc / 2) as nat
            &&& regs.o_regs@.len() == geo.o_reg_count()
            &&& lp.lsc@.len() == 16
            &&& pcs.bar0_pc < pcs.loop_hdr_pc
            &&& pcs.loop_hdr_pc + 2 < pcs.loop_body_pc < pcs.wait_full_pc
            &&& pcs.wait_full_pc + 5 < pcs.stage1_pc <= pcs.after_s1_pc <= pcs.scale_pc
            &&& lp.pref_if_end < pcs.stage1_pc
            &&& pcs.max_shfl0_pc as int == pcs.scale_pc as int + (if geo.backend
                == TcBackend::Wgmma {
                163int
            } else {
                79
            })
            &&& pcs.max_shfl1_pc == pcs.max_shfl0_pc + 4
            &&& pcs.rescale_pc == pcs.max_shfl0_pc + 8
            &&& pcs.ex2_pc == pcs.rescale_pc + 12 + geo.o_reg_count()
            &&& pcs.sum_shfl0_pc as int == pcs.ex2_pc as int + (if geo.backend == TcBackend::Wgmma {
                228int
            } else {
                112
            })
            &&& pcs.sum_shfl1_pc == pcs.sum_shfl0_pc + 5
            &&& pcs.pack_pc == pcs.sum_shfl0_pc + 10
            &&& pcs.stage2_pc == pcs.pack_pc + geo.s_reg_count() / 2
            &&& pcs.stage2_pc < pcs.advance_pc < pcs.loop_latch_pc
            &&& pcs.loop_latch_pc + 1 < pcs.loop_exit_pc < ctx.lines().len()
            &&& (geo.backend == TcBackend::Wgmma ==> geo.bc == 64 && lp.is_diag_p is Some && (
            geo.n_wgs == 2 ==> lp.vt_bar_pre_pc is Some && lp.vt_bar_pre_pc->Some_0
                < lp.vt_bar_post_pc) && lp.vt_fence_pc < lp.vt_bar_post_pc < pcs.arrive_ce_pc
                < pcs.scale_pc)
            &&& (geo.backend == TcBackend::MmaSync ==> geo.bc == 32 && pcs.stage2_pc
                < pcs.arrive_ce_pc < pcs.advance_pc)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(tc_regs_disjoint);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
        reveal(wgmma_vt_block_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

pub open spec fn mask_index(off: int) -> int {
    if off < 2 {
        0
    } else if off < 5 {
        1
    } else if off < 7 {
        2
    } else {
        3 + (off - 7) / 3
    }
}

pub open spec fn scale_index(off: int) -> int {
    if off < 3 {
        0
    } else if off < 7 {
        1
    } else if off < 10 {
        2
    } else {
        3 + (off - 10) / 4
    }
}

pub open spec fn ex2_index(off: int) -> int {
    if off < 6 {
        0
    } else if off < 13 {
        1
    } else if off < 19 {
        2
    } else {
        3 + (off - 19) / 7
    }
}

pub open spec fn rescaling_scalar(ctx: TcCtaCtx, line: FlatPtxLine) -> bool {
    let lp = &ctx.plan.lp;
    &&& match line {
        FlatPtxLine::Label { .. } | FlatPtxLine::BranchIf { .. } => true,
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::AddU32 { dst_r, .. } => dst_r == lp.lsc@[0] || dst_r == lp.lsc@[1] || dst_r
                == lp.lsc@[2],
            KernelInst::SetpU32 { dst_p, .. } => dst_p == lp.loop_p || lp.is_diag_p == Some(dst_p),
            KernelInst::MovF32 { .. }
            | KernelInst::SelpF32 { .. }
            | KernelInst::MaxF32 { .. }
            | KernelInst::MulRnF32 { .. }
            | KernelInst::AddRnF32 { .. }
            | KernelInst::SubRnF32 { .. }
            | KernelInst::Ex2ApproxF32 { .. } => true,
            _ => false,
        },
        _ => false,
    }
    &&& !line_in_scope(line, CollectiveScope::Warp)
    &&& !line_in_scope(line, CollectiveScope::Block)
    &&& !line_in_scope(line, CollectiveScope::Warpgroup)
    &&& !(line is Ret)
    &&& !(line matches FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { .. } })
}

pub open spec fn float_destination(line: FlatPtxLine) -> Option<RegF32> {
    match line {
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::MovF32 { dst_f, .. }
            | KernelInst::SelpF32 { dst_f, .. }
            | KernelInst::MaxF32 { dst_f, .. }
            | KernelInst::MulRnF32 { dst_f, .. }
            | KernelInst::AddRnF32 { dst_f, .. }
            | KernelInst::SubRnF32 { dst_f, .. }
            | KernelInst::Ex2ApproxF32 { dst_f, .. } => Some(dst_f),
            _ => None,
        },
        _ => None,
    }
}

pub open spec fn score_destination(ctx: TcCtaCtx, pc: int) -> bool {
    let dst = float_destination(ctx.lines()[pc]);
    dst is None || exists|i: int|
        0 <= i < ctx.plan.lp.s_regs@.len() && dst == Some(#[trigger] ctx.plan.lp.s_regs@[i])
}

pub proof fn lemma_mask_scope(ctx: TcCtaCtx, start: int, bits: u32, pc: int)
    requires
        wgmma_mask_block_valid(ctx.lines(), &ctx.plan.regs, &ctx.plan.lp, start, start + 97, bits),
        start <= pc <= start + 97,
    ensures
        rescaling_scalar(ctx, ctx.lines()[pc]),
        score_destination(ctx, pc),
{
    if start + 3 <= pc < start + 97 {
        let off = pc - start - 3;
        let i = mask_index(off);
        let p = start + 3 + wgmma_mask_elem_off(i);
        assert(0 <= i < 32);
        assert(i == 0 || i == 2 || 0 < 8 * (i / 4) + i % 2 <= 57);
        assert(p <= pc < p + 3);
        let r = ctx.plan.lp.s_regs@[i];
        assert(float_destination(ctx.lines()[pc]) is None || float_destination(ctx.lines()[pc])
            == Some(r));
    }
}

} // verus!
