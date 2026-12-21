//! PC order and instruction classes for the shared row reductions.
use super::cta_ctx::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1_plan::*;
use super::cta_wgmma_seq::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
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

pub open spec fn rescaling_shuffle_start(pcs: TcPcs, pc: nat) -> nat {
    if pc < pcs.max_shfl1_pc {
        pcs.max_shfl0_pc as nat
    } else if pc < pcs.sum_shfl0_pc {
        pcs.max_shfl1_pc as nat
    } else if pc < pcs.sum_shfl1_pc {
        pcs.sum_shfl0_pc as nat
    } else {
        pcs.sum_shfl1_pc as nat
    }
}

pub open spec fn rescaling_shuffle_inst(ctx: TcCtaCtx, pc: nat) -> KernelInst {
    let p = ctx.plan.pcs;
    let f = ctx.plan.lp.f_sc;
    let start = rescaling_shuffle_start(p, pc);
    KernelInst::ShflSyncBflyF32 {
        dst_f: f[2],
        src_f: if start == p.max_shfl0_pc || start == p.sum_shfl0_pc {
            f[0]
        } else {
            f[1]
        },
        offset: if pc == start {
            1
        } else {
            2
        },
        clamp: 31,
        membermask: u32::MAX,
    }
}

pub proof fn lemma_rescaling_shared(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let pcs = ctx.plan.pcs;
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            &&& tc_local_max_valid(
                ctx.lines(),
                lp.s_regs@,
                lp.f_sc,
                pcs.max_shfl0_pc as int - lp.s_regs@.len(),
            )
            &&& tc_max_and_rescale_valid(
                ctx.lines(),
                regs,
                lp,
                pcs.max_shfl0_pc as int,
                pcs.max_shfl1_pc as int,
                pcs.rescale_pc as int,
            )
            &&& tc_sum_and_pack_valid(
                ctx.lines(),
                regs,
                lp,
                pcs.sum_shfl0_pc as int,
                pcs.sum_shfl1_pc as int,
                pcs.pack_pc as int,
            )
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

proof fn lemma_hopper_scale_scope(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= i <= 32,
    ensures
        rescaling_scalar(ctx, ctx.lines()[ctx.plan.pcs.scale_pc as int + i]),
        score_destination(ctx, ctx.plan.pcs.scale_pc as int + i),
{
    lemma_rescaling_s1_plan(ctx);
    if i < 32 {
        lemma_rescaling_plan(ctx);
        assert(ctx.lines()[ctx.plan.pcs.scale_pc as int + i]->Inst_inst is MulRnF32);
        touch(ctx.plan.lp.s_regs@[i]);
    }
}

proof fn lemma_hopper_exp_scope(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= i < 32,
    ensures
        ({
            let p = ctx.plan.pcs.ex2_pc as int + 3 * i;
            &&& rescaling_scalar(ctx, ctx.lines()[p])
            &&& rescaling_scalar(ctx, ctx.lines()[p + 1])
            &&& rescaling_scalar(ctx, ctx.lines()[p + 2])
            &&& rescaling_scalar(ctx, ctx.lines()[ctx.plan.pcs.ex2_pc as int + 196 + i])
        }),
{
    lemma_rescaling_ex2_plan(ctx);
    assert(ctx.lines()[ctx.plan.pcs.ex2_pc as int + 3 * i]->Inst_inst is SubRnF32);
    assert(ctx.lines()[ctx.plan.pcs.ex2_pc as int + 196 + i]->Inst_inst is AddRnF32);
}

proof fn lemma_rescaling_hopper_scalar(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        ctx.plan.pcs.scale_pc as int <= pc < ctx.plan.pcs.scale_pc as int + 131
            || ctx.plan.pcs.ex2_pc as int <= pc < ctx.plan.pcs.sum_shfl0_pc as int,
    ensures
        pc < ctx.plan.pcs.ex2_pc ==> score_destination(ctx, pc),
        rescaling_scalar(ctx, ctx.lines()[pc]),
{
    lemma_rescaling_plan(ctx);
    let sc = ctx.plan.pcs.scale_pc as int;
    let ep = ctx.plan.pcs.ex2_pc as int;
    if pc < sc + 33 {
        lemma_hopper_scale_scope(ctx, pc - sc);
    } else if pc < sc + 131 {
        lemma_rescaling_s1_plan(ctx);
        lemma_mask_scope(ctx, sc + 33, TC_NEG_16, pc);
    } else if pc < ep + 96 {
        lemma_hopper_exp_scope(ctx, (pc - ep) / 3);
    } else if pc < ep + 194 {
        lemma_rescaling_ex2_plan(ctx);
        lemma_mask_scope(ctx, ep + 96, 0, pc);
    } else if pc < ep + 196 {
        lemma_rescaling_ex2_plan(ctx);
    } else {
        lemma_hopper_exp_scope(ctx, pc - ep - 196);
    }
}

proof fn lemma_mma_scale_scope(ctx: TcCtaCtx, i: int, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= i < 16,
        scale_index(pc - ctx.plan.pcs.scale_pc as int - 1) == i,
        (ctx.plan.pcs.scale_pc as int) < pc < ctx.plan.pcs.scale_pc as int + 63,
    ensures
        score_destination(ctx, pc),
        rescaling_scalar(ctx, ctx.lines()[pc]),
{
    let p = ctx.plan.pcs.scale_pc as int + 1 + mma_mask1_off(i);
    let c = 8 * (i / 4) + i % 2;
    assert(0 <= c <= 25 && (c == 0 <==> i == 0 || i == 2));
    assert(p <= pc <= p + (if c == 0 {
        2int
    } else {
        3int
    }));
    lemma_rescaling_s1_plan(ctx);
    lemma_rescaling_plan(ctx);
    assert(ctx.lines()[p]->Inst_inst is MulRnF32);
    touch(ctx.plan.lp.s_regs@[i]);
    if c == 0 {
    } else {
    }
}

proof fn lemma_mma_exp_scope(ctx: TcCtaCtx, i: int, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= i < 16,
        ex2_index(pc - ctx.plan.pcs.ex2_pc as int - 2) == i,
        ctx.plan.pcs.ex2_pc as int + 2 <= pc < ctx.plan.pcs.ex2_pc as int + 112,
    ensures
        rescaling_scalar(ctx, ctx.lines()[pc]),
{
    let p = ctx.plan.pcs.ex2_pc as int + 2 + mma_ex2_off(i);
    let c = 8 * (i / 4) + i % 2;
    assert(0 <= c <= 25 && (c == 0 <==> i == 0 || i == 2));
    assert(p <= pc <= p + (if c == 0 {
        5int
    } else {
        6int
    }));
    lemma_rescaling_ex2_plan(ctx);
    assert(ctx.lines()[p]->Inst_inst is SubRnF32);
    if c == 0 {
    } else {
    }
}

proof fn lemma_rescaling_mma_scalar(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        ctx.plan.pcs.scale_pc as int <= pc < ctx.plan.pcs.scale_pc as int + 63
            || ctx.plan.pcs.ex2_pc as int <= pc < ctx.plan.pcs.sum_shfl0_pc as int,
    ensures
        pc < ctx.plan.pcs.ex2_pc ==> score_destination(ctx, pc),
        rescaling_scalar(ctx, ctx.lines()[pc]),
{
    lemma_rescaling_plan(ctx);
    let sc = ctx.plan.pcs.scale_pc as int;
    let ep = ctx.plan.pcs.ex2_pc as int;
    if pc == sc {
        lemma_rescaling_s1_plan(ctx);
    } else if pc < sc + 63 {
        lemma_mma_scale_scope(ctx, scale_index(pc - sc - 1), pc);
    } else if pc < ep + 2 {
        lemma_rescaling_ex2_plan(ctx);
    } else {
        lemma_mma_exp_scope(ctx, ex2_index(pc - ep - 2), pc);
    }
}

/// Classify a lowered rescaling line and identify the exact instruction at each warp rendezvous.
pub proof fn lemma_rescaling_line_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        rescaling_in_range(ctx.plan.pcs, pc),
    ensures
        pc < ctx.lines().len(),
        pc < ctx.plan.pcs.max_shfl0_pc as int - ctx.plan.lp.s_regs@.len() ==> score_destination(
            ctx,
            pc as int,
        ),
        ctx.plan.pcs.max_shfl0_pc as int - ctx.plan.lp.s_regs@.len() <= pc < ctx.plan.pcs.rescale_pc
            + 8 && !rescaling_pc_is_warp(ctx.plan.pcs, pc) ==> {
            let f = ctx.plan.lp.f_sc;
            let dst = float_destination(ctx.lines()[pc as int]);
            dst == Some(f[0]) || dst == Some(f[1]) || dst == Some(f[2]) || dst == Some(f[3])
        },
        pc < ctx.plan.pcs.pack_pc && !rescaling_pc_is_warp(ctx.plan.pcs, pc) ==> rescaling_scalar(
            ctx,
            ctx.lines()[pc as int],
        ),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) <==> rescaling_pc_is_warp(
            ctx.plan.pcs,
            pc,
        ),
        !(ctx.lines()[pc as int] is Ret),
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
        rescaling_pc_is_warp(ctx.plan.pcs, pc) ==> ctx.lines()[pc as int] == (FlatPtxLine::Inst {
            inst: rescaling_shuffle_inst(ctx, pc),
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_shared(ctx);
    let pcs = ctx.plan.pcs;
    let lm = pcs.max_shfl0_pc as int - ctx.plan.lp.s_regs@.len();
    if pc < lm || pcs.ex2_pc <= pc < pcs.sum_shfl0_pc {
        if ctx.geo().backend == TcBackend::Wgmma {
            lemma_rescaling_hopper_scalar(ctx, pc as int);
        } else {
            lemma_rescaling_mma_scalar(ctx, pc as int);
        }
    } else if pc < pcs.max_shfl0_pc {
        touch(ctx.lines()[lm + (pc as int - lm)]);
    } else if pc < pcs.rescale_pc {
        if pc < pcs.max_shfl1_pc {
        } else {
        }
    } else if pc < pcs.ex2_pc {
        let p = pcs.rescale_pc as int + 12;
        if pc >= p {
            touch(ctx.lines()[p + (pc as int - p)]);
        }
    } else if pc < pcs.pack_pc {
        if pc < pcs.sum_shfl1_pc {
        } else {
        }
    } else {
        let p = pcs.pack_pc as int;
        touch(ctx.lines()[p + (pc as int - p)]);
    }
}

} // verus!
