//! Isolated Blackwell (`TcBackend::MmaSync`) Stage-2 instruction extraction
//! lemmas with exact array equality on `LdMatrixX4B16` and `MmaSyncBf16M16N8K16`.
use super::cta_ctx::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::plan_extract::*;
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// A CTA member indexes the launch grid at the CTA offset plus its thread index.
pub proof fn lemma_mma_member_arch(ctx: TcCtaCtx, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < 128,
    ensures
        ctx.members()[t].target_arch == ctx.l.target_arch,
{
    lemma_mma_ctx_facts(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    assert(ctx.l.block[0] == 128 && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(block_threads(&ctx.l) == 128);
    let b = block_threads(&ctx.l) as int;
    assert(0 <= ctx.c * b && ctx.c * b + b <= grid_threads(&ctx.l, &ctx.inp) as int)
        by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp) as int,
            b == 128,
            grid_threads(&ctx.l, &ctx.inp) as int == grid_ctas(&ctx.l, &ctx.inp) as int * b,
    ;
    let start = ctx.c * b;
    assert(0 <= start && start + b <= ctx.grid_ctxs().len());
    assert(ctx.members()[t] == ctx.grid_ctxs()[start + t]);
    assert(ctx.grid_ctxs()[start + t] == grid_context(
        &ctx.l,
        &ctx.inp,
        ctx.base,
        (start + t) as nat,
        ctx.choices,
    ));
}

/// Isolated Stage-2 raw plan projection (keeps `tc_mma_loop_valid` out of `dp` proofs).
proof fn lemma_mma_s2_valid_raw(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
    ensures
        mma_stage2_valid(
            ctx.lines(),
            ctx.geo(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            ctx.plan.pcs.stage2_pc as int,
            ctx.plan.pcs.arrive_ce_pc as int,
        ),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_mma_loop_valid);
}

/// Isolated Stage-2 sub-clause extraction for one concrete `(dh, k_blk, dp)` block.
proof fn lemma_mma_s2_dp_block(ctx: TcCtaCtx, dh: int, k_blk: int, dp: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        dh == 0 || (ctx.geo().d_halves == 2 && dh == 1),
        k_blk == 0 || k_blk == 1,
        0 <= dp < 4,
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let o = regs.o_regs@;
            let s2_pc = ctx.plan.pcs.stage2_pc as int;
            let v_h = if dh == 0 {
                lsc[14]
            } else {
                lsc[12]
            };
            let r_v = if k_blk == 0 {
                regs.lane_lo16
            } else {
                lsc[13]
            };
            let col_v = if dp == 0 {
                regs.col_lane
            } else {
                lsc[11]
            };
            let p = mma_s2_dp_pc(s2_pc, dh, k_blk, dp);
            let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
            let a4 = [lsc[4 * k_blk], lsc[4 * k_blk + 1], lsc[4 * k_blk + 2], lsc[4 * k_blk + 3]];
            let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
            let b0 = 4 * (dh * 8 + dp * 2);
            let b1 = b0 + 4;
            let d0 = [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]];
            let d1 = [o[b1], o[b1 + 1], o[b1 + 2], o[b1 + 3]];
            &&& b1 + 3 < o.len()
            &&& (dp > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[11],
                    lhs_r: regs.col_lane,
                    rhs_u32: U32Operand::Imm { val: (dp * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz_pc, lsc[8], lsc[9], lsc[10], v_h, r_v, col_v)
            &&& lines[swz_pc + 6] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4: vb4, addr_r: lsc[8], trans: true },
            })
            &&& lines[swz_pc + 7] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: d0,
                    a_r4: a4,
                    b_r2: [lsc[8], lsc[9]],
                    c_f4: d0,
                },
            })
            &&& lines[swz_pc + 8] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: d1,
                    a_r4: a4,
                    b_r2: [lsc[10], lsc[11]],
                    c_f4: d1,
                },
            })
        }),
{
    lemma_mma_s2_valid_raw(ctx);
    let _ = mma_s2_dp_off(dp);
    let lines = ctx.lines();
    let lsc = ctx.plan.lp.lsc@;
    let o = ctx.plan.regs.o_regs@;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
    let a4 = [lsc[4 * k_blk], lsc[4 * k_blk + 1], lsc[4 * k_blk + 2], lsc[4 * k_blk + 3]];
    let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
    let b0 = 4 * (dh * 8 + dp * 2);
    let b1 = b0 + 4;
    lemma_ldm4_exact(lines, swz_pc + 6, vb4, lsc[8], true);
    lemma_mma_sync_exact(
        lines,
        swz_pc + 7,
        [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]],
        a4,
        [lsc[8], lsc[9]],
    );
    lemma_mma_sync_exact(
        lines,
        swz_pc + 8,
        [o[b1], o[b1 + 1], o[b1 + 2], o[b1 + 3]],
        a4,
        [lsc[10], lsc[11]],
    );
}

/// Isolated Stage-2 header/tail instructions (`AddVh`, `AddVRow`, `ArriveCe`).
proof fn lemma_mma_s2_hdr_inst(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= pc,
        mma_in_s2(ctx.plan.pcs, pc as nat),
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lsc = ctx.plan.lp.lsc@;
            let s2_pc = ctx.plan.pcs.stage2_pc as int;
            let d_halves = ctx.geo().d_halves as int;
            &&& (d_halves == 2 && pc == s2_pc + 79 ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[12],
                    lhs_r: lsc[14],
                    rhs_u32: U32Operand::Imm { val: 4096 },
                },
            }))
            &&& (pc == mma_s2_kblk_pc(s2_pc, 0, 1) || (d_halves == 2 && pc == mma_s2_kblk_pc(
                s2_pc,
                1,
                1,
            )) ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[13],
                    lhs_r: regs.lane_lo16,
                    rhs_u32: U32Operand::Imm { val: 16 },
                },
            }))
            &&& (pc == ctx.plan.pcs.arrive_ce_pc as int ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: lsc[15] } },
            }))
        }),
{
    lemma_mma_s2_valid_raw(ctx);
}

/// Extract exact Stage-2 instruction or micro-sequence pattern at `pc`.
pub proof fn lemma_mma_s2_inst(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= pc,
        mma_in_s2(ctx.plan.pcs, pc as nat),
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let o = regs.o_regs@;
            let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
            let s2_pc = ctx.plan.pcs.stage2_pc as int;
            let d_halves = ctx.geo().d_halves as int;
            &&& 0 <= pc < lines.len()
            &&& match mma_classify_s2(s2_pc, d_halves, pc) {
                MmaS2Kind::AddVh => d_halves == 2 && pc == s2_pc + 79 && lines[pc] == (
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[12],
                        lhs_r: lsc[14],
                        rhs_u32: U32Operand::Imm { val: 4096 },
                    },
                }),
                MmaS2Kind::AddVRow { dh } => (dh == 0 || (d_halves == 2 && dh == 1)) && pc
                    == mma_s2_kblk_pc(s2_pc, dh, 1) && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[13],
                        lhs_r: regs.lane_lo16,
                        rhs_u32: U32Operand::Imm { val: 16 },
                    },
                }),
                MmaS2Kind::AddVCol { dh, k_blk, dp } => (dh == 0 || (d_halves == 2 && dh == 1)) && (
                k_blk == 0 || k_blk == 1) && 1 <= dp < 4 && pc == mma_s2_dp_pc(s2_pc, dh, k_blk, dp)
                    && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[11],
                        lhs_r: regs.col_lane,
                        rhs_u32: U32Operand::Imm { val: (dp * 32) as u32 },
                    },
                }),
                MmaS2Kind::SwzV { dh, k_blk, dp, step } => {
                    let v_h = if dh == 0 {
                        lsc[14]
                    } else {
                        lsc[12]
                    };
                    let r_v = if k_blk == 0 {
                        regs.lane_lo16
                    } else {
                        lsc[13]
                    };
                    let col_v = if dp == 0 {
                        regs.col_lane
                    } else {
                        lsc[11]
                    };
                    let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
                    (dh == 0 || (d_halves == 2 && dh == 1)) && (k_blk == 0 || k_blk == 1) && 0 <= dp
                        < 4 && 0 <= step < 6 && pc == swz_pc + step && swizzled_xor128b_at(
                        lines,
                        swz_pc,
                        lsc[8],
                        lsc[9],
                        lsc[10],
                        v_h,
                        r_v,
                        col_v,
                    )
                },
                MmaS2Kind::LdV { dh, k_blk, dp } => (dh == 0 || (d_halves == 2 && dh == 1)) && (
                k_blk == 0 || k_blk == 1) && 0 <= dp < 4 && pc == mma_s2_swz_pc(
                    s2_pc,
                    dh,
                    k_blk,
                    dp,
                ) + 6 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::LdMatrixX4B16 { dst_r4: vb4, addr_r: lsc[8], trans: true },
                }),
                MmaS2Kind::MmaS2 { dh, k_blk, dp, panel } => {
                    let a4 = [
                        lsc[4 * k_blk],
                        lsc[4 * k_blk + 1],
                        lsc[4 * k_blk + 2],
                        lsc[4 * k_blk + 3],
                    ];
                    let b_r2 = if panel == 0 {
                        [lsc[8], lsc[9]]
                    } else {
                        [lsc[10], lsc[11]]
                    };
                    let b0 = 4 * (dh * 8 + dp * 2 + panel);
                    let d4 = [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]];
                    (dh == 0 || (d_halves == 2 && dh == 1)) && (k_blk == 0 || k_blk == 1) && 0 <= dp
                        < 4 && (panel == 0 || panel == 1) && pc == mma_s2_mma_pc(
                        s2_pc,
                        dh,
                        k_blk,
                        dp,
                        panel,
                    ) && b0 + 3 < o.len() && lines[pc] == (FlatPtxLine::Inst {
                        inst: KernelInst::MmaSyncBf16M16N8K16 {
                            d_f4: d4,
                            a_r4: a4,
                            b_r2,
                            c_f4: d4,
                        },
                    })
                },
                MmaS2Kind::ArriveCe => pc == ctx.plan.pcs.arrive_ce_pc as int && lines[pc] == (
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArrive {
                        target: MbarTarget::AddrReg { addr: lsc[15] },
                    },
                }),
            }
        }),
{
    hide(swizzled_xor128b_at);
    lemma_mma_ctx_facts(ctx);
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let d_halves = ctx.geo().d_halves as int;
    match mma_classify_s2(s2_pc, d_halves, pc) {
        MmaS2Kind::ArriveCe | MmaS2Kind::AddVh | MmaS2Kind::AddVRow { .. } => {
            lemma_mma_s2_hdr_inst(ctx, pc);
        },
        MmaS2Kind::AddVCol { dh, k_blk, dp }
        | MmaS2Kind::SwzV { dh, k_blk, dp, .. }
        | MmaS2Kind::LdV { dh, k_blk, dp }
        | MmaS2Kind::MmaS2 { dh, k_blk, dp, .. } => {
            lemma_mma_s2_dp_block(ctx, dh, k_blk, dp);
        },
    }
}

/// Lean Stage-2 `MmaSyncBf16M16N8K16` instruction lookup (ZERO `swizzled_xor128b_at`/classifier bloat).
pub proof fn lemma_mma_s2_mma_inst(ctx: TcCtaCtx, dh: int, k_blk: int, dp: int, panel: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        (dh == 0 || (ctx.geo().d_halves == 2 && dh == 1)) && (k_blk == 0 || k_blk == 1) && 0 <= dp
            < 4 && (panel == 0 || panel == 1),
    ensures
        ({
            let lsc = ctx.plan.lp.lsc@;
            let o = ctx.plan.regs.o_regs@;
            let a4 = [lsc[4 * k_blk], lsc[4 * k_blk + 1], lsc[4 * k_blk + 2], lsc[4 * k_blk + 3]];
            let b_r2 = if panel == 0 {
                [lsc[8], lsc[9]]
            } else {
                [lsc[10], lsc[11]]
            };
            let b0 = 4 * (dh * 8 + dp * 2 + panel);
            let d4 = [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]];
            let pc = mma_s2_mma_pc(ctx.plan.pcs.stage2_pc as int, dh, k_blk, dp, panel);
            0 <= pc < ctx.lines().len() && b0 + 3 < o.len() && ctx.lines()[pc] == (
            FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4: d4, a_r4: a4, b_r2, c_f4: d4 },
            })
        }),
{
    hide(swizzled_xor128b_at);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s2_dp_block(ctx, dh, k_blk, dp);
}

/// Exact `line_in_scope` classification for every Blackwell Stage-2 PC.
pub proof fn lemma_mma_s2_line_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        mma_in_s2(ctx.plan.pcs, pc),
    ensures
        pc < ctx.lines().len(),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) <==> mma_s2_is_warp(
            mma_classify_s2(ctx.plan.pcs.stage2_pc as int, ctx.geo().d_halves as int, pc as int),
        ),
        !(ctx.lines()[pc as int] is Ret),
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
{
    lemma_mma_s2_inst(ctx, pc as int);
}

} // verus!
