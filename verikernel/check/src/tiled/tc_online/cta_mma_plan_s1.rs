//! Blackwell Stage-1 instruction extraction and line-scope helpers.
use super::cta_ctx::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_plan_s2::*;
use super::plan_epi::*;
use super::plan_extract::*;
use super::plan_loop_shared::*;
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated Stage-1 sub-clause extraction for one concrete `(dh, ks)` block.
pub proof fn lemma_mma_s1_ks_block(ctx: TcCtaCtx, dh: int, ks: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        dh == 0 || (ctx.geo().d_halves == 2 && dh == 1),
        0 <= ks < 4,
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let s = lp.s_regs@;
            let a4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
            let b4 = [lsc[4], lsc[5], lsc[6], lsc[7]];
            let s1_pc = ctx.plan.pcs.stage1_pc as int;
            let q_h = if dh == 0 {
                regs.arena_base
            } else {
                lsc[8]
            };
            let k_h = if dh == 0 {
                lsc[13]
            } else {
                lsc[9]
            };
            let p = mma_s1_ks_pc(s1_pc, dh, ks);
            let col_k = if ks == 0 {
                regs.col_lane
            } else {
                lsc[11]
            };
            let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
            let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
            let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
            &&& (ks > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[11],
                    lhs_r: regs.col_lane,
                    rhs_u32: U32Operand::Imm { val: (ks * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(
                lines,
                q_swz,
                lsc[12],
                lsc[4],
                lsc[5],
                q_h,
                regs.warp_row->Some_0,
                col_k,
            )
            &&& lines[q_swz + 6] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4: a4, addr_r: lsc[12], trans: false },
            })
            &&& swizzled_xor128b_at(lines, bp0, lsc[12], lsc[4], lsc[5], k_h, regs.lane_lo16, col_k)
            &&& lines[bp0 + 6] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4: b4, addr_r: lsc[12], trans: false },
            })
            &&& lines[bp0 + 7] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: [s[0], s[1], s[2], s[3]],
                    a_r4: a4,
                    b_r2: [lsc[4], lsc[6]],
                    c_f4: [s[0], s[1], s[2], s[3]],
                },
            })
            &&& lines[bp0 + 8] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: [s[4], s[5], s[6], s[7]],
                    a_r4: a4,
                    b_r2: [lsc[5], lsc[7]],
                    c_f4: [s[4], s[5], s[6], s[7]],
                },
            })
            &&& lines[bp1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[10],
                    lhs_r: regs.lane_lo16,
                    rhs_u32: U32Operand::Imm { val: 16 },
                },
            })
            &&& swizzled_xor128b_at(lines, bp1 + 1, lsc[12], lsc[4], lsc[5], k_h, lsc[10], col_k)
            &&& lines[bp1 + 7] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4: b4, addr_r: lsc[12], trans: false },
            })
            &&& lines[bp1 + 8] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: [s[8], s[9], s[10], s[11]],
                    a_r4: a4,
                    b_r2: [lsc[4], lsc[6]],
                    c_f4: [s[8], s[9], s[10], s[11]],
                },
            })
            &&& lines[bp1 + 9] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 {
                    d_f4: [s[12], s[13], s[14], s[15]],
                    a_r4: a4,
                    b_r2: [lsc[5], lsc[7]],
                    c_f4: [s[12], s[13], s[14], s[15]],
                },
            })
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_mma_loop_valid);
    let _ = mma_s1_ks_off(ks);
    let lines = ctx.lines();
    let lsc = ctx.plan.lp.lsc@;
    let s = ctx.plan.lp.s_regs@;
    let a4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let b4 = [lsc[4], lsc[5], lsc[6], lsc[7]];
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
    let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
    let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
    lemma_ldm4_exact(lines, q_swz + 6, a4, lsc[12], false);
    lemma_ldm4_exact(lines, bp0 + 6, b4, lsc[12], false);
    lemma_mma_sync_exact(lines, bp0 + 7, [s[0], s[1], s[2], s[3]], a4, [lsc[4], lsc[6]]);
    lemma_mma_sync_exact(lines, bp0 + 8, [s[4], s[5], s[6], s[7]], a4, [lsc[5], lsc[7]]);
    lemma_ldm4_exact(lines, bp1 + 7, b4, lsc[12], false);
    lemma_mma_sync_exact(lines, bp1 + 8, [s[8], s[9], s[10], s[11]], a4, [lsc[4], lsc[6]]);
    lemma_mma_sync_exact(lines, bp1 + 9, [s[12], s[13], s[14], s[15]], a4, [lsc[5], lsc[7]]);
}

/// Isolated Stage-1 header instructions (`ZeroS`, `AddQh`, `AddKh`).
#[verifier::rlimit(40)]
pub proof fn lemma_mma_s1_hdr_inst(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= pc,
        mma_in_s1(ctx.plan.pcs, pc as nat),
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let s1_pc = ctx.plan.pcs.stage1_pc as int;
            let d_halves = ctx.geo().d_halves as int;
            &&& (pc < s1_pc + 16 ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: lp.s_regs@[pc - s1_pc],
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }))
            &&& (d_halves == 2 && pc == s1_pc + 123 ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[8],
                    lhs_r: regs.arena_base,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }))
            &&& (d_halves == 2 && pc == s1_pc + 124 ==> lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[9],
                    lhs_r: lsc[13],
                    rhs_u32: U32Operand::Imm { val: 4096 },
                },
            }))
        }),
{
    hide(tc_loop_bounds_valid);
    hide(tc_loop_prefetch_valid);
    hide(tc_loop_wait_full_valid);
    hide(tc_local_max_valid);
    hide(tc_max_and_rescale_valid);
    hide(tc_sum_and_pack_valid);
    hide(mma_stage2_valid);
    hide(tc_loop_advance_valid);
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(mma_sync_at);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(tc_mma_loop_valid);
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    if pc < s1_pc + 16 {
        assert(ctx.lines()[s1_pc + (pc - s1_pc)] == ctx.lines()[pc]);
    }
}

/// Extract exact Stage-1 instruction or micro-sequence pattern at `pc`.
pub proof fn lemma_mma_s1_inst(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= pc,
        mma_in_s1(ctx.plan.pcs, pc as nat),
    ensures
        ({
            let lines = ctx.lines();
            let regs = &ctx.plan.regs;
            let lp = &ctx.plan.lp;
            let lsc = lp.lsc@;
            let s = lp.s_regs@;
            let a4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
            let b4 = [lsc[4], lsc[5], lsc[6], lsc[7]];
            let s1_pc = ctx.plan.pcs.stage1_pc as int;
            let d_halves = ctx.geo().d_halves as int;
            &&& 0 <= pc < lines.len()
            &&& match mma_classify_s1(s1_pc, d_halves, pc) {
                MmaS1Kind::ZeroS { idx } => 0 <= idx < 16 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: s[idx],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                }),
                MmaS1Kind::AddQh => d_halves == 2 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[8],
                        lhs_r: regs.arena_base,
                        rhs_u32: U32Operand::Imm { val: 8192 },
                    },
                }),
                MmaS1Kind::AddKh => d_halves == 2 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[9],
                        lhs_r: lsc[13],
                        rhs_u32: U32Operand::Imm { val: 4096 },
                    },
                }),
                MmaS1Kind::AddCol { dh, ks } => (dh == 0 || (d_halves == 2 && dh == 1)) && 1 <= ks
                    < 4 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[11],
                        lhs_r: regs.col_lane,
                        rhs_u32: U32Operand::Imm { val: (ks * 32) as u32 },
                    },
                }),
                MmaS1Kind::SwzQ { dh, ks, step } => {
                    let q_h = if dh == 0 {
                        regs.arena_base
                    } else {
                        lsc[8]
                    };
                    let col_k = if ks == 0 {
                        regs.col_lane
                    } else {
                        lsc[11]
                    };
                    let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
                    (dh == 0 || (d_halves == 2 && dh == 1)) && 0 <= ks < 4 && 0 <= step < 6 && pc
                        == q_swz + step && swizzled_xor128b_at(
                        lines,
                        q_swz,
                        lsc[12],
                        lsc[4],
                        lsc[5],
                        q_h,
                        regs.warp_row->Some_0,
                        col_k,
                    )
                },
                MmaS1Kind::LdQ { dh, ks } => (dh == 0 || (d_halves == 2 && dh == 1)) && 0 <= ks < 4
                    && pc == mma_s1_q_swz_pc(s1_pc, dh, ks) + 6 && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::LdMatrixX4B16 { dst_r4: a4, addr_r: lsc[12], trans: false },
                }),
                MmaS1Kind::SwzK { dh, ks, half_k, step } => {
                    let k_h = if dh == 0 {
                        lsc[13]
                    } else {
                        lsc[9]
                    };
                    let col_k = if ks == 0 {
                        regs.col_lane
                    } else {
                        lsc[11]
                    };
                    let row_r = if half_k == 0 {
                        regs.lane_lo16
                    } else {
                        lsc[10]
                    };
                    let k_swz = if half_k == 0 {
                        mma_s1_bp0_pc(s1_pc, dh, ks)
                    } else {
                        mma_s1_bp1_pc(s1_pc, dh, ks) + 1
                    };
                    (dh == 0 || (d_halves == 2 && dh == 1)) && 0 <= ks < 4 && (half_k == 0 || half_k
                        == 1) && 0 <= step < 6 && pc == k_swz + step && swizzled_xor128b_at(
                        lines,
                        k_swz,
                        lsc[12],
                        lsc[4],
                        lsc[5],
                        k_h,
                        row_r,
                        col_k,
                    )
                },
                MmaS1Kind::AddKRow { dh, ks } => (dh == 0 || (d_halves == 2 && dh == 1)) && 0 <= ks
                    < 4 && pc == mma_s1_bp1_pc(s1_pc, dh, ks) && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: lsc[10],
                        lhs_r: regs.lane_lo16,
                        rhs_u32: U32Operand::Imm { val: 16 },
                    },
                }),
                MmaS1Kind::LdK { dh, ks, half_k } => (dh == 0 || (d_halves == 2 && dh == 1)) && 0
                    <= ks < 4 && (half_k == 0 || half_k == 1) && pc == (if half_k == 0 {
                    mma_s1_bp0_pc(s1_pc, dh, ks) + 6
                } else {
                    mma_s1_bp1_pc(s1_pc, dh, ks) + 7
                }) && lines[pc] == (FlatPtxLine::Inst {
                    inst: KernelInst::LdMatrixX4B16 { dst_r4: b4, addr_r: lsc[12], trans: false },
                }),
                MmaS1Kind::MmaS1 { dh, ks, panel } => {
                    let p0 = 4 * panel;
                    let d4 = [s[p0], s[p0 + 1], s[p0 + 2], s[p0 + 3]];
                    let b_r2 = if panel % 2 == 0 {
                        [lsc[4], lsc[6]]
                    } else {
                        [lsc[5], lsc[7]]
                    };
                    (dh == 0 || (d_halves == 2 && dh == 1)) && 0 <= ks < 4 && 0 <= panel < 4 && pc
                        == mma_s1_mma_pc(s1_pc, dh, ks, panel) && lines[pc] == (FlatPtxLine::Inst {
                        inst: KernelInst::MmaSyncBf16M16N8K16 {
                            d_f4: d4,
                            a_r4: a4,
                            b_r2,
                            c_f4: d4,
                        },
                    })
                },
            }
        }),
{
    hide(swizzled_xor128b_at);
    lemma_mma_ctx_facts(ctx);
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let d_halves = ctx.geo().d_halves as int;
    match mma_classify_s1(s1_pc, d_halves, pc) {
        MmaS1Kind::ZeroS { .. } | MmaS1Kind::AddQh | MmaS1Kind::AddKh => {
            lemma_mma_s1_hdr_inst(ctx, pc);
        },
        MmaS1Kind::AddCol { dh, ks }
        | MmaS1Kind::SwzQ { dh, ks, .. }
        | MmaS1Kind::LdQ { dh, ks }
        | MmaS1Kind::SwzK { dh, ks, .. }
        | MmaS1Kind::AddKRow { dh, ks }
        | MmaS1Kind::LdK { dh, ks, .. }
        | MmaS1Kind::MmaS1 { dh, ks, .. } => {
            lemma_mma_s1_ks_block(ctx, dh, ks);
        },
    }
}

/// Lean Stage-1 `MmaSyncBf16M16N8K16` instruction lookup (ZERO `swizzled_xor128b_at`/classifier bloat).
pub proof fn lemma_mma_s1_mma_inst(ctx: TcCtaCtx, dh: int, ks: int, panel: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        (dh == 0 || (ctx.geo().d_halves == 2 && dh == 1)) && 0 <= ks < 4 && 0 <= panel < 4,
    ensures
        ({
            let lsc = ctx.plan.lp.lsc@;
            let s = ctx.plan.lp.s_regs@;
            let p0 = 4 * panel;
            let d4 = [s[p0], s[p0 + 1], s[p0 + 2], s[p0 + 3]];
            let a4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
            let b_r2 = if panel % 2 == 0 {
                [lsc[4], lsc[6]]
            } else {
                [lsc[5], lsc[7]]
            };
            let pc = mma_s1_mma_pc(ctx.plan.pcs.stage1_pc as int, dh, ks, panel);
            0 <= pc < ctx.lines().len() && ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4: d4, a_r4: a4, b_r2, c_f4: d4 },
            })
        }),
{
    hide(swizzled_xor128b_at);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s1_ks_block(ctx, dh, ks);
}

/// Exact `line_in_scope` classification for every Blackwell Stage-1 PC.
pub proof fn lemma_mma_s1_line_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        mma_in_s1(ctx.plan.pcs, pc),
    ensures
        pc < ctx.lines().len(),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) <==> mma_s1_is_warp(
            mma_classify_s1(ctx.plan.pcs.stage1_pc as int, ctx.geo().d_halves as int, pc as int),
        ),
        !(ctx.lines()[pc as int] is Ret),
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
{
    lemma_mma_s1_inst(ctx, pc as int);
}

} // verus!
