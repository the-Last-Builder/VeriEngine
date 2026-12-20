//! Instruction decoding and scratch registers for the shared output tile.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_prologue_aux::*;
use super::plan_epi::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract `[epi_st_pc ..= epi_bar1_pc]` plan & register disjointness facts (single reveal).
#[verifier::rlimit(15)]
pub proof fn lemma_epi_st_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let geo = ctx.geo();
            let regs = &ctx.plan.regs;
            let pcs = ctx.plan.pcs;
            let epi = ctx.plan.epi;
            let st = pcs.epi_st_pc as int;
            let st_total: int = if geo.d_halves == 1 {
                47
            } else {
                95
            };
            &&& pcs.epi_fence_pc as int == st + st_total
            &&& pcs.epi_bar1_pc as int == st + st_total + 1
            &&& epi_st_half_valid(ctx.lines(), regs, &epi, 0, st)
            &&& (geo.d_halves == 2 ==> epi_st_half_valid(ctx.lines(), regs, &epi, 1, st + 47))
            &&& ctx.lines()[pcs.epi_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
            &&& ctx.lines()[pcs.epi_bar1_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            })
            &&& (geo.d_halves == 2 ==> epi.blk_r.id < ctx.p.reg_r_count && !persist_r_ids(
                regs,
            ).contains(epi.blk_r.id) && epi.blk_r.id != epi.col_r.id && epi.blk_r.id != epi.lin_r.id
                && epi.blk_r.id != epi.swz_r.id && epi.blk_r.id != epi.st_addr_r.id && epi.blk_r.id
                != epi.warp_row_r.id)
            &&& (epi.col_r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                epi.col_r.id,
            )
            &&& (epi.lin_r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                epi.lin_r.id,
            )
            &&& (epi.swz_r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                epi.swz_r.id,
            )
            &&& (epi.st_addr_r.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(
                regs,
            ).contains(epi.st_addr_r.id)
            &&& epi.lin_r.id != epi.swz_r.id
            &&& epi.lin_r.id != epi.col_r.id && epi.swz_r.id != epi.col_r.id
            &&& epi.col_r.id != epi.warp_row_r.id
            &&& epi.lin_r.id != epi.warp_row_r.id && epi.swz_r.id != epi.warp_row_r.id
                && epi.st_addr_r.id != epi.warp_row_r.id
            &&& (forall|k: int|
                0 <= k < 4 ==> {
                    let vr = #[trigger] epi.v_regs[k];
                    &&& (vr.id as int) < ctx.p.reg_r_count as int && !persist_r_ids(regs).contains(
                        vr.id,
                    )
                    &&& (geo.d_halves == 2 ==> vr.id != epi.blk_r.id) && vr.id != epi.col_r.id
                        && vr.id != epi.lin_r.id
                    &&& vr.id != epi.swz_r.id && vr.id != epi.st_addr_r.id && vr.id
                        != epi.warp_row_r.id
                    &&& (forall|j: int|
                        0 <= j < 4 && j != k ==> vr.id != (#[trigger] epi.v_regs[j]).id)
                })
        }),
{
    hide(swizzled_xor128b_at);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_epilogue_valid);
    let e = ctx.plan.epi;
    lemma_epi_scratch_bounds(ctx);
    assert forall|i: int, j: int| 0 <= i < 4 && 0 <= j < 4 && i != j implies (
    #[trigger] e.v_regs[i]).id != (#[trigger] e.v_regs[j]).id by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
        assert(j == 0 || j == 1 || j == 2 || j == 3);
    }
}

proof fn lemma_epi_scratch_bounds(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let e = ctx.plan.epi;
            let n = ctx.p.reg_r_count;
            &&& e.lin_r.id < n && e.swz_r.id < n && e.st_addr_r.id < n && e.col_r.id < n
            &&& (ctx.geo().d_halves == 2 ==> e.blk_r.id < n)
            &&& forall|k: int| 0 <= k < 4 ==> (#[trigger] e.v_regs[k]).id < n
        }),
{
    hide(swizzled_xor128b_at);
    hide(stm4_at);
    lemma_epi_layout(ctx);

    reveal(tc_epilogue_valid);
    let p = ctx.plan.pcs.epi_st_pc as int;
    let e = ctx.plan.epi;
    assert(epi_chunk_off(0) == 0 && epi_chunk_off(1) == 11);
    assert(e.lin_r.id < ctx.p.reg_r_count && e.swz_r.id < ctx.p.reg_r_count && e.st_addr_r.id
        < ctx.p.reg_r_count) by {
        reveal(swizzled_xor128b_at);
        lemma_epi_lines(ctx);
        let l = ctx.lines();
        assert(l[p + 4] is Inst && l[p + 5] is Inst && l[p + 9] is Inst);
    }
    lemma_epi_lines(ctx);
    assert(ctx.lines()[p + 15] is Inst);
    assert(e.col_r.id < ctx.p.reg_r_count);
    if ctx.geo().d_halves == 2 {
        assert(ctx.lines()[p + 47] is Inst);
        assert(e.blk_r.id < ctx.p.reg_r_count);
    }
    assert forall|k: int| 0 <= k < 4 implies (#[trigger] e.v_regs[k]).id < ctx.p.reg_r_count by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
        if k == 0 {
            assert(ctx.lines()[p] is Inst);
        } else if k == 1 {
            assert(ctx.lines()[p + 1] is Inst);
        } else if k == 2 {
            assert(ctx.lines()[p + 2] is Inst);
        } else {
            assert(ctx.lines()[p + 3] is Inst);
        }
    }
}

pub open spec fn epi_st_ord(ctx: TcCtaCtx, pc: nat) -> int {
    (pc as int - ctx.plan.pcs.epi_st_pc as int + 1) / 12
}

pub open spec fn epi_st_swz(ctx: TcCtaCtx, ord: int) -> int {
    ctx.plan.pcs.epi_st_pc as int + 12 * ord + 4
}

pub open spec fn epi_st_sub(ctx: TcCtaCtx, pc: nat) -> int {
    let ord = epi_st_ord(ctx, pc);
    pc as int - epi_st_swz(ctx, ord) + (if ord % 4 == 0 {
        4int
    } else {
        5int
    })
}

proof fn lemma_epi_chunk(ctx: TcCtaCtx, dh: int, c: int, sub: int)
    requires
        0 <= dh < 2,
        0 <= c < 4,
        epi_st_half_valid(
            ctx.lines(),
            &ctx.plan.regs,
            &ctx.plan.epi,
            dh,
            ctx.plan.pcs.epi_st_pc as int + 47 * dh,
        ),
    ensures
        ({
            let e = ctx.plan.epi;
            let r = ctx.plan.regs;
            let p = ctx.plan.pcs.epi_st_pc as int + 48 * dh + epi_chunk_off(c);
            let sw = p + (if c == 0 {
                4int
            } else {
                5int
            });
            let oi = (dh * 4 + c) * 8 + 2 * sub;
            let ln = ctx.lines()[p + sub];
            &&& (dh == 1 && c == 0 && sub == -1 ==> ln == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: e.blk_r,
                    lhs_r: r.q_wg_smem,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }))
            &&& (0 <= sub < 4 ==> oi + 1 < r.o_regs@.len() && ln == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: e.v_regs[sub],
                    hi_f: r.o_regs@[oi + 1],
                    lo_f: r.o_regs@[oi],
                },
            }))
            &&& (c > 0 && sub == 4 ==> ln == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: e.col_r,
                    lhs_r: r.col_lane,
                    rhs_u32: U32Operand::Imm { val: (c * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(
                ctx.lines(),
                sw,
                e.st_addr_r,
                e.lin_r,
                e.swz_r,
                if dh == 0 {
                    r.q_wg_smem
                } else {
                    e.blk_r
                },
                e.warp_row_r,
                if c == 0 {
                    r.col_lane
                } else {
                    e.col_r
                },
            )
            &&& stm4_at(ctx.lines(), sw + 6, e.st_addr_r, e.v_regs, false)
        }),
{
    hide(swizzled_xor128b_at);
    hide(stm4_at);
    let p = ctx.plan.pcs.epi_st_pc as int + 48 * dh + epi_chunk_off(c);
    assert(ctx.plan.pcs.epi_st_pc as int + 47 * dh + (if dh == 0 {
        0int
    } else {
        1int
    }) + epi_chunk_off(c) == p);
    assert(ctx.lines()[p] is Inst);
    if 0 <= sub < 4 {
        assert(sub == 0 || sub == 1 || sub == 2 || sub == 3);
    }
}

pub proof fn lemma_epi_swizzle_line(ctx: TcCtaCtx, ord: int, pc: nat)
    requires
        ({
            let sw = epi_st_swz(ctx, ord);
            let e = ctx.plan.epi;
            let r = ctx.plan.regs;
            &&& sw <= pc < sw + 6
            &&& swizzled_xor128b_at(
                ctx.lines(),
                sw,
                e.st_addr_r,
                e.lin_r,
                e.swz_r,
                if ord / 4 == 0 {
                    r.q_wg_smem
                } else {
                    e.blk_r
                },
                e.warp_row_r,
                if ord % 4 == 0 {
                    r.col_lane
                } else {
                    e.col_r
                },
            )
        }),
    ensures
        ctx.lines()[pc as int] is Inst,
        !(ctx.lines()[pc as int]->Inst_inst is StMatrixX4B16),
        !(ctx.lines()[pc as int]->Inst_inst is BulkWaitGroup),
        forall|scope: CollectiveScope| !#[trigger] line_in_scope(ctx.lines()[pc as int], scope),
{
    let sw = epi_st_swz(ctx, ord);
    assert(pc == sw || pc == sw + 1 || pc == sw + 2 || pc == sw + 3 || pc == sw + 4 || pc == sw
        + 5);
}

pub proof fn lemma_epi_st_decode(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.plan.pcs.epi_st_pc as nat <= pc < ctx.plan.pcs.epi_fence_pc as nat,
    ensures
        ({
            let ord = epi_st_ord(ctx, pc);
            let sw = epi_st_swz(ctx, ord);
            let sub = epi_st_sub(ctx, pc);
            let dh = ord / 4;
            let c = ord % 4;
            let k = pc as int - sw;
            let epi = ctx.plan.epi;
            let r = ctx.plan.regs;
            let ln = ctx.lines()[pc as int];
            &&& 0 <= ord < 4 * ctx.geo().d_halves
            &&& -1 <= sub && k <= 6
            &&& ln is Inst
            &&& (sub == -1 ==> ord == 4 && ln == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: epi.blk_r,
                    lhs_r: r.q_wg_smem,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }))
            &&& (0 <= sub < 4 ==> {
                let oi = ord * 8 + 2 * sub;
                &&& oi + 1 < r.o_regs@.len()
                &&& ln == (FlatPtxLine::Inst {
                    inst: KernelInst::CvtRnBf16x2F32 {
                        dst_r: epi.v_regs[sub],
                        hi_f: r.o_regs@[oi + 1],
                        lo_f: r.o_regs@[oi],
                    },
                })
            })
            &&& (4 <= sub && k < 0 ==> c > 0 && sub == 4 && ln == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: epi.col_r,
                    lhs_r: r.col_lane,
                    rhs_u32: U32Operand::Imm { val: (c * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(
                ctx.lines(),
                sw,
                epi.st_addr_r,
                epi.lin_r,
                epi.swz_r,
                if dh == 0 {
                    r.q_wg_smem
                } else {
                    epi.blk_r
                },
                epi.warp_row_r,
                if c == 0 {
                    r.col_lane
                } else {
                    epi.col_r
                },
            )
            &&& epi_pc_is_warp(ctx, pc) == (k == 6)
            &&& (k == 6 ==> ln == (FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 {
                    addr_r: epi.st_addr_r,
                    vals_r4: epi.v_regs,
                    trans: false,
                },
            }))
            &&& (k != 6 ==> !(ln->Inst_inst is StMatrixX4B16))
        }),
{
    hide(epi_st_half_valid);
    hide(epi_tma_stores_valid);
    hide(swizzled_xor128b_at);
    lemma_epi_layout(ctx);
    reveal(tc_epilogue_valid);
    lemma_prologue_geo_facts(ctx);
    let ord = epi_st_ord(ctx, pc);
    assert(0 <= ord < 4 * ctx.geo().d_halves);
    let c = ord % 4;
    let dh = ord / 4;
    let p = ctx.plan.pcs.epi_st_pc as int + 48 * dh + epi_chunk_off(c);
    let sw = epi_st_swz(ctx, ord);
    let sub = epi_st_sub(ctx, pc);
    let epi = ctx.plan.epi;
    let r = ctx.plan.regs;
    assert(dh == 0 || dh == 1);
    assert(pc == p + sub);
    assert(sw == p + (if c == 0 {
        4int
    } else {
        5int
    }));
    assert(-1 <= sub && pc <= sw + 6);
    if sub == -1 {
        assert(ord == 4 && pc == ctx.plan.pcs.epi_st_pc + 47);
    }
    assert(ord == dh * 4 + c);
    lemma_epi_chunk(ctx, dh, c, sub);
    if pc == sw + 6 {
        assert(stm4_at(ctx.lines(), pc as int, epi.st_addr_r, epi.v_regs, false));
        let a = ctx.lines()[pc as int]->Inst_inst->StMatrixX4B16_vals_r4;
        assert(a@ == epi.v_regs@);
        assert(a =~= epi.v_regs);
    } else if pc >= sw {
        lemma_epi_swizzle_line(ctx, ord, pc);
    } else if 0 <= sub < 4 {
        assert(ctx.lines()[p + sub]->Inst_inst is CvtRnBf16x2F32);
    } else if sub == 4 {
        assert(c > 0);
    }
}

} // verus!
