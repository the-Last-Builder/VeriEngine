//! Warp MMA instruction, load, and per-stage block matchers.
use super::plan_mma::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

fn match_mma_inst(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    d: [RegF32; 4],
    a: [Reg32; 4],
    b: [Reg32; 2],
) -> (ok: bool)
    ensures
        ok ==> mma_sync_at(lines@, pc as int, d, a, b),
{
    if pc >= lines.len() {
        return false;
    }
    let FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } } =
        &lines[pc] else {
        return false;
    };
    let ok = d_f4[0].id == d[0].id && d_f4[1].id == d[1].id && d_f4[2].id == d[2].id && d_f4[3].id
        == d[3].id && c_f4[0].id == d[0].id && c_f4[1].id == d[1].id && c_f4[2].id == d[2].id
        && c_f4[3].id == d[3].id && a_r4[0].id == a[0].id && a_r4[1].id == a[1].id && a_r4[2].id
        == a[2].id && a_r4[3].id == a[3].id && b_r2[0].id == b[0].id && b_r2[1].id == b[1].id;
    proof {
        if ok {
            assert(d_f4@ =~= d@ && c_f4@ =~= d@ && a_r4@ =~= a@ && b_r2@ =~= b@);
        }
    }
    ok
}

fn match_ldm4(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    dst: [Reg32; 4],
    addr: Reg32,
    trans: bool,
) -> (ok: bool)
    ensures
        ok ==> ldm4_at(lines@, pc as int, dst, addr, trans),
{
    if pc >= lines.len() {
        return false;
    }
    let FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: tr } } =
        &lines[pc] else {
        return false;
    };
    let ok = *tr == trans && addr_r.id == addr.id && dst_r4[0].id == dst[0].id && dst_r4[1].id
        == dst[1].id && dst_r4[2].id == dst[2].id && dst_r4[3].id == dst[3].id;
    proof {
        if ok {
            assert(dst_r4@ =~= dst@);
        }
    }
    ok
}

pub(super) fn match_mma_s1_half(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    dh: usize,
    pc: usize,
) -> (ok: bool)
    requires
        dh == 0 || dh == 1,
    ensures
        ok ==> mma_s1_half_valid(lines@, regs, lp, dh as int, pc as int),
{
    let Some(wr) = regs.warp_row else {
        return false;
    };
    let need: usize = if dh == 0 {
        107
    } else {
        109
    };
    if lp.lsc.len() != 16 || lp.s_regs.len() != 16 || pc > lines.len() || lines.len() - pc < need {
        return false;
    }
    let lsc = &lp.lsc;
    let a4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let b4 = [lsc[4], lsc[5], lsc[6], lsc[7]];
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
    if dh == 1 {
        let ok_d =
            matches!(&lines[pc], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8192 } } }
                if dst_r.id == lsc[8].id && lhs_r.id == regs.arena_base.id)
            && matches!(&lines[pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 4096 } } }
                if dst_r.id == lsc[9].id && lhs_r.id == lsc[13].id);
        if !ok_d {
            return false;
        }
    }
    let ks_base = if dh == 0 {
        pc
    } else {
        pc + 2
    };
    let s = &lp.s_regs;
    let mut ks: usize = 0;
    while ks < 4
        invariant
            ks <= 4,
            lsc@.len() == 16,
            s@.len() == 16,
            regs.warp_row == Some(wr),
            a4 == [lsc@[0], lsc@[1], lsc@[2], lsc@[3]],
            b4 == [lsc@[4], lsc@[5], lsc@[6], lsc@[7]],
            q_h == (if dh == 0 {
                regs.arena_base
            } else {
                lsc@[8]
            }),
            k_h == (if dh == 0 {
                lsc@[13]
            } else {
                lsc@[9]
            }),
            ks_base as int + 107 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger mma_s1_ks_off(k)]
                0 <= k < ks as int ==> {
                    let p = ks_base as int + mma_s1_ks_off(k);
                    let col_k = if k == 0 {
                        regs.col_lane
                    } else {
                        lsc@[11]
                    };
                    let q_swz = if k == 0 {
                        p
                    } else {
                        p + 1
                    };
                    let bp0 = q_swz + 7;
                    let bp1 = bp0 + 9;
                    &&& (k > 0 ==> lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[11],
                            lhs_r: regs.col_lane,
                            rhs_u32: U32Operand::Imm { val: (k * 32) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        q_swz,
                        lsc@[12],
                        lsc@[4],
                        lsc@[5],
                        q_h,
                        wr,
                        col_k,
                    )
                    &&& ldm4_at(lines@, q_swz + 6, a4, lsc@[12], false)
                    &&& swizzled_xor128b_at(
                        lines@,
                        bp0,
                        lsc@[12],
                        lsc@[4],
                        lsc@[5],
                        k_h,
                        regs.lane_lo16,
                        col_k,
                    )
                    &&& ldm4_at(lines@, bp0 + 6, b4, lsc@[12], false)
                    &&& mma_sync_at(
                        lines@,
                        bp0 + 7,
                        [s@[0], s@[1], s@[2], s@[3]],
                        a4,
                        [lsc@[4], lsc@[6]],
                    )
                    &&& mma_sync_at(
                        lines@,
                        bp0 + 8,
                        [s@[4], s@[5], s@[6], s@[7]],
                        a4,
                        [lsc@[5], lsc@[7]],
                    )
                    &&& lines@[bp1] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[10],
                            lhs_r: regs.lane_lo16,
                            rhs_u32: U32Operand::Imm { val: 16 },
                        },
                    })
                    &&& swizzled_xor128b_at(
                        lines@,
                        bp1 + 1,
                        lsc@[12],
                        lsc@[4],
                        lsc@[5],
                        k_h,
                        lsc@[10],
                        col_k,
                    )
                    &&& ldm4_at(lines@, bp1 + 7, b4, lsc@[12], false)
                    &&& mma_sync_at(
                        lines@,
                        bp1 + 8,
                        [s@[8], s@[9], s@[10], s@[11]],
                        a4,
                        [lsc@[4], lsc@[6]],
                    )
                    &&& mma_sync_at(
                        lines@,
                        bp1 + 9,
                        [s@[12], s@[13], s@[14], s@[15]],
                        a4,
                        [lsc@[5], lsc@[7]],
                    )
                },
        decreases 4 - ks,
    {
        let off: usize = if ks == 0 {
            0
        } else {
            26 + 27 * (ks - 1)
        };
        let p = ks_base + off;
        let col_k = if ks == 0 {
            regs.col_lane
        } else {
            lsc[11]
        };
        let q_swz = if ks == 0 {
            p
        } else {
            p + 1
        };
        let bp0 = q_swz + 7;
        let bp1 = bp0 + 9;
        let ok = (ks == 0
            || matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[11].id && lhs_r.id == regs.col_lane.id && *val == (ks as u32) * 32))
            && match_swizzled_xor128b(lines, q_swz, lsc[12], lsc[4], lsc[5], q_h, wr, col_k)
            && match_ldm4(lines, q_swz + 6, a4, lsc[12], false) && match_swizzled_xor128b(
            lines,
            bp0,
            lsc[12],
            lsc[4],
            lsc[5],
            k_h,
            regs.lane_lo16,
            col_k,
        ) && match_ldm4(lines, bp0 + 6, b4, lsc[12], false) && match_mma_inst(
            lines,
            bp0 + 7,
            [s[0], s[1], s[2], s[3]],
            a4,
            [lsc[4], lsc[6]],
        ) && match_mma_inst(lines, bp0 + 8, [s[4], s[5], s[6], s[7]], a4, [lsc[5], lsc[7]])
            && matches!(&lines[bp1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 16 } } }
                if dst_r.id == lsc[10].id && lhs_r.id == regs.lane_lo16.id)
            && match_swizzled_xor128b(lines, bp1 + 1, lsc[12], lsc[4], lsc[5], k_h, lsc[10], col_k)
            && match_ldm4(lines, bp1 + 7, b4, lsc[12], false) && match_mma_inst(
            lines,
            bp1 + 8,
            [s[8], s[9], s[10], s[11]],
            a4,
            [lsc[4], lsc[6]],
        ) && match_mma_inst(lines, bp1 + 9, [s[12], s[13], s[14], s[15]], a4, [lsc[5], lsc[7]]);
        if !ok {
            return false;
        }
        ks += 1;
    }
    true
}

pub(super) fn match_mma_s2_kblk(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    dh: usize,
    k_blk: usize,
    v_h: Reg32,
    pc: usize,
) -> (ok: bool)
    requires
        dh == 0 || dh == 1,
        k_blk == 0 || k_blk == 1,
    ensures
        ok ==> mma_s2_kblk_valid(lines@, regs, lp, dh as int, k_blk as int, v_h, pc as int),
{
    let need: usize = if k_blk == 0 {
        39
    } else {
        40
    };
    if lp.lsc.len() != 16 || regs.o_regs.len() < (dh + 1) * 32 || pc > lines.len() || lines.len()
        - pc < need {
        return false;
    }
    let lsc = &lp.lsc;
    let a4 = [lsc[4 * k_blk], lsc[4 * k_blk + 1], lsc[4 * k_blk + 2], lsc[4 * k_blk + 3]];
    let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
    let r_v = if k_blk == 0 {
        regs.lane_lo16
    } else {
        lsc[13]
    };
    if k_blk == 1 {
        let ok_r =
            matches!(&lines[pc], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 16 } } }
            if dst_r.id == lsc[13].id && lhs_r.id == regs.lane_lo16.id);
        if !ok_r {
            return false;
        }
    }
    let dp_base = if k_blk == 0 {
        pc
    } else {
        pc + 1
    };
    let o = &regs.o_regs;
    let mut dp: usize = 0;
    while dp < 4
        invariant
            dp <= 4,
            dh == 0 || dh == 1,
            k_blk == 0 || k_blk == 1,
            lsc@.len() == 16,
            o@.len() >= (dh + 1) * 32,
            a4 == [
                lsc@[4 * k_blk as int],
                lsc@[4 * k_blk as int + 1],
                lsc@[4 * k_blk as int + 2],
                lsc@[4 * k_blk as int + 3],
            ],
            vb4 == [lsc@[8], lsc@[9], lsc@[10], lsc@[11]],
            r_v == (if k_blk == 0 {
                regs.lane_lo16
            } else {
                lsc@[13]
            }),
            dp_base as int + 39 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger mma_s2_dp_off(k)]
                0 <= k < dp as int ==> {
                    let p = dp_base as int + mma_s2_dp_off(k);
                    let col_v = if k == 0 {
                        regs.col_lane
                    } else {
                        lsc@[11]
                    };
                    let swz_pc = if k == 0 {
                        p
                    } else {
                        p + 1
                    };
                    let b0 = 4 * (dh as int * 8 + k * 2);
                    let b1 = b0 + 4;
                    &&& b1 + 3 < o@.len()
                    &&& (k > 0 ==> lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[11],
                            lhs_r: regs.col_lane,
                            rhs_u32: U32Operand::Imm { val: (k * 32) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz_pc,
                        lsc@[8],
                        lsc@[9],
                        lsc@[10],
                        v_h,
                        r_v,
                        col_v,
                    )
                    &&& ldm4_at(lines@, swz_pc + 6, vb4, lsc@[8], true)
                    &&& mma_sync_at(
                        lines@,
                        swz_pc + 7,
                        [o@[b0], o@[b0 + 1], o@[b0 + 2], o@[b0 + 3]],
                        a4,
                        [lsc@[8], lsc@[9]],
                    )
                    &&& mma_sync_at(
                        lines@,
                        swz_pc + 8,
                        [o@[b1], o@[b1 + 1], o@[b1 + 2], o@[b1 + 3]],
                        a4,
                        [lsc@[10], lsc@[11]],
                    )
                },
        decreases 4 - dp,
    {
        let off: usize = if dp == 0 {
            0
        } else {
            9 + 10 * (dp - 1)
        };
        let p = dp_base + off;
        let col_v = if dp == 0 {
            regs.col_lane
        } else {
            lsc[11]
        };
        let swz_pc = if dp == 0 {
            p
        } else {
            p + 1
        };
        let b0 = 4 * (dh * 8 + dp * 2);
        let b1 = b0 + 4;
        let ok = (dp == 0
            || matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[11].id && lhs_r.id == regs.col_lane.id && *val == (dp as u32) * 32))
            && match_swizzled_xor128b(lines, swz_pc, lsc[8], lsc[9], lsc[10], v_h, r_v, col_v)
            && match_ldm4(lines, swz_pc + 6, vb4, lsc[8], true) && match_mma_inst(
            lines,
            swz_pc + 7,
            [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]],
            a4,
            [lsc[8], lsc[9]],
        ) && match_mma_inst(
            lines,
            swz_pc + 8,
            [o[b1], o[b1 + 1], o[b1 + 2], o[b1 + 3]],
            a4,
            [lsc[10], lsc[11]],
        );
        if !ok {
            return false;
        }
        dp += 1;
    }
    true
}

} // verus!
