//! Executable O(N) Hopper (`sm_90a`) WGMMA sub-block matchers (Stage-1 SS,
//! cooperative `V -> V_T` transpose strips, guarded causal-mask blocks, Stage-2 RS).
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

pub fn match_reg_f32_seq(a: &Vec<RegF32>, b: &Vec<RegF32>) -> (ok: bool)
    ensures
        ok ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i as int ==> a@[k] == b@[k],
        decreases a.len() - i,
    {
        if a[i].id != b[i].id {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

pub fn match_wgmma_ss(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    d_regs: &Vec<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    scale_d: bool,
) -> (ok: bool)
    ensures
        ok ==> wgmma_ss_at(lines@, pc as int, d_regs@, desc_a, desc_b, scale_d),
{
    if pc >= lines.len() {
        return false;
    }
    match &lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs: dr,
                desc_a: da,
                desc_b: db,
                n_dim: 64,
                scale_d: sd,
                trans_a: false,
                trans_b: false,
            },
        } => da.id == desc_a.id && db.id == desc_b.id && *sd == scale_d && match_reg_f32_seq(
            dr,
            d_regs,
        ),
        _ => false,
    }
}

pub fn match_wgmma_rs(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    d_regs: &Vec<RegF32>,
    a_r4: [Reg32; 4],
    desc_b: Reg64,
    n_dim: u32,
) -> (ok: bool)
    ensures
        ok ==> wgmma_rs_at(lines@, pc as int, d_regs@, a_r4, desc_b, n_dim),
{
    if pc >= lines.len() {
        return false;
    }
    match &lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs: dr,
                a_r4: ar,
                desc_b: db,
                n_dim: nd,
                scale_d: true,
                trans_b: false,
            },
        } => {
            if *nd == n_dim && db.id == desc_b.id && ar[0].id == a_r4[0].id && ar[1].id
                == a_r4[1].id && ar[2].id == a_r4[2].id && ar[3].id == a_r4[3].id
                && match_reg_f32_seq(dr, d_regs) {
                proof {
                    assert(ar@ =~= a_r4@);
                }
                true
            } else {
                false
            }
        },
        _ => false,
    }
}

pub(crate) fn match_wgmma_stage1(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    pc: usize,
    end_pc: usize,
) -> (ok: bool)
    requires
        geo.d_halves == 1 || geo.d_halves == 2,
    ensures
        ok ==> wgmma_stage1_valid(lines@, geo, regs, lp, pc as int, end_pc as int),
{
    let s1_len: usize = if geo.d_halves == 1 {
        16
    } else {
        31
    };
    if lp.lsc.len() != 16 || lp.s_regs.len() != 32 || end_pc > lines.len() || pc > end_pc || end_pc
        - pc != s1_len {
        return false;
    }
    let (Some(dq0), Some(dk0), Some(da_s), Some(db_s)) = (regs.dq0, lp.dk0, lp.da_s, lp.db_s) else {
        return false;
    };
    let lsc = &lp.lsc;
    if !match_gmma_desc_xor128b(lines, pc, dk0, lsc[3], lsc[2]) {
        return false;
    }
    if geo.d_halves == 2 {
        let (Some(_), Some(dk1)) = (regs.dq1, lp.dk1) else {
            return false;
        };
        let ok_d1 =
            matches!(
            &lines[pc + 4],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8192 } } }
                if dst_r.id == lsc[3].id && lhs_r.id == lsc[2].id
        )
            && match_gmma_desc_xor128b(lines, pc + 5, dk1, lsc[4], lsc[3]);
        if !ok_d1 {
            return false;
        }
    }
    let p_fence = if geo.d_halves == 1 {
        pc + 4
    } else {
        pc + 9
    };
    if !matches!(&lines[p_fence], FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
        || !match_wgmma_ss(lines, p_fence + 1, &lp.s_regs, dq0, dk0, false) {
        return false;
    }
    let mut ks: usize = 1;
    while ks < 4
        invariant
            1 <= ks <= 4,
            p_fence as int + 11 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[p_fence as int + 2 + 3 * (k - 1)]]
                1 <= k < ks as int ==> {
                    let q = p_fence as int + 2 + 3 * (k - 1);
                    &&& lines@[q] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU64Imm {
                            dst_rd: da_s,
                            lhs_rd: dq0,
                            imm64: (2 * k) as u64,
                        },
                    })
                    &&& lines@[q + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU64Imm {
                            dst_rd: db_s,
                            lhs_rd: dk0,
                            imm64: (2 * k) as u64,
                        },
                    })
                    &&& wgmma_ss_at(lines@, q + 2, lp.s_regs@, da_s, db_s, true)
                },
        decreases 4 - ks,
    {
        let q = p_fence + 2 + 3 * (ks - 1);
        let imm = (2 * ks) as u64;
        let ok =
            matches!(&lines[q], FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } }
                if dst_rd.id == da_s.id && lhs_rd.id == dq0.id && *imm64 == imm)
            && matches!(&lines[q + 1], FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } }
                if dst_rd.id == db_s.id && lhs_rd.id == dk0.id && *imm64 == imm)
            && match_wgmma_ss(lines, q + 2, &lp.s_regs, da_s, db_s, true);
        if !ok {
            return false;
        }
        ks += 1;
    }
    let p_h1 = p_fence + 11;
    if geo.d_halves == 2 {
        let (Some(dq1), Some(dk1)) = (regs.dq1, lp.dk1) else {
            return false;
        };
        if !match_wgmma_ss(lines, p_h1, &lp.s_regs, dq1, dk1, true) {
            return false;
        }
        let mut ks2: usize = 1;
        while ks2 < 4
            invariant
                1 <= ks2 <= 4,
                p_h1 as int + 10 <= lines@.len(),
                lines@.len() <= usize::MAX,
                forall|k: int|
                    #![trigger lines@[p_h1 as int + 1 + 3 * (k - 1)]]
                    1 <= k < ks2 as int ==> {
                        let q = p_h1 as int + 1 + 3 * (k - 1);
                        &&& lines@[q] == (FlatPtxLine::Inst {
                            inst: KernelInst::AddU64Imm {
                                dst_rd: da_s,
                                lhs_rd: dq1,
                                imm64: (2 * k) as u64,
                            },
                        })
                        &&& lines@[q + 1] == (FlatPtxLine::Inst {
                            inst: KernelInst::AddU64Imm {
                                dst_rd: db_s,
                                lhs_rd: dk1,
                                imm64: (2 * k) as u64,
                            },
                        })
                        &&& wgmma_ss_at(lines@, q + 2, lp.s_regs@, da_s, db_s, true)
                    },
            decreases 4 - ks2,
        {
            let q = p_h1 + 1 + 3 * (ks2 - 1);
            let imm = (2 * ks2) as u64;
            let ok =
                matches!(&lines[q], FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } }
                    if dst_rd.id == da_s.id && lhs_rd.id == dq1.id && *imm64 == imm)
                && matches!(&lines[q + 1], FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } }
                    if dst_rd.id == db_s.id && lhs_rd.id == dk1.id && *imm64 == imm)
                && match_wgmma_ss(lines, q + 2, &lp.s_regs, da_s, db_s, true);
            if !ok {
                return false;
            }
            ks2 += 1;
        }
    }
    let p_commit = if geo.d_halves == 1 {
        p_h1
    } else {
        p_h1 + 10
    };
    matches!(&lines[p_commit], FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
}

pub fn match_vt_strip(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lsc: &Vec<Reg32>,
    strip_r: Reg32,
    pc: usize,
) -> (ok: bool)
    ensures
        ok ==> vt_strip_valid(lines@, regs, lsc@, strip_r, pc as int),
{
    let (Some(drl), Some(dcl)) = (regs.dst_row_lane, regs.dst_col_lane) else {
        return false;
    };
    if lsc.len() != 16 || pc > lines.len() || lines.len() - pc < 69 {
        return false;
    }
    let vals = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let ok_h =
        matches!(&lines[pc], FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift: 4 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lsc[6].id && lhs_r.id == lsc[12].id && reg.id == drl.id)
        && matches!(&lines[pc + 2], FlatPtxLine::Inst { inst: KernelInst::ShrU32 { dst_r, src_r, shift: 2 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 3], FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val: 8192 }, c_r } }
            if dst_r.id == lsc[4].id && a_r.id == lsc[12].id && c_r.id == lsc[14].id)
        && matches!(&lines[pc + 4], FlatPtxLine::Inst { inst: KernelInst::AndB32 { dst_r, src_r, mask: 3 } }
            if dst_r.id == lsc[12].id && src_r.id == strip_r.id)
        && matches!(&lines[pc + 5], FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, src_r, shift: 5 } }
            if dst_r.id == lsc[12].id && src_r.id == lsc[12].id)
        && matches!(&lines[pc + 6], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lsc[5].id && lhs_r.id == lsc[12].id && reg.id == regs.col_lane.id);
    if !ok_h {
        return false;
    }
    let mut j: usize = 0;
    while j < 4
        invariant
            j <= 4,
            lsc@.len() == 16,
            regs.dst_row_lane == Some(drl),
            regs.dst_col_lane == Some(dcl),
            vals == [lsc@[0], lsc@[1], lsc@[2], lsc@[3]],
            pc as int + 69 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger vt_jtile_off(k)]
                0 <= k < j as int ==> {
                    let p = pc as int + 7 + vt_jtile_off(k);
                    let src_row = if k == 0 {
                        regs.lane_lo16
                    } else {
                        lsc@[8]
                    };
                    let swz0 = if k == 0 {
                        p
                    } else {
                        p + 1
                    };
                    let dst_col = if k == 0 {
                        dcl
                    } else {
                        lsc@[8]
                    };
                    let swz1 = if k == 0 {
                        swz0 + 7
                    } else {
                        swz0 + 8
                    };
                    &&& (k > 0 ==> lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[8],
                            lhs_r: regs.lane_lo16,
                            rhs_u32: U32Operand::Imm { val: (16 * k) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz0,
                        lsc@[7],
                        lsc@[9],
                        lsc@[10],
                        lsc@[4],
                        src_row,
                        lsc@[5],
                    )
                    &&& ldm4_at(lines@, swz0 + 6, vals, lsc@[7], false)
                    &&& (k > 0 ==> lines@[swz0 + 7] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lsc@[8],
                            lhs_r: dcl,
                            rhs_u32: U32Operand::Imm { val: (32 * k) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz1,
                        lsc@[7],
                        lsc@[9],
                        lsc@[10],
                        lsc@[13],
                        lsc@[6],
                        dst_col,
                    )
                    &&& stm4_at(lines@, swz1 + 6, lsc@[7], vals, true)
                },
        decreases 4 - j,
    {
        let off: usize = if j == 0 {
            0
        } else {
            14 + 16 * (j - 1)
        };
        let p = pc + 7 + off;
        let src_row = if j == 0 {
            regs.lane_lo16
        } else {
            lsc[8]
        };
        let swz0 = if j == 0 {
            p
        } else {
            p + 1
        };
        let dst_col = if j == 0 {
            dcl
        } else {
            lsc[8]
        };
        let swz1 = if j == 0 {
            swz0 + 7
        } else {
            swz0 + 8
        };
        let ok = (j == 0
            || matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[8].id && lhs_r.id == regs.lane_lo16.id && *val == (16 * j) as u32))
            && match_swizzled_xor128b(lines, swz0, lsc[7], lsc[9], lsc[10], lsc[4], src_row, lsc[5])
            && (j == 0
            || matches!(&lines[swz0 + 7], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[8].id && lhs_r.id == dcl.id && *val == (32 * j) as u32))
            && match_swizzled_xor128b(
            lines,
            swz1,
            lsc[7],
            lsc[9],
            lsc[10],
            lsc[13],
            lsc[6],
            dst_col,
        );
        let ok_ld = match &lines[swz0 + 6] {
            FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: false },
            } if addr_r.id == lsc[7].id && dst_r4[0].id == vals[0].id && dst_r4[1].id == vals[1].id
                && dst_r4[2].id == vals[2].id && dst_r4[3].id == vals[3].id => {
                proof {
                    assert(dst_r4@ =~= vals@);
                }
                true
            },
            _ => false,
        };
        let ok_st = match &lines[swz1 + 6] {
            FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: true },
            } if addr_r.id == lsc[7].id && vals_r4[0].id == vals[0].id && vals_r4[1].id
                == vals[1].id && vals_r4[2].id == vals[2].id && vals_r4[3].id == vals[3].id => {
                proof {
                    assert(vals_r4@ =~= vals@);
                }
                true
            },
            _ => false,
        };
        if !ok || !ok_ld || !ok_st {
            return false;
        }
        j += 1;
    }
    true
}

pub fn match_wgmma_mask_block(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    if_pc: usize,
    end_pc: usize,
    mask_bits: u32,
) -> (ok: bool)
    ensures
        ok ==> wgmma_mask_block_valid(lines@, regs, lp, if_pc as int, end_pc as int, mask_bits),
{
    let Some(dp) = lp.is_diag_p else {
        return false;
    };
    if lp.lsc.len() != 16 || lp.s_regs.len() != 32 || end_pc >= lines.len() || if_pc > end_pc
        || end_pc - if_pc != 97 {
        return false;
    }
    let lsc = &lp.lsc;
    if !match_if_block(lines, if_pc, end_pc, dp)
        || !matches!(&lines[if_pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lsc[0].id && lhs_r.id == regs.kv_j.id && reg.id == regs.pair.id)
        || !matches!(&lines[if_pc + 2], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8 } } }
            if dst_r.id == lsc[1].id && lhs_r.id == regs.row0_glob.id) {
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            lp.lsc@.len() == 16,
            lsc@ == lp.lsc@,
            lp.s_regs@.len() == 32,
            if_pc as int + 97 == end_pc as int,
            end_pc < lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger wgmma_mask_elem_off(k)]
                0 <= k < i as int ==> {
                    let p = if_pc as int + 3 + wgmma_mask_elem_off(k);
                    let c_off: u32 = (8 * (k / 4) + (k % 2)) as u32;
                    let j_r = if c_off == 0 {
                        lp.lsc@[0]
                    } else {
                        lp.lsc@[2]
                    };
                    let sp_pc = if c_off == 0 {
                        p
                    } else {
                        p + 1
                    };
                    let row_r = if (k % 4) < 2 {
                        regs.row0_glob
                    } else {
                        lp.lsc@[1]
                    };
                    let sr = lp.s_regs@[k];
                    &&& (c_off > 0 ==> lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lp.lsc@[2],
                            lhs_r: lp.lsc@[0],
                            rhs_u32: U32Operand::Imm { val: c_off },
                        },
                    }))
                    &&& lines@[sp_pc] == (FlatPtxLine::Inst {
                        inst: KernelInst::SetpU32 {
                            dst_p: lp.loop_p,
                            op: CmpOp::Gt,
                            lhs_r: j_r,
                            rhs_u32: U32Operand::Reg { reg: row_r },
                        },
                    })
                    &&& lines@[sp_pc + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::SelpF32 {
                            dst_f: sr,
                            a_f32: F32Operand::Bits { bits: mask_bits },
                            b_f: sr,
                            pred: lp.loop_p,
                        },
                    })
                },
        decreases 32 - i,
    {
        let off: usize = if i == 0 {
            0
        } else if i == 1 {
            2
        } else if i == 2 {
            5
        } else {
            7 + 3 * (i - 3)
        };
        let p = if_pc + 3 + off;
        let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
        let j_r = if c_off == 0 {
            lsc[0]
        } else {
            lsc[2]
        };
        let sp_pc = if c_off == 0 {
            p
        } else {
            p + 1
        };
        let row_r = if (i % 4) < 2 {
            regs.row0_glob
        } else {
            lsc[1]
        };
        let sr = lp.s_regs[i];
        let ok = (c_off == 0
            || matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[2].id && lhs_r.id == lsc[0].id && *val == c_off))
            && matches!(&lines[sp_pc], FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Gt, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
                if dst_p.id == lp.loop_p.id && lhs_r.id == j_r.id && reg.id == row_r.id)
            && matches!(&lines[sp_pc + 1], FlatPtxLine::Inst { inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Bits { bits }, b_f, pred } }
                if dst_f.id == sr.id && *bits == mask_bits && b_f.id == sr.id && pred.id == lp.loop_p.id);
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
