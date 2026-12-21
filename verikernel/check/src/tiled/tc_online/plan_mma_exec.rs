//! Executable O(N) Blackwell (`sm_120a`) / warp-MMA loop matcher certifying
//! `tc_mma_loop_valid`.
use super::plan_loop_shared::*;
use super::plan_loop_shared_exec::*;
use super::plan_mma::*;
pub use super::plan_mma_stage_exec::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Certify the complete Blackwell `MmaSync` loop body (`tc_mma_loop_valid`).
pub(crate) fn match_mma_loop(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
) -> (ok: bool)
    requires
        geo.feat_dim == 64 || geo.feat_dim == 128,
        geo.d_halves == geo.feat_dim / 64,
        geo.kv_tile_bytes <= 1_048_576,
    ensures
        ok ==> tc_mma_loop_valid(lines@, geo, regs, pcs, lp),
{
    if !matches!(geo.backend, TcBackend::MmaSync) || lp.lsc.len() != 16 || lp.s_regs.len() != 16 {
        return false;
    }
    let Some(r1g) = regs.row1_glob else {
        return false;
    };
    let s1_len: usize = if geo.d_halves == 1 {
        123
    } else {
        232
    };
    if pcs.loop_hdr_pc > lines.len() || lines.len() - pcs.loop_hdr_pc < 10 || pcs.loop_body_pc
        != pcs.loop_hdr_pc + 3 || lp.pref_if_end >= lines.len() || pcs.wait_full_pc
        != lp.pref_if_end + 1 || pcs.wait_full_pc > lines.len() || lines.len() - pcs.wait_full_pc
        < 9 || pcs.stage1_pc != pcs.wait_full_pc + 9 || pcs.stage1_pc > lines.len() || lines.len()
        - pcs.stage1_pc < s1_len || pcs.after_s1_pc != pcs.stage1_pc + s1_len || pcs.scale_pc
        != pcs.after_s1_pc {
        return false;
    }
    if !match_loop_bounds(
        lines,
        geo,
        regs,
        lp,
        pcs.loop_hdr_pc,
        pcs.loop_latch_pc,
        pcs.loop_exit_pc,
    ) || !match_loop_prefetch(lines, geo, regs, lp, pcs.loop_body_pc) || !match_loop_wait_full(
        lines,
        geo,
        regs,
        lp,
        pcs.wait_full_pc,
        lp.lsc[13],
    ) {
        return false;
    }
    let s1 = pcs.stage1_pc;
    let mut z: usize = 0;
    while z < 16
        invariant
            z <= 16,
            lp.s_regs@.len() == 16,
            s1 as int + 16 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger lines@[s1 as int + k]]
                0 <= k < z as int ==> lines@[s1 as int + k] == (FlatPtxLine::Inst {
                    inst: KernelInst::MovF32 {
                        dst_f: lp.s_regs@[k],
                        src_f32: F32Operand::Bits { bits: 0 },
                    },
                }),
        decreases 16 - z,
    {
        let ok =
            matches!(&lines[s1 + z], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } }
            if dst_f.id == lp.s_regs[z].id);
        if !ok {
            return false;
        }
        z += 1;
    }
    if !match_mma_s1_half(lines, regs, lp, 0, s1 + 16) || (geo.d_halves == 2 && !match_mma_s1_half(
        lines,
        regs,
        lp,
        1,
        s1 + 123,
    )) {
        return false;
    }
    let sc = pcs.scale_pc;
    if sc > lines.len() || lines.len() - sc < 80
        || !matches!(&lines[sc], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
            if dst_r.id == lp.lsc[0].id && lhs_r.id == regs.kv_j.id && reg.id == regs.pair.id) {
        return false;
    }
    let mut i: usize = 0;
    while i < 16
        invariant
            i <= 16,
            lp.lsc@.len() == 16,
            lp.s_regs@.len() == 16,
            regs.row1_glob == Some(r1g),
            sc as int + 63 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger mma_mask1_off(k)]
                0 <= k < i as int ==> {
                    let p = sc as int + 1 + mma_mask1_off(k);
                    let c_off: u32 = (8 * (k / 4) + (k % 2)) as u32;
                    let j_r = if c_off == 0 {
                        lp.lsc@[0]
                    } else {
                        lp.lsc@[1]
                    };
                    let sp_pc = if c_off == 0 {
                        p + 1
                    } else {
                        p + 2
                    };
                    let row_r = if (k % 4) < 2 {
                        regs.row0_glob
                    } else {
                        r1g
                    };
                    let sr = lp.s_regs@[k];
                    &&& lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: sr,
                            lhs_f: sr,
                            rhs_f32: tc_inv_sqrt_op(geo.feat_dim),
                        },
                    })
                    &&& (c_off > 0 ==> lines@[p + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lp.lsc@[1],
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
                            a_f32: F32Operand::Bits { bits: TC_NEG_16 },
                            b_f: sr,
                            pred: lp.loop_p,
                        },
                    })
                },
        decreases 16 - i,
    {
        let off: usize = if i == 0 {
            0
        } else if i == 1 {
            3
        } else if i == 2 {
            7
        } else {
            10 + 4 * (i - 3)
        };
        let p = sc + 1 + off;
        let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
        let j_r = if c_off == 0 {
            lp.lsc[0]
        } else {
            lp.lsc[1]
        };
        let sp_pc = if c_off == 0 {
            p + 1
        } else {
            p + 2
        };
        let row_r = if (i % 4) < 2 {
            regs.row0_glob
        } else {
            r1g
        };
        let sr = lp.s_regs[i];
        let ok =
            matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
                if dst_f.id == sr.id && lhs_f.id == sr.id && match_inv_sqrt_op(rhs_f32, geo.feat_dim))
            && (c_off == 0
            || matches!(&lines[p + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lp.lsc[1].id && lhs_r.id == lp.lsc[0].id && *val == c_off))
            && matches!(&lines[sp_pc], FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Gt, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
                if dst_p.id == lp.loop_p.id && lhs_r.id == j_r.id && reg.id == row_r.id)
            && matches!(&lines[sp_pc + 1], FlatPtxLine::Inst { inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Bits { bits }, b_f, pred } }
                if dst_f.id == sr.id && *bits == TC_NEG_16 && b_f.id == sr.id && pred.id == lp.loop_p.id);
        if !ok {
            return false;
        }
        i += 1;
    }
    if !match_local_max(lines, &lp.s_regs, lp.f_sc, sc + 63) || pcs.max_shfl0_pc != sc + 79
        || !match_max_and_rescale(
        lines,
        regs,
        lp,
        pcs.max_shfl0_pc,
        pcs.max_shfl1_pc,
        pcs.rescale_pc,
    ) {
        return false;
    }
    let ex = pcs.ex2_pc;
    if regs.o_regs.len() > 64 || pcs.rescale_pc > lines.len() || lines.len() - pcs.rescale_pc < 12
        + regs.o_regs.len() || ex != pcs.rescale_pc + 12 + regs.o_regs.len() || ex > lines.len()
        || lines.len() - ex < 112
        || !matches!(&lines[ex], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } } if dst_f.id == lp.f_sc[0].id)
        || !matches!(&lines[ex + 1], FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } } if dst_f.id == lp.f_sc[1].id) {
        return false;
    }
    let mut j: usize = 0;
    while j < 16
        invariant
            j <= 16,
            lp.lsc@.len() == 16,
            lp.s_regs@.len() == 16,
            regs.row1_glob == Some(r1g),
            ex as int + 112 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger mma_ex2_off(k)]
                0 <= k < j as int ==> {
                    let p = ex as int + 2 + mma_ex2_off(k);
                    let c_off: u32 = (8 * (k / 4) + (k % 2)) as u32;
                    let j_r = if c_off == 0 {
                        lp.lsc@[0]
                    } else {
                        lp.lsc@[1]
                    };
                    let sp_pc = if c_off == 0 {
                        p + 3
                    } else {
                        p + 4
                    };
                    let row_r = if (k % 4) < 2 {
                        regs.row0_glob
                    } else {
                        r1g
                    };
                    let mr = if (k % 4) < 2 {
                        regs.m0
                    } else {
                        regs.m1
                    };
                    let acc = if (k % 4) < 2 {
                        lp.f_sc[0]
                    } else {
                        lp.f_sc[1]
                    };
                    let sr = lp.s_regs@[k];
                    &&& lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
                    })
                    &&& lines@[p + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulRnF32 {
                            dst_f: sr,
                            lhs_f: sr,
                            rhs_f32: tc_inv_log2_op(),
                        },
                    })
                    &&& lines@[p + 2] == (FlatPtxLine::Inst {
                        inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
                    })
                    &&& (c_off > 0 ==> lines@[p + 3] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: lp.lsc@[1],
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
                            a_f32: F32Operand::Bits { bits: 0 },
                            b_f: sr,
                            pred: lp.loop_p,
                        },
                    })
                    &&& lines@[sp_pc + 2] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddRnF32 {
                            dst_f: acc,
                            lhs_f: acc,
                            rhs_f32: F32Operand::Reg { reg: sr },
                        },
                    })
                },
        decreases 16 - j,
    {
        let off: usize = if j == 0 {
            0
        } else if j == 1 {
            6
        } else if j == 2 {
            13
        } else {
            19 + 7 * (j - 3)
        };
        let p = ex + 2 + off;
        let c_off: u32 = (8 * (j / 4) + (j % 2)) as u32;
        let j_r = if c_off == 0 {
            lp.lsc[0]
        } else {
            lp.lsc[1]
        };
        let sp_pc = if c_off == 0 {
            p + 3
        } else {
            p + 4
        };
        let row_r = if (j % 4) < 2 {
            regs.row0_glob
        } else {
            r1g
        };
        let mr = if (j % 4) < 2 {
            regs.m0
        } else {
            regs.m1
        };
        let acc = if (j % 4) < 2 {
            lp.f_sc[0]
        } else {
            lp.f_sc[1]
        };
        let sr = lp.s_regs[j];
        let ok =
            matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } }
                if dst_f.id == sr.id && lhs_f.id == sr.id && rhs_f.id == mr.id)
            && matches!(&lines[p + 1], FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } }
                if dst_f.id == sr.id && lhs_f.id == sr.id && match_inv_log2_op(rhs_f32))
            && matches!(&lines[p + 2], FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } }
                if dst_f.id == sr.id && src_f.id == sr.id)
            && (c_off == 0
            || matches!(&lines[p + 3], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lp.lsc[1].id && lhs_r.id == lp.lsc[0].id && *val == c_off))
            && matches!(&lines[sp_pc], FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Gt, lhs_r, rhs_u32: U32Operand::Reg { reg } } }
                if dst_p.id == lp.loop_p.id && lhs_r.id == j_r.id && reg.id == row_r.id)
            && matches!(&lines[sp_pc + 1], FlatPtxLine::Inst { inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Bits { bits: 0 }, b_f, pred } }
                if dst_f.id == sr.id && b_f.id == sr.id && pred.id == lp.loop_p.id)
            && matches!(&lines[sp_pc + 2], FlatPtxLine::Inst { inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } } }
                if dst_f.id == acc.id && lhs_f.id == acc.id && reg.id == sr.id);
        if !ok {
            return false;
        }
        j += 1;
    }
    let s2 = pcs.stage2_pc;
    if pcs.sum_shfl0_pc != ex + 112 || !match_sum_and_pack(
        lines,
        regs,
        lp,
        pcs.sum_shfl0_pc,
        pcs.sum_shfl1_pc,
        pcs.pack_pc,
    ) || pcs.pack_pc > lines.len() || lines.len() - pcs.pack_pc < 8 || s2 != pcs.pack_pc + 8 || s2
        > lines.len() || lines.len() - s2 < 80 || !match_mma_s2_kblk(
        lines,
        regs,
        lp,
        0,
        0,
        lp.lsc[14],
        s2,
    ) || !match_mma_s2_kblk(lines, regs, lp, 0, 1, lp.lsc[14], s2 + 39) {
        return false;
    }
    let h1 = s2 + 79;
    let arr_ok = if geo.d_halves == 1 {
        pcs.arrive_ce_pc == h1
    } else {
        lines.len() - h1 >= 81
            && matches!(&lines[h1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 4096 } } }
                if dst_r.id == lp.lsc[12].id && lhs_r.id == lp.lsc[14].id)
            && match_mma_s2_kblk(lines, regs, lp, 1, 0, lp.lsc[12], h1 + 1) && match_mma_s2_kblk(
            lines,
            regs,
            lp,
            1,
            1,
            lp.lsc[12],
            h1 + 40,
        ) && pcs.arrive_ce_pc == h1 + 80
    };
    if !arr_ok || pcs.arrive_ce_pc >= lines.len()
        || !matches!(&lines[pcs.arrive_ce_pc], FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } } } if addr.id == lp.lsc[15].id)
        || pcs.advance_pc != pcs.arrive_ce_pc + 1 || !match_loop_advance(
        lines,
        geo,
        regs,
        lp,
        pcs.advance_pc,
        pcs.loop_latch_pc,
    ) {
        return false;
    }
    proof {
        reveal(tc_mma_loop_valid);
    }
    true
}

} // verus!
