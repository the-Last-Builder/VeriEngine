//! Blackwell (`sm_120a`) / warp-level `ldmatrix + mma.sync` two-stage loop-body
//! specification: Stage-1 `ldmatrix(false)+mma.sync` + inline causal masking +
//! online rowwise rescaling + Stage-2 `ldmatrix(true)+mma.sync` + `arrive(ce)`.
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exact PC offset of `ks in 0..4` inside one Stage-1 `dh` half (`107` lines total).
pub open spec fn mma_s1_ks_off(ks: int) -> int {
    if ks == 0 {
        0
    } else {
        26 + 27 * (ks - 1)
    }
}

/// Exact PC offset of `i in 0..16` inside inline `scale + causal mask` (`62` lines).
pub open spec fn mma_mask1_off(i: int) -> int {
    if i == 0 {
        0
    } else if i == 1 {
        3
    } else if i == 2 {
        7
    } else {
        10 + 4 * (i - 3)
    }
}

/// Exact PC offset of `i in 0..16` inside inline `ex2 + causal zero + sum` (`110` lines).
pub open spec fn mma_ex2_off(i: int) -> int {
    if i == 0 {
        0
    } else if i == 1 {
        6
    } else if i == 2 {
        13
    } else {
        19 + 7 * (i - 3)
    }
}

/// Exact PC offset of `dp in 0..4` inside one Stage-2 `k_blk` (`39` lines after `r_v`).
pub open spec fn mma_s2_dp_off(dp: int) -> int {
    if dp == 0 {
        0
    } else {
        9 + 10 * (dp - 1)
    }
}

/// Exact Stage-1 half (`dh in 0..d_halves`): `107` lines (`dh=0`) or `109` (`dh=1`).
pub open spec fn mma_s1_half_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    dh: int,
    pc: int,
) -> bool {
    let lsc = lp.lsc@;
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
    let ks_base = if dh == 0 {
        pc
    } else {
        pc + 2
    };
    &&& lsc.len() == 16 && lp.s_regs@.len() == 16 && regs.warp_row is Some
    &&& 0 <= pc && ks_base + 107 <= lines.len()
    &&& (dh == 1 ==> {
        &&& lines[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[8],
                lhs_r: regs.arena_base,
                rhs_u32: U32Operand::Imm { val: 8192 },
            },
        })
        &&& lines[pc + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[9],
                lhs_r: lsc[13],
                rhs_u32: U32Operand::Imm { val: 4096 },
            },
        })
    })
    &&& (forall|ks: int|
        #![trigger mma_s1_ks_off(ks)]
        0 <= ks < 4 ==> {
            let p = ks_base + mma_s1_ks_off(ks);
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
            let s = lp.s_regs@;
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
            &&& ldm4_at(lines, q_swz + 6, a4, lsc[12], false)
            &&& swizzled_xor128b_at(lines, bp0, lsc[12], lsc[4], lsc[5], k_h, regs.lane_lo16, col_k)
            &&& ldm4_at(lines, bp0 + 6, b4, lsc[12], false)
            &&& mma_sync_at(lines, bp0 + 7, [s[0], s[1], s[2], s[3]], a4, [lsc[4], lsc[6]])
            &&& mma_sync_at(lines, bp0 + 8, [s[4], s[5], s[6], s[7]], a4, [lsc[5], lsc[7]])
            &&& lines[bp1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[10],
                    lhs_r: regs.lane_lo16,
                    rhs_u32: U32Operand::Imm { val: 16 },
                },
            })
            &&& swizzled_xor128b_at(lines, bp1 + 1, lsc[12], lsc[4], lsc[5], k_h, lsc[10], col_k)
            &&& ldm4_at(lines, bp1 + 7, b4, lsc[12], false)
            &&& mma_sync_at(lines, bp1 + 8, [s[8], s[9], s[10], s[11]], a4, [lsc[4], lsc[6]])
            &&& mma_sync_at(lines, bp1 + 9, [s[12], s[13], s[14], s[15]], a4, [lsc[5], lsc[7]])
        })
}

/// Exact Stage-2 `k_blk in 0..2` inside half `dh`: `39` lines (`k_blk=0`) or `40` (`k_blk=1`).
pub open spec fn mma_s2_kblk_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    dh: int,
    k_blk: int,
    v_h: Reg32,
    pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let a4 = [lsc[4 * k_blk], lsc[4 * k_blk + 1], lsc[4 * k_blk + 2], lsc[4 * k_blk + 3]];
    let vb4 = [lsc[8], lsc[9], lsc[10], lsc[11]];
    let r_v = if k_blk == 0 {
        regs.lane_lo16
    } else {
        lsc[13]
    };
    let dp_base = if k_blk == 0 {
        pc
    } else {
        pc + 1
    };
    &&& lsc.len() == 16 && (k_blk == 0 || k_blk == 1)
    &&& 0 <= pc && dp_base + 39 <= lines.len()
    &&& (k_blk == 1 ==> lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[13],
            lhs_r: regs.lane_lo16,
            rhs_u32: U32Operand::Imm { val: 16 },
        },
    }))
    &&& (forall|dp: int|
        #![trigger mma_s2_dp_off(dp)]
        0 <= dp < 4 ==> {
            let p = dp_base + mma_s2_dp_off(dp);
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
            let o = regs.o_regs@;
            &&& b1 + 3 < o.len()
            &&& (dp > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[11],
                    lhs_r: regs.col_lane,
                    rhs_u32: U32Operand::Imm { val: (dp * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz_pc, lsc[8], lsc[9], lsc[10], v_h, r_v, col_v)
            &&& ldm4_at(lines, swz_pc + 6, vb4, lsc[8], true)
            &&& mma_sync_at(
                lines,
                swz_pc + 7,
                [o[b0], o[b0 + 1], o[b0 + 2], o[b0 + 3]],
                a4,
                [lsc[8], lsc[9]],
            )
            &&& mma_sync_at(
                lines,
                swz_pc + 8,
                [o[b1], o[b1 + 1], o[b1 + 2], o[b1 + 3]],
                a4,
                [lsc[10], lsc[11]],
            )
        })
}

/// Complete Blackwell Stage-2 `ldmatrix(true)+mma.sync` block (`79` lines for `D=64`, `159` for `D=128`).
pub open spec fn mma_stage2_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    s2_pc: int,
    arrive_ce_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let h1_pc = s2_pc + 79;
    &&& lsc.len() == 16 && 0 <= s2_pc
    &&& mma_s2_kblk_valid(lines, regs, lp, 0, 0, lsc[14], s2_pc)
    &&& mma_s2_kblk_valid(lines, regs, lp, 0, 1, lsc[14], s2_pc + 39)
    &&& (if geo.d_halves == 1 {
        arrive_ce_pc == h1_pc
    } else {
        &&& h1_pc < lines.len()
        &&& lines[h1_pc] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[12],
                lhs_r: lsc[14],
                rhs_u32: U32Operand::Imm { val: 4096 },
            },
        })
        &&& mma_s2_kblk_valid(lines, regs, lp, 1, 0, lsc[12], h1_pc + 1)
        &&& mma_s2_kblk_valid(lines, regs, lp, 1, 1, lsc[12], h1_pc + 40)
        &&& arrive_ce_pc == h1_pc + 80
    })
    &&& arrive_ce_pc < lines.len()
    &&& lines[arrive_ce_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: lsc[15] } },
    })
}

/// Complete Blackwell `MmaSync` loop-body specification `[loop_hdr_pc .. loop_exit_pc]`.
#[verifier::opaque]
pub open spec fn tc_mma_loop_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
) -> bool {
    let lsc = lp.lsc@;
    let isqrt = tc_inv_sqrt_op(geo.feat_dim);
    let il2 = tc_inv_log2_op();
    let f = lp.f_sc;
    let s1_len: int = if geo.d_halves == 1 {
        123
    } else {
        232
    };
    &&& geo.backend == TcBackend::MmaSync
    &&& lsc.len() == 16 && lp.s_regs@.len() == 16 && regs.row1_glob is Some
    &&& pcs.loop_body_pc as int == pcs.loop_hdr_pc as int + 3
    &&& pcs.wait_full_pc as int == lp.pref_if_end as int + 1
    &&& pcs.stage1_pc as int == pcs.wait_full_pc as int + 9
    &&& pcs.after_s1_pc as int == pcs.stage1_pc as int + s1_len
    &&& pcs.scale_pc as int == pcs.after_s1_pc as int
    &&& tc_loop_bounds_valid(
        lines,
        geo,
        regs,
        lp,
        pcs.loop_hdr_pc as int,
        pcs.loop_latch_pc as int,
        pcs.loop_exit_pc as int,
    )
    &&& tc_loop_prefetch_valid(lines, geo, regs, lp, pcs.loop_body_pc as int)
    &&& tc_loop_wait_full_valid(lines, geo, regs, lp, pcs.wait_full_pc as int, lsc[13])
    &&& (pcs.stage1_pc as int) + 16 <= lines.len()
    &&& (forall|i: int|
        #![trigger lines[pcs.stage1_pc as int + i]]
        0 <= i < 16 ==> lines[pcs.stage1_pc as int + i] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: lp.s_regs@[i],
                src_f32: F32Operand::Bits { bits: 0 },
            },
        }))
    &&& mma_s1_half_valid(lines, regs, lp, 0, pcs.stage1_pc as int + 16)
    &&& (geo.d_halves == 2 ==> mma_s1_half_valid(lines, regs, lp, 1, pcs.stage1_pc as int + 123))
    &&& (pcs.scale_pc as int) + 63 <= lines.len()
    &&& lines[pcs.scale_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[0],
            lhs_r: regs.kv_j,
            rhs_u32: U32Operand::Reg { reg: regs.pair },
        },
    })
    &&& (forall|i: int|
        #![trigger mma_mask1_off(i)]
        0 <= i < 16 ==> {
            let p = pcs.scale_pc as int + 1 + mma_mask1_off(i);
            let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
            let j_r = if c_off == 0 {
                lsc[0]
            } else {
                lsc[1]
            };
            let sp_pc = if c_off == 0 {
                p + 1
            } else {
                p + 2
            };
            let row_r = if (i % 4) < 2 {
                regs.row0_glob
            } else {
                regs.row1_glob->Some_0
            };
            let sr = lp.s_regs@[i];
            &&& lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 { dst_f: sr, lhs_f: sr, rhs_f32: isqrt },
            })
            &&& (c_off > 0 ==> lines[p + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[1],
                    lhs_r: lsc[0],
                    rhs_u32: U32Operand::Imm { val: c_off },
                },
            }))
            &&& lines[sp_pc] == (FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: lp.loop_p,
                    op: CmpOp::Gt,
                    lhs_r: j_r,
                    rhs_u32: U32Operand::Reg { reg: row_r },
                },
            })
            &&& lines[sp_pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::SelpF32 {
                    dst_f: sr,
                    a_f32: F32Operand::Bits { bits: TC_NEG_16 },
                    b_f: sr,
                    pred: lp.loop_p,
                },
            })
        })
    &&& tc_local_max_valid(lines, lp.s_regs@, f, pcs.scale_pc as int + 63)
    &&& pcs.max_shfl0_pc as int == pcs.scale_pc as int + 79
    &&& tc_max_and_rescale_valid(
        lines,
        regs,
        lp,
        pcs.max_shfl0_pc as int,
        pcs.max_shfl1_pc as int,
        pcs.rescale_pc as int,
    )
    &&& pcs.ex2_pc as int == pcs.rescale_pc as int + 12 + regs.o_regs@.len()
    &&& (pcs.ex2_pc as int) + 112 <= lines.len()
    &&& lines[pcs.ex2_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f[0], src_f32: F32Operand::Bits { bits: 0 } },
    })
    &&& lines[pcs.ex2_pc as int + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f[1], src_f32: F32Operand::Bits { bits: 0 } },
    })
    &&& (forall|i: int|
        #![trigger mma_ex2_off(i)]
        0 <= i < 16 ==> {
            let p = pcs.ex2_pc as int + 2 + mma_ex2_off(i);
            let c_off: u32 = (8 * (i / 4) + (i % 2)) as u32;
            let j_r = if c_off == 0 {
                lsc[0]
            } else {
                lsc[1]
            };
            let sp_pc = if c_off == 0 {
                p + 3
            } else {
                p + 4
            };
            let row_r = if (i % 4) < 2 {
                regs.row0_glob
            } else {
                regs.row1_glob->Some_0
            };
            let mr = if (i % 4) < 2 {
                regs.m0
            } else {
                regs.m1
            };
            let acc = if (i % 4) < 2 {
                f[0]
            } else {
                f[1]
            };
            let sr = lp.s_regs@[i];
            &&& lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
            })
            &&& lines[p + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 { dst_f: sr, lhs_f: sr, rhs_f32: il2 },
            })
            &&& lines[p + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
            })
            &&& (c_off > 0 ==> lines[p + 3] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[1],
                    lhs_r: lsc[0],
                    rhs_u32: U32Operand::Imm { val: c_off },
                },
            }))
            &&& lines[sp_pc] == (FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: lp.loop_p,
                    op: CmpOp::Gt,
                    lhs_r: j_r,
                    rhs_u32: U32Operand::Reg { reg: row_r },
                },
            })
            &&& lines[sp_pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::SelpF32 {
                    dst_f: sr,
                    a_f32: F32Operand::Bits { bits: 0 },
                    b_f: sr,
                    pred: lp.loop_p,
                },
            })
            &&& lines[sp_pc + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: acc,
                    lhs_f: acc,
                    rhs_f32: F32Operand::Reg { reg: sr },
                },
            })
        })
    &&& pcs.sum_shfl0_pc as int == pcs.ex2_pc as int + 112
    &&& tc_sum_and_pack_valid(
        lines,
        regs,
        lp,
        pcs.sum_shfl0_pc as int,
        pcs.sum_shfl1_pc as int,
        pcs.pack_pc as int,
    )
    &&& pcs.stage2_pc as int == pcs.pack_pc as int + 8
    &&& mma_stage2_valid(lines, geo, regs, lp, pcs.stage2_pc as int, pcs.arrive_ce_pc as int)
    &&& pcs.advance_pc as int == pcs.arrive_ce_pc as int + 1
    &&& tc_loop_advance_valid(lines, geo, regs, lp, pcs.advance_pc as int, pcs.loop_latch_pc as int)
}

} // verus!
