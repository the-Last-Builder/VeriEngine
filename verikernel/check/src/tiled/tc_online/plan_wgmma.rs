//! Hopper (`sm_90a`) two-stage WGMMA loop-body specification:
//! Stage-1 `WgmmaMmaAsyncSsBf16` + overlapped cooperative `V -> V_T` transpose
//! + guarded causal masking + online rowwise rescaling + Stage-2 `WgmmaMmaAsyncRsBf16`.
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exact PC offset of element `i in 0..32` within Hopper's guarded causal-mask block.
/// Elements `i == 0` and `i == 2` have `c_off == 0` (2 lines); all others have `3` lines.
pub open spec fn wgmma_mask_elem_off(i: int) -> int {
    if i == 0 {
        0
    } else if i == 1 {
        2
    } else if i == 2 {
        5
    } else {
        7 + 3 * (i - 3)
    }
}

/// Exact PC offset of `j_tile in 0..4` inside one `V -> V_T` strip (`62` lines total).
pub open spec fn vt_jtile_off(j: int) -> int {
    if j == 0 {
        0
    } else {
        14 + 16 * (j - 1)
    }
}

/// Fence PC inside Hopper Stage-1 (`pc + 4` for `D=64`, `pc + 9` for `D=128`).
pub open spec fn wgmma_s1_fence_pc(geo: TcGeo, pc: int) -> int {
    if geo.d_halves == 1 {
        pc + 4
    } else {
        pc + 9
    }
}

/// Exact Stage-1 `WgmmaMmaAsyncSsBf16` sequence (`16` lines for `D=64`, `31` for `D=128`).
pub open spec fn wgmma_stage1_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    pc: int,
    end_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let p_fence = wgmma_s1_fence_pc(geo, pc);
    let p_h1 = p_fence + 11;
    let p_commit = if geo.d_halves == 1 {
        p_h1
    } else {
        p_h1 + 10
    };
    &&& lsc.len() == 16 && lp.s_regs@.len() == 32
    &&& regs.dq0 is Some && lp.dk0 is Some && lp.da_s is Some && lp.db_s is Some
    &&& 0 <= pc && p_commit + 1 == end_pc && end_pc <= lines.len()
    &&& gmma_desc_xor128b_at(lines, pc, lp.dk0->Some_0, lsc[3], lsc[2])
    &&& (geo.d_halves == 2 ==> {
        &&& regs.dq1 is Some && lp.dk1 is Some
        &&& lines[pc + 4] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[3],
                lhs_r: lsc[2],
                rhs_u32: U32Operand::Imm { val: 8192 },
            },
        })
        &&& gmma_desc_xor128b_at(lines, pc + 5, lp.dk1->Some_0, lsc[4], lsc[3])
    })
    &&& lines[p_fence] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
    &&& wgmma_ss_at(lines, p_fence + 1, lp.s_regs@, regs.dq0->Some_0, lp.dk0->Some_0, false)
    &&& (forall|ks: int|
        #![trigger lines[wgmma_s1_fence_pc(geo, pc) + 2 + 3 * (ks - 1)]]
        1 <= ks < 4 ==> {
            let q = wgmma_s1_fence_pc(geo, pc) + 2 + 3 * (ks - 1);
            &&& lines[q] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64Imm {
                    dst_rd: lp.da_s->Some_0,
                    lhs_rd: regs.dq0->Some_0,
                    imm64: (2 * ks) as u64,
                },
            })
            &&& lines[q + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64Imm {
                    dst_rd: lp.db_s->Some_0,
                    lhs_rd: lp.dk0->Some_0,
                    imm64: (2 * ks) as u64,
                },
            })
            &&& wgmma_ss_at(lines, q + 2, lp.s_regs@, lp.da_s->Some_0, lp.db_s->Some_0, true)
        })
    &&& (geo.d_halves == 2 ==> {
        &&& wgmma_ss_at(lines, p_h1, lp.s_regs@, regs.dq1->Some_0, lp.dk1->Some_0, true)
        &&& (forall|ks: int|
            #![trigger lines[wgmma_s1_fence_pc(geo, pc) + 12 + 3 * (ks - 1)]]
            1 <= ks < 4 ==> {
                let q = wgmma_s1_fence_pc(geo, pc) + 12 + 3 * (ks - 1);
                &&& lines[q] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU64Imm {
                        dst_rd: lp.da_s->Some_0,
                        lhs_rd: regs.dq1->Some_0,
                        imm64: (2 * ks) as u64,
                    },
                })
                &&& lines[q + 1] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU64Imm {
                        dst_rd: lp.db_s->Some_0,
                        lhs_rd: lp.dk1->Some_0,
                        imm64: (2 * ks) as u64,
                    },
                })
                &&& wgmma_ss_at(lines, q + 2, lp.s_regs@, lp.da_s->Some_0, lp.db_s->Some_0, true)
            })
    })
    &&& lines[p_commit] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
}

/// Exact single `WgmmaMmaAsyncSsBf16` (`n_dim = 64, trans_a = false, trans_b = false`) match.
pub open spec fn wgmma_ss_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    scale_d: bool,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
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
        } => dr@ == d_regs && da == desc_a && db == desc_b && sd == scale_d,
        _ => false,
    }
}

/// Exact single `WgmmaMmaAsyncRsBf16` (`trans_b = false, scale_d = true`) match.
pub open spec fn wgmma_rs_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    d_regs: Seq<RegF32>,
    a_r4: [Reg32; 4],
    desc_b: Reg64,
    n_dim: u32,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs: dr,
                a_r4: ar,
                desc_b: db,
                n_dim: nd,
                scale_d: true,
                trans_b: false,
            },
        } => dr@ == d_regs && ar@ == a_r4@ && db == desc_b && nd == n_dim,
        _ => false,
    }
}

/// Exact single strip of Hopper cooperative `V -> V_T` transpose (`7 + 62` lines after `strip_r`).
pub open spec fn vt_strip_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lsc: Seq<Reg32>,
    strip_r: Reg32,
    pc: int,
) -> bool {
    let vals = [lsc[0], lsc[1], lsc[2], lsc[3]];
    &&& lsc.len() == 16 && regs.dst_row_lane is Some && regs.dst_col_lane is Some
    &&& 0 <= pc && pc + 69 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: lsc[12], src_r: strip_r, shift: 4 },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[6],
            lhs_r: lsc[12],
            rhs_u32: U32Operand::Reg { reg: regs.dst_row_lane->Some_0 },
        },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::ShrU32 { dst_r: lsc[12], src_r: strip_r, shift: 2 },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: lsc[4],
            a_r: lsc[12],
            b_u32: U32Operand::Imm { val: 8192 },
            c_r: lsc[14],
        },
    })
    &&& lines[pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: lsc[12], src_r: strip_r, mask: 3 },
    })
    &&& lines[pc + 5] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: lsc[12], src_r: lsc[12], shift: 5 },
    })
    &&& lines[pc + 6] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[5],
            lhs_r: lsc[12],
            rhs_u32: U32Operand::Reg { reg: regs.col_lane },
        },
    })
    &&& (forall|j: int|
        #![trigger vt_jtile_off(j)]
        0 <= j < 4 ==> {
            let p = pc + 7 + vt_jtile_off(j);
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
                regs.dst_col_lane->Some_0
            } else {
                lsc[8]
            };
            let swz1 = if j == 0 {
                swz0 + 7
            } else {
                swz0 + 8
            };
            &&& (j > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[8],
                    lhs_r: regs.lane_lo16,
                    rhs_u32: U32Operand::Imm { val: (16 * j) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz0, lsc[7], lsc[9], lsc[10], lsc[4], src_row, lsc[5])
            &&& ldm4_at(lines, swz0 + 6, vals, lsc[7], false)
            &&& (j > 0 ==> lines[swz0 + 7] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[8],
                    lhs_r: regs.dst_col_lane->Some_0,
                    rhs_u32: U32Operand::Imm { val: (32 * j) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(lines, swz1, lsc[7], lsc[9], lsc[10], lsc[13], lsc[6], dst_col)
            &&& stm4_at(lines, swz1 + 6, lsc[7], vals, true)
        })
}

/// Complete Hopper `V -> V_T` transpose block + fence + bar_sync + wgmma_wait(0) + arrive(ce).
pub open spec fn wgmma_vt_block_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    after_s1_pc: int,
    arrive_ce_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    let spw: int = if geo.feat_dim == 128 && geo.n_wgs == 1 {
        2
    } else {
        1
    };
    let vt0 = lp.vt_start_pc as int;
    &&& !(geo.n_wgs == 2 && geo.feat_dim == 64)
    &&& lsc.len() == 16 && regs.gwarp is Some
    &&& (if geo.n_wgs == 2 {
        lp.vt_bar_pre_pc == Some(after_s1_pc as usize) && vt0 == after_s1_pc + 1 && 0 <= after_s1_pc
            < lines.len() && lines[after_s1_pc] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    } else {
        lp.vt_bar_pre_pc is None && vt0 == after_s1_pc
    })
    &&& 0 <= vt0 && vt0 < lines.len()
    &&& lines[vt0] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[13],
            lhs_r: regs.arena_base,
            rhs_u32: U32Operand::Imm { val: geo.vt_off },
        },
    })
    &&& (if spw == 1 {
        vt_strip_valid(lines, regs, lsc, regs.gwarp->Some_0, vt0 + 1) && lp.vt_fence_pc as int
            == vt0 + 70
    } else {
        &&& vt0 + 142 < lines.len()
        &&& lines[vt0 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: lsc[11],
                lhs_r: regs.gwarp->Some_0,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& vt_strip_valid(lines, regs, lsc, lsc[11], vt0 + 2)
        &&& lines[vt0 + 71] == (FlatPtxLine::Inst {
            inst: KernelInst::MulLoU32 {
                dst_r: lsc[11],
                lhs_r: regs.gwarp->Some_0,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& lines[vt0 + 72] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: lsc[11],
                lhs_r: lsc[11],
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        })
        &&& vt_strip_valid(lines, regs, lsc, lsc[11], vt0 + 73)
        &&& lp.vt_fence_pc as int == vt0 + 142
    })
    &&& lp.vt_bar_post_pc as int == lp.vt_fence_pc as int + 1
    &&& lp.wgmma_wait_s1_pc as int == lp.vt_fence_pc as int + 2
    &&& arrive_ce_pc == lp.vt_fence_pc as int + 3
    &&& arrive_ce_pc < lines.len()
    &&& lines[lp.vt_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceProxyAsyncSharedCta,
    })
    &&& lines[lp.vt_bar_post_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& lines[lp.wgmma_wait_s1_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    })
    &&& lines[arrive_ce_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: lsc[15] } },
    })
}

/// Exact guarded causal-mask block (`97` lines from `if_pc` to `end_pc`) for `mask_bits` (`NEG_16` or `0`).
pub open spec fn wgmma_mask_block_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    if_pc: int,
    end_pc: int,
    mask_bits: u32,
) -> bool {
    let lsc = lp.lsc@;
    &&& lsc.len() == 16 && lp.s_regs@.len() == 32 && lp.is_diag_p is Some
    &&& 0 <= if_pc && if_pc + 97 == end_pc && end_pc < lines.len()
    &&& if_block_bounds(lines, if_pc, end_pc, lp.is_diag_p->Some_0)
    &&& lines[if_pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[0],
            lhs_r: regs.kv_j,
            rhs_u32: U32Operand::Reg { reg: regs.pair },
        },
    })
    &&& lines[if_pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: lsc[1],
            lhs_r: regs.row0_glob,
            rhs_u32: U32Operand::Imm { val: 8 },
        },
    })
    &&& (forall|i: int|
        #![trigger wgmma_mask_elem_off(i)]
        0 <= i < 32 ==> {
            let p = if_pc + 3 + wgmma_mask_elem_off(i);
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
            let sr = lp.s_regs@[i];
            &&& (c_off > 0 ==> lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: lsc[2],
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
                    a_f32: F32Operand::Bits { bits: mask_bits },
                    b_f: sr,
                    pred: lp.loop_p,
                },
            })
        })
}

/// Complete Hopper Stage-2 `WgmmaMmaAsyncRsBf16` sequence (`10` lines).
pub open spec fn wgmma_stage2_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    s2_pc: int,
    adv_pc: int,
) -> bool {
    let lsc = lp.lsc@;
    &&& lsc.len() == 16 && regs.dvt0 is Some && lp.da_s is Some
    &&& 0 <= s2_pc && s2_pc + 10 == adv_pc && adv_pc <= lines.len()
    &&& lp.wgmma_wait_s2_pc as int == s2_pc + 9
    &&& lines[s2_pc] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
    &&& wgmma_rs_at(
        lines,
        s2_pc + 1,
        regs.o_regs@,
        [lsc[0], lsc[1], lsc[2], lsc[3]],
        regs.dvt0->Some_0,
        geo.feat_dim,
    )
    &&& (forall|kb: int|
        #![trigger lines[s2_pc + 2 + 2 * (kb - 1)]]
        1 <= kb < 4 ==> {
            let q = s2_pc + 2 + 2 * (kb - 1);
            let a_r4 = [lsc[4 * kb], lsc[4 * kb + 1], lsc[4 * kb + 2], lsc[4 * kb + 3]];
            &&& lines[q] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64Imm {
                    dst_rd: lp.da_s->Some_0,
                    lhs_rd: regs.dvt0->Some_0,
                    imm64: (2 * kb) as u64,
                },
            })
            &&& wgmma_rs_at(lines, q + 1, regs.o_regs@, a_r4, lp.da_s->Some_0, geo.feat_dim)
        })
    &&& lines[s2_pc + 8] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
    &&& lines[s2_pc + 9] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    })
}

/// Complete Hopper WGMMA loop body specification `[loop_hdr_pc .. loop_exit_pc]`.
#[verifier::opaque]
pub open spec fn tc_wgmma_loop_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    lp: &TcLoopPlan,
) -> bool {
    let isqrt = tc_inv_sqrt_op(geo.feat_dim);
    let il2 = tc_inv_log2_op();
    let f = lp.f_sc;
    &&& geo.backend == TcBackend::Wgmma
    &&& lp.lsc@.len() == 16 && lp.s_regs@.len() == 32 && lp.is_diag_p is Some
    &&& pcs.loop_body_pc as int == pcs.loop_hdr_pc as int + 3
    &&& pcs.wait_full_pc as int == lp.pref_if_end as int + 1
    &&& pcs.stage1_pc as int == pcs.wait_full_pc as int + 9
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
    &&& tc_loop_wait_full_valid(lines, geo, regs, lp, pcs.wait_full_pc as int, lp.lsc@[2])
    &&& wgmma_stage1_valid(lines, geo, regs, lp, pcs.stage1_pc as int, pcs.after_s1_pc as int)
    &&& wgmma_vt_block_valid(lines, geo, regs, lp, pcs.after_s1_pc as int, pcs.arrive_ce_pc as int)
    &&& pcs.scale_pc as int == pcs.arrive_ce_pc as int + 1
    &&& (pcs.scale_pc as int) + 33 < lines.len()
    &&& (forall|i: int|
        #![trigger lines[pcs.scale_pc as int + i]]
        0 <= i < 32 ==> lines[pcs.scale_pc as int + i] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: lp.s_regs@[i],
                lhs_f: lp.s_regs@[i],
                rhs_f32: isqrt,
            },
        }))
    &&& lines[pcs.scale_pc as int + 32] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: lp.is_diag_p->Some_0,
            op: CmpOp::Ge,
            lhs_r: regs.kv_j,
            rhs_u32: U32Operand::Reg { reg: regs.q_wg_row0 },
        },
    })
    &&& lp.mask1_if_pc == Some((pcs.scale_pc + 33) as usize)
    &&& lp.mask1_end_pc == Some((pcs.scale_pc + 130) as usize)
    &&& wgmma_mask_block_valid(
        lines,
        regs,
        lp,
        pcs.scale_pc as int + 33,
        pcs.scale_pc as int + 130,
        TC_NEG_16,
    )
    &&& tc_local_max_valid(lines, lp.s_regs@, f, pcs.scale_pc as int + 131)
    &&& pcs.max_shfl0_pc as int == pcs.scale_pc as int + 163
    &&& tc_max_and_rescale_valid(
        lines,
        regs,
        lp,
        pcs.max_shfl0_pc as int,
        pcs.max_shfl1_pc as int,
        pcs.rescale_pc as int,
    )
    &&& pcs.ex2_pc as int == pcs.rescale_pc as int + 12 + regs.o_regs@.len()
    &&& (pcs.ex2_pc as int) + 96 < lines.len()
    &&& (forall|i: int|
        #![trigger lines[pcs.ex2_pc as int + 3 * i]]
        0 <= i < 32 ==> {
            let q = pcs.ex2_pc as int + 3 * i;
            let sr = lp.s_regs@[i];
            let mr = if (i % 4) < 2 {
                regs.m0
            } else {
                regs.m1
            };
            &&& lines[q] == (FlatPtxLine::Inst {
                inst: KernelInst::SubRnF32 { dst_f: sr, lhs_f: sr, rhs_f: mr },
            })
            &&& lines[q + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 { dst_f: sr, lhs_f: sr, rhs_f32: il2 },
            })
            &&& lines[q + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::Ex2ApproxF32 { dst_f: sr, src_f: sr, ftz: true },
            })
        })
    &&& lp.mask2_if_pc == Some((pcs.ex2_pc + 96) as usize)
    &&& lp.mask2_end_pc == Some((pcs.ex2_pc + 193) as usize)
    &&& wgmma_mask_block_valid(lines, regs, lp, pcs.ex2_pc as int + 96, pcs.ex2_pc as int + 193, 0)
    &&& (pcs.ex2_pc as int) + 228 <= lines.len()
    &&& lines[pcs.ex2_pc as int + 194] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f[0], src_f32: F32Operand::Bits { bits: 0 } },
    })
    &&& lines[pcs.ex2_pc as int + 195] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f[1], src_f32: F32Operand::Bits { bits: 0 } },
    })
    &&& (forall|i: int|
        #![trigger lines[pcs.ex2_pc as int + 196 + i]]
        0 <= i < 32 ==> {
            let acc = if (i % 4) < 2 {
                f[0]
            } else {
                f[1]
            };
            lines[pcs.ex2_pc as int + 196 + i] == (FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: acc,
                    lhs_f: acc,
                    rhs_f32: F32Operand::Reg { reg: lp.s_regs@[i] },
                },
            })
        })
    &&& pcs.sum_shfl0_pc as int == pcs.ex2_pc as int + 228
    &&& tc_sum_and_pack_valid(
        lines,
        regs,
        lp,
        pcs.sum_shfl0_pc as int,
        pcs.sum_shfl1_pc as int,
        pcs.pack_pc as int,
    )
    &&& pcs.stage2_pc as int == pcs.pack_pc as int + 16
    &&& wgmma_stage2_valid(lines, geo, regs, lp, pcs.stage2_pc as int, pcs.advance_pc as int)
    &&& tc_loop_advance_valid(lines, geo, regs, lp, pcs.advance_pc as int, pcs.loop_latch_pc as int)
}

} // verus!
