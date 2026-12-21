//! Shared final-normalization + `Xor128B` `StMatrixX4B16` + 4D `TmaStoreS2G`
//! epilogue specification for both Hopper and Blackwell two-stage kernels.
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// Exact PC length of one `(dh, chunk)` `cvt_rn_bf16x2 x4 + [col add] + swizzled + stmatrix` block.
pub open spec fn epi_chunk_len(chunk: int) -> int {
    if chunk == 0 {
        11
    } else {
        12
    }
}

/// Exact PC offset of chunk `chunk in 0..4` within a `dh` half (`47` lines total per half).
pub open spec fn epi_chunk_off(chunk: int) -> int {
    if chunk == 0 {
        0
    } else {
        11 + 12 * (chunk - 1)
    }
}

/// Exact `StMatrixX4B16` block for half `dh in 0..d_halves` (`47` lines for `dh=0`, `48` for `dh=1`).
pub open spec fn epi_st_half_valid(
    lines: Seq<FlatPtxLine>,
    regs: &TcRegs,
    epi: &TcEpiPlan,
    dh: int,
    pc: int,
) -> bool {
    let blk_base = if dh == 0 {
        regs.q_wg_smem
    } else {
        epi.blk_r
    };
    let c_pc = if dh == 0 {
        pc
    } else {
        pc + 1
    };
    &&& 0 <= pc && c_pc + 47 <= lines.len()
    &&& (dh == 1 ==> lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: epi.blk_r,
            lhs_r: regs.q_wg_smem,
            rhs_u32: U32Operand::Imm { val: 8192 },
        },
    }))
    &&& (forall|chunk: int|
        #![trigger epi_chunk_off(chunk)]
        0 <= chunk < 4 ==> {
            let p = c_pc + epi_chunk_off(chunk);
            let bi = (dh * 4 + chunk) * 8;
            let col_b = if chunk == 0 {
                regs.col_lane
            } else {
                epi.col_r
            };
            let swz_pc = if chunk == 0 {
                p + 4
            } else {
                p + 5
            };
            &&& bi + 7 < regs.o_regs@.len()
            &&& lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: epi.v_regs[0],
                    hi_f: regs.o_regs@[bi + 1],
                    lo_f: regs.o_regs@[bi],
                },
            })
            &&& lines[p + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: epi.v_regs[1],
                    hi_f: regs.o_regs@[bi + 3],
                    lo_f: regs.o_regs@[bi + 2],
                },
            })
            &&& lines[p + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: epi.v_regs[2],
                    hi_f: regs.o_regs@[bi + 5],
                    lo_f: regs.o_regs@[bi + 4],
                },
            })
            &&& lines[p + 3] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: epi.v_regs[3],
                    hi_f: regs.o_regs@[bi + 7],
                    lo_f: regs.o_regs@[bi + 6],
                },
            })
            &&& (chunk > 0 ==> lines[p + 4] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: epi.col_r,
                    lhs_r: regs.col_lane,
                    rhs_u32: U32Operand::Imm { val: (chunk * 32) as u32 },
                },
            }))
            &&& swizzled_xor128b_at(
                lines,
                swz_pc,
                epi.st_addr_r,
                epi.lin_r,
                epi.swz_r,
                blk_base,
                epi.warp_row_r,
                col_b,
            )
            &&& stm4_at(lines, swz_pc + 6, epi.st_addr_r, epi.v_regs, false)
        })
}

/// Exact leader-only 4D `TmaStoreS2G` + `BulkCommitGroup` + `BulkWaitGroup(0)` sequence.
pub open spec fn epi_tma_stores_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    epi: &TcEpiPlan,
    start_pc: int,
    end_pc: int,
) -> bool {
    let (p1, ok_w0) = if geo.d_halves == 1 {
        (
            start_pc + 1,
            tma_store_4d_at(
                lines,
                start_pc,
                geo.o_map_id,
                epi.desc_o_r,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                regs.arena_base,
            ),
        )
    } else {
        let d64 = regs.d64->Some_0;
        (
            start_pc + 3,
            tma_store_4d_at(
                lines,
                start_pc,
                geo.o_map_id,
                epi.desc_o_r,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                regs.arena_base,
            ) && start_pc + 2 < lines.len() && lines[start_pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: epi.src_tmp_r,
                    lhs_r: regs.arena_base,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }) && tma_store_4d_at(
                lines,
                start_pc + 2,
                geo.o_map_id,
                epi.desc_o_r,
                d64,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                epi.src_tmp_r,
            ),
        )
    };
    let (p2, ok_w1) = if geo.n_wgs == 1 {
        (p1, true)
    } else {
        let row_ok = 0 <= p1 && p1 + 2 < lines.len() && lines[p1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: epi.row_tmp_r,
                lhs_r: regs.q_cta_row0,
                rhs_u32: U32Operand::Imm { val: 64 },
            },
        }) && lines[p1 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: epi.src_tmp_r,
                lhs_r: regs.arena_base,
                rhs_u32: U32Operand::Imm { val: geo.q_wg_bytes },
            },
        }) && tma_store_4d_at(
            lines,
            p1 + 2,
            geo.o_map_id,
            epi.desc_o_r,
            regs.d0,
            epi.row_tmp_r,
            regs.head,
            regs.batch,
            epi.src_tmp_r,
        );
        if geo.d_halves == 1 {
            (p1 + 3, row_ok)
        } else {
            let d64 = regs.d64->Some_0;
            (
                p1 + 5,
                row_ok && p1 + 4 < lines.len() && lines[p1 + 3] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: epi.src_tmp_r,
                        lhs_r: regs.arena_base,
                        rhs_u32: U32Operand::Imm { val: (geo.q_wg_bytes + 8192) as u32 },
                    },
                }) && tma_store_4d_at(
                    lines,
                    p1 + 4,
                    geo.o_map_id,
                    epi.desc_o_r,
                    d64,
                    epi.row_tmp_r,
                    regs.head,
                    regs.batch,
                    epi.src_tmp_r,
                ),
            )
        }
    };
    &&& (geo.d_halves == 2 ==> regs.d64 is Some)
    &&& ok_w0 && ok_w1
    &&& end_pc == p2 + 2 && 0 <= p2 && p2 + 1 < lines.len()
    &&& lines[p2] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
    &&& lines[p2 + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
    })
}

/// Complete epilogue specification `[loop_exit_pc + 1 .. ret_pc]`.
#[verifier::opaque]
pub open spec fn tc_epilogue_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pcs: &TcPcs,
    epi: &TcEpiPlan,
) -> bool {
    let o_len = regs.o_regs@.len();
    let rcp = pcs.epi_rcp_pc as int;
    let bar0 = pcs.epi_bar0_pc as int;
    let st = pcs.epi_st_pc as int;
    let fence = pcs.epi_fence_pc as int;
    let bar1 = pcs.epi_bar1_pc as int;
    let st_if = pcs.epi_store_if_pc as int;
    let ret = pcs.ret_pc as int;
    let st_total = if geo.d_halves == 1 {
        47int
    } else {
        95int
    };
    &&& o_len == geo.o_reg_count()
    &&& pcs.loop_exit_pc as int + 1 == rcp
    &&& rcp + 3 + o_len == bar0
    &&& st == (match geo.backend {
        TcBackend::Wgmma => bar0 + 2,
        TcBackend::MmaSync => bar0 + 1,
    })
    &&& fence == st + st_total
    &&& bar1 == fence + 1
    &&& st_if == bar1 + 1
    &&& ret == epi.store_end_pc as int + 1 && ret + 1 == lines.len()
    &&& lines[rcp] == (FlatPtxLine::Inst {
        inst: KernelInst::LoadParamTensorMap { dst_rd: epi.desc_o_r, param_id: geo.o_param_id },
    })
    &&& lines[rcp + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::RcpApproxFtzF32 { dst_f: epi.inv0_r, src_f: regs.l0 },
    })
    &&& lines[rcp + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::RcpApproxFtzF32 { dst_f: epi.inv1_r, src_f: regs.l1 },
    })
    &&& (forall|oi: int|
        #![trigger lines[rcp + 3 + oi]]
        0 <= oi < o_len ==> {
            let o_r = regs.o_regs@[oi];
            let inv_r = if (oi % 4) < 2 {
                epi.inv0_r
            } else {
                epi.inv1_r
            };
            lines[rcp + 3 + oi] == (FlatPtxLine::Inst {
                inst: KernelInst::MulRnF32 {
                    dst_f: o_r,
                    lhs_f: o_r,
                    rhs_f32: F32Operand::Reg { reg: inv_r },
                },
            })
        })
    &&& lines[bar0] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& (match geo.backend {
        TcBackend::Wgmma => regs.warp is Some && lines[bar0 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 {
                dst_r: epi.warp_row_r,
                a_r: regs.warp->Some_0,
                b_u32: U32Operand::Imm { val: 16 },
                c_r: regs.lane_lo16,
            },
        }),
        TcBackend::MmaSync => regs.warp_row == Some(epi.warp_row_r),
    })
    &&& epi_st_half_valid(lines, regs, epi, 0, st)
    &&& (geo.d_halves == 2 ==> epi_st_half_valid(lines, regs, epi, 1, st + 47))
    &&& lines[fence] == (FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
    &&& lines[bar1] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& if_block_bounds(lines, st_if, epi.store_end_pc as int, regs.is_leader)
    &&& epi_tma_stores_valid(lines, geo, regs, epi, st_if + 1, epi.store_end_pc as int)
    &&& lines[ret] == FlatPtxLine::Ret
}

} // verus!
