//! Epilogue shared-memory writes and TMA store matchers.
use super::plan_epi::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

pub(super) fn match_epi_st_half(
    lines: &Vec<FlatPtxLine>,
    regs: &TcRegs,
    epi: &TcEpiPlan,
    dh: usize,
    pc: usize,
) -> (ok: bool)
    requires
        dh == 0 || dh == 1,
        regs.o_regs@.len() == 32 || regs.o_regs@.len() == 64,
        dh == 1 ==> regs.o_regs@.len() == 64,
    ensures
        ok ==> epi_st_half_valid(lines@, regs, epi, dh as int, pc as int),
{
    let blk_base = if dh == 0 {
        regs.q_wg_smem
    } else {
        epi.blk_r
    };
    let need: usize = if dh == 0 {
        47
    } else {
        48
    };
    if pc > lines.len() || lines.len() - pc < need {
        return false;
    }
    if dh == 1 {
        let ok_b =
            matches!(
            &lines[pc],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8192 } } }
                if dst_r.id == epi.blk_r.id && lhs_r.id == regs.q_wg_smem.id
        );
        if !ok_b {
            return false;
        }
    }
    let c_pc = if dh == 0 {
        pc
    } else {
        pc + 1
    };
    let mut chunk: usize = 0;
    while chunk < 4
        invariant
            chunk <= 4,
            dh == 0 || dh == 1,
            regs.o_regs@.len() == 32 || regs.o_regs@.len() == 64,
            dh == 1 ==> regs.o_regs@.len() == 64,
            blk_base == (if dh == 0 {
                regs.q_wg_smem
            } else {
                epi.blk_r
            }),
            c_pc as int + 47 <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                #![trigger epi_chunk_off(k)]
                0 <= k < chunk as int ==> {
                    let p = c_pc as int + epi_chunk_off(k);
                    let bi = (dh as int * 4 + k) * 8;
                    let col_b = if k == 0 {
                        regs.col_lane
                    } else {
                        epi.col_r
                    };
                    let swz_pc = if k == 0 {
                        p + 4
                    } else {
                        p + 5
                    };
                    &&& bi + 7 < regs.o_regs@.len()
                    &&& lines@[p] == (FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 {
                            dst_r: epi.v_regs[0],
                            hi_f: regs.o_regs@[bi + 1],
                            lo_f: regs.o_regs@[bi],
                        },
                    })
                    &&& lines@[p + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 {
                            dst_r: epi.v_regs[1],
                            hi_f: regs.o_regs@[bi + 3],
                            lo_f: regs.o_regs@[bi + 2],
                        },
                    })
                    &&& lines@[p + 2] == (FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 {
                            dst_r: epi.v_regs[2],
                            hi_f: regs.o_regs@[bi + 5],
                            lo_f: regs.o_regs@[bi + 4],
                        },
                    })
                    &&& lines@[p + 3] == (FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 {
                            dst_r: epi.v_regs[3],
                            hi_f: regs.o_regs@[bi + 7],
                            lo_f: regs.o_regs@[bi + 6],
                        },
                    })
                    &&& (k > 0 ==> lines@[p + 4] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: epi.col_r,
                            lhs_r: regs.col_lane,
                            rhs_u32: U32Operand::Imm { val: (k * 32) as u32 },
                        },
                    }))
                    &&& swizzled_xor128b_at(
                        lines@,
                        swz_pc,
                        epi.st_addr_r,
                        epi.lin_r,
                        epi.swz_r,
                        blk_base,
                        epi.warp_row_r,
                        col_b,
                    )
                    &&& stm4_at(lines@, swz_pc + 6, epi.st_addr_r, epi.v_regs, false)
                },
        decreases 4 - chunk,
    {
        let off: usize = if chunk == 0 {
            0
        } else {
            11 + 12 * (chunk - 1)
        };
        let p = c_pc + off;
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
        let ok_c =
            matches!(&lines[p], FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } }
                if dst_r.id == epi.v_regs[0].id && hi_f.id == regs.o_regs[bi + 1].id && lo_f.id == regs.o_regs[bi].id)
            && matches!(&lines[p + 1], FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } }
                if dst_r.id == epi.v_regs[1].id && hi_f.id == regs.o_regs[bi + 3].id && lo_f.id == regs.o_regs[bi + 2].id)
            && matches!(&lines[p + 2], FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } }
                if dst_r.id == epi.v_regs[2].id && hi_f.id == regs.o_regs[bi + 5].id && lo_f.id == regs.o_regs[bi + 4].id)
            && matches!(&lines[p + 3], FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } }
                if dst_r.id == epi.v_regs[3].id && hi_f.id == regs.o_regs[bi + 7].id && lo_f.id == regs.o_regs[bi + 6].id)
            && (chunk == 0
            || matches!(&lines[p + 4], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == epi.col_r.id && lhs_r.id == regs.col_lane.id && *val == (chunk as u32) * 32))
            && match_swizzled_xor128b(
            lines,
            swz_pc,
            epi.st_addr_r,
            epi.lin_r,
            epi.swz_r,
            blk_base,
            epi.warp_row_r,
            col_b,
        );
        let ok_st = match &lines[swz_pc + 6] {
            FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false },
            } if addr_r.id == epi.st_addr_r.id && vals_r4[0].id == epi.v_regs[0].id && vals_r4[1].id
                == epi.v_regs[1].id && vals_r4[2].id == epi.v_regs[2].id && vals_r4[3].id
                == epi.v_regs[3].id => {
                proof {
                    assert(vals_r4@ =~= epi.v_regs@);
                }
                true
            },
            _ => false,
        };
        if !ok_c || !ok_st {
            return false;
        }
        chunk += 1;
    }
    true
}

pub(super) fn match_epi_tma_stores(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    epi: &TcEpiPlan,
    start_pc: usize,
    end_pc: usize,
) -> (ok: bool)
    requires
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.n_wgs == 1 || geo.n_wgs == 2,
        geo.q_wg_bytes <= 1_048_576,
    ensures
        ok ==> epi_tma_stores_valid(lines@, geo, regs, epi, start_pc as int, end_pc as int),
{
    let w0_len: usize = if geo.d_halves == 1 {
        1
    } else {
        3
    };
    let w1_len: usize = if geo.n_wgs == 1 {
        0
    } else if geo.d_halves == 1 {
        3
    } else {
        5
    };
    if end_pc >= lines.len() || start_pc > end_pc || end_pc - start_pc != w0_len + w1_len + 2 {
        return false;
    }
    if !match_tma_store_4d(
        lines,
        start_pc,
        geo.o_map_id,
        epi.desc_o_r,
        regs.d0,
        regs.q_cta_row0,
        regs.head,
        regs.batch,
        regs.arena_base,
    ) {
        return false;
    }
    if geo.d_halves == 2 {
        let Some(d64) = regs.d64 else {
            return false;
        };
        let ok =
            matches!(&lines[start_pc + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 8192 } } }
                if dst_r.id == epi.src_tmp_r.id && lhs_r.id == regs.arena_base.id)
            && match_tma_store_4d(
            lines,
            start_pc + 2,
            geo.o_map_id,
            epi.desc_o_r,
            d64,
            regs.q_cta_row0,
            regs.head,
            regs.batch,
            epi.src_tmp_r,
        );
        if !ok {
            return false;
        }
    }
    let p1 = start_pc + w0_len;
    if geo.n_wgs == 2 {
        let ok_r =
            matches!(&lines[p1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 64 } } }
                if dst_r.id == epi.row_tmp_r.id && lhs_r.id == regs.q_cta_row0.id)
            && matches!(&lines[p1 + 1], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == epi.src_tmp_r.id && lhs_r.id == regs.arena_base.id && *val == geo.q_wg_bytes)
            && match_tma_store_4d(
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
        if !ok_r {
            return false;
        }
        if geo.d_halves == 2 {
            let Some(d64) = regs.d64 else {
                return false;
            };
            let off1 = geo.q_wg_bytes + 8192u32;
            let ok2 =
                matches!(&lines[p1 + 3], FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                    if dst_r.id == epi.src_tmp_r.id && lhs_r.id == regs.arena_base.id && *val == off1)
                && match_tma_store_4d(
                lines,
                p1 + 4,
                geo.o_map_id,
                epi.desc_o_r,
                d64,
                epi.row_tmp_r,
                regs.head,
                regs.batch,
                epi.src_tmp_r,
            );
            if !ok2 {
                return false;
            }
        }
    }
    let p2 = p1 + w1_len;
    matches!(&lines[p2], FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
        && matches!(&lines[p2 + 1], FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false } })
}

} // verus!
