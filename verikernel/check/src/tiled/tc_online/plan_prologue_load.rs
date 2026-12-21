//! Q loads and guarded KV prefetch slots in the prologue.
use super::plan_pat::*;
use super::plan_prologue::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exact Q TMA load sequence for `(w in 0..n_wgs, dh in 0..d_halves)` plus `ExpectTx`.
#[verifier::opaque]
pub open spec fn q_tma_loads_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    start_pc: int,
    end_pc: int,
) -> bool {
    let q_mb = MbarTarget::StaticRegion { region_id: geo.q_bar_region };
    let (p1, ok_w0) = if geo.d_halves == 1 {
        (
            start_pc + 1,
            tma_load_4d_at(
                lines,
                start_pc,
                geo.q_map_id,
                pm.desc_q,
                regs.arena_base,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ),
        )
    } else {
        let d64 = regs.d64->Some_0;
        (
            start_pc + 3,
            tma_load_4d_at(
                lines,
                start_pc,
                geo.q_map_id,
                pm.desc_q,
                regs.arena_base,
                regs.d0,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ) && start_pc + 2 < lines.len() && lines[start_pc + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: pm.q_dst_r,
                    lhs_r: regs.arena_base,
                    rhs_u32: U32Operand::Imm { val: 8192 },
                },
            }) && tma_load_4d_at(
                lines,
                start_pc + 2,
                geo.q_map_id,
                pm.desc_q,
                pm.q_dst_r,
                d64,
                regs.q_cta_row0,
                regs.head,
                regs.batch,
                q_mb,
            ),
        )
    };
    let (p2, ok_w1) = if geo.n_wgs == 1 {
        (p1, true)
    } else {
        let row_ok = 0 <= p1 < lines.len() && lines[p1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.q_row_r,
                lhs_r: regs.q_cta_row0,
                rhs_u32: U32Operand::Imm { val: 64 },
            },
        }) && p1 + 2 < lines.len() && lines[p1 + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.q_dst_r,
                lhs_r: regs.arena_base,
                rhs_u32: U32Operand::Imm { val: geo.q_wg_bytes },
            },
        }) && tma_load_4d_at(
            lines,
            p1 + 2,
            geo.q_map_id,
            pm.desc_q,
            pm.q_dst_r,
            regs.d0,
            pm.q_row_r,
            regs.head,
            regs.batch,
            q_mb,
        );
        if geo.d_halves == 1 {
            (p1 + 3, row_ok)
        } else {
            let d64 = regs.d64->Some_0;
            (
                p1 + 5,
                row_ok && p1 + 4 < lines.len() && lines[p1 + 3] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: pm.q_dst_r,
                        lhs_r: regs.arena_base,
                        rhs_u32: U32Operand::Imm { val: (geo.q_wg_bytes + 8192) as u32 },
                    },
                }) && tma_load_4d_at(
                    lines,
                    p1 + 4,
                    geo.q_map_id,
                    pm.desc_q,
                    pm.q_dst_r,
                    d64,
                    pm.q_row_r,
                    regs.head,
                    regs.batch,
                    q_mb,
                ),
            )
        }
    };
    &&& (geo.d_halves == 2 ==> regs.d64 is Some)
    &&& ok_w0 && ok_w1
    &&& end_pc == p2 + 1 && 0 <= p2 < lines.len()
    &&& lines[p2] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: q_mb, tx_bytes: geo.q_bytes },
    })
}

/// Exact guarded KV prologue prefetch slot `s in 0..stages - 1`.
#[verifier::opaque]
pub open spec fn kv_pref_slot_valid(
    lines: Seq<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    pm: &TcPrologueMeta,
    s: u32,
    pc: int,
    end_pc: int,
) -> bool {
    let mb = MbarTarget::AddrReg { addr: pm.pref_f_r };
    let k_smem = if s == 0 {
        pm.kv_ring_p_r
    } else {
        pm.pref_k_r
    };
    let p_k = if s == 0 {
        pc + 7
    } else {
        pc + 8
    };
    let p_after_v0 = p_k + 3;
    let p_tx = if geo.d_halves == 1 {
        p_after_v0
    } else {
        p_after_v0 + 4
    };
    &&& 0 <= pc && p_tx + 1 == end_pc && end_pc < lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MovU32 {
            dst_r: pm.pref_j_r,
            src_u32: U32Operand::Imm { val: (s * geo.bc) as u32 },
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: pm.top_p,
            op: CmpOp::Lt,
            lhs_r: pm.pref_j_r,
            rhs_u32: U32Operand::Reg { reg: regs.kv_limit },
        },
    })
    &&& if_block_bounds(lines, pc + 2, end_pc, pm.top_p)
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: pm.pref_s_r, src_u32: U32Operand::Imm { val: s } },
    })
    &&& slot_bars_at(
        lines,
        pc + 4,
        pm.pref_f_r,
        pm.pref_e_r,
        regs.full_base,
        regs.empty_base,
        pm.pref_s_r,
    )
    &&& (s > 0 ==> lines[pc + 7] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.pref_k_r,
            lhs_r: pm.kv_ring_p_r,
            rhs_u32: U32Operand::Imm { val: (s * geo.slot_stride) as u32 },
        },
    }))
    &&& lines[p_k] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: pm.pref_v_r,
            lhs_r: k_smem,
            rhs_u32: U32Operand::Imm { val: geo.kv_tile_bytes },
        },
    })
    &&& tma_load_4d_at(
        lines,
        p_k + 1,
        geo.k_map_id,
        regs.desc_k,
        k_smem,
        regs.d0,
        pm.pref_j_r,
        regs.kv_head,
        regs.batch,
        mb,
    )
    &&& tma_load_4d_at(
        lines,
        p_k + 2,
        geo.v_map_id,
        regs.desc_v,
        pm.pref_v_r,
        regs.d0,
        pm.pref_j_r,
        regs.kv_head,
        regs.batch,
        mb,
    )
    &&& (geo.d_halves == 2 ==> {
        let d64 = regs.d64->Some_0;
        &&& regs.d64 is Some
        &&& lines[p_after_v0] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.pref_h1_r,
                lhs_r: k_smem,
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_after_v0 + 1,
            geo.k_map_id,
            regs.desc_k,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        )
        &&& lines[p_after_v0 + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: pm.pref_h1_r,
                lhs_r: pm.pref_v_r,
                rhs_u32: U32Operand::Imm { val: geo.kv_half_bytes },
            },
        })
        &&& tma_load_4d_at(
            lines,
            p_after_v0 + 3,
            geo.v_map_id,
            regs.desc_v,
            pm.pref_h1_r,
            d64,
            pm.pref_j_r,
            regs.kv_head,
            regs.batch,
            mb,
        )
    })
    &&& lines[p_tx] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx {
            target: mb,
            tx_bytes: (2 * geo.kv_tile_bytes) as u32,
        },
    })
}

} // verus!
