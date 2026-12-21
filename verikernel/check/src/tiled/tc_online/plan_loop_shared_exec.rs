//! Executable O(N) matchers certifying `plan_loop_shared` specifications.
pub use super::plan_loop_reduce_exec::*;
use super::plan_loop_shared::*;
use super::plan_pat::*;
use super::plan_pat_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Certify `tc_loop_bounds_valid`.
pub fn match_loop_bounds(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    hdr_pc: usize,
    latch_pc: usize,
    exit_pc: usize,
) -> (ok: bool)
    ensures
        ok ==> tc_loop_bounds_valid(
            lines@,
            geo,
            regs,
            lp,
            hdr_pc as int,
            latch_pc as int,
            exit_pc as int,
        ),
{
    if exit_pc >= lines.len() || latch_pc > exit_pc || exit_pc - latch_pc != 2 || hdr_pc >= latch_pc
        || latch_pc - hdr_pc <= 3 {
        return false;
    }
    match (
        &lines[hdr_pc],
        &lines[hdr_pc + 1],
        &lines[hdr_pc + 2],
        &lines[latch_pc],
        &lines[latch_pc + 1],
        &lines[exit_pc],
    ) {
        (
            FlatPtxLine::Label { id: hdr_lbl },
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: cp,
                    op: CmpOp::Lt,
                    lhs_r: iv,
                    rhs_u32: U32Operand::Reg { reg: lim },
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label: exit_lbl },
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: iv2,
                    lhs_r: iv3,
                    rhs_u32: U32Operand::Imm { val: step },
                },
            },
            FlatPtxLine::Branch { target_label: back_lbl },
            FlatPtxLine::Label { id: exit_lbl2 },
        ) => cp.id == lp.cond_pred.id && bp.id == lp.cond_pred.id && iv.id == regs.kv_j.id && lim.id
            == regs.kv_limit.id && iv2.id == regs.kv_j.id && iv3.id == regs.kv_j.id && *step
            == geo.bc && *back_lbl == *hdr_lbl && *exit_lbl2 == *exit_lbl,
        _ => false,
    }
}

/// Certify `tc_loop_prefetch_valid`.
pub(crate) fn match_loop_prefetch(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    body_pc: usize,
) -> (ok: bool)
    requires
        geo.d_halves == 1 || geo.d_halves == 2,
        geo.kv_tile_bytes <= 1_048_576,
    ensures
        ok ==> tc_loop_prefetch_valid(lines@, geo, regs, lp, body_pc as int),
{
    if lp.lsc.len() != 16 || body_pc > lines.len() || lines.len() - body_pc < 21 {
        return false;
    }
    let p_v0 = body_pc + 14;
    let p_tx = if geo.d_halves == 1 {
        p_v0
    } else {
        p_v0 + 4
    };
    if lp.pref_if_end >= lines.len() || lp.pref_inner_end != p_tx + 1 || lp.pref_if_end != p_tx
        + 2 {
        return false;
    }
    let lsc = &lp.lsc;
    let mb_pf = MbarTarget::AddrReg { addr: lsc[0] };
    let mb_pe = MbarTarget::AddrReg { addr: lsc[1] };
    let ok0 =
        matches!(
        &lines[body_pc],
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Lt, lhs_r, rhs_u32: U32Operand::Reg { reg } }
        } if dst_p.id == lp.loop_p.id && lhs_r.id == regs.k_prod.id && reg.id == regs.kv_limit.id
    );
    if !ok0 || !match_if_block(lines, body_pc + 1, lp.pref_if_end, regs.is_leader)
        || !match_if_block(lines, body_pc + 2, lp.pref_inner_end, lp.loop_p) || !match_slot_bars(
        lines,
        body_pc + 3,
        lsc[0],
        lsc[1],
        regs.full_base,
        regs.empty_base,
        regs.p_slot,
    ) || !match_mbar_wait_loop(
        lines,
        body_pc + 6,
        mb_pe,
        ParityOperand::Reg { reg: regs.p_par },
        lp.loop_p,
    ) {
        return false;
    }
    let ok_mid =
        matches!(
        &lines[body_pc + 9],
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == lsc[2].id && lhs_r.id == regs.arena_base.id && *val == geo.kv_ring_off
    )
        && matches!(
        &lines[body_pc + 10],
        FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } }
            if dst_r.id == lsc[3].id && a_r.id == regs.p_slot.id && *val == geo.slot_stride && c_r.id == lsc[2].id
    )
        && matches!(
        &lines[body_pc + 11],
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
            if dst_r.id == lsc[4].id && lhs_r.id == lsc[3].id && *val == geo.kv_tile_bytes
    );
    if !ok_mid || !match_tma_load_4d(
        lines,
        body_pc + 12,
        geo.k_map_id,
        regs.desc_k,
        lsc[3],
        regs.d0,
        regs.k_prod,
        regs.kv_head,
        regs.batch,
        mb_pf,
    ) || !match_tma_load_4d(
        lines,
        body_pc + 13,
        geo.v_map_id,
        regs.desc_v,
        lsc[4],
        regs.d0,
        regs.k_prod,
        regs.kv_head,
        regs.batch,
        mb_pf,
    ) {
        return false;
    }
    if geo.d_halves == 2 {
        let Some(d64) = regs.d64 else {
            return false;
        };
        let ok_h1 =
            matches!(
            &lines[p_v0],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[5].id && lhs_r.id == lsc[3].id && *val == geo.kv_half_bytes
        )
            && match_tma_load_4d(
            lines,
            p_v0 + 1,
            geo.k_map_id,
            regs.desc_k,
            lsc[5],
            d64,
            regs.k_prod,
            regs.kv_head,
            regs.batch,
            mb_pf,
        )
            && matches!(
                &lines[p_v0 + 2],
                FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                    if dst_r.id == lsc[5].id && lhs_r.id == lsc[4].id && *val == geo.kv_half_bytes
            )
            && match_tma_load_4d(
            lines,
            p_v0 + 3,
            geo.v_map_id,
            regs.desc_v,
            lsc[5],
            d64,
            regs.k_prod,
            regs.kv_head,
            regs.batch,
            mb_pf,
        );
        if !ok_h1 {
            return false;
        }
    }
    let tx = 2u32 * geo.kv_tile_bytes;
    matches!(
        &lines[p_tx],
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target: MbarTarget::AddrReg { addr }, tx_bytes }
        } if addr.id == lsc[0].id && *tx_bytes == tx
    )
}

/// Certify `tc_loop_wait_full_valid`.
pub fn match_loop_wait_full(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    wait_pc: usize,
    ck_r: Reg32,
) -> (ok: bool)
    ensures
        ok ==> tc_loop_wait_full_valid(lines@, geo, regs, lp, wait_pc as int, ck_r),
{
    if lp.lsc.len() != 16 || wait_pc > lines.len() || lines.len() - wait_pc < 9 {
        return false;
    }
    let lsc = &lp.lsc;
    match_slot_bars(lines, wait_pc, lsc[0], lsc[15], regs.full_base, regs.empty_base, regs.c_slot)
        && match_mbar_wait_loop(
        lines,
        wait_pc + 3,
        MbarTarget::AddrReg { addr: lsc[0] },
        ParityOperand::Reg { reg: regs.c_par },
        lp.loop_p,
    )
        && matches!(
            &lines[wait_pc + 6],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[1].id && lhs_r.id == regs.arena_base.id && *val == geo.kv_ring_off
        )
        && matches!(
            &lines[wait_pc + 7],
            FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } }
                if dst_r.id == ck_r.id && a_r.id == regs.c_slot.id && *val == geo.slot_stride && c_r.id == lsc[1].id
        )
        && matches!(
            &lines[wait_pc + 8],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == lsc[14].id && lhs_r.id == ck_r.id && *val == geo.kv_tile_bytes
        )
}

/// Certify `tc_loop_advance_valid`.
pub fn match_loop_advance(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    adv_pc: usize,
    latch_pc: usize,
) -> (ok: bool)
    ensures
        ok ==> tc_loop_advance_valid(lines@, geo, regs, lp, adv_pc as int, latch_pc as int),
{
    if lp.lsc.len() != 16 || latch_pc > lines.len() || adv_pc > latch_pc || latch_pc - adv_pc
        != 11 {
        return false;
    }
    let lsc = &lp.lsc;
    match_advance_slot(
        lines,
        adv_pc,
        geo.stages,
        lsc[0],
        lsc[1],
        lp.loop_p,
        regs.c_slot,
        regs.c_par,
    ) && match_advance_slot(
        lines,
        adv_pc + 5,
        geo.stages,
        lsc[0],
        lsc[1],
        lp.loop_p,
        regs.p_slot,
        regs.p_par,
    )
        && matches!(
            &lines[adv_pc + 10],
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } }
                if dst_r.id == regs.k_prod.id && lhs_r.id == regs.k_prod.id && *val == geo.bc
        )
}

} // verus!
