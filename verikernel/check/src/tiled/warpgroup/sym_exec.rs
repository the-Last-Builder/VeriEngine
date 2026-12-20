//! Verified executable symbolic stepper (`exec_step_sym_inst`)
//! matching `wg_step_sym_inst` for `plan_extract`.
use super::sym::*;
use super::sym_eq::*;
use super::sym_step::*;
use super::WgLayout;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, SwizzleKind};
use vstd::prelude::*;

verus! {

fn exec_wgmma_desc_upper_imm(sw: SwizzleKind) -> (out: u64)
    ensures
        out == wgmma_desc_upper_imm(sw),
{
    match sw {
        SwizzleKind::Xor128B => (1u64 << 16) | (64u64 << 32) | (1u64 << 62),
        SwizzleKind::Xor64B => (1u64 << 16) | (32u64 << 32) | (2u64 << 62),
        SwizzleKind::Xor32B => (1u64 << 16) | (16u64 << 32) | (3u64 << 62),
        _ => 0u64,
    }
}

fn exec_mask_to_swizzle(mask: u32) -> (out: Option<SwizzleKind>)
    ensures
        out == mask_to_swizzle(mask),
{
    if mask == 1 {
        Some(SwizzleKind::Xor32B)
    } else if mask == 3 {
        Some(SwizzleKind::Xor64B)
    } else if mask == 7 {
        Some(SwizzleKind::Xor128B)
    } else {
        None
    }
}

fn set_r(cur: &ExecWgSymFile, dst: usize, v: WgSymU32) -> (out: ExecWgSymFile)
    requires
        dst < cur@.r.len(),
    ensures
        out@ == (WgSymFile { r: cur@.r.update(dst as int, v), ..cur@ }),
{
    let mut next = cur.clone_file();
    next.r.set(dst, v);
    next
}

fn set_rd(cur: &ExecWgSymFile, dst: usize, v: WgSymU64) -> (out: ExecWgSymFile)
    requires
        dst < cur@.rd.len(),
    ensures
        out@ == (WgSymFile { rd: cur@.rd.update(dst as int, v), ..cur@ }),
{
    let mut next = cur.clone_file();
    next.rd.set(dst, v);
    next
}

fn set_p(cur: &ExecWgSymFile, dst: usize, v: WgSymPred) -> (out: ExecWgSymFile)
    requires
        dst < cur@.p.len(),
    ensures
        out@ == (WgSymFile { p: cur@.p.update(dst as int, v), ..cur@ }),
{
    let mut next = cur.clone_file();
    next.p.set(dst, v);
    next
}

/// Executable mirror of `wg_step_sym_u32_alu`.
pub fn exec_step_sym_u32_alu(
    lay: &WgLayout,
    epi_off: u32,
    cur: &ExecWgSymFile,
    inst: &KernelInst,
) -> (out: Option<ExecWgSymFile>)
    ensures
        out is Some ==> wg_step_sym_u32_alu(*lay, epi_off, cur@, *inst, out->Some_0@),
{
    proof {
        reveal(wg_step_sym_u32_alu);
    }
    match *inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            let d = dst_r.id as usize;
            let l = lhs_r.id as usize;
            if d >= cur.r.len() || l >= cur.r.len() {
                return None;
            }
            let stages8: u64 = (lay.stages as u64) * 8u64;
            let tile_n2: u64 = 2u64 * (lay.tile_n as u64);
            let res: Option<WgSymU32> = match (cur.r[l], rhs_u32) {
                (
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: 0 },
                    U32Operand::Imm { val },
                ) if (region == lay.full_region || region == lay.empty_region) && (val as u64)
                    < stages8 => Some(
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: val },
                ),
                (
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: 0 },
                    U32Operand::Imm { val },
                ) if region == lay.arena_region && epi_off > 0 && val == epi_off => Some(
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: val },
                ),
                (
                    WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: 0 },
                    U32Operand::Imm { val },
                ) if region == lay.arena_region && slot_stride == lay.slot_stride && val
                    == lay.b_off => Some(
                    WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: val },
                ),
                (
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: 0 },
                    U32Operand::Reg { reg },
                ) if (reg.id as usize) < cur.r.len() && sym_u32_eq(
                    cur.r[reg.id as usize],
                    WgSymU32::RingSlotOff8,
                ) && (region == lay.full_region || region == lay.empty_region) => Some(
                    WgSymU32::SmemAddr { region, slot_stride: 8, wg_a_off: false, const_off: 0 },
                ),
                (
                    WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: 0 },
                    U32Operand::Reg { reg },
                ) if region == lay.arena_region && slot_stride == lay.slot_stride && (
                reg.id as usize) < cur.r.len() && sym_u32_eq(
                    cur.r[reg.id as usize],
                    WgSymU32::AWgOff,
                ) => Some(WgSymU32::SmemAddr { region, slot_stride, wg_a_off: true, const_off: 0 }),
                (
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off },
                    U32Operand::Reg { reg },
                ) if region == lay.arena_region && epi_off > 0 && const_off == epi_off && (
                reg.id as usize) < cur.r.len() => match cur.r[reg.id as usize] {
                    WgSymU32::EpiSwzOff { col_off, swizzle } => Some(
                        WgSymU32::EpiSwzAddr { col_off, swizzle },
                    ),
                    WgSymU32::EpiLinOff(col_off) => Some(
                        WgSymU32::EpiSwzAddr { col_off, swizzle: SwizzleKind::Linear },
                    ),
                    _ => None,
                },
                (WgSymU32::RingSlot, U32Operand::Imm { val: 1 }) => Some(WgSymU32::RingSlotPlus1),
                (WgSymU32::LoopK, U32Operand::Imm { val }) if val == lay.tile_k => Some(
                    WgSymU32::LoopKNext,
                ),
                (WgSymU32::MBase, U32Operand::Reg { reg }) if (reg.id as usize) < cur.r.len()
                    && sym_u32_eq(cur.r[reg.id as usize], WgSymU32::WgMOff) => Some(
                    WgSymU32::WgMBase,
                ),
                (WgSymU32::WgMBase, U32Operand::Reg { reg }) if (reg.id as usize) < cur.r.len()
                    && sym_u32_eq(cur.r[reg.id as usize], WgSymU32::LocalRow) => Some(
                    WgSymU32::GlobalRow(0),
                ),
                (WgSymU32::MBase, U32Operand::Reg { reg }) if lay.cons_wgs == 1 && (reg.id as usize)
                    < cur.r.len() && sym_u32_eq(cur.r[reg.id as usize], WgSymU32::LocalRow) => Some(
                    WgSymU32::GlobalRow(0),
                ),
                (WgSymU32::GlobalRow(r), U32Operand::Imm { val }) if (r as u64) + (val as u64)
                    <= 8u64 => Some(WgSymU32::GlobalRow(((r as u64) + (val as u64)) as u32)),
                (WgSymU32::NBase, U32Operand::Reg { reg }) if (reg.id as usize) < cur.r.len()
                    && sym_u32_eq(cur.r[reg.id as usize], WgSymU32::PairCol) => Some(
                    WgSymU32::GlobalCol(0),
                ),
                (WgSymU32::GlobalCol(c), U32Operand::Imm { val }) if (c as u64) + (val as u64)
                    + 6u64 < (lay.tile_n as u64) => Some(
                    WgSymU32::GlobalCol(((c as u64) + (val as u64)) as u32),
                ),
                (WgSymU32::WgMOff, U32Operand::Reg { reg }) if (reg.id as usize) < cur.r.len()
                    && sym_u32_eq(cur.r[reg.id as usize], WgSymU32::WarpStRow) => Some(
                    WgSymU32::StRow,
                ),
                (WgSymU32::LaneColBytes(c), U32Operand::Imm { val }) if (c as u64) + (val as u64)
                    + 16u64 < tile_n2 => Some(
                    WgSymU32::LaneColBytes(((c as u64) + (val as u64)) as u32),
                ),
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } } => {
            let d = dst_r.id as usize;
            let l = lhs_r.id as usize;
            if d < cur.r.len() && l < cur.r.len() && sym_u32_eq(cur.r[l], WgSymU32::WgId) {
                Some(set_r(cur, d, WgSymU32::ConsWg))
            } else {
                None
            }
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let d = dst_r.id as usize;
            let l = lhs_r.id as usize;
            if d >= cur.r.len() || l >= cur.r.len() {
                return None;
            }
            let wga: u64 = 64u64 * (lay.tile_k as u64) * 2u64;
            let res = match cur.r[l] {
                WgSymU32::CtaY if val == lay.tile_m => Some(WgSymU32::MBase),
                WgSymU32::CtaX if val == lay.tile_n => Some(WgSymU32::NBase),
                WgSymU32::ConsWg if (val as u64) == wga => Some(WgSymU32::AWgOff),
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            let d = dst_r.id as usize;
            let a = a_r.id as usize;
            let c = c_r.id as usize;
            if d >= cur.r.len() || a >= cur.r.len() || c >= cur.r.len() {
                return None;
            }
            let tn2: u64 = 2u64 * (lay.tile_n as u64);
            let res = match (cur.r[a], cur.r[c]) {
                (
                    WgSymU32::RingSlot,
                    WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off: 0 },
                ) if region == lay.arena_region && val == lay.slot_stride => Some(
                    WgSymU32::SmemAddr { region, slot_stride: val, wg_a_off: false, const_off: 0 },
                ),
                (WgSymU32::WgWarp, WgSymU32::QuadId) if val == 16 => Some(WgSymU32::LocalRow),
                (WgSymU32::WgWarp, WgSymU32::LaneMod16) if val == 16 => Some(WgSymU32::WarpStRow),
                (WgSymU32::GlobalRow(ro), WgSymU32::GlobalCol(co)) if (val as u64)
                    == lay.n_val => Some(WgSymU32::FlatOut { row_off: ro, col_off: co }),
                (WgSymU32::StRow, WgSymU32::LaneColBytes(co)) if (val as u64) == tn2 => Some(
                    WgSymU32::EpiLinOff(co),
                ),
                (WgSymU32::WarpStRow, WgSymU32::LaneColBytes(co)) if lay.cons_wgs == 1 && (
                val as u64) == tn2 => Some(WgSymU32::EpiLinOff(co)),
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            let d = dst_r.id as usize;
            let s = src_r.id as usize;
            if d >= cur.r.len() || s >= cur.r.len() {
                return None;
            }
            let res = match (cur.r[s], shift) {
                (WgSymU32::RingSlot, 3) => Some(WgSymU32::RingSlotOff8),
                (WgSymU32::ConsWg, 6) => Some(WgSymU32::WgMOff),
                (WgSymU32::LaneMod4, 1) => Some(WgSymU32::PairCol),
                (WgSymU32::LaneHi16, 4) => Some(WgSymU32::LaneColBytes(0)),
                (WgSymU32::EpiSwzMask { col_off, mask }, 4) => match exec_mask_to_swizzle(mask) {
                    Some(swizzle) => Some(WgSymU32::EpiSwzShift { col_off, swizzle }),
                    None => None,
                },
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let d = dst_r.id as usize;
            let s = src_r.id as usize;
            if d >= cur.r.len() || s >= cur.r.len() {
                return None;
            }
            let res = match (cur.r[s], shift) {
                (WgSymU32::TidX, 7) => Some(WgSymU32::WgId),
                (WgSymU32::WgTid, 5) => Some(WgSymU32::WgWarp),
                (WgSymU32::LaneId, 2) => Some(WgSymU32::QuadId),
                (WgSymU32::LaneId, 4) => Some(WgSymU32::LaneHi16),
                (WgSymU32::EpiLinOff(c), 7) => Some(WgSymU32::EpiSwzShr7(c)),
                (WgSymU32::SmemAddr { region, slot_stride, wg_a_off, const_off }, 4) if region
                    == lay.arena_region && slot_stride == lay.slot_stride => if const_off
                    == lay.b_off && !wg_a_off {
                    Some(WgSymU32::GmmaAddrShr4 { is_b: true })
                } else if const_off == lay.a_off && (wg_a_off || lay.cons_wgs == 1) {
                    Some(WgSymU32::GmmaAddrShr4 { is_b: false })
                } else {
                    None
                },
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let d = dst_r.id as usize;
            let s = src_r.id as usize;
            if d >= cur.r.len() || s >= cur.r.len() {
                return None;
            }
            let res = match (cur.r[s], mask) {
                (WgSymU32::TidX, 127) => Some(WgSymU32::WgTid),
                (WgSymU32::LaneId, 3) => Some(WgSymU32::LaneMod4),
                (WgSymU32::LaneId, 15) => Some(WgSymU32::LaneMod16),
                (WgSymU32::GmmaAddrShr4 { is_b }, 0x3fff) => Some(WgSymU32::GmmaAddrLo14 { is_b }),
                (WgSymU32::EpiSwzShr7(c), m) if m == 1 || m == 3 || m == 7 => Some(
                    WgSymU32::EpiSwzMask { col_off: c, mask: m },
                ),
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            let d = dst_r.id as usize;
            let l = lhs_r.id as usize;
            if d >= cur.r.len() || l >= cur.r.len() {
                return None;
            }
            let res = match (cur.r[l], rhs_u32) {
                (WgSymU32::RingParity, U32Operand::Imm { val: 1 }) => Some(
                    WgSymU32::RingParityFlip,
                ),
                (WgSymU32::EpiLinOff(c), U32Operand::Reg { reg }) if (reg.id as usize)
                    < cur.r.len() => match cur.r[reg.id as usize] {
                    WgSymU32::EpiSwzShift { col_off, swizzle } if col_off == c => Some(
                        WgSymU32::EpiSwzOff { col_off: c, swizzle },
                    ),
                    _ => None,
                },
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            let d = dst_r.id as usize;
            let p = pred.id as usize;
            if d >= cur.r.len() || p >= cur.p.len() || !sym_pred_eq(cur.p[p], WgSymPred::WrapCond) {
                return None;
            }
            let res = match (a_u32, b_u32) {
                (U32Operand::Reg { reg: ar }, U32Operand::Reg { reg: br }) if (ar.id as usize)
                    < cur.r.len() && (br.id as usize) < cur.r.len() && sym_u32_eq(
                    cur.r[ar.id as usize],
                    WgSymU32::RingParityFlip,
                ) && sym_u32_eq(cur.r[br.id as usize], WgSymU32::RingParity) => Some(
                    WgSymU32::RingParityAdv,
                ),
                (U32Operand::Imm { val: 0 }, U32Operand::Reg { reg: br }) if (br.id as usize)
                    < cur.r.len() && sym_u32_eq(
                    cur.r[br.id as usize],
                    WgSymU32::RingSlotPlus1,
                ) => Some(WgSymU32::RingSlotAdv),
                _ => None,
            };
            match res {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        _ => None,
    }
}

/// Executable mirror of `wg_step_sym_inst`.
pub fn exec_step_sym_inst(
    lay: &WgLayout,
    epi_off: u32,
    c_param_id: Option<u32>,
    cur: &ExecWgSymFile,
    inst: &KernelInst,
) -> (out: Option<ExecWgSymFile>)
    ensures
        out is Some ==> wg_step_sym_inst(*lay, epi_off, c_param_id, cur@, *inst, out->Some_0@),
{
    match *inst {
        KernelInst::ReadSpecial { dst_r, reg } => {
            let d = dst_r.id as usize;
            if d >= cur.r.len() {
                return None;
            }
            let sym = match reg {
                SpecialReg::TidX => Some(WgSymU32::TidX),
                SpecialReg::LaneId => Some(WgSymU32::LaneId),
                SpecialReg::CtaIdX => Some(WgSymU32::CtaX),
                SpecialReg::CtaIdY => Some(WgSymU32::CtaY),
                _ => None,
            };
            match sym {
                Some(v) => Some(set_r(cur, d, v)),
                None => None,
            }
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            let d = dst_r.id as usize;
            if d < cur.r.len() {
                Some(set_r(cur, d, WgSymU32::Const(val)))
            } else {
                None
            }
        },
        KernelInst::SmemBase { dst_r, region_id } => {
            let d = dst_r.id as usize;
            if d < cur.r.len() && (region_id == lay.full_region || region_id == lay.empty_region
                || region_id == lay.arena_region) {
                Some(
                    set_r(
                        cur,
                        d,
                        WgSymU32::SmemAddr {
                            region: region_id,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: 0,
                        },
                    ),
                )
            } else {
                None
            }
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let d = dst_rd.id as usize;
            if d < cur.rd.len() && param_id == lay.out_param_id {
                Some(set_rd(cur, d, WgSymU64::OutPtr))
            } else {
                None
            }
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            let d = dst_rd.id as usize;
            let c_match = match c_param_id {
                Some(pid) => param_id == pid,
                None => false,
            };
            if d < cur.rd.len() && (param_id == lay.a_param_id || param_id == lay.b_param_id
                || c_match) {
                Some(set_rd(cur, d, WgSymU64::TensorMap(param_id)))
            } else {
                None
            }
        },
        KernelInst::MovF32 { src_f32: F32Operand::Bits { bits: 0 }, .. } => Some(cur.clone_file()),
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            let d = dst_p.id as usize;
            let l = lhs_r.id as usize;
            if d >= cur.p.len() || l >= cur.r.len() {
                return None;
            }
            let res: Option<WgSymPred> = match (op, cur.r[l], rhs_u32) {
                (CmpOp::Eq, WgSymU32::TidX, U32Operand::Imm { val: 0 }) => Some(
                    WgSymPred::IsLeader,
                ),
                (CmpOp::Eq, WgSymU32::WgId, U32Operand::Imm { val: 0 }) => Some(WgSymPred::IsProd),
                (CmpOp::Eq, WgSymU32::TidX, U32Operand::Imm { val: 128 }) => Some(
                    WgSymPred::IsConsLeader,
                ),
                (CmpOp::Lt, WgSymU32::LoopK, U32Operand::Reg { reg }) if (reg.id as usize)
                    < cur.r.len() && lay.k_val <= u32::MAX as u64 && sym_u32_eq(
                    cur.r[reg.id as usize],
                    WgSymU32::Const(lay.k_val as u32),
                ) => Some(WgSymPred::KCond),
                (CmpOp::Eq, WgSymU32::RingSlotPlus1, U32Operand::Imm { val }) if val
                    == lay.stages => Some(WgSymPred::WrapCond),
                _ => None,
            };
            match res {
                Some(v) => Some(set_p(cur, d, v)),
                None => None,
            }
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            let d = dst_rd.id as usize;
            let s = src_r.id as usize;
            if d >= cur.rd.len() || s >= cur.r.len() {
                return None;
            }
            match cur.r[s] {
                WgSymU32::GmmaAddrLo14 { is_b } => Some(
                    set_rd(cur, d, WgSymU64::GmmaDescLo { is_b }),
                ),
                _ => None,
            }
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            let d = dst_rd.id as usize;
            let s = src_rd.id as usize;
            if d >= cur.rd.len() || s >= cur.rd.len() {
                return None;
            }
            match cur.rd[s] {
                WgSymU64::GmmaDescLo { is_b } => {
                    let sw = if is_b {
                        lay.swizzle_b
                    } else {
                        lay.swizzle_a
                    };
                    if imm64 == exec_wgmma_desc_upper_imm(sw) {
                        Some(set_rd(cur, d, WgSymU64::GmmaDesc { is_b, byte_delta: 0 }))
                    } else {
                        None
                    }
                },
                _ => None,
            }
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            let d = dst_rd.id as usize;
            let l = lhs_rd.id as usize;
            if d >= cur.rd.len() || l >= cur.rd.len() {
                return None;
            }
            match cur.rd[l] {
                WgSymU64::GmmaDesc { is_b, byte_delta } => {
                    if imm64 <= 8u64 && (byte_delta as u64) + 16u64 * imm64 < 128u64 {
                        Some(
                            set_rd(
                                cur,
                                d,
                                WgSymU64::GmmaDesc {
                                    is_b,
                                    byte_delta: (byte_delta as u64 + 16u64 * imm64) as u32,
                                },
                            ),
                        )
                    } else {
                        None
                    }
                },
                _ => None,
            }
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let d = dst_rd.id as usize;
            let l = lhs_r.id as usize;
            let eb: u32 = match lay.out_dtype {
                verimath_model::opspec::Storage::Bf16 => 2u32,
                _ => 4u32,
            };
            if d >= cur.rd.len() || l >= cur.r.len() || val != eb {
                return None;
            }
            match cur.r[l] {
                WgSymU32::FlatOut { row_off, col_off } => Some(
                    set_rd(cur, d, WgSymU64::ByteOff { row_off, col_off, elem_bytes: val }),
                ),
                _ => None,
            }
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let d = dst_rd.id as usize;
            let l = lhs_rd.id as usize;
            let r = rhs_rd.id as usize;
            if d >= cur.rd.len() || l >= cur.rd.len() || r >= cur.rd.len() || !sym_u64_eq(
                cur.rd[l],
                WgSymU64::OutPtr,
            ) {
                return None;
            }
            match cur.rd[r] {
                WgSymU64::ByteOff { row_off, col_off, elem_bytes } => Some(
                    set_rd(cur, d, WgSymU64::OutAddr { row_off, col_off, elem_bytes }),
                ),
                _ => None,
            }
        },
        KernelInst::AddU32 { .. }
        | KernelInst::SubU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::ShlB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::XorB32 { .. }
        | KernelInst::SelpU32 { .. } => exec_step_sym_u32_alu(lay, epi_off, cur, inst),
        _ => None,
    }
}

} // verus!
