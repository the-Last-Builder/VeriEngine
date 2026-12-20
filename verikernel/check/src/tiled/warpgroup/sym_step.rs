//! Declarative symbolic step relation (`wg_step_sym_inst`) and static bounds
//! (`wg_sym_file_wf`) for warp-specialized WGMMA kernels.
use super::sym::*;
use super::WgLayout;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, SwizzleKind};
use vstd::prelude::*;

verus! {

/// Well-formed static bounds on symbolic `WgSymU32` values so ALU steps never wrap mod `2^32`.
pub open spec fn wg_sym_u32_wf(lay: WgLayout, epi_off: u32, v: WgSymU32) -> bool {
    match v {
        WgSymU32::GlobalRow(r) => (r as int) <= 8,
        WgSymU32::GlobalCol(c) => (c as int) + 6 < (lay.tile_n as int),
        WgSymU32::FlatOut { row_off, col_off } => {
            (row_off as int) <= 8 && (col_off as int) + 6 < (lay.tile_n as int)
        },
        WgSymU32::LaneColBytes(c)
        | WgSymU32::EpiLinOff(c)
        | WgSymU32::EpiSwzShr7(c)
        | WgSymU32::EpiSwzMask { col_off: c, .. } => (c as int) + 16 < 2 * (lay.tile_n as int),
        WgSymU32::EpiSwzShift { col_off: c, swizzle }
        | WgSymU32::EpiSwzOff { col_off: c, swizzle } => {
            (c as int) + 16 < 2 * (lay.tile_n as int) && (swizzle is Xor32B || swizzle is Xor64B
                || swizzle is Xor128B)
        },
        WgSymU32::EpiSwzAddr { col_off: c, .. } => (c as int) + 16 < 2 * (lay.tile_n as int),
        WgSymU32::SmemAddr { region, slot_stride, wg_a_off, const_off } => {
            if region == lay.arena_region {
                ||| (slot_stride == 0 && !wg_a_off && (const_off == 0 || const_off == epi_off))
                ||| (slot_stride == lay.slot_stride && !wg_a_off && (const_off == 0 || const_off
                    == lay.b_off))
                ||| (slot_stride == lay.slot_stride && wg_a_off && const_off == 0)
            } else if region == lay.full_region || region == lay.empty_region {
                !wg_a_off && ((slot_stride == 0 && (const_off as int) < (lay.stages as int) * 8)
                    || (slot_stride == 8 && const_off == 0))
            } else {
                false
            }
        },
        _ => true,
    }
}

/// Well-formed static bounds on symbolic `WgSymU64` values.
pub open spec fn wg_sym_u64_wf(lay: WgLayout, v: WgSymU64) -> bool {
    match v {
        WgSymU64::GmmaDesc { byte_delta, .. } => (byte_delta as int) < 128 && (byte_delta as int)
            % 16 == 0,
        WgSymU64::ByteOff { row_off, col_off, elem_bytes }
        | WgSymU64::OutAddr { row_off, col_off, elem_bytes } => {
            (row_off as int) <= 8 && (col_off as int) + 6 < (lay.tile_n as int) && elem_bytes
                == lay.elem_bytes()
        },
        _ => true,
    }
}

/// Well-formed static bounds across all `r` and `rd` slots of a `WgSymFile`.
#[verifier::opaque]
pub open spec fn wg_sym_file_wf(lay: WgLayout, epi_off: u32, f: WgSymFile) -> bool {
    &&& (forall|i: int| 0 <= i < f.r.len() ==> wg_sym_u32_wf(lay, epi_off, #[trigger] f.r[i]))
    &&& (forall|i: int| 0 <= i < f.rd.len() ==> wg_sym_u64_wf(lay, #[trigger] f.rd[i]))
}

pub proof fn lemma_wf_get_r(lay: WgLayout, epi_off: u32, f: WgSymFile, reg: Reg32)
    requires
        wg_sym_file_wf(lay, epi_off, f),
        (reg.id as int) < f.r.len(),
    ensures
        wg_sym_u32_wf(lay, epi_off, f.r[reg.id as int]),
{
    reveal(wg_sym_file_wf);
}

pub proof fn lemma_wf_get_rd(lay: WgLayout, epi_off: u32, f: WgSymFile, reg: Reg64)
    requires
        wg_sym_file_wf(lay, epi_off, f),
        (reg.id as int) < f.rd.len(),
    ensures
        wg_sym_u64_wf(lay, f.rd[reg.id as int]),
{
    reveal(wg_sym_file_wf);
}

pub proof fn lemma_wf_update_r(lay: WgLayout, epi_off: u32, f: WgSymFile, dst: u32, v: WgSymU32)
    requires
        wg_sym_file_wf(lay, epi_off, f),
        (dst as int) < f.r.len(),
        wg_sym_u32_wf(lay, epi_off, v),
    ensures
        wg_sym_file_wf(lay, epi_off, WgSymFile { r: f.r.update(dst as int, v), ..f }),
{
    reveal(wg_sym_file_wf);
}

pub proof fn lemma_wf_update_rd(lay: WgLayout, epi_off: u32, f: WgSymFile, dst: u32, v: WgSymU64)
    requires
        wg_sym_file_wf(lay, epi_off, f),
        (dst as int) < f.rd.len(),
        wg_sym_u64_wf(lay, v),
    ensures
        wg_sym_file_wf(lay, epi_off, WgSymFile { rd: f.rd.update(dst as int, v), ..f }),
{
    reveal(wg_sym_file_wf);
}

pub proof fn lemma_wf_update_p(lay: WgLayout, epi_off: u32, f: WgSymFile, dst: u32, v: WgSymPred)
    requires
        wg_sym_file_wf(lay, epi_off, f),
        (dst as int) < f.p.len(),
    ensures
        wg_sym_file_wf(lay, epi_off, WgSymFile { p: f.p.update(dst as int, v), ..f }),
{
    reveal(wg_sym_file_wf);
}

/// Pure symbolic step relation for 32-bit ALU/bitwise/select instructions.
#[verifier::opaque]
pub open spec fn wg_step_sym_u32_alu(
    lay: WgLayout,
    epi_off: u32,
    pre: WgSymFile,
    inst: KernelInst,
    post: WgSymFile,
) -> bool {
    match inst {
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
            (dst_r.id as int) < pre.r.len() && (lhs_r.id as int) < pre.r.len() && {
                let res: Option<WgSymU32> = match (pre.r[lhs_r.id as int], rhs_u32) {
                    (
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: 0,
                        },
                        U32Operand::Imm { val },
                    ) if (region == lay.full_region || region == lay.empty_region) && (val as int)
                        < (lay.stages as int) * 8 => Some(
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: val,
                        },
                    ),
                    (
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: 0,
                        },
                        U32Operand::Imm { val },
                    ) if region == lay.arena_region && epi_off > 0 && val == epi_off => Some(
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: val,
                        },
                    ),
                    (
                        WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: 0 },
                        U32Operand::Imm { val },
                    ) if region == lay.arena_region && slot_stride == lay.slot_stride && val
                        == lay.b_off => Some(
                        WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: val },
                    ),
                    (
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: 0,
                        },
                        U32Operand::Reg { reg },
                    ) if (reg.id as int) < pre.r.len() && pre.r[reg.id as int]
                        == WgSymU32::RingSlotOff8 && (region == lay.full_region || region
                        == lay.empty_region) => Some(
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 8,
                            wg_a_off: false,
                            const_off: 0,
                        },
                    ),
                    (
                        WgSymU32::SmemAddr { region, slot_stride, wg_a_off: false, const_off: 0 },
                        U32Operand::Reg { reg },
                    ) if region == lay.arena_region && slot_stride == lay.slot_stride && (
                    reg.id as int) < pre.r.len() && pre.r[reg.id as int]
                        == WgSymU32::AWgOff => Some(
                        WgSymU32::SmemAddr { region, slot_stride, wg_a_off: true, const_off: 0 },
                    ),
                    (
                        WgSymU32::SmemAddr { region, slot_stride: 0, wg_a_off: false, const_off },
                        U32Operand::Reg { reg },
                    ) if region == lay.arena_region && epi_off > 0 && const_off == epi_off && (
                    reg.id as int) < pre.r.len() => match pre.r[reg.id as int] {
                        WgSymU32::EpiSwzOff { col_off, swizzle } => Some(
                            WgSymU32::EpiSwzAddr { col_off, swizzle },
                        ),
                        WgSymU32::EpiLinOff(col_off) => Some(
                            WgSymU32::EpiSwzAddr { col_off, swizzle: SwizzleKind::Linear },
                        ),
                        _ => None,
                    },
                    (WgSymU32::RingSlot, U32Operand::Imm { val: 1 }) => Some(
                        WgSymU32::RingSlotPlus1,
                    ),
                    (WgSymU32::LoopK, U32Operand::Imm { val }) if val == lay.tile_k => Some(
                        WgSymU32::LoopKNext,
                    ),
                    (WgSymU32::MBase, U32Operand::Reg { reg }) if (reg.id as int) < pre.r.len()
                        && pre.r[reg.id as int] == WgSymU32::WgMOff => Some(WgSymU32::WgMBase),
                    (WgSymU32::WgMBase, U32Operand::Reg { reg }) if (reg.id as int) < pre.r.len()
                        && pre.r[reg.id as int] == WgSymU32::LocalRow => Some(
                        WgSymU32::GlobalRow(0),
                    ),
                    (WgSymU32::MBase, U32Operand::Reg { reg }) if lay.cons_wgs == 1 && (
                    reg.id as int) < pre.r.len() && pre.r[reg.id as int]
                        == WgSymU32::LocalRow => Some(WgSymU32::GlobalRow(0)),
                    (WgSymU32::GlobalRow(r), U32Operand::Imm { val }) if (r as int) + (val as int)
                        <= 8 => Some(WgSymU32::GlobalRow((r + val) as u32)),
                    (WgSymU32::NBase, U32Operand::Reg { reg }) if (reg.id as int) < pre.r.len()
                        && pre.r[reg.id as int] == WgSymU32::PairCol => Some(
                        WgSymU32::GlobalCol(0),
                    ),
                    (WgSymU32::GlobalCol(c), U32Operand::Imm { val }) if (c as int) + (val as int)
                        + 6 < (lay.tile_n as int) => Some(WgSymU32::GlobalCol((c + val) as u32)),
                    (WgSymU32::WgMOff, U32Operand::Reg { reg }) if (reg.id as int) < pre.r.len()
                        && pre.r[reg.id as int] == WgSymU32::WarpStRow => Some(WgSymU32::StRow),
                    (WgSymU32::LaneColBytes(c), U32Operand::Imm { val }) if (c as int) + (
                    val as int) + 16 < 2 * (lay.tile_n as int) => Some(
                        WgSymU32::LaneColBytes((c + val) as u32),
                    ),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } } => {
            (dst_r.id as int) < pre.r.len() && (lhs_r.id as int) < pre.r.len()
                && pre.r[lhs_r.id as int] == WgSymU32::WgId && post == WgSymFile {
                r: pre.r.update(dst_r.id as int, WgSymU32::ConsWg),
                ..pre
            }
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            (dst_r.id as int) < pre.r.len() && (lhs_r.id as int) < pre.r.len() && {
                let res = match pre.r[lhs_r.id as int] {
                    WgSymU32::CtaY if val == lay.tile_m => Some(WgSymU32::MBase),
                    WgSymU32::CtaX if val == lay.tile_n => Some(WgSymU32::NBase),
                    WgSymU32::ConsWg if (val as nat) == lay.wg_a_bytes() => Some(WgSymU32::AWgOff),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            (dst_r.id as int) < pre.r.len() && (a_r.id as int) < pre.r.len() && (c_r.id as int)
                < pre.r.len() && {
                let res = match (pre.r[a_r.id as int], pre.r[c_r.id as int]) {
                    (
                        WgSymU32::RingSlot,
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: 0,
                            wg_a_off: false,
                            const_off: 0,
                        },
                    ) if region == lay.arena_region && val == lay.slot_stride => Some(
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride: val,
                            wg_a_off: false,
                            const_off: 0,
                        },
                    ),
                    (WgSymU32::WgWarp, WgSymU32::QuadId) if val == 16 => Some(WgSymU32::LocalRow),
                    (WgSymU32::WgWarp, WgSymU32::LaneMod16) if val == 16 => Some(
                        WgSymU32::WarpStRow,
                    ),
                    (WgSymU32::GlobalRow(ro), WgSymU32::GlobalCol(co)) if (val as u64)
                        == lay.n_val => Some(WgSymU32::FlatOut { row_off: ro, col_off: co }),
                    (WgSymU32::StRow, WgSymU32::LaneColBytes(c)) if (val as int) == 2 * (
                    lay.tile_n as int) => Some(WgSymU32::EpiLinOff(c)),
                    (WgSymU32::WarpStRow, WgSymU32::LaneColBytes(c)) if lay.cons_wgs == 1 && (
                    val as int) == 2 * (lay.tile_n as int) => Some(WgSymU32::EpiLinOff(c)),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => {
            (dst_r.id as int) < pre.r.len() && (src_r.id as int) < pre.r.len() && {
                let res = match (pre.r[src_r.id as int], shift) {
                    (WgSymU32::RingSlot, 3) => Some(WgSymU32::RingSlotOff8),
                    (WgSymU32::ConsWg, 6) => Some(WgSymU32::WgMOff),
                    (WgSymU32::LaneMod4, 1) => Some(WgSymU32::PairCol),
                    (WgSymU32::LaneHi16, 4) => Some(WgSymU32::LaneColBytes(0)),
                    (WgSymU32::EpiSwzMask { col_off, mask }, 4) => match mask_to_swizzle(mask) {
                        Some(swizzle) => Some(WgSymU32::EpiSwzShift { col_off, swizzle }),
                        None => None,
                    },
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            (dst_r.id as int) < pre.r.len() && (src_r.id as int) < pre.r.len() && {
                let res = match (pre.r[src_r.id as int], shift) {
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
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            (dst_r.id as int) < pre.r.len() && (src_r.id as int) < pre.r.len() && {
                let res = match (pre.r[src_r.id as int], mask) {
                    (WgSymU32::TidX, 127) => Some(WgSymU32::WgTid),
                    (WgSymU32::LaneId, 3) => Some(WgSymU32::LaneMod4),
                    (WgSymU32::LaneId, 15) => Some(WgSymU32::LaneMod16),
                    (WgSymU32::GmmaAddrShr4 { is_b }, 0x3fff) => Some(
                        WgSymU32::GmmaAddrLo14 { is_b },
                    ),
                    (WgSymU32::EpiSwzShr7(c), m) if m == 1 || m == 3 || m == 7 => Some(
                        WgSymU32::EpiSwzMask { col_off: c, mask: m },
                    ),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            (dst_r.id as int) < pre.r.len() && (lhs_r.id as int) < pre.r.len() && {
                let res = match (pre.r[lhs_r.id as int], rhs_u32) {
                    (WgSymU32::RingParity, U32Operand::Imm { val: 1 }) => Some(
                        WgSymU32::RingParityFlip,
                    ),
                    (WgSymU32::EpiLinOff(c), U32Operand::Reg { reg }) if (reg.id as int)
                        < pre.r.len() => match pre.r[reg.id as int] {
                        WgSymU32::EpiSwzShift { col_off, swizzle } if col_off == c => Some(
                            WgSymU32::EpiSwzOff { col_off: c, swizzle },
                        ),
                        _ => None,
                    },
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            (dst_r.id as int) < pre.r.len() && (pred.id as int) < pre.p.len()
                && pre.p[pred.id as int] == WgSymPred::WrapCond && {
                let res = match (a_u32, b_u32) {
                    (U32Operand::Reg { reg: ar }, U32Operand::Reg { reg: br }) if (ar.id as int)
                        < pre.r.len() && (br.id as int) < pre.r.len() && pre.r[ar.id as int]
                        == WgSymU32::RingParityFlip && pre.r[br.id as int]
                        == WgSymU32::RingParity => Some(WgSymU32::RingParityAdv),
                    (U32Operand::Imm { val: 0 }, U32Operand::Reg { reg: br }) if (br.id as int)
                        < pre.r.len() && pre.r[br.id as int] == WgSymU32::RingSlotPlus1 => Some(
                        WgSymU32::RingSlotAdv,
                    ),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    r: pre.r.update(dst_r.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        _ => false,
    }
}

/// Pure symbolic step relation for one non-memory, non-sync instruction.
pub open spec fn wg_step_sym_inst(
    lay: WgLayout,
    epi_off: u32,
    c_param_id: Option<u32>,
    pre: WgSymFile,
    inst: KernelInst,
    post: WgSymFile,
) -> bool {
    match inst {
        KernelInst::ReadSpecial { dst_r, reg } => {
            let sym = match reg {
                SpecialReg::TidX => Some(WgSymU32::TidX),
                SpecialReg::LaneId => Some(WgSymU32::LaneId),
                SpecialReg::CtaIdX => Some(WgSymU32::CtaX),
                SpecialReg::CtaIdY => Some(WgSymU32::CtaY),
                _ => None,
            };
            (dst_r.id as int) < pre.r.len() && sym is Some && post == WgSymFile {
                r: pre.r.update(dst_r.id as int, sym->Some_0),
                ..pre
            }
        },
        KernelInst::MovU32 { dst_r, src_u32 } => match src_u32 {
            U32Operand::Imm { val } => (dst_r.id as int) < pre.r.len() && post == WgSymFile {
                r: pre.r.update(dst_r.id as int, WgSymU32::Const(val)),
                ..pre
            },
            _ => false,
        },
        KernelInst::SmemBase { dst_r, region_id } => {
            (dst_r.id as int) < pre.r.len() && (region_id == lay.full_region || region_id
                == lay.empty_region || region_id == lay.arena_region) && post == WgSymFile {
                r: pre.r.update(
                    dst_r.id as int,
                    WgSymU32::SmemAddr {
                        region: region_id,
                        slot_stride: 0,
                        wg_a_off: false,
                        const_off: 0,
                    },
                ),
                ..pre
            }
        },
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            (dst_rd.id as int) < pre.rd.len() && param_id == lay.out_param_id && post == WgSymFile {
                rd: pre.rd.update(dst_rd.id as int, WgSymU64::OutPtr),
                ..pre
            }
        },
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
            (dst_rd.id as int) < pre.rd.len() && (param_id == lay.a_param_id || param_id
                == lay.b_param_id || c_param_id == Some(param_id)) && post == WgSymFile {
                rd: pre.rd.update(dst_rd.id as int, WgSymU64::TensorMap(param_id)),
                ..pre
            }
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            let _ = dst_f;
            src_f32 == (F32Operand::Bits { bits: 0 }) && post == pre
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            (dst_p.id as int) < pre.p.len() && (lhs_r.id as int) < pre.r.len() && {
                let res: Option<WgSymPred> = match (op, pre.r[lhs_r.id as int], rhs_u32) {
                    (CmpOp::Eq, WgSymU32::TidX, U32Operand::Imm { val: 0 }) => Some(
                        WgSymPred::IsLeader,
                    ),
                    (CmpOp::Eq, WgSymU32::WgId, U32Operand::Imm { val: 0 }) => Some(
                        WgSymPred::IsProd,
                    ),
                    (CmpOp::Eq, WgSymU32::TidX, U32Operand::Imm { val: 128 }) => Some(
                        WgSymPred::IsConsLeader,
                    ),
                    (CmpOp::Lt, WgSymU32::LoopK, U32Operand::Reg { reg }) if (reg.id as int)
                        < pre.r.len() && pre.r[reg.id as int] == WgSymU32::Const(
                        lay.k_val as u32,
                    ) => Some(WgSymPred::KCond),
                    (CmpOp::Eq, WgSymU32::RingSlotPlus1, U32Operand::Imm { val }) if val
                        == lay.stages => Some(WgSymPred::WrapCond),
                    _ => None,
                };
                res is Some && post == WgSymFile {
                    p: pre.p.update(dst_p.id as int, res->Some_0),
                    ..pre
                }
            }
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            (dst_rd.id as int) < pre.rd.len() && (src_r.id as int) < pre.r.len()
                && match pre.r[src_r.id as int] {
                WgSymU32::GmmaAddrLo14 { is_b } => post == WgSymFile {
                    rd: pre.rd.update(dst_rd.id as int, WgSymU64::GmmaDescLo { is_b }),
                    ..pre
                },
                _ => false,
            }
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => {
            (dst_rd.id as int) < pre.rd.len() && (src_rd.id as int) < pre.rd.len()
                && match pre.rd[src_rd.id as int] {
                WgSymU64::GmmaDescLo { is_b } => {
                    let sw = if is_b {
                        lay.swizzle_b
                    } else {
                        lay.swizzle_a
                    };
                    imm64 == wgmma_desc_upper_imm(sw) && post == WgSymFile {
                        rd: pre.rd.update(
                            dst_rd.id as int,
                            WgSymU64::GmmaDesc { is_b, byte_delta: 0 },
                        ),
                        ..pre
                    }
                },
                _ => false,
            }
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => {
            (dst_rd.id as int) < pre.rd.len() && (lhs_rd.id as int) < pre.rd.len()
                && match pre.rd[lhs_rd.id as int] {
                WgSymU64::GmmaDesc { is_b, byte_delta } => {
                    imm64 <= 8 && (byte_delta as int) + 16 * (imm64 as int) < 128 && post
                        == WgSymFile {
                        rd: pre.rd.update(
                            dst_rd.id as int,
                            WgSymU64::GmmaDesc {
                                is_b,
                                byte_delta: (byte_delta as u64 + 16 * imm64) as u32,
                            },
                        ),
                        ..pre
                    }
                },
                _ => false,
            }
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => match rhs_u32 {
            U32Operand::Imm { val } => (dst_rd.id as int) < pre.rd.len() && (lhs_r.id as int)
                < pre.r.len() && val == lay.elem_bytes() && match pre.r[lhs_r.id as int] {
                WgSymU32::FlatOut { row_off, col_off } => post == WgSymFile {
                    rd: pre.rd.update(
                        dst_rd.id as int,
                        WgSymU64::ByteOff { row_off, col_off, elem_bytes: val },
                    ),
                    ..pre
                },
                _ => false,
            },
            _ => false,
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            (dst_rd.id as int) < pre.rd.len() && (lhs_rd.id as int) < pre.rd.len() && (
            rhs_rd.id as int) < pre.rd.len() && pre.rd[lhs_rd.id as int] == WgSymU64::OutPtr
                && match pre.rd[rhs_rd.id as int] {
                WgSymU64::ByteOff { row_off, col_off, elem_bytes } => post == WgSymFile {
                    rd: pre.rd.update(
                        dst_rd.id as int,
                        WgSymU64::OutAddr { row_off, col_off, elem_bytes },
                    ),
                    ..pre
                },
                _ => false,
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
        | KernelInst::SelpU32 { .. } => wg_step_sym_u32_alu(lay, epi_off, pre, inst, post),
        _ => false,
    }
}

} // verus!
