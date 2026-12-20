//! Symbolic transfer and straight-line execution of prologue instructions.
use super::plan_pat::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Abstract transfer function for one pure prologue/setup `KernelInst` (spec).
pub open spec fn tc_sym_step_spec(geo: TcGeo, sf: TcSymView, inst: KernelInst) -> Option<
    TcSymView,
> {
    let n_q = (geo.seq_len / (geo.br as u64)) as u32;
    match inst {
        KernelInst::LoadParamTensorMap { dst_rd, param_id } => if (dst_rd.id as int) < sf.rd.len()
            && (param_id == geo.q_param_id || param_id == geo.k_param_id || param_id
            == geo.v_param_id) {
            Some(
                TcSymView {
                    rd: sf.rd.update(dst_rd.id as int, TcSymU64::TensorMapParam { param_id }),
                    ..sf
                },
            )
        } else {
            None
        },
        KernelInst::ReadSpecial { dst_r, reg } => if (dst_r.id as int) < sf.r.len() {
            let v_opt = match reg {
                SpecialReg::TidX => Some(TcSymU32::TidX),
                SpecialReg::LaneId => Some(TcSymU32::LaneId),
                SpecialReg::CtaIdX => Some(
                    if geo.swap_grid_xy {
                        TcSymU32::Head
                    } else {
                        TcSymU32::CtaQ
                    },
                ),
                SpecialReg::CtaIdY => Some(
                    if geo.swap_grid_xy {
                        TcSymU32::CtaQ
                    } else {
                        TcSymU32::Head
                    },
                ),
                SpecialReg::CtaIdZ => Some(TcSymU32::Batch),
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => if (dst_r.id as int)
            < sf.r.len() {
            Some(TcSymView { r: sf.r.update(dst_r.id as int, TcSymU32::Const { val }), ..sf })
        } else {
            None
        },
        KernelInst::SmemBase { dst_r, region_id } => if (dst_r.id as int) < sf.r.len() && (region_id
            == geo.q_bar_region || region_id == geo.full_region || region_id == geo.empty_region
            || region_id == geo.arena_region) {
            Some(
                TcSymView {
                    r: sf.r.update(
                        dst_r.id as int,
                        TcSymU32::SmemOff { region: region_id, off: 0 },
                    ),
                    ..sf
                },
            )
        } else {
            None
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => if (dst_r.id as int) < sf.r.len() && (
        src_r.id as int) < sf.r.len() {
            let sv = sf.r[src_r.id as int];
            let v_opt = match (sv, shift) {
                (TcSymU32::Head, sh) if sh == geo.g_shift && sh > 0 => Some(TcSymU32::KvHead),
                (TcSymU32::TidX, 7) => Some(TcSymU32::WgId),
                (TcSymU32::TidX, 5) => Some(
                    if geo.n_wgs == 1 {
                        TcSymU32::Warp
                    } else {
                        TcSymU32::Gwarp
                    },
                ),
                (TcSymU32::WgTid, 5) => Some(TcSymU32::Warp),
                (TcSymU32::LaneId, 2) => Some(TcSymU32::Quad),
                (TcSymU32::LaneId, 4) => Some(TcSymU32::LaneHi16),
                (TcSymU32::LaneId, 3) => Some(TcSymU32::LaneB3T),
                (TcSymU32::QWgSmemOff { off }, 4) if off < geo.q_wg_bytes && off % 16 == 0 => Some(
                    TcSymU32::DescShrQWg { off },
                ),
                (TcSymU32::SmemOff { region, off }, 4) if region == geo.arena_region && off
                    < geo.arena_bytes && off % 16 == 0 => {
                    if geo.n_wgs == 1 && off < geo.q_bytes {
                        Some(TcSymU32::DescShrQWg { off })
                    } else {
                        Some(TcSymU32::DescShrArena { off })
                    }
                },
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => if (dst_r.id as int) < sf.r.len() && (
        src_r.id as int) < sf.r.len() {
            let sv = sf.r[src_r.id as int];
            let v_opt = match (sv, mask) {
                (TcSymU32::TidX, 127) => Some(TcSymU32::WgTid),
                (TcSymU32::LaneId, 3) => Some(TcSymU32::Lmod4),
                (TcSymU32::LaneId, 15) => Some(TcSymU32::LaneLo16),
                (TcSymU32::LaneId, 7) => Some(TcSymU32::LaneLo8),
                (TcSymU32::LaneB3T, 1) => Some(TcSymU32::LaneB3),
                (TcSymU32::DescShrQWg { off }, 0x3fff) if off < geo.q_wg_bytes && off % 16
                    == 0 => Some(TcSymU32::DescLoQWg { off }),
                (TcSymU32::DescShrArena { off }, 0x3fff) if off < geo.arena_bytes && off % 16
                    == 0 => Some(TcSymU32::DescLoArena { off }),
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::ShlB32 { dst_r, src_r, shift } => if (dst_r.id as int) < sf.r.len() && (
        src_r.id as int) < sf.r.len() {
            let sv = sf.r[src_r.id as int];
            let v_opt = match (sv, shift) {
                (TcSymU32::WgId, 6) => Some(TcSymU32::WgRowOff),
                (TcSymU32::Lmod4, 1) => Some(TcSymU32::Pair),
                (TcSymU32::LaneHi16, 4) => Some(TcSymU32::ColLane),
                (TcSymU32::LaneHi16, 3) => Some(TcSymU32::DstRowHi),
                (TcSymU32::LaneB3, 4) => Some(TcSymU32::DstColLane),
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } } => if (
        dst_r.id as int) < sf.r.len() && (lhs_r.id as int) < sf.r.len() && (reg.id as int)
            < sf.r.len() {
            let lv = sf.r[lhs_r.id as int];
            let rv = sf.r[reg.id as int];
            if geo.reversed_q && n_q > 0 && lv == (TcSymU32::Const { val: (n_q - 1) as u32 }) && rv
                == TcSymU32::CtaQ {
                Some(TcSymView { r: sf.r.update(dst_r.id as int, TcSymU32::QTile), ..sf })
            } else {
                None
            }
        } else {
            None
        },
        KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => if (
        dst_r.id as int) < sf.r.len() && (lhs_r.id as int) < sf.r.len() {
            let lv = sf.r[lhs_r.id as int];
            if val == geo.br && ((geo.reversed_q && lv == TcSymU32::QTile) || (!geo.reversed_q && lv
                == TcSymU32::CtaQ)) {
                Some(TcSymView { r: sf.r.update(dst_r.id as int, TcSymU32::QCtaRow0), ..sf })
            } else {
                None
            }
        } else {
            None
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => if (dst_r.id as int) < sf.r.len() && (
        lhs_r.id as int) < sf.r.len() {
            let lv = sf.r[lhs_r.id as int];
            let v_opt = match rhs_u32 {
                U32Operand::Imm { val } => match lv {
                    TcSymU32::QCtaRow0 if val == geo.br => Some(TcSymU32::KvLimit),
                    TcSymU32::Row0Glob if val == 8 => Some(TcSymU32::Row1Glob),
                    TcSymU32::SmemOff { region, off } if region == geo.arena_region && (off as u64)
                        + (val as u64) < geo.arena_bytes as u64 && off % 16 == 0 && val % 16
                        == 0 => Some(TcSymU32::SmemOff { region, off: (off + val) as u32 }),
                    TcSymU32::QWgSmemOff { off } if (off as u64) + (val as u64)
                        < geo.q_wg_bytes as u64 && off % 16 == 0 && val % 16 == 0 => Some(
                        TcSymU32::QWgSmemOff { off: (off + val) as u32 },
                    ),
                    _ => None,
                },
                U32Operand::Reg { reg } if (reg.id as int) < sf.r.len() => {
                    let rv = sf.r[reg.id as int];
                    match (lv, rv) {
                        (TcSymU32::QCtaRow0, TcSymU32::WgRowOff) => Some(TcSymU32::QWgRow0),
                        (TcSymU32::QWgRow0, TcSymU32::Row0Loc) => Some(TcSymU32::Row0Glob),
                        (TcSymU32::QCtaRow0, TcSymU32::Row0Loc) if geo.n_wgs == 1 => Some(
                            TcSymU32::Row0Glob,
                        ),
                        (TcSymU32::LaneLo8, TcSymU32::DstRowHi) => Some(TcSymU32::DstRowLane),
                        _ => None,
                    }
                },
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => if (
        dst_r.id as int) < sf.r.len() && (a_r.id as int) < sf.r.len() && (c_r.id as int)
            < sf.r.len() {
            let av = sf.r[a_r.id as int];
            let cv = sf.r[c_r.id as int];
            let v_opt = match (av, val, cv) {
                (TcSymU32::Warp, 16, TcSymU32::Quad) => Some(TcSymU32::Row0Loc),
                (TcSymU32::Warp, 16, TcSymU32::LaneLo16) => Some(TcSymU32::WarpRow),
                (TcSymU32::WgId, b, TcSymU32::SmemOff { region, off: 0 }) if b == geo.q_wg_bytes
                    && region == geo.arena_region => Some(TcSymU32::QWgSmemOff { off: 0 }),
                _ => None,
            };
            match v_opt {
                Some(v) => Some(TcSymView { r: sf.r.update(dst_r.id as int, v), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::SetpU32 {
            dst_p,
            op: CmpOp::Eq,
            lhs_r,
            rhs_u32: U32Operand::Imm { val: 0 },
        } => if (dst_p.id as int) < sf.p.len() && (lhs_r.id as int) < sf.r.len()
            && sf.r[lhs_r.id as int] == TcSymU32::TidX {
            Some(TcSymView { p: sf.p.update(dst_p.id as int, TcSymPred::IsLeader), ..sf })
        } else {
            None
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => if (dst_rd.id as int) < sf.rd.len() && (
        src_r.id as int) < sf.r.len() {
            let dv_opt = match sf.r[src_r.id as int] {
                TcSymU32::DescLoQWg { off } if off < geo.q_wg_bytes && off % 16 == 0 => Some(
                    TcSymU64::DescWideQWg { off },
                ),
                TcSymU32::DescLoArena { off } if off < geo.arena_bytes && off % 16 == 0 => Some(
                    TcSymU64::DescWideArena { off },
                ),
                _ => None,
            };
            match dv_opt {
                Some(dv) => Some(TcSymView { rd: sf.rd.update(dst_rd.id as int, dv), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => if (dst_rd.id as int) < sf.rd.len() && (
        src_rd.id as int) < sf.rd.len() && imm64 == WGMMA_XOR128B_UPPER {
            let dv_opt = match sf.rd[src_rd.id as int] {
                TcSymU64::DescWideQWg { off } if off < geo.q_wg_bytes && off % 16 == 0 => Some(
                    TcSymU64::WgmmaDescQWg { off },
                ),
                TcSymU64::DescWideArena { off } if off < geo.arena_bytes && off % 16 == 0 => Some(
                    TcSymU64::WgmmaDescArena { off },
                ),
                _ => None,
            };
            match dv_opt {
                Some(dv) => Some(TcSymView { rd: sf.rd.update(dst_rd.id as int, dv), ..sf }),
                None => None,
            }
        } else {
            None
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => if (dst_f.id as int)
            < sf.f.len() && (bits == 0 || bits == 0xc180_0000) {
            Some(TcSymView { f: sf.f.update(dst_f.id as int, TcSymF32::ConstBits { bits }), ..sf })
        } else {
            None
        },
        _ => None,
    }
}

/// Multi-step straight-line symbolic execution over `lines[pc .. end]`.
pub open spec fn tc_sym_run_spec(
    geo: TcGeo,
    lines: Seq<FlatPtxLine>,
    pc: int,
    end: int,
    sf: TcSymView,
) -> Option<TcSymView>
    decreases end - pc,
{
    if pc < 0 || pc > end || end > lines.len() {
        None
    } else if pc == end {
        Some(sf)
    } else {
        match lines[pc] {
            FlatPtxLine::Inst { inst } => match tc_sym_step_spec(geo, sf, inst) {
                Some(sf2) => tc_sym_run_spec(geo, lines, pc + 1, end, sf2),
                None => None,
            },
            _ => None,
        }
    }
}

} // verus!
