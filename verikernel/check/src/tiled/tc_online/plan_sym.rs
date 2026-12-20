//! Finite non-recursive symbolic register domain for straight-line prologue
//! and setup blocks in two-stage tensor-core online-rescaling kernels.
use super::plan_pat::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Symbolic 32-bit value during straight-line prologue/setup execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TcSymU32 {
    Unknown,
    Const { val: u32 },
    TidX,
    LaneId,
    CtaQ,
    Head,
    Batch,
    KvHead,
    QTile,
    QCtaRow0,
    KvLimit,
    WgId,
    WgTid,
    Warp,
    Gwarp,
    WgRowOff,
    QWgRow0,
    Quad,
    Lmod4,
    Pair,
    Row0Loc,
    Row0Glob,
    Row1Glob,
    LaneLo16,
    LaneHi16,
    LaneLo8,
    LaneB3T,
    LaneB3,
    ColLane,
    DstRowHi,
    DstRowLane,
    DstColLane,
    WarpRow,
    SmemOff { region: u32, off: u32 },
    QWgSmemOff { off: u32 },
    DescShrQWg { off: u32 },
    DescShrArena { off: u32 },
    DescLoQWg { off: u32 },
    DescLoArena { off: u32 },
}

/// Symbolic 64-bit value during straight-line prologue/setup execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TcSymU64 {
    Unknown,
    TensorMapParam { param_id: u32 },
    DescWideQWg { off: u32 },
    DescWideArena { off: u32 },
    WgmmaDescQWg { off: u32 },
    WgmmaDescArena { off: u32 },
}

/// Symbolic predicate value during straight-line prologue/setup execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TcSymPred {
    Unknown,
    IsLeader,
}

/// Symbolic F32 value during straight-line prologue/setup execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TcSymF32 {
    Unknown,
    ConstBits { bits: u32 },
}

/// Ghost view of a symbolic register file snapshot.
pub ghost struct TcSymView {
    pub r: Seq<TcSymU32>,
    pub rd: Seq<TcSymU64>,
    pub p: Seq<TcSymPred>,
    pub f: Seq<TcSymF32>,
}

/// Symbolic register file snapshot across a straight-line basic block.
#[derive(Debug, PartialEq, Eq)]
pub struct TcSymFile {
    pub r: Vec<TcSymU32>,
    pub rd: Vec<TcSymU64>,
    pub p: Vec<TcSymPred>,
    pub f: Vec<TcSymF32>,
}

impl TcSymFile {
    pub open spec fn view_sym(&self) -> TcSymView {
        TcSymView { r: self.r@, rd: self.rd@, p: self.p@, f: self.f@ }
    }
}

/// CTA-level logical `(cta_q, head, batch)` coordinates extracted from `ThreadContext`.
pub open spec fn cta_q_coord(geo: TcGeo, ctx: ThreadContext) -> int {
    if geo.swap_grid_xy {
        ctx.coords.cta_y as int
    } else {
        ctx.coords.cta_x as int
    }
}

pub open spec fn cta_head_coord(geo: TcGeo, ctx: ThreadContext) -> int {
    if geo.swap_grid_xy {
        ctx.coords.cta_x as int
    } else {
        ctx.coords.cta_y as int
    }
}

pub open spec fn cta_q_tile(geo: TcGeo, ctx: ThreadContext) -> int {
    let cq = cta_q_coord(geo, ctx);
    if geo.reversed_q {
        (geo.n_q_tiles() as int) - 1 - cq
    } else {
        cq
    }
}

pub open spec fn cta_q_row0(geo: TcGeo, ctx: ThreadContext) -> int {
    cta_q_tile(geo, ctx) * (geo.br as int)
}

pub open spec fn cta_kv_limit(geo: TcGeo, ctx: ThreadContext) -> int {
    cta_q_row0(geo, ctx) + (geo.br as int)
}

/// Exact integer denotation of `TcSymU32` under `(geo, l, place, ctx)`.
pub open spec fn eval_tc_u32(
    geo: TcGeo,
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    v: TcSymU32,
) -> Option<int> {
    let tid = ctx.coords.tid_x as int;
    let lane = ctx.coords.lane_id as int;
    let head = cta_head_coord(geo, ctx);
    let q_cta = cta_q_row0(geo, ctx);
    let wg_id = tid / 128;
    let wg_tid = tid % 128;
    let warp = wg_tid / 32;
    let q_wg = q_cta + wg_id * 64;
    let quad = lane / 4;
    let lmod4 = lane % 4;
    let r0g = q_wg + warp * 16 + quad;
    match v {
        TcSymU32::Unknown => None,
        TcSymU32::Const { val } => Some(val as int),
        TcSymU32::TidX => Some(tid),
        TcSymU32::LaneId => Some(lane),
        TcSymU32::CtaQ => Some(cta_q_coord(geo, ctx)),
        TcSymU32::Head => Some(head),
        TcSymU32::Batch => Some(ctx.coords.cta_z as int),
        TcSymU32::KvHead => Some(head / (geo.per_group as int)),
        TcSymU32::QTile => Some(cta_q_tile(geo, ctx)),
        TcSymU32::QCtaRow0 => Some(q_cta),
        TcSymU32::KvLimit => Some(q_cta + (geo.br as int)),
        TcSymU32::WgId => Some(wg_id),
        TcSymU32::WgTid => Some(wg_tid),
        TcSymU32::Warp => Some(warp),
        TcSymU32::Gwarp => Some(tid / 32),
        TcSymU32::WgRowOff => Some(wg_id * 64),
        TcSymU32::QWgRow0 => Some(q_wg),
        TcSymU32::Quad => Some(quad),
        TcSymU32::Lmod4 => Some(lmod4),
        TcSymU32::Pair => Some(lmod4 * 2),
        TcSymU32::Row0Loc => Some(warp * 16 + quad),
        TcSymU32::Row0Glob => Some(r0g),
        TcSymU32::Row1Glob => Some(r0g + 8),
        TcSymU32::LaneLo16 => Some(lane % 16),
        TcSymU32::LaneHi16 => Some(lane / 16),
        TcSymU32::LaneLo8 => Some(lane % 8),
        TcSymU32::LaneB3T => Some(lane / 8),
        TcSymU32::LaneB3 => Some((lane / 8) % 2),
        TcSymU32::ColLane => Some((lane / 16) * 16),
        TcSymU32::DstRowHi => Some((lane / 16) * 8),
        TcSymU32::DstRowLane => Some((lane % 8) + (lane / 16) * 8),
        TcSymU32::DstColLane => Some(((lane / 8) % 2) * 16),
        TcSymU32::WarpRow => Some(warp * 16 + (lane % 16)),
        TcSymU32::SmemOff { region, off } => match placement::general_binding(l, place, region) {
            Some(r) => Some((r.base as int) + (off as int)),
            None => None,
        },
        TcSymU32::QWgSmemOff { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => Some((r.base as int) + wg_id * (geo.q_wg_bytes as int) + (off as int)),
            None => None,
        },
        TcSymU32::DescShrQWg { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => Some(
                ((r.base as int) + wg_id * (geo.q_wg_bytes as int) + (off as int)) / 16,
            ),
            None => None,
        },
        TcSymU32::DescShrArena { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => Some(((r.base as int) + (off as int)) / 16),
            None => None,
        },
        TcSymU32::DescLoQWg { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => {
                let addr = (r.base as int) + wg_id * (geo.q_wg_bytes as int) + (off as int);
                Some((addr / 16) % 16384)
            },
            None => None,
        },
        TcSymU32::DescLoArena { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => Some((((r.base as int) + (off as int)) / 16) % 16384),
            None => None,
        },
    }
}

/// Exact 64-bit denotation of `TcSymU64`.
pub open spec fn eval_tc_u64(
    geo: TcGeo,
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    v: TcSymU64,
) -> Option<int> {
    let wg_id = (ctx.coords.tid_x as int) / 128;
    match v {
        TcSymU64::Unknown => None,
        TcSymU64::TensorMapParam { param_id } => if ctx.params_u64.dom().contains(param_id) {
            Some(ctx.params_u64[param_id] as int)
        } else {
            None
        },
        TcSymU64::DescWideQWg { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => {
                let addr = (r.base as int) + wg_id * (geo.q_wg_bytes as int) + (off as int);
                Some((addr / 16) % 16384)
            },
            None => None,
        },
        TcSymU64::DescWideArena { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => Some((((r.base as int) + (off as int)) / 16) % 16384),
            None => None,
        },
        TcSymU64::WgmmaDescQWg { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => {
                let addr = (r.base as int) + wg_id * (geo.q_wg_bytes as int) + (off as int);
                Some(encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B))
            },
            None => None,
        },
        TcSymU64::WgmmaDescArena { off } => match placement::general_binding(
            l,
            place,
            geo.arena_region,
        ) {
            Some(r) => {
                let addr = (r.base as int) + (off as int);
                Some(encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B))
            },
            None => None,
        },
    }
}

/// Agreement between symbolic register snapshot `sf` and concrete thread `th` / `ideal_regs`.
#[verifier::opaque]
pub open spec fn tc_sym_agrees(
    geo: TcGeo,
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    sf: TcSymView,
    th: ThreadState,
    iregs: Map<u32, verimath_model::analysis::Cut>,
) -> bool {
    &&& sf.r.len() == th.r.len() && sf.rd.len() == th.rd.len()
    &&& sf.p.len() == th.p.len() && sf.f.len() == th.f.len()
    &&& (forall|i: int|
        0 <= i < sf.r.len() ==> match eval_tc_u32(geo, l, place, ctx, #[trigger] sf.r[i]) {
            Some(v) => th.r[i] == Some(v) && 0 <= v <= u32::MAX as int,
            None => true,
        })
    &&& (forall|i: int|
        0 <= i < sf.rd.len() ==> match eval_tc_u64(geo, l, place, ctx, #[trigger] sf.rd[i]) {
            Some(v) => th.rd[i] == Some(v) && 0 <= v <= u64::MAX as int,
            None => true,
        })
    &&& (forall|i: int|
        0 <= i < sf.p.len() ==> match #[trigger] sf.p[i] {
            TcSymPred::IsLeader => th.p[i] == Some(ctx.coords.tid_x == 0),
            TcSymPred::Unknown => true,
        })
    &&& (forall|i: int|
        0 <= i < sf.f.len() ==> match #[trigger] sf.f[i] {
            TcSymF32::ConstBits { bits } => th.f[i] == Some(bits as int) && Storage::F32.finite(
                bits as int,
            ) && !iregs.dom().contains(i as u32),
            TcSymF32::Unknown => true,
        })
}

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
