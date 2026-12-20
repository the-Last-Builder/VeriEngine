//! Finite non-recursive symbolic register domain for straight-line prologue
//! and setup blocks in two-stage tensor-core online-rescaling kernels.
pub use super::plan_sym_step::*;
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

pub(crate) fn tc_sym_u32_eq(a: TcSymU32, b: TcSymU32) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (TcSymU32::Unknown, TcSymU32::Unknown)
        | (TcSymU32::TidX, TcSymU32::TidX)
        | (TcSymU32::LaneId, TcSymU32::LaneId)
        | (TcSymU32::CtaQ, TcSymU32::CtaQ)
        | (TcSymU32::Head, TcSymU32::Head)
        | (TcSymU32::Batch, TcSymU32::Batch)
        | (TcSymU32::KvHead, TcSymU32::KvHead)
        | (TcSymU32::QTile, TcSymU32::QTile)
        | (TcSymU32::QCtaRow0, TcSymU32::QCtaRow0)
        | (TcSymU32::KvLimit, TcSymU32::KvLimit)
        | (TcSymU32::WgId, TcSymU32::WgId)
        | (TcSymU32::WgTid, TcSymU32::WgTid)
        | (TcSymU32::Warp, TcSymU32::Warp)
        | (TcSymU32::Gwarp, TcSymU32::Gwarp)
        | (TcSymU32::WgRowOff, TcSymU32::WgRowOff)
        | (TcSymU32::QWgRow0, TcSymU32::QWgRow0)
        | (TcSymU32::Quad, TcSymU32::Quad)
        | (TcSymU32::Lmod4, TcSymU32::Lmod4)
        | (TcSymU32::Pair, TcSymU32::Pair)
        | (TcSymU32::Row0Loc, TcSymU32::Row0Loc)
        | (TcSymU32::Row0Glob, TcSymU32::Row0Glob)
        | (TcSymU32::Row1Glob, TcSymU32::Row1Glob)
        | (TcSymU32::LaneLo16, TcSymU32::LaneLo16)
        | (TcSymU32::LaneHi16, TcSymU32::LaneHi16)
        | (TcSymU32::LaneLo8, TcSymU32::LaneLo8)
        | (TcSymU32::LaneB3T, TcSymU32::LaneB3T)
        | (TcSymU32::LaneB3, TcSymU32::LaneB3)
        | (TcSymU32::ColLane, TcSymU32::ColLane)
        | (TcSymU32::DstRowHi, TcSymU32::DstRowHi)
        | (TcSymU32::DstRowLane, TcSymU32::DstRowLane)
        | (TcSymU32::DstColLane, TcSymU32::DstColLane)
        | (TcSymU32::WarpRow, TcSymU32::WarpRow) => true,
        (TcSymU32::Const { val: x }, TcSymU32::Const { val: y })
        | (TcSymU32::QWgSmemOff { off: x }, TcSymU32::QWgSmemOff { off: y })
        | (TcSymU32::DescShrQWg { off: x }, TcSymU32::DescShrQWg { off: y })
        | (TcSymU32::DescShrArena { off: x }, TcSymU32::DescShrArena { off: y })
        | (TcSymU32::DescLoQWg { off: x }, TcSymU32::DescLoQWg { off: y })
        | (TcSymU32::DescLoArena { off: x }, TcSymU32::DescLoArena { off: y }) => x == y,
        (TcSymU32::SmemOff { region: r1, off: o1 }, TcSymU32::SmemOff { region: r2, off: o2 }) => r1
            == r2 && o1 == o2,
        _ => false,
    }
}

pub(crate) fn tc_sym_u64_eq(a: TcSymU64, b: TcSymU64) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (TcSymU64::Unknown, TcSymU64::Unknown) => true,
        (TcSymU64::TensorMapParam { param_id: x }, TcSymU64::TensorMapParam { param_id: y })
        | (TcSymU64::DescWideQWg { off: x }, TcSymU64::DescWideQWg { off: y })
        | (TcSymU64::DescWideArena { off: x }, TcSymU64::DescWideArena { off: y })
        | (TcSymU64::WgmmaDescQWg { off: x }, TcSymU64::WgmmaDescQWg { off: y })
        | (TcSymU64::WgmmaDescArena { off: x }, TcSymU64::WgmmaDescArena { off: y }) => x == y,
        _ => false,
    }
}

pub(crate) fn tc_sym_pred_eq(a: TcSymPred, b: TcSymPred) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!((a, b), (TcSymPred::Unknown, TcSymPred::Unknown) | (TcSymPred::IsLeader, TcSymPred::IsLeader))
}

pub(crate) fn tc_sym_f32_eq(a: TcSymF32, b: TcSymF32) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (TcSymF32::Unknown, TcSymF32::Unknown) => true,
        (TcSymF32::ConstBits { bits: x }, TcSymF32::ConstBits { bits: y }) => x == y,
        _ => false,
    }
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

} // verus!
