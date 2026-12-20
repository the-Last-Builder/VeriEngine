//! Flat symbolic register value lattice and thread agreement predicate for
//! `stages - 1` prologue-prefetched 2D BF16 contractions (Hopper WGMMA + TMA
//! epilogue and Blackwell MMA + scalar epilogue).
use super::prefetch_layout::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Slot-selector tag for symbolic SMEM addresses: `0` = static, `1` = `c_slot`, `2` = `p_slot`.
pub open spec fn pf_eval_slot(slot_kind: u8, stages: nat, iter: nat) -> int {
    if slot_kind == 1 {
        (iter % stages) as int
    } else if slot_kind == 2 {
        ((iter + (stages - 1) as nat) % stages) as int
    } else {
        0int
    }
}

/// Row-selector mode for `swizzled_xor128b`:
/// `0` = `(lane & 15) + extra`, `1` = `(tid / 32) * 16 + (lane & 15) + extra`.
pub open spec fn pf_eval_swz_row(ctx: ThreadContext, row_mode: u8, extra: u32) -> int {
    let lane = ctx.coords.lane_id as int;
    let warp = (ctx.coords.tid_x as int) / 32;
    (if row_mode == 1 {
        warp * 16
    } else {
        0int
    }) + (lane % 16) + (extra as int)
}

/// Flat non-recursive symbolic `u32` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PfSymU32 {
    Unknown,
    Const(u32),
    TidX,
    LaneId,
    WarpId,
    QuadId,
    LaneMod4,
    PairCol,
    LaneLo16,
    LaneHi16,
    LaneColPlus(u32),
    CtaX,
    CtaY,
    MBase(u32),
    NBasePlus { tile_n: u32, off: u32 },
    LocalRow { row_mode: u8, extra: u32 },
    RowOff { tile_m: u32, extra: u32 },
    ColOff { tile_n: u32, extra: u32 },
    FlatOut { tile_m: u32, tile_n: u32, r_extra: u32, c_extra: u32, stride_n: u32 },
    LoopK,
    LoopKNext,
    LoopKProd,
    LoopKProdNext,
    CSlot,
    CSlotOff8,
    CSlotPlus1,
    CSlotAdv,
    CPar,
    CParFlip,
    CParAdv,
    PSlot,
    PSlotOff8,
    PSlotPlus1,
    PSlotAdv,
    PPar,
    PParFlip,
    PParAdv,
    SmemAddr { region: u32, slot_kind: u8, stride: u32, off: u32 },
    SwzLin { row_mode: u8, row_extra: u32, col_off: u32 },
    SwzShr7 { row_mode: u8, row_extra: u32, col_off: u32 },
    SwzMask { row_mode: u8, row_extra: u32, col_off: u32 },
    SwzShl4 { row_mode: u8, row_extra: u32, col_off: u32 },
    SwzOff { row_mode: u8, row_extra: u32, col_off: u32 },
    SwzAddr {
        region: u32,
        slot_kind: u8,
        stride: u32,
        off: u32,
        row_mode: u8,
        row_extra: u32,
        col_off: u32,
    },
    GmmaShr4 { region: u32, slot_kind: u8, stride: u32, off: u32 },
    GmmaLo14 { region: u32, slot_kind: u8, stride: u32, off: u32 },
}

/// Flat non-recursive symbolic `u64` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PfSymU64 {
    Unknown,
    PtrBuf(u32),
    TmaDesc { param_id: u32, map_id: u32 },
    WideOut { tile_m: u32, tile_n: u32, r_extra: u32, c_extra: u32, stride_n: u32 },
    GlobalOut { buf_id: u32, tile_m: u32, tile_n: u32, r_extra: u32, c_extra: u32, stride_n: u32 },
    GmmaWide { region: u32, slot_kind: u8, stride: u32, off: u32 },
    GmmaDesc { region: u32, slot_kind: u8, stride: u32, off: u32, sub_off: u32 },
}

/// Flat symbolic predicate register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PfSymPred {
    Unknown,
    IsLeader,
    LoopCond,
    HasMore,
    CWrap,
    PWrap,
}

/// Flat symbolic `f32` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PfSymF32 {
    Unknown,
    Zero,
    Acc(u32),
}

/// Evaluation parameters for interpreting symbolic registers at one CTA thread & iteration.
pub ghost struct PfEvalCtx {
    pub stages: nat,
    pub iter: nat,
    pub k_limit: nat,
    pub acc_words: Seq<int>,
    pub acc_ideals: Seq<Cut>,
    pub acc_has_override: Seq<bool>,
}

pub open spec fn pf_reg_base_opt(l: &CoreLaunch, place: Placement, region: u32) -> Option<int> {
    match placement::general_binding(l, place, region) {
        Some(r) => Some(r.base as int),
        None => None,
    }
}

pub open spec fn pf_swz_lin_val(ctx: ThreadContext, rm: u8, re: u32, co: u32) -> int {
    let lane = ctx.coords.lane_id as int;
    pf_eval_swz_row(ctx, rm, re) * 128 + (if lane >= 16 {
        16int
    } else {
        0int
    }) + (co as int)
}

/// Exact mathematical evaluation of a `PfSymU32`.
pub open spec fn pf_eval_u32(
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    ec: PfEvalCtx,
    v: PfSymU32,
) -> Option<int> {
    let tid = ctx.coords.tid_x as int;
    let lane = ctx.coords.lane_id as int;
    let st = ec.stages;
    let pref = (st - 1) as nat;
    let c_s = (ec.iter % st) as int;
    let c_p = ((ec.iter / st) % 2) as int;
    let p_s = ((ec.iter + pref) % st) as int;
    let p_p = (((ec.iter + pref) / st + 1) % 2) as int;
    match v {
        PfSymU32::Unknown => None,
        PfSymU32::Const(c) => Some(c as int),
        PfSymU32::TidX => Some(tid),
        PfSymU32::LaneId => Some(lane),
        PfSymU32::WarpId => Some(tid / 32),
        PfSymU32::QuadId => Some(lane / 4),
        PfSymU32::LaneMod4 => Some(lane % 4),
        PfSymU32::PairCol => Some(2 * (lane % 4)),
        PfSymU32::LaneLo16 => Some(lane % 16),
        PfSymU32::LaneHi16 => Some(lane / 16),
        PfSymU32::LaneColPlus(off) => Some(
            (if lane >= 16 {
                16int
            } else {
                0int
            }) + (off as int),
        ),
        PfSymU32::CtaX => Some(ctx.coords.cta_x as int),
        PfSymU32::CtaY => Some(ctx.coords.cta_y as int),
        PfSymU32::MBase(tm) => Some((ctx.coords.cta_y as int) * (tm as int)),
        PfSymU32::NBasePlus { tile_n, off } => Some(
            (ctx.coords.cta_x as int) * (tile_n as int) + (off as int),
        ),
        PfSymU32::LocalRow { row_mode, extra } => Some(pf_eval_swz_row(ctx, row_mode, extra)),
        PfSymU32::RowOff { tile_m, extra } => Some(
            (ctx.coords.cta_y as int) * (tile_m as int) + (lane / 4) + (extra as int),
        ),
        PfSymU32::ColOff { tile_n, extra } => Some(
            (ctx.coords.cta_x as int) * (tile_n as int) + 2 * (lane % 4) + (extra as int),
        ),
        PfSymU32::FlatOut { tile_m, tile_n, r_extra, c_extra, stride_n } => {
            let r = (ctx.coords.cta_y as int) * (tile_m as int) + (lane / 4) + (r_extra as int);
            let c = (ctx.coords.cta_x as int) * (tile_n as int) + 2 * (lane % 4) + (c_extra as int);
            Some(r * (stride_n as int) + c)
        },
        PfSymU32::LoopK => Some((ec.iter * 64) as int),
        PfSymU32::LoopKNext => Some(((ec.iter + 1) * 64) as int),
        PfSymU32::LoopKProd => Some(((ec.iter + pref) * 64) as int),
        PfSymU32::LoopKProdNext => Some(((ec.iter + 1 + pref) * 64) as int),
        PfSymU32::CSlot => Some(c_s),
        PfSymU32::CSlotOff8 => Some(c_s * 8),
        PfSymU32::CSlotPlus1 => Some(c_s + 1),
        PfSymU32::CSlotAdv => Some(((ec.iter + 1) % st) as int),
        PfSymU32::CPar => Some(c_p),
        PfSymU32::CParFlip => Some(1 - c_p),
        PfSymU32::CParAdv => Some((((ec.iter + 1) / st) % 2) as int),
        PfSymU32::PSlot => Some(p_s),
        PfSymU32::PSlotOff8 => Some(p_s * 8),
        PfSymU32::PSlotPlus1 => Some(p_s + 1),
        PfSymU32::PSlotAdv => Some(((ec.iter + 1 + pref) % st) as int),
        PfSymU32::PPar => Some(p_p),
        PfSymU32::PParFlip => Some(1 - p_p),
        PfSymU32::PParAdv => Some((((ec.iter + 1 + pref) / st + 1) % 2) as int),
        PfSymU32::SmemAddr { region, slot_kind, stride, off } => match pf_reg_base_opt(
            l,
            place,
            region,
        ) {
            Some(b) => Some(
                b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int),
            ),
            None => None,
        },
        PfSymU32::SwzLin { row_mode, row_extra, col_off } => Some(
            pf_swz_lin_val(ctx, row_mode, row_extra, col_off),
        ),
        PfSymU32::SwzShr7 { row_mode, row_extra, col_off } => Some(
            pf_swz_lin_val(ctx, row_mode, row_extra, col_off) / 128,
        ),
        PfSymU32::SwzMask { row_mode, row_extra, col_off } => Some(
            ((pf_swz_lin_val(ctx, row_mode, row_extra, col_off) / 128) as u32 & 7u32) as int,
        ),
        PfSymU32::SwzShl4 { row_mode, row_extra, col_off } => Some(
            (((pf_swz_lin_val(ctx, row_mode, row_extra, col_off) / 128) as u32 & 7u32) as int) * 16,
        ),
        PfSymU32::SwzOff { row_mode, row_extra, col_off } => Some(
            tma_swizzle_addr(
                pf_swz_lin_val(ctx, row_mode, row_extra, col_off),
                SwizzleKind::Xor128B,
            ),
        ),
        PfSymU32::SwzAddr {
            region,
            slot_kind,
            stride,
            off,
            row_mode,
            row_extra,
            col_off,
        } => match pf_reg_base_opt(l, place, region) {
            Some(b) => Some(
                b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int)
                    + tma_swizzle_addr(
                    pf_swz_lin_val(ctx, row_mode, row_extra, col_off),
                    SwizzleKind::Xor128B,
                ),
            ),
            None => None,
        },
        PfSymU32::GmmaShr4 { region, slot_kind, stride, off } => match pf_reg_base_opt(
            l,
            place,
            region,
        ) {
            Some(b) => Some(
                (b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int)) / 16,
            ),
            None => None,
        },
        PfSymU32::GmmaLo14 { region, slot_kind, stride, off } => match pf_reg_base_opt(
            l,
            place,
            region,
        ) {
            Some(b) => Some(
                ((b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int))
                    % 262144) / 16,
            ),
            None => None,
        },
    }
}

/// Exact mathematical evaluation of a `PfSymU64`.
pub open spec fn pf_eval_u64(
    l: &CoreLaunch,
    place: Placement,
    ctx: ThreadContext,
    ec: PfEvalCtx,
    v: PfSymU64,
) -> Option<int> {
    let st = ec.stages;
    let lane = ctx.coords.lane_id as int;
    match v {
        PfSymU64::Unknown => None,
        PfSymU64::PtrBuf(bid) => if ctx.params_u64.dom().contains(bid) {
            Some(ctx.params_u64[bid] as int)
        } else {
            None
        },
        PfSymU64::TmaDesc { param_id, .. } => if ctx.params_u64.dom().contains(param_id) {
            Some(ctx.params_u64[param_id] as int)
        } else {
            None
        },
        PfSymU64::WideOut { tile_m, tile_n, r_extra, c_extra, stride_n } => {
            let r = (ctx.coords.cta_y as int) * (tile_m as int) + (lane / 4) + (r_extra as int);
            let c = (ctx.coords.cta_x as int) * (tile_n as int) + 2 * (lane % 4) + (c_extra as int);
            Some((r * (stride_n as int) + c) * 2)
        },
        PfSymU64::GlobalOut { buf_id, tile_m, tile_n, r_extra, c_extra, stride_n } => {
            if ctx.params_u64.dom().contains(buf_id) {
                let r = (ctx.coords.cta_y as int) * (tile_m as int) + (lane / 4) + (r_extra as int);
                let c = (ctx.coords.cta_x as int) * (tile_n as int) + 2 * (lane % 4) + (
                c_extra as int);
                Some((ctx.params_u64[buf_id] as int) + (r * (stride_n as int) + c) * 2)
            } else {
                None
            }
        },
        PfSymU64::GmmaWide { region, slot_kind, stride, off } => match pf_reg_base_opt(
            l,
            place,
            region,
        ) {
            Some(b) => Some(
                ((b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int))
                    % 262144) / 16,
            ),
            None => None,
        },
        PfSymU64::GmmaDesc { region, slot_kind, stride, off, sub_off } => match pf_reg_base_opt(
            l,
            place,
            region,
        ) {
            Some(b) => {
                let addr = b + pf_eval_slot(slot_kind, st, ec.iter) * (stride as int) + (off as int)
                    + (sub_off as int);
                Some(encode_general_wgmma_desc(addr, 16, 1024, SwizzleKind::Xor128B))
            },
            None => None,
        },
    }
}

/// Exact mathematical evaluation of a `PfSymPred`.
pub open spec fn pf_eval_pred(ctx: ThreadContext, ec: PfEvalCtx, p: PfSymPred) -> Option<bool> {
    let st = ec.stages;
    let pref = (st - 1) as nat;
    match p {
        PfSymPred::Unknown => None,
        PfSymPred::IsLeader => Some(ctx.coords.tid_x == 0),
        PfSymPred::LoopCond => Some(ec.iter * 64 < ec.k_limit),
        PfSymPred::HasMore => Some((ec.iter + pref) * 64 < ec.k_limit),
        PfSymPred::CWrap => Some((ec.iter % st) + 1 == st),
        PfSymPred::PWrap => Some(((ec.iter + pref) % st) + 1 == st),
    }
}

/// Exact mathematical evaluation of a `PfSymF32`.
pub open spec fn pf_eval_f32(ec: PfEvalCtx, f: PfSymF32) -> Option<(int, Cut)> {
    match f {
        PfSymF32::Unknown => None,
        PfSymF32::Zero => Some((0int, Cut::point(0real))),
        PfSymF32::Acc(i) => if (i as int) < ec.acc_words.len() && (i as int) < ec.acc_ideals.len() {
            Some((ec.acc_words[i as int], ec.acc_ideals[i as int]))
        } else {
            None
        },
    }
}

} // verus!
