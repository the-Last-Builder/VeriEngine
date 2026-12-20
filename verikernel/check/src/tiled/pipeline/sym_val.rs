//! Operator-agnostic symbolic register value lattice for straight-line PTX basic
//! blocks inside multi-stage TMA + `MbarrierRing` + tensor-core contraction pipelines.
use crate::tiled::contraction_eval::DimSource;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, CoreParamKind, SwizzleKind};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Grid CTA axis selector (`cta.x`, `cta.y`, or `cta.z`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GridAxis {
    X,
    Y,
    Z,
}

impl GridAxis {
    pub open spec fn eval(self, ctx: ThreadContext) -> int {
        match self {
            GridAxis::X => ctx.coords.cta_x as int,
            GridAxis::Y => ctx.coords.cta_y as int,
            GridAxis::Z => ctx.coords.cta_z as int,
        }
    }
}

/// Local row/col index form used by `swizzled_smem_addr` for warp `ldmatrix.x4` tiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LocalMatRow {
    /// `lane & 15` (`0..15`), col byte `lane & 16` (`0` or `16`) -- standard `16 x 16` tile.
    Lane16,
    /// `lane & 7` (`0..7`), col byte `lane & 16` (`0` or `16`) -- `8 x 16` half-panel tile.
    Lane8,
}

impl LocalMatRow {
    pub open spec fn eval_row(self, ctx: ThreadContext) -> int {
        let lane = ctx.coords.lane_id as int;
        match self {
            LocalMatRow::Lane16 => lane % 16,
            LocalMatRow::Lane8 => lane % 8,
        }
    }

    pub open spec fn eval_col_base(self, ctx: ThreadContext) -> int {
        let lane = ctx.coords.lane_id as int;
        if lane >= 16 {
            16int
        } else {
            0int
        }
    }
}

/// Symbolic thread-local row index `cta_axis * tile + warp * warp_mul + quad + extra_row`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ThreadRowSpec {
    pub axis: GridAxis,
    pub tile: u32,
    pub warp_mul: u32,
    pub use_quad: bool,
    pub extra_row: u32,
}

impl ThreadRowSpec {
    pub open spec fn eval(self, ctx: ThreadContext) -> int {
        let warp = (ctx.coords.tid_x as int) / 32;
        let quad = (ctx.coords.lane_id as int) / 4;
        self.axis.eval(ctx) * (self.tile as int) + warp * (self.warp_mul as int) + (
        if self.use_quad {
            quad
        } else {
            0int
        }) + (self.extra_row as int)
    }
}

/// Symbolic thread-local column index `cta_axis * tile + 2 * (lane % 4) + extra_col`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ThreadColSpec {
    pub axis: GridAxis,
    pub tile: u32,
    pub use_pair: bool,
    pub extra_col: u32,
}

impl ThreadColSpec {
    pub open spec fn eval(self, ctx: ThreadContext) -> int {
        let pair = 2 * ((ctx.coords.lane_id as int) % 4);
        self.axis.eval(ctx) * (self.tile as int) + (if self.use_pair {
            pair
        } else {
            0int
        }) + (self.extra_col as int)
    }
}

/// Symbolic flat output element index for 2D `[M, N]` (`batch_axis is None`)
/// or 3D batched `[B, M, N]` (`batch_axis is Some`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FlatOutSpec {
    pub batch_axis: Option<GridAxis>,
    pub m_dim: DimSource,
    pub n_dim: DimSource,
    pub row: ThreadRowSpec,
    pub col: ThreadColSpec,
}

impl FlatOutSpec {
    pub open spec fn eval(self, inp: &InputState, ctx: ThreadContext) -> int {
        let r = self.row.eval(ctx);
        let c = self.col.eval(ctx);
        let n = self.n_dim.eval(inp);
        match self.batch_axis {
            None => r * n + c,
            Some(ba) => (ba.eval(ctx) * self.m_dim.eval(inp) + r) * n + c,
        }
    }
}

/// Flat non-recursive symbolic `u32` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SymU32 {
    Unknown,
    Const(u32),
    TidX,
    LaneId,
    WarpId,
    QuadId,
    LaneMod4,
    PairCol,
    LaneMod16,
    /// `(lane & 16) + off` (column byte base for `swizzled_smem_addr`, e.g. `off = 32 * ks`).
    LaneBit4Plus(u32),
    LaneMod8,
    Cta(GridAxis),
    Dim(u32),
    /// `cta_axis * tile` (e.g. `m_base = cta_y * BM`, `n_base = cta_x * BN`).
    TileBase { axis: GridAxis, tile: u32 },
    /// `warp * warp_mul + quad` (intra-CTA row offset).
    LocalRow { warp_mul: u32, use_quad: bool, extra: u32 },
    /// Global row coordinate `cta_axis * tile + warp * warp_mul + quad + extra_row`.
    GlobalRow(ThreadRowSpec),
    /// Global column coordinate `cta_axis * tile + 2*(lane%4) + extra_col`.
    GlobalCol(ThreadColSpec),
    /// `batch * M + row` (intermediate for 3D batched output indexing).
    BatchRow { batch: GridAxis, m_dim: DimSource, row: ThreadRowSpec },
    /// `row * N` or `(batch * M + row) * N` (before adding `col`).
    RowStride {
        batch_axis: Option<GridAxis>,
        m_dim: DimSource,
        n_dim: DimSource,
        row: ThreadRowSpec,
    },
    /// Flat element index `(batch * M + row) * N + col` (or `row * N + col`).
    FlatOut(FlatOutSpec),
    /// Counted K-loop induction variable `iter * tile_k`.
    LoopK,
    /// `iter * tile_k + tile_k`.
    LoopKNext,
    /// Current `MbarrierRing` slot `iter % stages`.
    RingSlot,
    /// `(iter % stages) * 8`.
    RingSlotOff8,
    /// `(iter % stages) * stride` (byte offset of current slot inside `SharedArena`).
    RingSlotScaled { stride: u32 },
    /// `(iter % stages) + 1` (pre-wrap slot).
    RingSlotPlus1,
    /// Advanced slot `(iter + 1) % stages`.
    RingSlotAdv,
    /// Current `MbarrierRing` full-wait parity `(iter / stages) % 2`.
    RingParity,
    /// Flipped parity `1 - (iter / stages) % 2` (also `empty_parity`!).
    RingParityFlip,
    /// Advanced full-wait parity `((iter + 1) / stages) % 2`.
    RingParityAdv,
    /// Advanced empty-wait parity `1 - ((iter + 1) / stages) % 2`.
    RingEmptyParityAdv,
    /// Linear CTA shared-memory address `base(region) + slot * slot_stride + const_off`.
    SmemAddr { region: u32, slot_stride: u32, const_off: u32 },
    /// Unswizzled linear offset `local_row * row_bytes + local_col + col_off` (before XOR).
    SmemLinOff { row_kind: LocalMatRow, row_bytes: u32, col_off: u32 },
    /// Intermediate `off >> 7` of `swizzled_smem_addr`.
    SmemSwzShr7 { row_kind: LocalMatRow, row_bytes: u32, col_off: u32 },
    /// Intermediate `(off >> 7) & mask` of `swizzled_smem_addr`.
    SmemSwzMask { row_kind: LocalMatRow, row_bytes: u32, col_off: u32, mask: u32 },
    /// Intermediate `((off >> 7) & mask) << 4` of `swizzled_smem_addr`.
    SmemSwzShift { row_kind: LocalMatRow, row_bytes: u32, col_off: u32, swizzle: SwizzleKind },
    /// Swizzled relative byte offset `off ^ (((off >> 7) & mask) << 4)`.
    SmemSwzOff { row_kind: LocalMatRow, row_bytes: u32, col_off: u32, swizzle: SwizzleKind },
    /// Full swizzled CTA shared address `base(region) + slot * slot_stride + tile_off + swz_off`.
    SmemSwzAddr {
        region: u32,
        slot_stride: u32,
        tile_off: u32,
        row_kind: LocalMatRow,
        row_bytes: u32,
        col_off: u32,
        swizzle: SwizzleKind,
    },
    /// Intermediate `smem_addr >> 4` of `gmma_smem_desc`.
    GmmaShr4 { region: u32, slot_stride: u32, const_off: u32 },
    /// Intermediate `(smem_addr >> 4) & 0x3fff` of `gmma_smem_desc`.
    GmmaLo14 { region: u32, slot_stride: u32, const_off: u32 },
}

/// Flat non-recursive symbolic `u64` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SymU64 {
    Unknown,
    PtrBuf(u32),
    TmaDesc { param_id: u32, map_id: u32 },
    WideBytes { elem: FlatOutSpec, elem_bytes: u32 },
    GlobalOutAddr { buf_id: u32, elem: FlatOutSpec, elem_bytes: u32, extra_bytes: u64 },
    GmmaWideLo14 { region: u32, slot_stride: u32, tile_off: u32 },
    GmmaDesc { region: u32, slot_stride: u32, tile_off: u32, sub_off: u32, swizzle: SwizzleKind },
}

/// Flat symbolic predicate register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SymPred {
    Unknown,
    TidIsZero,
    LoopCond,
    RingWrap,
}

/// Flat symbolic `f32` register value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SymF32 {
    Unknown,
    Zero,
    Acc(u32),
    ScaledAcc { idx: u32, factor_bits: u32 },
}

/// Evaluation parameters for interpreting symbolic register values at one CTA thread & iteration.
pub ghost struct SymEvalCtx {
    pub stages: nat,
    pub tile_k: nat,
    pub iter: nat,
    pub k_limit: nat,
    pub acc_words: Seq<int>,
    pub acc_ideals: Seq<Cut>,
    pub acc_has_override: Seq<bool>,
    pub scaled_words: Seq<int>,
    pub scaled_ideals: Seq<Cut>,
    pub scale_bits: int,
}

/// Whether symbolic `f32` value `f` carries an explicit `IdealValues::regs` override.
pub open spec fn sym_f32_needs_override(ec: SymEvalCtx, f: SymF32) -> bool {
    match f {
        SymF32::ScaledAcc { .. } => true,
        SymF32::Acc(k) => (k as int) < ec.acc_has_override.len() && ec.acc_has_override[k as int],
        _ => false,
    }
}

pub open spec fn swizzle_period_bytes(kind: SwizzleKind) -> int {
    match kind {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
        _ => 16,
    }
}

pub open spec fn swizzle_mask_u32(kind: SwizzleKind) -> u32 {
    match kind {
        SwizzleKind::Xor32B => 1u32,
        SwizzleKind::Xor64B => 3u32,
        SwizzleKind::Xor128B => 7u32,
        _ => 0u32,
    }
}

pub open spec fn wgmma_desc_upper_imm(kind: SwizzleKind) -> u64 {
    match kind {
        SwizzleKind::Xor32B => (1u64 << 16) | (16u64 << 32) | (3u64 << 62),
        SwizzleKind::Xor64B => (1u64 << 16) | (32u64 << 32) | (2u64 << 62),
        SwizzleKind::Xor128B => (1u64 << 16) | (64u64 << 32) | (1u64 << 62),
        _ => 0u64,
    }
}

pub open spec fn region_base_addr(l: &CoreLaunch, place: Placement, region: u32) -> Option<int> {
    match placement::general_binding(l, place, region) {
        Some(r) => Some(r.base as int),
        None => None,
    }
}

/// Evaluate a symbolic `u32` expression to its exact mathematical `u32` value (if defined).
pub open spec fn eval_sym_u32(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    v: SymU32,
) -> Option<int> {
    let tid = ctx.coords.tid_x as int;
    let lane = ctx.coords.lane_id as int;
    let slot = (ec.iter % ec.stages) as int;
    let par = ((ec.iter / ec.stages) % 2) as int;
    let slot_next = ((ec.iter + 1) % ec.stages) as int;
    let par_next = (((ec.iter + 1) / ec.stages) % 2) as int;
    match v {
        SymU32::Unknown => None,
        SymU32::Const(c) => Some(c as int),
        SymU32::TidX => Some(tid),
        SymU32::LaneId => Some(lane),
        SymU32::WarpId => Some(tid / 32),
        SymU32::QuadId => Some(lane / 4),
        SymU32::LaneMod4 => Some(lane % 4),
        SymU32::PairCol => Some(2 * (lane % 4)),
        SymU32::LaneMod16 => Some(lane % 16),
        SymU32::LaneBit4Plus(off) => Some(
            (if lane >= 16 {
                16int
            } else {
                0int
            }) + (off as int),
        ),
        SymU32::LaneMod8 => Some(lane % 8),
        SymU32::Cta(ax) => Some(ax.eval(ctx)),
        SymU32::Dim(did) => Some(scalar_dim_param_value(s, inp, did)),
        SymU32::TileBase { axis, tile } => Some(axis.eval(ctx) * (tile as int)),
        SymU32::LocalRow { warp_mul, use_quad, extra } => Some(
            (tid / 32) * (warp_mul as int) + (if use_quad {
                lane / 4
            } else {
                0int
            }) + (extra as int),
        ),
        SymU32::GlobalRow(r) => Some(r.eval(ctx)),
        SymU32::GlobalCol(c) => Some(c.eval(ctx)),
        SymU32::BatchRow { batch, m_dim, row } => Some(
            batch.eval(ctx) * m_dim.eval(inp) + row.eval(ctx),
        ),
        SymU32::RowStride { batch_axis, m_dim, n_dim, row } => {
            let r = row.eval(ctx);
            let n = n_dim.eval(inp);
            match batch_axis {
                None => Some(r * n),
                Some(ba) => Some((ba.eval(ctx) * m_dim.eval(inp) + r) * n),
            }
        },
        SymU32::FlatOut(fo) => Some(fo.eval(inp, ctx)),
        SymU32::LoopK => Some((ec.iter * ec.tile_k) as int),
        SymU32::LoopKNext => Some(((ec.iter + 1) * ec.tile_k) as int),
        SymU32::RingSlot => Some(slot),
        SymU32::RingSlotOff8 => Some(slot * 8),
        SymU32::RingSlotScaled { stride } => Some(slot * (stride as int)),
        SymU32::RingSlotPlus1 => Some(slot + 1),
        SymU32::RingSlotAdv => Some(slot_next),
        SymU32::RingParity => Some(par),
        SymU32::RingParityFlip => Some(1 - par),
        SymU32::RingParityAdv => Some(par_next),
        SymU32::RingEmptyParityAdv => Some(1 - par_next),
        SymU32::SmemAddr { region, slot_stride, const_off } => match region_base_addr(
            l,
            place,
            region,
        ) {
            Some(base) => Some(base + slot * (slot_stride as int) + (const_off as int)),
            None => None,
        },
        SymU32::SmemLinOff { row_kind, row_bytes, col_off } => Some(
            row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx) + (
            col_off as int),
        ),
        SymU32::SmemSwzShr7 { row_kind, row_bytes, col_off } => {
            let off = row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx) + (
            col_off as int);
            Some(off / 128)
        },
        SymU32::SmemSwzMask { row_kind, row_bytes, col_off, mask } => {
            let off = row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx) + (
            col_off as int);
            Some(((off / 128) as u32 & mask) as int)
        },
        SymU32::SmemSwzShift { row_kind, row_bytes, col_off, swizzle } => {
            let off = row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx) + (
            col_off as int);
            let m = swizzle_mask_u32(swizzle);
            Some((((off / 128) as u32 & m) as int) * 16)
        },
        SymU32::SmemSwzOff { row_kind, row_bytes, col_off, swizzle } => {
            let off = row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx) + (
            col_off as int);
            Some(tma_swizzle_addr(off, swizzle))
        },
        SymU32::SmemSwzAddr {
            region,
            slot_stride,
            tile_off,
            row_kind,
            row_bytes,
            col_off,
            swizzle,
        } => match region_base_addr(l, place, region) {
            Some(base) => {
                let off = row_kind.eval_row(ctx) * (row_bytes as int) + row_kind.eval_col_base(ctx)
                    + (col_off as int);
                Some(
                    base + slot * (slot_stride as int) + (tile_off as int) + tma_swizzle_addr(
                        off,
                        swizzle,
                    ),
                )
            },
            None => None,
        },
        SymU32::GmmaShr4 { region, slot_stride, const_off } => match region_base_addr(
            l,
            place,
            region,
        ) {
            Some(base) => Some((base + slot * (slot_stride as int) + (const_off as int)) / 16),
            None => None,
        },
        SymU32::GmmaLo14 { region, slot_stride, const_off } => match region_base_addr(
            l,
            place,
            region,
        ) {
            Some(base) => Some(
                ((base + slot * (slot_stride as int) + (const_off as int)) % 262144) / 16,
            ),
            None => None,
        },
    }
}

/// Evaluate a symbolic `u64` expression to its exact mathematical `u64` value (if defined).
pub open spec fn eval_sym_u64(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    v: SymU64,
) -> Option<int> {
    let slot = (ec.iter % ec.stages) as int;
    match v {
        SymU64::Unknown => None,
        SymU64::PtrBuf(bid) => if ctx.params_u64.dom().contains(bid) {
            Some(ctx.params_u64[bid] as int)
        } else {
            None
        },
        SymU64::TmaDesc { param_id, .. } => if ctx.params_u64.dom().contains(param_id) {
            Some(ctx.params_u64[param_id] as int)
        } else {
            None
        },
        SymU64::WideBytes { elem, elem_bytes } => Some(elem.eval(inp, ctx) * (elem_bytes as int)),
        SymU64::GlobalOutAddr {
            buf_id,
            elem,
            elem_bytes,
            extra_bytes,
        } => if ctx.params_u64.dom().contains(buf_id) {
            Some(
                (ctx.params_u64[buf_id] as int) + elem.eval(inp, ctx) * (elem_bytes as int) + (
                extra_bytes as int),
            )
        } else {
            None
        },
        SymU64::GmmaWideLo14 { region, slot_stride, tile_off } => match region_base_addr(
            l,
            place,
            region,
        ) {
            Some(base) => Some(
                ((base + slot * (slot_stride as int) + (tile_off as int)) % 262144) / 16,
            ),
            None => None,
        },
        SymU64::GmmaDesc {
            region,
            slot_stride,
            tile_off,
            sub_off,
            swizzle,
        } => match region_base_addr(l, place, region) {
            Some(base) => {
                let addr = base + slot * (slot_stride as int) + (tile_off as int) + (
                sub_off as int);
                let sw_p = swizzle_period_bytes(swizzle);
                Some(encode_general_wgmma_desc(addr, 16, 8 * sw_p, swizzle))
            },
            None => None,
        },
    }
}

/// Evaluate a symbolic predicate expression.
pub open spec fn eval_sym_pred(ctx: ThreadContext, ec: SymEvalCtx, p: SymPred) -> Option<bool> {
    match p {
        SymPred::Unknown => None,
        SymPred::TidIsZero => Some(ctx.coords.tid_x == 0),
        SymPred::LoopCond => Some(ec.iter * ec.tile_k < ec.k_limit),
        SymPred::RingWrap => Some((ec.iter % ec.stages) + 1 == ec.stages),
    }
}

/// Evaluate a symbolic `f32` expression to `(bits, ideal_cut)`.
pub open spec fn eval_sym_f32(ec: SymEvalCtx, f: SymF32) -> Option<(int, Cut)> {
    match f {
        SymF32::Unknown => None,
        SymF32::Zero => Some((0int, Cut::point(0real))),
        SymF32::Acc(i) => if (i as int) < ec.acc_words.len() && (i as int) < ec.acc_ideals.len() {
            Some((ec.acc_words[i as int], ec.acc_ideals[i as int]))
        } else {
            None
        },
        SymF32::ScaledAcc { idx, factor_bits } => if (idx as int) < ec.scaled_words.len() && (
        idx as int) < ec.scaled_ideals.len() && factor_bits as int == ec.scale_bits {
            Some((ec.scaled_words[idx as int], ec.scaled_ideals[idx as int]))
        } else {
            None
        },
    }
}

/// Shared environment for symbolic register agreement predicates and lemmas.
pub ghost struct SymAgreeCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub ctx: ThreadContext,
    pub ec: SymEvalCtx,
}

/// Abstract symbolic register file for one PC in a straight-line PTX basic block.
#[derive(Debug, PartialEq, Eq)]
pub struct SymRegFile {
    pub r: Vec<SymU32>,
    pub rd: Vec<SymU64>,
    pub p: Vec<SymPred>,
    pub f: Vec<SymF32>,
}

impl SymRegFile {
    pub fn clone_file(&self) -> (out: Self)
        ensures
            out.r@ == self.r@,
            out.rd@ == self.rd@,
            out.p@ == self.p@,
            out.f@ == self.f@,
    {
        let mut r: Vec<SymU32> = Vec::with_capacity(self.r.len());
        let mut i: usize = 0;
        while i < self.r.len()
            invariant
                0 <= i <= self.r.len(),
                r@.len() == i,
                forall|j: int| 0 <= j < i ==> r@[j] == self.r@[j],
            decreases self.r.len() - i,
        {
            r.push(self.r[i]);
            i = i + 1;
        }
        let mut rd: Vec<SymU64> = Vec::with_capacity(self.rd.len());
        let mut i: usize = 0;
        while i < self.rd.len()
            invariant
                0 <= i <= self.rd.len(),
                rd@.len() == i,
                forall|j: int| 0 <= j < i ==> rd@[j] == self.rd@[j],
            decreases self.rd.len() - i,
        {
            rd.push(self.rd[i]);
            i = i + 1;
        }
        let mut p: Vec<SymPred> = Vec::with_capacity(self.p.len());
        let mut i: usize = 0;
        while i < self.p.len()
            invariant
                0 <= i <= self.p.len(),
                p@.len() == i,
                forall|j: int| 0 <= j < i ==> p@[j] == self.p@[j],
            decreases self.p.len() - i,
        {
            p.push(self.p[i]);
            i = i + 1;
        }
        let mut f: Vec<SymF32> = Vec::with_capacity(self.f.len());
        let mut i: usize = 0;
        while i < self.f.len()
            invariant
                0 <= i <= self.f.len(),
                f@.len() == i,
                forall|j: int| 0 <= j < i ==> f@[j] == self.f@[j],
            decreases self.f.len() - i,
        {
            f.push(self.f[i]);
            i = i + 1;
        }
        proof {
            assert(r@ =~= self.r@);
            assert(rd@ =~= self.rd@);
            assert(p@ =~= self.p@);
            assert(f@ =~= self.f@);
        }
        SymRegFile { r, rd, p, f }
    }

    pub fn empty(n_r: usize, n_rd: usize, n_p: usize, n_f: usize) -> (out: Self)
        ensures
            out.r@.len() == n_r,
            out.rd@.len() == n_rd,
            out.p@.len() == n_p,
            out.f@.len() == n_f,
            forall|i: int| 0 <= i < n_r ==> out.r@[i] == SymU32::Unknown,
            forall|i: int| 0 <= i < n_rd ==> out.rd@[i] == SymU64::Unknown,
            forall|i: int| 0 <= i < n_p ==> out.p@[i] == SymPred::Unknown,
            forall|i: int| 0 <= i < n_f ==> out.f@[i] == SymF32::Unknown,
    {
        SymRegFile {
            r: vec![SymU32::Unknown; n_r],
            rd: vec![SymU64::Unknown; n_rd],
            p: vec![SymPred::Unknown; n_p],
            f: vec![SymF32::Unknown; n_f],
        }
    }

    pub open spec fn agrees_ctx(&self, a: SymAgreeCtx, th: ThreadState, iv: IdealValues) -> bool {
        self.agrees(&a.s, &a.l, &a.inp, a.place, a.ctx, a.ec, th, iv)
    }

    #[verifier::opaque]
    pub open spec fn agrees(
        &self,
        s: &OpSpec,
        l: &CoreLaunch,
        inp: &InputState,
        place: Placement,
        ctx: ThreadContext,
        ec: SymEvalCtx,
        th: ThreadState,
        iv: IdealValues,
    ) -> bool {
        &&& self.r@.len() == th.r.len()
        &&& self.rd@.len() == th.rd.len()
        &&& self.p@.len() == th.p.len()
        &&& self.f@.len() == th.f.len()
        &&& forall|i: int|
            0 <= i < self.r@.len() ==> match eval_sym_u32(
                s,
                l,
                inp,
                place,
                ctx,
                ec,
                #[trigger] self.r@[i],
            ) {
                Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
                None => true,
            }
        &&& forall|i: int|
            0 <= i < self.rd@.len() ==> match eval_sym_u64(
                l,
                inp,
                place,
                ctx,
                ec,
                #[trigger] self.rd@[i],
            ) {
                Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
                None => true,
            }
        &&& forall|i: int|
            0 <= i < self.p@.len() ==> match eval_sym_pred(ctx, ec, #[trigger] self.p@[i]) {
                Some(b) => th.p[i] == Some(b),
                None => true,
            }
        &&& forall|i: int|
            0 <= i < self.f@.len() ==> match eval_sym_f32(ec, #[trigger] self.f@[i]) {
                Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i]
                    == Some(bits) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
                sym_f32_needs_override(ec, self.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
                None => true,
            }
    }
}

pub proof fn lemma_agrees_r(
    st: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: Reg32,
    v: int,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (reg.id as int) < st.r@.len(),
        eval_sym_u32(s, l, inp, place, ctx, ec, st.r@[reg.id as int]) == Some(v),
    ensures
        0 <= v < 4294967296,
        spec_current_r(th, reg) == Ok(v),
{
    reveal(SymRegFile::agrees);
    let _ = st.r@[reg.id as int];
}

pub proof fn lemma_agrees_rd(
    st: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: Reg64,
    v: int,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (reg.id as int) < st.rd@.len(),
        eval_sym_u64(l, inp, place, ctx, ec, st.rd@[reg.id as int]) == Some(v),
    ensures
        0 <= v < 18446744073709551616,
        spec_current_rd(th, reg) == Ok(v),
{
    reveal(SymRegFile::agrees);
    let _ = st.rd@[reg.id as int];
}

pub proof fn lemma_agrees_p(
    st: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    pred: Pred,
    b: bool,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (pred.id as int) < st.p@.len(),
        eval_sym_pred(ctx, ec, st.p@[pred.id as int]) == Some(b),
    ensures
        spec_current_p(th, pred) == Ok(b),
{
    reveal(SymRegFile::agrees);
    let _ = st.p@[pred.id as int];
}

pub proof fn lemma_agrees_f(
    st: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: RegF32,
    bits: int,
    cut: Cut,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (reg.id as int) < st.f@.len(),
        eval_sym_f32(ec, st.f@[reg.id as int]) == Some((bits, cut)),
    ensures
        0 <= bits < 4294967296,
        Storage::F32.finite(bits),
        spec_current_f(th, reg) == Ok(bits),
        ideal_reg(th, iv, reg) == Some(cut),
        sym_f32_needs_override(ec, st.f@[reg.id as int]) ==> iv.regs.get(reg.id) == Some(cut),
{
    reveal(SymRegFile::agrees);
    let _ = st.f@[reg.id as int];
}

pub proof fn lemma_agrees_shapes(
    st: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
    ensures
        st.r@.len() == th.r.len(),
        st.rd@.len() == th.rd.len(),
        st.p@.len() == th.p.len(),
        st.f@.len() == th.f.len(),
{
    reveal(SymRegFile::agrees);
}

pub proof fn lemma_agrees_update_r(
    st: &SymRegFile,
    next: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    dst_id: u32,
    v: int,
    next_pc: nat,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (dst_id as int) < st.r@.len(),
        next.r@ == st.r@.update(dst_id as int, next.r@[dst_id as int]),
        next.rd@ == st.rd@ && next.p@ == st.p@ && next.f@ == st.f@,
        eval_sym_u32(s, l, inp, place, ctx, ec, next.r@[dst_id as int]) == Some(v),
        0 <= v < 4294967296,
    ensures
        next.agrees(
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            spec_with_pc(spec_set_r(th, dst_id, v), next_pc),
            iv,
        ),
{
    reveal(SymRegFile::agrees);
    let th2 = spec_with_pc(spec_set_r(th, dst_id, v), next_pc);
    assert forall|i: int| 0 <= i < next.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.r@[i],
    ) {
        Some(w) => 0 <= w < 4294967296 && th2.r[i] == Some(w),
        None => true,
    } by {
        if i != dst_id as int {
            let _ = st.r@[i];
        }
    }
    assert forall|i: int| 0 <= i < next.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.rd@[i],
    ) {
        Some(w) => 0 <= w < 18446744073709551616 && th2.rd[i] == Some(w),
        None => true,
    } by {
        let _ = st.rd@[i];
    }
    assert forall|i: int| 0 <= i < next.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] next.p@[i],
    ) {
        Some(b) => th2.p[i] == Some(b),
        None => true,
    } by {
        let _ = st.p@[i];
    }
    assert forall|i: int| 0 <= i < next.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] next.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, next.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        let _ = st.f@[i];
    }
}

pub proof fn lemma_agrees_update_rd(
    st: &SymRegFile,
    next: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    dst_id: u32,
    v: int,
    next_pc: nat,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (dst_id as int) < st.rd@.len(),
        next.r@ == st.r@ && next.p@ == st.p@ && next.f@ == st.f@,
        next.rd@ == st.rd@.update(dst_id as int, next.rd@[dst_id as int]),
        eval_sym_u64(l, inp, place, ctx, ec, next.rd@[dst_id as int]) == Some(v),
        0 <= v < 18446744073709551616,
    ensures
        next.agrees(
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            spec_with_pc(spec_set_rd(th, dst_id, v), next_pc),
            iv,
        ),
{
    reveal(SymRegFile::agrees);
    let th2 = spec_with_pc(spec_set_rd(th, dst_id, v), next_pc);
    assert forall|i: int| 0 <= i < next.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.r@[i],
    ) {
        Some(w) => 0 <= w < 4294967296 && th2.r[i] == Some(w),
        None => true,
    } by {
        let _ = st.r@[i];
    }
    assert forall|i: int| 0 <= i < next.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.rd@[i],
    ) {
        Some(w) => 0 <= w < 18446744073709551616 && th2.rd[i] == Some(w),
        None => true,
    } by {
        if i != dst_id as int {
            let _ = st.rd@[i];
        }
    }
    assert forall|i: int| 0 <= i < next.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] next.p@[i],
    ) {
        Some(b) => th2.p[i] == Some(b),
        None => true,
    } by {
        let _ = st.p@[i];
    }
    assert forall|i: int| 0 <= i < next.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] next.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, next.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        let _ = st.f@[i];
    }
}

pub proof fn lemma_agrees_update_p(
    st: &SymRegFile,
    next: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    dst_id: u32,
    b: bool,
    next_pc: nat,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (dst_id as int) < st.p@.len(),
        next.r@ == st.r@ && next.rd@ == st.rd@ && next.f@ == st.f@,
        next.p@ == st.p@.update(dst_id as int, next.p@[dst_id as int]),
        eval_sym_pred(ctx, ec, next.p@[dst_id as int]) == Some(b),
    ensures
        next.agrees(
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            spec_with_pc(spec_set_p(th, dst_id, b), next_pc),
            iv,
        ),
{
    reveal(SymRegFile::agrees);
    let th2 = spec_with_pc(spec_set_p(th, dst_id, b), next_pc);
    assert forall|i: int| 0 <= i < next.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.r@[i],
    ) {
        Some(w) => 0 <= w < 4294967296 && th2.r[i] == Some(w),
        None => true,
    } by {
        let _ = st.r@[i];
    }
    assert forall|i: int| 0 <= i < next.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.rd@[i],
    ) {
        Some(w) => 0 <= w < 18446744073709551616 && th2.rd[i] == Some(w),
        None => true,
    } by {
        let _ = st.rd@[i];
    }
    assert forall|i: int| 0 <= i < next.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] next.p@[i],
    ) {
        Some(bv) => th2.p[i] == Some(bv),
        None => true,
    } by {
        if i != dst_id as int {
            let _ = st.p@[i];
        }
    }
    assert forall|i: int| 0 <= i < next.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] next.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, next.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        let _ = st.f@[i];
    }
}

pub proof fn lemma_agrees_update_f(
    st: &SymRegFile,
    next: &SymRegFile,
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    th: ThreadState,
    iv: IdealValues,
    th2: ThreadState,
    iv2: IdealValues,
    dst_id: u32,
    bits: int,
    cut: Cut,
)
    requires
        st.agrees(s, l, inp, place, ctx, ec, th, iv),
        (dst_id as int) < st.f@.len(),
        st.f@.len() <= 4096,
        next.r@ == st.r@ && next.rd@ == st.rd@ && next.p@ == st.p@,
        next.f@ == st.f@.update(dst_id as int, next.f@[dst_id as int]),
        eval_sym_f32(ec, next.f@[dst_id as int]) == Some((bits, cut)),
        0 <= bits < 4294967296 && Storage::F32.finite(bits),
        th2.r == th.r && th2.rd == th.rd && th2.p == th.p,
        th2.f == th.f.update(dst_id as int, Some(bits)),
        iv2.words == iv.words,
        ideal_reg(th2, iv2, RegF32 { id: dst_id }) == Some(cut),
        sym_f32_needs_override(ec, next.f@[dst_id as int]) ==> iv2.regs.get(dst_id) == Some(cut),
        forall|id: u32| id != dst_id ==> iv2.regs.get(id) == iv.regs.get(id),
    ensures
        next.agrees(s, l, inp, place, ctx, ec, th2, iv2),
{
    reveal(SymRegFile::agrees);
    assert forall|i: int| 0 <= i < next.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.r@[i],
    ) {
        Some(w) => 0 <= w < 4294967296 && th2.r[i] == Some(w),
        None => true,
    } by {
        let _ = st.r@[i];
    }
    assert forall|i: int| 0 <= i < next.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] next.rd@[i],
    ) {
        Some(w) => 0 <= w < 18446744073709551616 && th2.rd[i] == Some(w),
        None => true,
    } by {
        let _ = st.rd@[i];
    }
    assert forall|i: int| 0 <= i < next.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] next.p@[i],
    ) {
        Some(b) => th2.p[i] == Some(b),
        None => true,
    } by {
        let _ = st.p@[i];
    }
    assert forall|i: int| 0 <= i < next.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] next.f@[i],
    ) {
        Some((b2, c2)) => 0 <= b2 < 4294967296 && Storage::F32.finite(b2) && th2.f[i] == Some(b2)
            && ideal_reg(th2, iv2, RegF32 { id: i as u32 }) == Some(c2) && (sym_f32_needs_override(
            ec,
            next.f@[i],
        ) ==> iv2.regs.get(i as u32) == Some(c2)),
        None => true,
    } by {
        if i != dst_id as int {
            let _ = st.f@[i];
            let reg = RegF32 { id: i as u32 };
            assert(reg.id != dst_id);
            assert(iv2.regs.get(reg.id) == iv.regs.get(reg.id));
            assert(th2.f[i] == th.f[i]);
            assert(ideal_reg(th2, iv2, reg) == ideal_reg(th, iv, reg));
        }
    }
}

} // verus!
