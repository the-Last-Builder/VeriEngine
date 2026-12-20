//! Lightweight symbolic register value lattice (`WgSymU32`, `WgSymU64`, `WgSymPred`,
//! `WgSymFile`) and evaluation semantics for warp-specialized WGMMA CTA kernels.
use super::WgLayout;
use crate::swizzle::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::{ThreadContext, ThreadState};
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Symbolic 32-bit unsigned register value for warp-specialized WGMMA kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WgSymU32 {
    Unknown,
    Const(u32),
    TidX,
    LaneId,
    CtaX,
    CtaY,
    WgId,
    ConsWg,
    WgTid,
    WgWarp,
    QuadId,
    LaneMod4,
    PairCol,
    LaneMod16,
    LaneHi16,
    LaneColBytes(u32),
    MBase,
    NBase,
    WgMOff,
    WgMBase,
    AWgOff,
    LocalRow,
    GlobalRow(u32),
    GlobalCol(u32),
    FlatOut { row_off: u32, col_off: u32 },
    WarpStRow,
    StRow,
    EpiLinOff(u32),
    EpiSwzShr7(u32),
    EpiSwzMask { col_off: u32, mask: u32 },
    EpiSwzShift { col_off: u32, swizzle: SwizzleKind },
    EpiSwzOff { col_off: u32, swizzle: SwizzleKind },
    EpiSwzAddr { col_off: u32, swizzle: SwizzleKind },
    GmmaAddrShr4 { is_b: bool },
    GmmaAddrLo14 { is_b: bool },
    PackedBf16 { lo_acc: u32, hi_acc: u32 },
    LoopK,
    LoopKNext,
    RingSlot,
    RingSlotOff8,
    RingSlotPlus1,
    RingSlotAdv,
    RingParity,
    RingParityFlip,
    RingParityAdv,
    SmemAddr { region: u32, slot_stride: u32, wg_a_off: bool, const_off: u32 },
}

/// Symbolic 64-bit unsigned register value for warp-specialized WGMMA kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WgSymU64 {
    Unknown,
    OutPtr,
    TensorMap(u32),
    ByteOff { row_off: u32, col_off: u32, elem_bytes: u32 },
    OutAddr { row_off: u32, col_off: u32, elem_bytes: u32 },
    GmmaDescLo { is_b: bool },
    GmmaDesc { is_b: bool, byte_delta: u32 },
}

/// Symbolic predicate register value for warp-specialized WGMMA kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WgSymPred {
    Unknown,
    IsLeader,
    IsProd,
    IsConsLeader,
    KCond,
    WrapCond,
    WaitReady,
}

/// Per-PC symbolic register file snapshot (ghost).
pub ghost struct WgSymFile {
    pub r: Seq<WgSymU32>,
    pub rd: Seq<WgSymU64>,
    pub p: Seq<WgSymPred>,
}

/// Executable mirror of `WgSymFile` used during `plan_extract`.
#[derive(Debug, PartialEq, Eq)]
pub struct ExecWgSymFile {
    pub r: Vec<WgSymU32>,
    pub rd: Vec<WgSymU64>,
    pub p: Vec<WgSymPred>,
}

impl ExecWgSymFile {
    pub open spec fn view(self) -> WgSymFile {
        WgSymFile { r: self.r@, rd: self.rd@, p: self.p@ }
    }

    pub fn new(nr: usize, nrd: usize, np: usize) -> (out: Self)
        ensures
            out@.r.len() == nr && out@.rd.len() == nrd && out@.p.len() == np,
            forall|i: int| 0 <= i < nr ==> out@.r[i] is Unknown,
            forall|i: int| 0 <= i < nrd ==> out@.rd[i] is Unknown,
            forall|i: int| 0 <= i < np ==> out@.p[i] is Unknown,
    {
        let mut r = Vec::with_capacity(nr);
        let mut i = 0usize;
        while i < nr
            invariant
                0 <= i <= nr,
                r@.len() == i,
                forall|j: int| 0 <= j < i ==> r@[j] is Unknown,
            decreases nr - i,
        {
            r.push(WgSymU32::Unknown);
            i += 1;
        }
        let mut rd = Vec::with_capacity(nrd);
        let mut j = 0usize;
        while j < nrd
            invariant
                0 <= j <= nrd,
                rd@.len() == j,
                forall|m: int| 0 <= m < j ==> rd@[m] is Unknown,
            decreases nrd - j,
        {
            rd.push(WgSymU64::Unknown);
            j += 1;
        }
        let mut p = Vec::with_capacity(np);
        let mut k = 0usize;
        while k < np
            invariant
                0 <= k <= np,
                p@.len() == k,
                forall|m: int| 0 <= m < k ==> p@[m] is Unknown,
            decreases np - k,
        {
            p.push(WgSymPred::Unknown);
            k += 1;
        }
        ExecWgSymFile { r, rd, p }
    }

    pub fn clone_file(&self) -> (out: Self)
        ensures
            out@ == self@,
    {
        let mut r = Vec::with_capacity(self.r.len());
        let mut i = 0usize;
        while i < self.r.len()
            invariant
                0 <= i <= self.r@.len(),
                r@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] r@[j] == self.r@[j],
            decreases self.r@.len() - i,
        {
            r.push(self.r[i]);
            i += 1;
        }
        let mut rd = Vec::with_capacity(self.rd.len());
        let mut j = 0usize;
        while j < self.rd.len()
            invariant
                0 <= j <= self.rd@.len(),
                rd@.len() == j,
                forall|m: int| 0 <= m < j ==> #[trigger] rd@[m] == self.rd@[m],
            decreases self.rd@.len() - j,
        {
            rd.push(self.rd[j]);
            j += 1;
        }
        let mut p = Vec::with_capacity(self.p.len());
        let mut k = 0usize;
        while k < self.p.len()
            invariant
                0 <= k <= self.p@.len(),
                p@.len() == k,
                forall|m: int| 0 <= m < k ==> #[trigger] p@[m] == self.p@[m],
            decreases self.p@.len() - k,
        {
            p.push(self.p[k]);
            k += 1;
        }
        proof {
            assert(r@ =~= self.r@ && rd@ =~= self.rd@ && p@ =~= self.p@);
        }
        ExecWgSymFile { r, rd, p }
    }
}

/// Evaluation environment for one thread at iteration `iter` (producer or consumer).
pub ghost struct WgEvalEnv {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub ctx: ThreadContext,
    pub layout: WgLayout,
    pub iter: nat,
    pub is_producer: bool,
    pub epi_off: u32,
}

impl WgEvalEnv {
    pub open spec fn tid(self) -> int {
        self.ctx.coords.tid_x as int
    }

    pub open spec fn lane(self) -> int {
        self.ctx.coords.lane_id as int
    }

    pub open spec fn wg(self) -> int {
        self.tid() / 128
    }

    pub open spec fn cons_wg(self) -> int {
        if self.wg() >= 1 {
            self.wg() - 1
        } else {
            0
        }
    }

    pub open spec fn wg_tid(self) -> int {
        self.tid() % 128
    }

    pub open spec fn wg_warp(self) -> int {
        self.wg_tid() / 32
    }

    pub open spec fn m_base(self) -> int {
        (self.ctx.coords.cta_y as int) * (self.layout.tile_m as int)
    }

    pub open spec fn n_base(self) -> int {
        (self.ctx.coords.cta_x as int) * (self.layout.tile_n as int)
    }

    pub open spec fn wg_m_base(self) -> int {
        self.m_base() + self.cons_wg() * 64
    }

    pub open spec fn st_row(self) -> int {
        self.cons_wg() * 64 + self.wg_warp() * 16 + (self.lane() % 16)
    }

    pub open spec fn epi_lin(self, col_off: u32) -> int {
        self.st_row() * (2 * (self.layout.tile_n as int)) + (self.lane() / 16) * 16 + (
        col_off as int)
    }

    pub open spec fn cur_slot(self) -> nat {
        self.iter % (self.layout.stages as nat)
    }

    pub open spec fn cur_parity(self) -> nat {
        ((if self.is_producer {
            1nat
        } else {
            0nat
        }) + self.iter / (self.layout.stages as nat)) % 2
    }

    pub open spec fn slot_gmma_addr(self, is_b: bool) -> int {
        if is_b {
            self.layout.slot_b_addr(&self.l, self.place, self.cur_slot())
        } else {
            self.layout.slot_wg_a_addr(&self.l, self.place, self.cur_slot(), self.cons_wg() as nat)
        }
    }

    #[verifier::opaque]
    pub open spec fn valid(self) -> bool {
        let lay = self.layout;
        &&& parameters_valid(&self.s, &self.l)
        &&& placement::general_admissible(&self.l, self.place)
        &&& lay.cons_wgs >= 1 && lay.stages >= 2 && lay.tile_k >= 16 && lay.tile_k % 16 == 0
        &&& lay.k_val % (lay.tile_k as u64) == 0 && (lay.stages as int) < 4096
        &&& lay.num_threads == (1 + lay.cons_wgs) * 128 && lay.cons_wgs <= 16
        &&& lay.tile_m == 64 * lay.cons_wgs && (lay.tile_n == 32 || lay.tile_n == 64)
        &&& 0 <= self.tid() < (lay.num_threads as int) && self.lane() == self.tid() % 32
        &&& self.is_producer == (self.wg() == 0) && self.iter <= lay.trips()
        &&& (lay.k_val as int) + (lay.tile_k as int) < 4294967296
        &&& (lay.m_val as int) < 4294967296 && (lay.n_val as int) < 4294967296
        &&& (lay.m_val as int) * (lay.n_val as int) * (lay.elem_bytes() as int) < 4294967296
        &&& 0 <= (self.ctx.coords.cta_y as int)
        &&& ((self.ctx.coords.cta_y as int) + 1) * (lay.tile_m as int) <= (lay.m_val as int)
        &&& 0 <= (self.ctx.coords.cta_x as int)
        &&& ((self.ctx.coords.cta_x as int) + 1) * (lay.tile_n as int) <= (lay.n_val as int)
        &&& self.ctx.params_u64.dom().contains(lay.out_param_id)
        &&& (self.ctx.params_u64[lay.out_param_id] as int) + (lay.m_val as int) * (lay.n_val as int)
            * (lay.elem_bytes() as int) <= 18446744073709551616
        &&& self.ctx.params_u64.dom().contains(lay.a_param_id)
        &&& self.ctx.params_u64.dom().contains(lay.b_param_id)
        &&& lay.full_region != lay.empty_region
        &&& lay.full_region != lay.arena_region && lay.empty_region != lay.arena_region
        &&& match placement::general_binding(&self.l, self.place, lay.full_region) {
            Some(r) => (r.base as int) + (r.bytes as int) <= 4294967296 && (lay.stages as int) * 8
                <= (r.bytes as int),
            None => false,
        }
        &&& match placement::general_binding(&self.l, self.place, lay.empty_region) {
            Some(r) => (r.base as int) + (r.bytes as int) <= 4294967296 && (lay.stages as int) * 8
                <= (r.bytes as int),
            None => false,
        }
        &&& match placement::general_binding(&self.l, self.place, lay.arena_region) {
            Some(r) => (r.base as int) % 128 == 0 && (lay.slot_stride as int) % 128 == 0 && (
            r.base as int) + (r.bytes as int) <= 4294967296 && (r.bytes as int) <= 1048576 && (
            lay.stages as int) * (lay.slot_stride as int) <= (r.bytes as int) && (self.epi_off > 0
                ==> (self.epi_off as int) + 2 * (lay.tile_m as int) * (lay.tile_n as int) <= (
            r.bytes as int)),
            None => false,
        }
        &&& (lay.swizzle_a is Xor32B || lay.swizzle_a is Xor64B || lay.swizzle_a is Xor128B)
        &&& (lay.swizzle_b is Xor32B || lay.swizzle_b is Xor64B || lay.swizzle_b is Xor128B)
        &&& (lay.a_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_k as int)
        &&& (lay.b_bytes as int) == 2 * (lay.tile_n as int) * (lay.tile_k as int)
        &&& (lay.a_off as int) == 0 && (lay.a_bytes as int) <= (lay.b_off as int) && (
        lay.b_off as int) % 128 == 0
        &&& (lay.wg_a_bytes() as int) % 128 == 0
        &&& (lay.a_off as int) + (lay.a_bytes as int) <= (lay.slot_stride as int)
        &&& (lay.b_off as int) + (lay.b_bytes as int) <= (lay.slot_stride as int)
        &&& (lay.stages as int) * (lay.slot_stride as int) <= 1048576
        &&& (self.epi_off as int) + 2 * (lay.tile_m as int) * (lay.tile_n as int) <= 1048576
    }
}

impl WgSymU32 {
    pub open spec fn eval(self, env: WgEvalEnv) -> Option<int> {
        let lay = env.layout;
        match self {
            WgSymU32::Unknown | WgSymU32::PackedBf16 { .. } => None,
            WgSymU32::Const(v) => Some(v as int),
            WgSymU32::TidX => Some(env.tid()),
            WgSymU32::LaneId => Some(env.lane()),
            WgSymU32::CtaX => Some(env.ctx.coords.cta_x as int),
            WgSymU32::CtaY => Some(env.ctx.coords.cta_y as int),
            WgSymU32::WgId => Some(env.wg()),
            WgSymU32::ConsWg => Some(env.cons_wg()),
            WgSymU32::WgTid => Some(env.wg_tid()),
            WgSymU32::WgWarp => Some(env.wg_warp()),
            WgSymU32::QuadId => Some(env.lane() / 4),
            WgSymU32::LaneMod4 => Some(env.lane() % 4),
            WgSymU32::PairCol => Some(2 * (env.lane() % 4)),
            WgSymU32::LaneMod16 => Some(env.lane() % 16),
            WgSymU32::LaneHi16 => Some(env.lane() / 16),
            WgSymU32::LaneColBytes(off) => Some((env.lane() / 16) * 16 + (off as int)),
            WgSymU32::MBase => Some(env.m_base()),
            WgSymU32::NBase => Some(env.n_base()),
            WgSymU32::WgMOff => Some(env.cons_wg() * 64),
            WgSymU32::WgMBase => Some(env.wg_m_base()),
            WgSymU32::AWgOff => Some(env.cons_wg() * (lay.wg_a_bytes() as int)),
            WgSymU32::LocalRow => Some(env.wg_warp() * 16 + (env.lane() / 4)),
            WgSymU32::GlobalRow(extra) => Some(
                env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + (extra as int),
            ),
            WgSymU32::GlobalCol(extra) => Some(
                env.n_base() + 2 * (env.lane() % 4) + (extra as int),
            ),
            WgSymU32::FlatOut { row_off, col_off } => Some(
                (env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + (row_off as int)) * (
                lay.n_val as int) + env.n_base() + 2 * (env.lane() % 4) + (col_off as int),
            ),
            WgSymU32::WarpStRow => Some(env.wg_warp() * 16 + (env.lane() % 16)),
            WgSymU32::StRow => Some(env.st_row()),
            WgSymU32::EpiLinOff(c) => Some(env.epi_lin(c)),
            WgSymU32::EpiSwzShr7(c) => Some(env.epi_lin(c) / 128),
            WgSymU32::EpiSwzMask { col_off, mask } => {
                Some(((env.epi_lin(col_off) / 128) as u32 & mask) as int)
            },
            WgSymU32::EpiSwzShift { col_off, swizzle } => Some(
                (((env.epi_lin(col_off) / 128) as u32 & swizzle_mask_u32(swizzle)) as int) * 16,
            ),
            WgSymU32::EpiSwzOff { col_off, swizzle } => {
                Some(tma_swizzle_addr(env.epi_lin(col_off), swizzle))
            },
            WgSymU32::EpiSwzAddr { col_off, swizzle } => Some(
                region_base_addr(&env.l, env.place, lay.arena_region)->Some_0 + (env.epi_off as int)
                    + tma_swizzle_addr(env.epi_lin(col_off), swizzle),
            ),
            WgSymU32::GmmaAddrShr4 { is_b } => Some(env.slot_gmma_addr(is_b) / 16),
            WgSymU32::GmmaAddrLo14 { is_b } => Some((env.slot_gmma_addr(is_b) % 262144) / 16),
            WgSymU32::LoopK => Some((env.iter as int) * (lay.tile_k as int)),
            WgSymU32::LoopKNext => Some(((env.iter + 1) as int) * (lay.tile_k as int)),
            WgSymU32::RingSlot => Some(env.cur_slot() as int),
            WgSymU32::RingSlotOff8 => Some((env.cur_slot() as int) * 8),
            WgSymU32::RingSlotPlus1 => Some((env.cur_slot() as int) + 1),
            WgSymU32::RingSlotAdv => Some(((env.iter + 1) % (lay.stages as nat)) as int),
            WgSymU32::RingParity => Some(env.cur_parity() as int),
            WgSymU32::RingParityFlip => Some(1 - (env.cur_parity() as int)),
            WgSymU32::RingParityAdv => Some(
                (((if env.is_producer {
                    1nat
                } else {
                    0nat
                }) + (env.iter + 1) / (lay.stages as nat)) % 2) as int,
            ),
            WgSymU32::SmemAddr { region, slot_stride, wg_a_off, const_off } => Some(
                region_base_addr(&env.l, env.place, region)->Some_0 + (env.cur_slot() as int) * (
                slot_stride as int) + (if wg_a_off {
                    env.cons_wg() * (lay.wg_a_bytes() as int)
                } else {
                    0int
                }) + (const_off as int),
            ),
        }
    }
}

impl WgSymU64 {
    pub open spec fn eval(self, env: WgEvalEnv) -> Option<int> {
        let lay = env.layout;
        match self {
            WgSymU64::Unknown => None,
            WgSymU64::OutPtr => Some(env.ctx.params_u64[lay.out_param_id] as int),
            WgSymU64::TensorMap(pid) => Some(env.ctx.params_u64[pid] as int),
            WgSymU64::ByteOff { row_off, col_off, elem_bytes } => Some(
                ((env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + (row_off as int)) * (
                lay.n_val as int) + env.n_base() + 2 * (env.lane() % 4) + (col_off as int)) * (
                elem_bytes as int),
            ),
            WgSymU64::OutAddr { row_off, col_off, elem_bytes } => Some(
                (env.ctx.params_u64[lay.out_param_id] as int) + ((env.wg_m_base() + env.wg_warp()
                    * 16 + (env.lane() / 4) + (row_off as int)) * (lay.n_val as int) + env.n_base()
                    + 2 * (env.lane() % 4) + (col_off as int)) * (elem_bytes as int),
            ),
            WgSymU64::GmmaDescLo { is_b } => Some((env.slot_gmma_addr(is_b) % 262144) / 16),
            WgSymU64::GmmaDesc { is_b, byte_delta } => {
                let sw = if is_b {
                    lay.swizzle_b
                } else {
                    lay.swizzle_a
                };
                let sw_p = swizzle_period_bytes(sw);
                Some(
                    encode_general_wgmma_desc(
                        env.slot_gmma_addr(is_b) + (byte_delta as int),
                        16,
                        8 * sw_p,
                        sw,
                    ),
                )
            },
        }
    }
}

impl WgSymPred {
    pub open spec fn eval(self, env: WgEvalEnv) -> Option<bool> {
        let lay = env.layout;
        match self {
            WgSymPred::Unknown | WgSymPred::WaitReady => None,
            WgSymPred::IsLeader => Some(env.tid() == 0),
            WgSymPred::IsProd => Some(env.wg() == 0),
            WgSymPred::IsConsLeader => Some(env.tid() == 128),
            WgSymPred::KCond => Some(env.iter < lay.trips()),
            WgSymPred::WrapCond => Some((env.cur_slot() + 1) == (lay.stages as nat)),
        }
    }
}

impl WgSymFile {
    /// Whether physical register file `th` refines symbolic snapshot `self` under `env`.
    #[verifier::opaque]
    pub open spec fn matches_thread(self, env: WgEvalEnv, th: ThreadState) -> bool {
        &&& self.r.len() == th.r.len()
        &&& self.rd.len() == th.rd.len()
        &&& self.p.len() == th.p.len()
        &&& (forall|i: int|
            0 <= i < self.r.len() ==> match #[trigger] self.r[i].eval(env) {
                Some(v) => th.r[i] == Some(v),
                None => true,
            })
        &&& (forall|i: int|
            0 <= i < self.rd.len() ==> match #[trigger] self.rd[i].eval(env) {
                Some(v) => th.rd[i] == Some(v),
                None => true,
            })
        &&& (forall|i: int|
            0 <= i < self.p.len() ==> match #[trigger] self.p[i].eval(env) {
                Some(v) => th.p[i] == Some(v),
                None => true,
            })
    }
}

/// Whether `strong` is at least as informative as `weak` on every register slot.
pub open spec fn wg_sym_subsumes(strong: WgSymFile, weak: WgSymFile) -> bool {
    &&& strong.r.len() == weak.r.len()
    &&& strong.rd.len() == weak.rd.len()
    &&& strong.p.len() == weak.p.len()
    &&& (forall|i: int| 0 <= i < weak.r.len() ==> weak.r[i] is Unknown || strong.r[i] == weak.r[i])
    &&& (forall|i: int|
        0 <= i < weak.rd.len() ==> weak.rd[i] is Unknown || strong.rd[i] == weak.rd[i])
    &&& (forall|i: int| 0 <= i < weak.p.len() ==> weak.p[i] is Unknown || strong.p[i] == weak.p[i])
}

/// Helper: mask -> XOR swizzle kind for `swizzled_smem_addr`.
pub open spec fn mask_to_swizzle(mask: u32) -> Option<SwizzleKind> {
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

} // verus!
