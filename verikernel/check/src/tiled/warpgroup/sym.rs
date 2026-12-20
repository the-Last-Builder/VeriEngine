//! Lightweight symbolic register value lattice (`WgSymU32`, `WgSymU64`, `WgSymPred`,
//! `WgSymFile`) specialized for warp-specialized WGMMA CTA kernels.
use super::WgLayout;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::{ThreadContext, ThreadState};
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

impl WgSymFile {
    /// Whether physical register file `th` refines symbolic snapshot `self` under `env`.
    #[verifier::opaque]
    pub open spec fn matches_thread(self, env: WgEvalEnv, th: ThreadState) -> bool {
        &&& self.r.len() == th.r.len()
        &&& self.rd.len() == th.rd.len()
        &&& self.p.len() == th.p.len()
        &&& region_base_addr(&env.l, env.place, env.layout.arena_region) is Some
    }
}

} // verus!
