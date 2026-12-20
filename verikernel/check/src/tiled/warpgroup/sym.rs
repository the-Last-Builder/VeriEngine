//! Lightweight symbolic register value lattice (`WgSymU32`, `WgSymU64`, `WgSymPred`,
//! `WgSymFile`), evaluation semantics, and executable pure-instruction stepper for
//! warp-specialized WGMMA CTA kernels.
use super::WgLayout;
use crate::swizzle::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CmpOp, CoreLaunch, CoreParamKind, SwizzleKind};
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
    {
        let mut r = Vec::with_capacity(nr);
        let mut i = 0usize;
        while i < nr
            invariant
                0 <= i <= nr,
                r@.len() == i,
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
            decreases np - k,
        {
            p.push(WgSymPred::Unknown);
            k += 1;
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
        &&& lay.num_threads == (1 + lay.cons_wgs) * 128
        &&& lay.tile_m == 64 * lay.cons_wgs && (lay.tile_n == 32 || lay.tile_n == 64)
        &&& 0 <= self.tid() < (lay.num_threads as int)
        &&& self.lane() == self.tid() % 32
        &&& self.is_producer == (self.wg() == 0)
        &&& self.iter <= lay.trips()
        &&& (lay.k_val as int) + (lay.tile_k as int) < 4294967296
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
        &&& region_base_addr(&self.l, self.place, lay.full_region) is Some
        &&& region_base_addr(&self.l, self.place, lay.empty_region) is Some
        &&& match placement::general_binding(&self.l, self.place, lay.arena_region) {
            Some(r) => (r.base as int) % 128 == 0 && (lay.slot_stride as int) % 128 == 0 && (
            r.base as int) + (r.bytes as int) <= 4294967296 && (r.bytes as int) <= 1048576 && (
            lay.stages as int) * (lay.slot_stride as int) <= (r.bytes as int) && (
            self.epi_off as int) + 2 * (lay.tile_m as int) * (lay.tile_n as int) <= (
            r.bytes as int),
            None => false,
        }
        &&& (lay.swizzle_a is Xor32B || lay.swizzle_a is Xor64B || lay.swizzle_a is Xor128B)
        &&& (lay.swizzle_b is Xor32B || lay.swizzle_b is Xor64B || lay.swizzle_b is Xor128B)
        &&& (lay.a_off as int) % 128 == 0 && (lay.b_off as int) % 128 == 0
        &&& (lay.wg_a_bytes() as int) % 128 == 0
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
            WgSymU32::EpiSwzMask { col_off, mask } => Some(
                ((env.epi_lin(col_off) / 128) as u32 & mask) as int,
            ),
            WgSymU32::EpiSwzShift { col_off, swizzle } => Some(
                ((((env.epi_lin(col_off) / 128) as u32 & swizzle_mask_u32(swizzle)) as int) * 16),
            ),
            WgSymU32::EpiSwzOff { col_off, swizzle } => Some(
                tma_swizzle_addr(env.epi_lin(col_off), swizzle),
            ),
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

/// Pure symbolic step relation for one non-memory, non-sync instruction.
pub open spec fn wg_step_sym_inst(
    l: &CoreLaunch,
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
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            (dst_r.id as int) < pre.r.len() && post == WgSymFile {
                r: pre.r.update(dst_r.id as int, WgSymU32::Const(val)),
                ..pre
            }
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
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } } => {
            let _ = dst_f;
            post == pre
        },
        KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => {
            (dst_p.id as int) < pre.p.len() && (lhs_r.id as int) < pre.r.len() && {
                let lv = pre.r[lhs_r.id as int];
                let res: Option<WgSymPred> = match (op, lv, rhs_u32) {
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
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            (dst_rd.id as int) < pre.rd.len() && (lhs_r.id as int) < pre.r.len() && val
                == lay.elem_bytes() && match pre.r[lhs_r.id as int] {
                WgSymU32::FlatOut { row_off, col_off } => post == WgSymFile {
                    rd: pre.rd.update(
                        dst_rd.id as int,
                        WgSymU64::ByteOff { row_off, col_off, elem_bytes: val },
                    ),
                    ..pre
                },
                _ => false,
            }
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
        _ => wg_step_sym_u32_alu(lay, epi_off, pre, inst, post),
    }
}

/// Pure symbolic step relation for 32-bit ALU/bitwise/select instructions.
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
                let lv = pre.r[lhs_r.id as int];
                let res: Option<WgSymU32> = match (lv, rhs_u32) {
                    (
                        WgSymU32::SmemAddr { region, slot_stride, wg_a_off, const_off },
                        U32Operand::Imm { val },
                    ) if (const_off as int) + (val as int) < 1048576 => Some(
                        WgSymU32::SmemAddr {
                            region,
                            slot_stride,
                            wg_a_off,
                            const_off: (const_off + val) as u32,
                        },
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
                    ) if region == lay.arena_region && const_off == epi_off && (reg.id as int)
                        < pre.r.len() => match pre.r[reg.id as int] {
                        WgSymU32::EpiSwzOff { col_off, swizzle } => Some(
                            WgSymU32::EpiSwzAddr { col_off, swizzle },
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
                        < 64 => Some(WgSymU32::GlobalRow((r + val) as u32)),
                    (WgSymU32::NBase, U32Operand::Reg { reg }) if (reg.id as int) < pre.r.len()
                        && pre.r[reg.id as int] == WgSymU32::PairCol => Some(
                        WgSymU32::GlobalCol(0),
                    ),
                    (WgSymU32::GlobalCol(c), U32Operand::Imm { val }) if (c as int) + (val as int)
                        < (lay.tile_n as int) => Some(WgSymU32::GlobalCol((c + val) as u32)),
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

} // verus!
