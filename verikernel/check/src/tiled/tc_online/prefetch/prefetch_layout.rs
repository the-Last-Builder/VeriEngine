//! Static layout, slot/epilogue address geometry, disjointness, and swizzled
//! tile-loaded predicates for single-warpgroup/single-warp `stages - 1`
//! prologue-prefetched 2D BF16 contractions (`Xor128B`).
pub use super::prefetch_layout_bounds::*;
use super::tma_epi_types::*;
use super::v_transpose_addr::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Static ring and staging layout for a single-WG/single-warp prefetched 2D contraction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrefetchLayout {
    pub num_threads: u32,
    pub stages: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub k_steps: u32,
    pub m_val: u32,
    pub n_val: u32,
    pub k_val: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub arena_region: u32,
    pub epi_bar_region: Option<u32>,
    pub a_bytes: u32,
    pub b_bytes: u32,
    pub b_off: u32,
    pub slot_stride: u32,
    pub tx_bytes: u32,
    pub epi_off: u32,
    pub epi_blk_bytes: u32,
    pub n_blks: u32,
    pub a_map_id: u32,
    pub b_map_id: u32,
    pub c_map_id: u32,
    pub a_param_id: u32,
    pub b_param_id: u32,
    pub c_param_id: u32,
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
}

pub open spec fn pf_reg_base(l: &CoreLaunch, place: Placement, region: u32) -> int {
    placement::general_binding(l, place, region)->Some_0.base as int
}

pub open spec fn pf_full_bar(
    l: &CoreLaunch,
    place: Placement,
    lay: PrefetchLayout,
    si: nat,
) -> int {
    pf_reg_base(l, place, lay.full_region) + (si as int) * 8
}

pub open spec fn pf_empty_bar(
    l: &CoreLaunch,
    place: Placement,
    lay: PrefetchLayout,
    si: nat,
) -> int {
    pf_reg_base(l, place, lay.empty_region) + (si as int) * 8
}

pub open spec fn pf_epi_bar(l: &CoreLaunch, place: Placement, lay: PrefetchLayout) -> int {
    pf_reg_base(l, place, lay.epi_bar_region->Some_0)
}

pub open spec fn pf_slot_a(l: &CoreLaunch, place: Placement, lay: PrefetchLayout, si: nat) -> int {
    pf_reg_base(l, place, lay.arena_region) + (si as int) * (lay.slot_stride as int)
}

pub open spec fn pf_slot_b(l: &CoreLaunch, place: Placement, lay: PrefetchLayout, si: nat) -> int {
    pf_slot_a(l, place, lay, si) + (lay.b_off as int)
}

pub open spec fn pf_epi_blk(
    l: &CoreLaunch,
    place: Placement,
    lay: PrefetchLayout,
    blk: nat,
) -> int {
    pf_reg_base(l, place, lay.arena_region) + (lay.epi_off as int) + (blk as int) * (
    lay.epi_blk_bytes as int)
}

/// 2D `TmaEpiBox` for epilogue block `blk in 0..lay.n_blks`.
pub open spec fn pf_epi_box(
    l: &CoreLaunch,
    place: Placement,
    lay: PrefetchLayout,
    ctx0: ThreadContext,
    blk: nat,
) -> TmaEpiBox {
    TmaEpiBox {
        smem_base: pf_epi_blk(l, place, lay, blk),
        box_rows: lay.tile_m as int,
        rank: TmaEpiRank::Rank2 {
            m_base: (ctx0.coords.cta_y as int) * (lay.tile_m as int),
            n_base: (ctx0.coords.cta_x as int) * (lay.tile_n as int) + 64 * (blk as int),
        },
    }
}

/// Number of K-loop iterations `k_val / tile_k`.
pub open spec fn pf_num_iters(lay: PrefetchLayout) -> nat {
    ((lay.k_val as int) / (lay.tile_k as int)) as nat
}

impl PrefetchLayout {
    pub open spec fn is_tma_epi(self) -> bool {
        self.epi_bar_region is Some
    }

    pub open spec fn num_acc(self) -> nat {
        if self.is_tma_epi() {
            (self.tile_n / 2) as nat
        } else {
            32nat
        }
    }

    #[verifier::opaque]
    pub open spec fn valid(&self, s: &OpSpec, l: &CoreLaunch, cs: &ContractionSpec) -> bool {
        let is_tma = self.epi_bar_region is Some;
        &&& cs.valid(s)
        &&& cs.batch_dims@.len() == 0
        &&& cs.out_dtype is Bf16
        &&& cs.epilogue is Identity
        &&& self.lhs_buf == cs.lhs_buf && self.rhs_buf == cs.rhs_buf && self.out_buf == cs.out_buf
        &&& cs.m_dim == DimSource::Const(self.m_val as u64)
        &&& cs.n_dim == DimSource::Const(self.n_val as u64)
        &&& cs.k_dim == DimSource::Const(self.k_val as u64)
        &&& self.tile_k == 64 && self.k_steps == 4
        &&& 2 <= self.stages <= 16
        &&& self.m_val > 0 && self.n_val > 0 && self.k_val > 0
        &&& self.m_val <= 1073741824 && self.n_val <= 1073741824 && self.k_val <= 1073741824
        &&& self.m_val % self.tile_m == 0 && self.n_val % self.tile_n == 0
        &&& self.k_val % self.tile_k == 0
        &&& (self.k_val as int) >= ((self.stages - 1) as int) * (self.tile_k as int)
        &&& if is_tma {
            &&& self.num_threads == 128 && self.tile_m == 64
            &&& (self.tile_n == 64 || self.tile_n == 128 || self.tile_n == 256)
            &&& self.n_blks == self.tile_n / 64
            &&& self.epi_blk_bytes == 8192
            &&& (self.epi_off as int) >= (self.stages as int) * (self.slot_stride as int)
            &&& self.epi_off % 1024 == 0
            &&& (self.epi_off as int) + (self.n_blks as int) * 8192 <= 1048576
        } else {
            &&& self.num_threads == 32 && self.tile_m == 32 && self.tile_n == 32
            &&& self.n_blks == 0 && self.epi_off == 0 && self.epi_blk_bytes == 0
            &&& (self.m_val as int) * (self.n_val as int) <= u32::MAX as int
        }
        &&& block_threads(l) == self.num_threads as nat
        &&& l.block == [self.num_threads, 1u32, 1u32]
        &&& l.grid[0] == (DimExpr::Const { val: (self.n_val / self.tile_n) as u64 })
        &&& l.grid[1] == (DimExpr::Const { val: (self.m_val / self.tile_m) as u64 })
        &&& l.grid[2] == (DimExpr::Const { val: 1u64 })
        &&& self.a_bytes == 2 * self.tile_m * self.tile_k
        &&& self.b_bytes == 2 * self.tile_n * self.tile_k
        &&& self.tx_bytes == self.a_bytes + self.b_bytes
        &&& (self.tx_bytes as int) <= 1048575
        &&& self.a_bytes <= self.b_off && self.b_off % 1024 == 0
        &&& self.b_off + self.b_bytes <= self.slot_stride && self.slot_stride % 1024 == 0
        &&& (self.stages as int) * (self.slot_stride as int) <= 1048576
        &&& self.full_region != self.empty_region
        &&& self.full_region != self.arena_region
        &&& self.empty_region != self.arena_region
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.full_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (self.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0)
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.empty_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (self.stages as nat) * 8 && l.shared_regions@[i].align_bytes >= 8
                && l.shared_regions@[i].align_bytes % 8 == 0)
        &&& (exists|i: int|
            placement::names(l.shared_regions@, self.arena_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (if is_tma {
                (self.epi_off as nat) + (self.n_blks as nat) * 8192
            } else {
                (self.stages as nat) * (self.slot_stride as nat)
            }) && placement::region_bytes(l, l.shared_regions@[i]) <= 1048576 && (
            l.shared_regions@[i].align_bytes as int) % 1024 == 0)
        &&& match self.epi_bar_region {
            None => true,
            Some(eb) => {
                &&& eb != self.full_region && eb != self.empty_region && eb != self.arena_region
                &&& exists|i: int|
                    placement::names(l.shared_regions@, eb, i) && placement::region_bytes(
                        l,
                        l.shared_regions@[i],
                    ) >= 8 && l.shared_regions@[i].align_bytes >= 8
                        && l.shared_regions@[i].align_bytes % 8 == 0
            },
        }
        &&& (self.a_map_id as int) < l.tensor_maps@.len()
        &&& (self.b_map_id as int) < l.tensor_maps@.len()
        &&& (self.a_param_id as int) < l.params@.len()
        &&& (self.b_param_id as int) < l.params@.len()
        &&& l.params@[self.a_param_id as int].kind == (CoreParamKind::TensorMap {
            map_id: self.a_map_id,
        })
        &&& l.params@[self.b_param_id as int].kind == (CoreParamKind::TensorMap {
            map_id: self.b_map_id,
        })
        &&& l.tensor_maps@[self.a_map_id as int].buf_id == self.lhs_buf
        &&& l.tensor_maps@[self.a_map_id as int].swizzle == SwizzleKind::Xor128B
        &&& l.tensor_maps@[self.a_map_id as int].box_dims@ == seq![self.tile_k, self.tile_m]
        &&& l.tensor_maps@[self.a_map_id as int].elem_strides@ == seq![1u32, 1u32]
        &&& l.tensor_maps@[self.b_map_id as int].buf_id == self.rhs_buf
        &&& l.tensor_maps@[self.b_map_id as int].swizzle == SwizzleKind::Xor128B
        &&& l.tensor_maps@[self.b_map_id as int].box_dims@ == seq![self.tile_k, self.tile_n]
        &&& l.tensor_maps@[self.b_map_id as int].elem_strides@ == seq![1u32, 1u32]
        &&& (is_tma ==> {
            &&& (self.c_map_id as int) < l.tensor_maps@.len()
            &&& (self.c_param_id as int) < l.params@.len()
            &&& l.params@[self.c_param_id as int].kind == (CoreParamKind::TensorMap {
                map_id: self.c_map_id,
            })
            &&& l.tensor_maps@[self.c_map_id as int].buf_id == self.out_buf
            &&& l.tensor_maps@[self.c_map_id as int].swizzle == SwizzleKind::Xor128B
            &&& l.tensor_maps@[self.c_map_id as int].box_dims@ == seq![64u32, self.tile_m]
            &&& l.tensor_maps@[self.c_map_id as int].elem_strides@ == seq![1u32, 1u32]
        })
    }
}

} // verus!
