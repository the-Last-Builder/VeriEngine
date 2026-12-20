//! Static plan types, geometry invariants, and disjoint register-bank
//! specifications for two-stage tensor-core online rowwise rescaling kernels
//! across Hopper (`sm_90a`) and Blackwell (`sm_120a`).
use super::spec_nd_types::*;
use super::types::*;
use crate::swizzle::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Execution backend for the two-stage tensor-core loop.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TcBackend {
    /// Warpgroup-asynchronous `WgmmaMmaAsyncSsBf16` + in-SMEM transpose + `WgmmaMmaAsyncRsBf16`.
    Wgmma,
    /// Warp-synchronous `LdMatrixX4B16` + `MmaSyncBf16M16N8K16` with on-the-fly `.trans`.
    MmaSync,
}

/// Static launch, 4D TensorMap, and shared-memory arena geometry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TcGeo {
    pub backend: TcBackend,
    pub batch: u64,
    pub heads: u32,
    pub kv_heads: u32,
    pub per_group: u32,
    pub g_shift: u32,
    pub seq_len: u64,
    pub feat_dim: u32,
    pub d_halves: u32,
    pub n_wgs: u32,
    pub br: u32,
    pub bc: u32,
    pub stages: u32,
    pub num_threads: u32,
    pub swap_grid_xy: bool,
    pub reversed_q: bool,
    pub q_map_id: u32,
    pub k_map_id: u32,
    pub v_map_id: u32,
    pub o_map_id: u32,
    pub q_param_id: u32,
    pub k_param_id: u32,
    pub v_param_id: u32,
    pub o_param_id: u32,
    pub q_bar_region: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub arena_region: u32,
    pub q_wg_bytes: u32,
    pub q_bytes: u32,
    pub kv_tile_bytes: u32,
    pub kv_half_bytes: u32,
    pub slot_stride: u32,
    pub kv_ring_off: u32,
    pub vt_off: u32,
    pub arena_bytes: u32,
}

/// Persistent + loop-carried register allocation shared across prologue, loop, and epilogue.
#[derive(Debug, PartialEq, Eq)]
pub struct TcRegs {
    pub desc_k: Reg64,
    pub desc_v: Reg64,
    pub dq0: Option<Reg64>,
    pub dq1: Option<Reg64>,
    pub dvt0: Option<Reg64>,
    pub head: Reg32,
    pub batch: Reg32,
    pub kv_head: Reg32,
    pub q_cta_row0: Reg32,
    pub kv_limit: Reg32,
    pub q_wg_row0: Reg32,
    pub warp: Option<Reg32>,
    pub gwarp: Option<Reg32>,
    pub arena_base: Reg32,
    pub full_base: Reg32,
    pub empty_base: Reg32,
    pub q_wg_smem: Reg32,
    pub d0: Reg32,
    pub d64: Option<Reg32>,
    pub row0_glob: Reg32,
    pub row1_glob: Option<Reg32>,
    pub pair: Reg32,
    pub lane_lo16: Reg32,
    pub col_lane: Reg32,
    pub dst_row_lane: Option<Reg32>,
    pub dst_col_lane: Option<Reg32>,
    pub warp_row: Option<Reg32>,
    pub is_leader: Pred,
    pub kv_j: Reg32,
    pub c_slot: Reg32,
    pub c_par: Reg32,
    pub p_slot: Reg32,
    pub p_par: Reg32,
    pub k_prod: Reg32,
    pub m0: RegF32,
    pub m1: RegF32,
    pub l0: RegF32,
    pub l1: RegF32,
    pub o_regs: Vec<RegF32>,
}

/// Key PC landmarks of the lowered flat PTX module.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TcPcs {
    pub init_if_pc: usize,
    pub bar0_pc: usize,
    pub load_if_pc: usize,
    pub q_wait_pc: usize,
    pub loop_hdr_pc: usize,
    pub loop_body_pc: usize,
    pub wait_full_pc: usize,
    pub stage1_pc: usize,
    pub after_s1_pc: usize,
    pub arrive_ce_pc: usize,
    pub scale_pc: usize,
    pub max_shfl0_pc: usize,
    pub max_shfl1_pc: usize,
    pub rescale_pc: usize,
    pub ex2_pc: usize,
    pub sum_shfl0_pc: usize,
    pub sum_shfl1_pc: usize,
    pub pack_pc: usize,
    pub stage2_pc: usize,
    pub advance_pc: usize,
    pub loop_latch_pc: usize,
    pub loop_exit_pc: usize,
    pub epi_rcp_pc: usize,
    pub epi_bar0_pc: usize,
    pub epi_st_pc: usize,
    pub epi_fence_pc: usize,
    pub epi_bar1_pc: usize,
    pub epi_store_if_pc: usize,
    pub ret_pc: usize,
}

/// Loop-local scratch registers and stage-specific PCs for the Hopper/Blackwell loop body.
#[derive(Debug, PartialEq, Eq)]
pub struct TcLoopPlan {
    pub cond_pred: Pred,
    pub loop_p: Pred,
    pub is_diag_p: Option<Pred>,
    pub lsc: Vec<Reg32>,
    pub dk0: Option<Reg64>,
    pub dk1: Option<Reg64>,
    pub da_s: Option<Reg64>,
    pub db_s: Option<Reg64>,
    pub s_regs: Vec<RegF32>,
    pub f_sc: [RegF32; 4],
    pub pref_if_end: usize,
    pub pref_inner_end: usize,
    pub vt_bar_pre_pc: Option<usize>,
    pub vt_start_pc: usize,
    pub vt_fence_pc: usize,
    pub vt_bar_post_pc: usize,
    pub wgmma_wait_s1_pc: usize,
    pub mask1_if_pc: Option<usize>,
    pub mask1_end_pc: Option<usize>,
    pub mask2_if_pc: Option<usize>,
    pub mask2_end_pc: Option<usize>,
    pub wgmma_wait_s2_pc: usize,
}

/// Epilogue scratch registers and store PCs (shared across Hopper & Blackwell).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TcEpiPlan {
    pub desc_o_r: Reg64,
    pub inv0_r: RegF32,
    pub inv1_r: RegF32,
    pub warp_row_r: Reg32,
    pub v_regs: [Reg32; 4],
    pub blk_r: Reg32,
    pub col_r: Reg32,
    pub st_addr_r: Reg32,
    pub lin_r: Reg32,
    pub swz_r: Reg32,
    pub row_tmp_r: Reg32,
    pub src_tmp_r: Reg32,
    pub store_end_pc: usize,
}

/// Complete extracted two-stage tensor-core online-rescaling plan.
#[derive(Debug, PartialEq, Eq)]
pub struct TcOnlinePlan {
    pub sp: TcOnlineSpec,
    pub geo: TcGeo,
    pub regs: TcRegs,
    pub pcs: TcPcs,
    pub lp: TcLoopPlan,
    pub epi: TcEpiPlan,
}

/// Check 4D TensorMap `map_id` binds `buf_id` with `Xor128B` and box `[64, box_rows, 1, 1]`.
pub open spec fn tmap_4d_ok(
    l: &CoreLaunch,
    param_id: u32,
    map_id: u32,
    buf_id: u32,
    box_rows: u32,
) -> bool {
    &&& (param_id as int) < l.params@.len()
    &&& (map_id as int) < l.tensor_maps@.len()
    &&& l.params@[param_id as int].kind == (CoreParamKind::TensorMap { map_id })
    &&& {
        let m = l.tensor_maps@[map_id as int];
        &&& m.buf_id == buf_id
        &&& m.swizzle == SwizzleKind::Xor128B
        &&& m.box_dims@ == seq![64u32, box_rows, 1u32, 1u32]
        &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
    }
}

/// Check declared shared region `rid` exists with byte size `>= min_bytes` and alignment `align`.
pub open spec fn region_ok(l: &CoreLaunch, rid: u32, min_bytes: nat, min_align: u32) -> bool {
    exists|i: int| #[trigger]
        placement::names(l.shared_regions@, rid, i) && placement::region_bytes(
            l,
            l.shared_regions@[i],
        ) >= min_bytes && placement::region_bytes(l, l.shared_regions@[i]) <= 1_048_576
            && l.shared_regions@[i].align_bytes >= min_align && l.shared_regions@[i].align_bytes
            % min_align == 0
}

impl TcGeo {
    pub open spec fn o_reg_count(&self) -> nat {
        if self.feat_dim == 64 {
            32nat
        } else {
            64nat
        }
    }

    pub open spec fn s_reg_count(&self) -> nat {
        match self.backend {
            TcBackend::Wgmma => 32nat,
            TcBackend::MmaSync => 16nat,
        }
    }

    pub open spec fn n_q_tiles(&self) -> nat {
        (self.seq_len as nat) / (self.br as nat)
    }

    pub open spec fn max_kv_iters(&self) -> nat {
        (self.seq_len as nat) / (self.bc as nat)
    }

    #[verifier::opaque]
    pub open spec fn valid(&self, s: &OpSpec, l: &CoreLaunch, sp: &TcOnlineSpec) -> bool {
        let g = *self;
        let q_blocks = g.seq_len / (g.br as u64);
        let grid_x: u64 = if g.swap_grid_xy {
            g.heads as u64
        } else {
            q_blocks
        };
        let grid_y: u64 = if g.swap_grid_xy {
            q_blocks
        } else {
            g.heads as u64
        };
        &&& sp.valid(s)
        &&& g.batch == sp.batch && g.heads == sp.heads && g.kv_heads == sp.kv_heads
        &&& g.per_group == sp.per_group && g.seq_len == sp.seq_len && g.feat_dim == sp.feat_dim
        &&& (g.feat_dim == 64 || g.feat_dim == 128) && g.d_halves == g.feat_dim / 64
        &&& g.g_shift < 31 && (1u32 << g.g_shift) == g.per_group
        &&& 2 <= g.stages <= 8
        &&& (match g.backend {
            TcBackend::Wgmma => {
                &&& l.target_arch.spec_supports_wgmma()
                &&& (g.n_wgs == 1 || g.n_wgs == 2)
                &&& g.br == 64 * g.n_wgs && g.bc == 64 && g.num_threads == 128 * g.n_wgs
                &&& g.kv_half_bytes == 8192
                &&& g.vt_off % 1024 == 0
                &&& g.kv_ring_off + g.stages * g.slot_stride <= g.vt_off
                &&& g.vt_off + g.feat_dim * 64 * 2 <= g.arena_bytes
            },
            TcBackend::MmaSync => {
                &&& !g.reversed_q
                &&& g.n_wgs == 1 && g.br == 64 && g.bc == 32 && g.num_threads == 128
                &&& g.kv_half_bytes == 4096
                &&& g.kv_ring_off + g.stages * g.slot_stride <= g.arena_bytes
            },
        })
        &&& g.seq_len % (g.br as u64) == 0 && q_blocks > 0
        &&& g.max_kv_iters() <= 128
        &&& real_dy(
            tc_online_budget_dy(
                g.seq_len as u32,
                g.max_kv_iters() as u32,
                g.feat_dim,
                sp.out_dtype,
            ),
        ) <= real_dy(sp.abs_tol)
        &&& l.grid@ == seq![
            DimExpr::Const { val: grid_x },
            DimExpr::Const { val: grid_y },
            DimExpr::Const { val: g.batch },
        ]
        &&& l.block@ == seq![g.num_threads, 1u32, 1u32]
        &&& tmap_4d_ok(l, g.q_param_id, g.q_map_id, sp.q_buf, 64)
        &&& tmap_4d_ok(l, g.k_param_id, g.k_map_id, sp.k_buf, g.bc)
        &&& tmap_4d_ok(l, g.v_param_id, g.v_map_id, sp.v_buf, g.bc)
        &&& tmap_4d_ok(l, g.o_param_id, g.o_map_id, sp.out_buf, 64)
        &&& g.q_bar_region != g.full_region && g.q_bar_region != g.empty_region
        &&& g.q_bar_region != g.arena_region && g.full_region != g.empty_region
        &&& g.full_region != g.arena_region && g.empty_region != g.arena_region
        &&& region_ok(l, g.q_bar_region, 8, 8)
        &&& region_ok(l, g.full_region, (g.stages as nat) * 8, 8)
        &&& region_ok(l, g.empty_region, (g.stages as nat) * 8, 8)
        &&& region_ok(l, g.arena_region, g.arena_bytes as nat, 1024)
        &&& g.q_wg_bytes == 64 * g.feat_dim * 2
        &&& g.q_bytes == g.n_wgs * g.q_wg_bytes && g.q_bytes <= 1_048_575
        &&& g.kv_tile_bytes == g.bc * g.feat_dim * 2
        &&& 2 * g.kv_tile_bytes <= g.slot_stride && g.slot_stride % 1024 == 0
        &&& 2 * g.kv_tile_bytes <= 1_048_575
        &&& g.q_bytes <= g.kv_ring_off && g.kv_ring_off % 1024 == 0
        &&& g.arena_bytes <= 1_048_576
    }
}

/// Set of persistent `Reg32` IDs live across the entire KV loop.
pub open spec fn persist_r_ids(regs: &TcRegs) -> Set<u32> {
    let base = Set::<u32>::empty().insert(regs.head.id).insert(regs.batch.id).insert(
        regs.kv_head.id,
    ).insert(regs.q_cta_row0.id).insert(regs.kv_limit.id).insert(regs.q_wg_row0.id).insert(
        regs.arena_base.id,
    ).insert(regs.full_base.id).insert(regs.empty_base.id).insert(regs.q_wg_smem.id).insert(
        regs.d0.id,
    ).insert(regs.row0_glob.id).insert(regs.pair.id).insert(regs.lane_lo16.id).insert(
        regs.col_lane.id,
    );
    let b1 = match regs.warp {
        Some(r) => base.insert(r.id),
        None => base,
    };
    let b2 = match regs.gwarp {
        Some(r) => b1.insert(r.id),
        None => b1,
    };
    let b3 = match regs.d64 {
        Some(r) => b2.insert(r.id),
        None => b2,
    };
    let b4 = match regs.row1_glob {
        Some(r) => b3.insert(r.id),
        None => b3,
    };
    let b5 = match regs.dst_row_lane {
        Some(r) => b4.insert(r.id),
        None => b4,
    };
    let b6 = match regs.dst_col_lane {
        Some(r) => b5.insert(r.id),
        None => b5,
    };
    match regs.warp_row {
        Some(r) => b6.insert(r.id),
        None => b6,
    }
}

/// Set of loop-carried `Reg32` state IDs (`kv_j, c_slot, c_par, p_slot, p_par, k_prod`).
pub open spec fn loop_state_r_ids(regs: &TcRegs) -> Set<u32> {
    Set::<u32>::empty().insert(regs.kv_j.id).insert(regs.c_slot.id).insert(regs.c_par.id).insert(
        regs.p_slot.id,
    ).insert(regs.p_par.id).insert(regs.k_prod.id)
}

/// Set of persistent `Reg64` IDs live across the entire KV loop.
pub open spec fn persist_rd_ids(regs: &TcRegs) -> Set<u32> {
    let base = Set::<u32>::empty().insert(regs.desc_k.id).insert(regs.desc_v.id);
    let b1 = match regs.dq0 {
        Some(r) => base.insert(r.id),
        None => base,
    };
    let b2 = match regs.dq1 {
        Some(r) => b1.insert(r.id),
        None => b1,
    };
    match regs.dvt0 {
        Some(r) => b2.insert(r.id),
        None => b2,
    }
}

/// Pairwise distinctness of all register banks so loop scratch never aliases live state.
#[verifier::opaque]
pub open spec fn tc_regs_disjoint(
    p: &KernelProgram,
    geo: &TcGeo,
    regs: &TcRegs,
    lp: &TcLoopPlan,
    epi: &TcEpiPlan,
) -> bool {
    let pr = persist_r_ids(regs);
    let ls = loop_state_r_ids(regs);
    let prd = persist_rd_ids(regs);
    &&& pr.disjoint(ls)
    &&& regs.kv_j.id != regs.c_slot.id && regs.kv_j.id != regs.c_par.id
    &&& regs.kv_j.id != regs.p_slot.id && regs.kv_j.id != regs.p_par.id
    &&& regs.kv_j.id != regs.k_prod.id && regs.c_slot.id != regs.c_par.id
    &&& regs.c_slot.id != regs.p_slot.id && regs.c_slot.id != regs.p_par.id
    &&& regs.c_slot.id != regs.k_prod.id && regs.c_par.id != regs.p_slot.id
    &&& regs.c_par.id != regs.p_par.id && regs.c_par.id != regs.k_prod.id
    &&& regs.p_slot.id != regs.p_par.id && regs.p_slot.id != regs.k_prod.id
    &&& regs.p_par.id != regs.k_prod.id
    &&& lp.lsc@.len() == 16
    &&& (forall|i: int|
        0 <= i < 16 ==> {
            let id = (#[trigger] lp.lsc@[i]).id;
            id < p.reg_r_count && !pr.contains(id) && !ls.contains(id)
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < 16 ==> (#[trigger] lp.lsc@[i]).id != (#[trigger] lp.lsc@[j]).id)
    &&& regs.o_regs@.len() == geo.o_reg_count()
    &&& lp.s_regs@.len() == geo.s_reg_count()
    &&& regs.m0.id != regs.m1.id && regs.m0.id != regs.l0.id && regs.m0.id != regs.l1.id
    &&& regs.m1.id != regs.l0.id && regs.m1.id != regs.l1.id && regs.l0.id != regs.l1.id
    &&& lp.f_sc[0].id < p.reg_f_count && lp.f_sc[1].id < p.reg_f_count
    &&& lp.f_sc[2].id < p.reg_f_count && lp.f_sc[3].id < p.reg_f_count
    &&& lp.f_sc[0].id != lp.f_sc[1].id && lp.f_sc[0].id != lp.f_sc[2].id && lp.f_sc[0].id
        != lp.f_sc[3].id
    &&& lp.f_sc[1].id != lp.f_sc[2].id && lp.f_sc[1].id != lp.f_sc[3].id && lp.f_sc[2].id
        != lp.f_sc[3].id
    &&& lp.f_sc[0].id != regs.m0.id && lp.f_sc[0].id != regs.m1.id && lp.f_sc[0].id != regs.l0.id
        && lp.f_sc[0].id != regs.l1.id
    &&& lp.f_sc[1].id != regs.m0.id && lp.f_sc[1].id != regs.m1.id && lp.f_sc[1].id != regs.l0.id
        && lp.f_sc[1].id != regs.l1.id
    &&& lp.f_sc[2].id != regs.m0.id && lp.f_sc[2].id != regs.m1.id && lp.f_sc[2].id != regs.l0.id
        && lp.f_sc[2].id != regs.l1.id
    &&& lp.f_sc[3].id != regs.m0.id && lp.f_sc[3].id != regs.m1.id && lp.f_sc[3].id != regs.l0.id
        && lp.f_sc[3].id != regs.l1.id
    &&& (forall|i: int|
        0 <= i < regs.o_regs@.len() ==> {
            let id = (#[trigger] regs.o_regs@[i]).id;
            &&& id < p.reg_f_count
            &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
            &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                != lp.f_sc[3].id
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < regs.o_regs@.len() ==> (#[trigger] regs.o_regs@[i]).id != (
        #[trigger] regs.o_regs@[j]).id)
    &&& (forall|i: int|
        0 <= i < lp.s_regs@.len() ==> {
            let id = (#[trigger] lp.s_regs@[i]).id;
            &&& id < p.reg_f_count
            &&& id != regs.m0.id && id != regs.m1.id && id != regs.l0.id && id != regs.l1.id
            &&& id != lp.f_sc[0].id && id != lp.f_sc[1].id && id != lp.f_sc[2].id && id
                != lp.f_sc[3].id
            &&& (forall|oi: int|
                0 <= oi < regs.o_regs@.len() ==> id != (#[trigger] regs.o_regs@[oi]).id)
        })
    &&& (forall|i: int, j: int|
        0 <= i < j < lp.s_regs@.len() ==> (#[trigger] lp.s_regs@[i]).id != (
        #[trigger] lp.s_regs@[j]).id)
    &&& regs.is_leader.id != lp.cond_pred.id && regs.is_leader.id != lp.loop_p.id
    &&& lp.cond_pred.id != lp.loop_p.id
    &&& match lp.is_diag_p {
        Some(dp) => dp.id != regs.is_leader.id && dp.id != lp.cond_pred.id && dp.id != lp.loop_p.id,
        None => true,
    }
    &&& match lp.dk0 {
        Some(r) => !prd.contains(r.id),
        None => true,
    }
    &&& match lp.dk1 {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r),
        None => true,
    }
    &&& match lp.da_s {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r) && lp.dk1 != Some(r),
        None => true,
    }
    &&& match lp.db_s {
        Some(r) => !prd.contains(r.id) && lp.dk0 != Some(r) && lp.dk1 != Some(r) && lp.da_s != Some(
            r,
        ),
        None => true,
    }
    &&& epi.inv0_r.id != epi.inv1_r.id
    &&& epi.inv0_r.id != regs.l0.id && epi.inv0_r.id != regs.l1.id
    &&& epi.inv1_r.id != regs.l0.id && epi.inv1_r.id != regs.l1.id
    &&& (forall|oi: int|
        0 <= oi < regs.o_regs@.len() ==> {
            let id = (#[trigger] regs.o_regs@[oi]).id;
            id != epi.inv0_r.id && id != epi.inv1_r.id && id != regs.l0.id && id != regs.l1.id
        })
    &&& epi.desc_o_r.id < p.reg_rd_count && !prd.contains(epi.desc_o_r.id)
    &&& !pr.contains(epi.v_regs[0].id) && !pr.contains(epi.v_regs[1].id)
    &&& !pr.contains(epi.v_regs[2].id) && !pr.contains(epi.v_regs[3].id)
    &&& !pr.contains(epi.col_r.id)
    &&& !pr.contains(epi.st_addr_r.id) && !pr.contains(epi.lin_r.id) && !pr.contains(epi.swz_r.id)
    &&& (geo.d_halves == 2 ==> !pr.contains(epi.blk_r.id) && epi.blk_r.id != epi.lin_r.id
        && epi.blk_r.id != epi.swz_r.id && epi.blk_r.id != epi.col_r.id && epi.blk_r.id
        != epi.warp_row_r.id && epi.blk_r.id != epi.st_addr_r.id && epi.blk_r.id != epi.v_regs[0].id
        && epi.blk_r.id != epi.v_regs[1].id && epi.blk_r.id != epi.v_regs[2].id && epi.blk_r.id
        != epi.v_regs[3].id)
    &&& (geo.n_wgs == 2 ==> !pr.contains(epi.row_tmp_r.id) && epi.row_tmp_r.id != epi.src_tmp_r.id
        && epi.row_tmp_r.id != epi.warp_row_r.id)
    &&& ((geo.n_wgs == 2 || geo.d_halves == 2) ==> !pr.contains(epi.src_tmp_r.id)
        && epi.src_tmp_r.id != epi.warp_row_r.id)
    &&& (match geo.backend {
        TcBackend::Wgmma => !pr.contains(epi.warp_row_r.id),
        TcBackend::MmaSync => regs.warp_row == Some(epi.warp_row_r),
    })
    &&& epi.v_regs[0].id != epi.v_regs[1].id && epi.v_regs[0].id != epi.v_regs[2].id
    &&& epi.v_regs[0].id != epi.v_regs[3].id && epi.v_regs[1].id != epi.v_regs[2].id
    &&& epi.v_regs[1].id != epi.v_regs[3].id && epi.v_regs[2].id != epi.v_regs[3].id
    &&& epi.st_addr_r.id != epi.v_regs[0].id && epi.st_addr_r.id != epi.v_regs[1].id
    &&& epi.st_addr_r.id != epi.v_regs[2].id && epi.st_addr_r.id != epi.v_regs[3].id
    &&& epi.warp_row_r.id != epi.v_regs[0].id && epi.warp_row_r.id != epi.v_regs[1].id
    &&& epi.warp_row_r.id != epi.v_regs[2].id && epi.warp_row_r.id != epi.v_regs[3].id
    &&& epi.warp_row_r.id != epi.st_addr_r.id
    &&& epi.lin_r.id != epi.swz_r.id && epi.lin_r.id != epi.col_r.id && epi.swz_r.id != epi.col_r.id
    &&& epi.lin_r.id != epi.warp_row_r.id && epi.swz_r.id != epi.warp_row_r.id
    &&& epi.col_r.id != epi.warp_row_r.id
    &&& epi.lin_r.id != epi.v_regs[0].id && epi.lin_r.id != epi.v_regs[1].id
    &&& epi.lin_r.id != epi.v_regs[2].id && epi.lin_r.id != epi.v_regs[3].id
    &&& epi.swz_r.id != epi.v_regs[0].id && epi.swz_r.id != epi.v_regs[1].id
    &&& epi.swz_r.id != epi.v_regs[2].id && epi.swz_r.id != epi.v_regs[3].id
    &&& epi.col_r.id != epi.v_regs[0].id && epi.col_r.id != epi.v_regs[1].id
    &&& epi.col_r.id != epi.v_regs[2].id && epi.col_r.id != epi.v_regs[3].id
}

} // verus!
