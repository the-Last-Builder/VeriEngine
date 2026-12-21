//! Plan data structures and site records for single-warpgroup/single-warp
//! `stages - 1` prologue-prefetched 2D BF16 contractions (Hopper WGMMA + TMA
//! epilogue and Blackwell MMA + scalar epilogue).
use super::prefetch_layout::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::dot_error::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

/// One `MbarrierInit` site inside the leader-guarded init block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfInitSite {
    pub pc: usize,
    pub is_epi: bool,
    pub is_full: bool,
    pub slot: u32,
    pub target: MbarTarget,
}

/// One prologue TMA prefetch triple `(tma_load_a, tma_load_b, expect_tx)` for slot `slot`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfProSlot {
    pub slot: u32,
    pub a_pc: usize,
    pub b_pc: usize,
    pub expect_pc: usize,
    pub a_dst: Reg32,
    pub b_dst: Reg32,
    pub a_desc: Reg64,
    pub b_desc: Reg64,
    pub a_c0: Reg32,
    pub a_c1: Reg32,
    pub b_c0: Reg32,
    pub b_c1: Reg32,
    pub mbar: MbarTarget,
}

/// One `CvtRnBf16x2F32` site inside the TMA epilogue (`blk in 0..n_blks`, `chunk in 0..4`, `reg_i in 0..4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfCvtSite {
    pub pc: usize,
    pub blk: u32,
    pub chunk: u32,
    pub reg_i: u32,
    pub dst_r: Reg32,
    pub hi_f: RegF32,
    pub lo_f: RegF32,
}

/// One `StMatrixX4B16 { trans: false }` site inside the TMA epilogue (`blk in 0..n_blks`, `chunk in 0..4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfStSite {
    pub pc: usize,
    pub blk: u32,
    pub chunk: u32,
    pub addr_r: Reg32,
    pub vals_r4: [Reg32; 4],
}

/// One `TmaStoreS2G` site inside the leader-guarded TMA epilogue (`blk in 0..n_blks`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfTmaStoreSite {
    pub pc: usize,
    pub blk: u32,
    pub desc_rd: Reg64,
    pub n_coord: Reg32,
    pub m_coord: Reg32,
    pub src_smem: Reg32,
}

/// One `LdMatrixX4B16 { trans: false }` site inside the Blackwell MMA loop body.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfLdSite {
    pub pc: usize,
    pub is_b: bool,
    pub ks: u32,
    pub panel: u32,
    pub dst_r4: [Reg32; 4],
    pub addr_r: Reg32,
}

/// One `MmaSyncBf16M16N8K16` site inside the Blackwell MMA loop body.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfMmaSite {
    pub pc: usize,
    pub ks: u32,
    pub mp: u32,
    pub np: u32,
    pub d_f4: [RegF32; 4],
    pub a_r4: [Reg32; 4],
    pub b_r2: [Reg32; 2],
}

/// One scalar `StGlobalF32AsBf16` site inside the Blackwell MMA epilogue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfScalarStoreSite {
    pub pc: usize,
    pub mp: u32,
    pub np: u32,
    pub lane_i: u32,
    pub addr_rd: Reg64,
    pub tmp_h: Reg16,
    pub val_f: RegF32,
}

/// Compute + epilogue flavor of a prefetched contraction plan.
#[derive(Debug)]
pub enum PrefetchFlavor {
    /// Hopper `sm_90a` single-warpgroup (`128` threads) `WgmmaMmaAsyncSsBf16` + `Xor128B` TMA epilogue.
    WgmmaTmaEpi {
        acc_regs: Vec<RegF32>,
        wgmma_fence_pc: usize,
        issue_pcs: Vec<usize>,
        desc_a_regs: Vec<Reg64>,
        desc_b_regs: Vec<Reg64>,
        wgmma_commit_pc: usize,
        wgmma_wait_pc: usize,
        epi_cvt_sites: Vec<PfCvtSite>,
        epi_st_sites: Vec<PfStSite>,
        epi_fence_pc: usize,
        epi_arrive_pc: usize,
        epi_arrive_target: MbarTarget,
        epi_wait_lbl_pc: usize,
        epi_wait_pc: usize,
        epi_wait_target: MbarTarget,
        epi_wait_pred: Pred,
        epi_br_pc: usize,
        epi_br_pred: Pred,
        epi_store_sites: Vec<PfTmaStoreSite>,
        epi_commit_pc: usize,
        epi_bulk_wait_pc: usize,
        epi_join_pc: usize,
    },
    /// Blackwell `sm_120a` single-warp (`32` threads) `LdMatrixX4B16` + `MmaSyncBf16M16N8K16` + scalar BF16 epilogue.
    MmaScalarEpi {
        acc_regs: Vec<RegF32>,
        ld_sites: Vec<PfLdSite>,
        mma_sites: Vec<PfMmaSite>,
        store_sites: Vec<PfScalarStoreSite>,
    },
}

/// Shared loop-producer site descriptor (for both Hopper and Blackwell flavors).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PfLoopProdSites {
    pub outer_br_pc: usize,
    pub outer_pred: Pred,
    pub inner_br_pc: usize,
    pub inner_pred: Pred,
    pub wait_empty_lbl_pc: usize,
    pub wait_empty_pc: usize,
    pub wait_empty_target: MbarTarget,
    pub wait_empty_par: ParityOperand,
    pub wait_empty_pred: Pred,
    pub a_pc: usize,
    pub b_pc: usize,
    pub expect_pc: usize,
    pub a_dst: Reg32,
    pub b_dst: Reg32,
    pub a_desc: Reg64,
    pub b_desc: Reg64,
    pub a_c0: Reg32,
    pub a_c1: Reg32,
    pub b_c0: Reg32,
    pub b_c1: Reg32,
    pub full_target: MbarTarget,
    pub inner_join_pc: usize,
    pub outer_join_pc: usize,
}

/// Complete verified structural plan of a single-WG/single-warp prefetched contraction kernel.
#[derive(Debug)]
pub struct PrefetchPlan {
    pub cs: ContractionSpec,
    pub err: DotLoopErrorPlan,
    pub lay: PrefetchLayout,
    pub env: PfSymEnv,
    pub flavor: PrefetchFlavor,
    pub init_br_pc: usize,
    pub init_br_pred: Pred,
    pub init_sites: Vec<PfInitSite>,
    pub init_fence_pc: usize,
    pub init_join_pc: usize,
    pub barsync_pc: usize,
    pub pro_br_pc: usize,
    pub pro_br_pred: Pred,
    pub pro_slots: Vec<PfProSlot>,
    pub pro_join_pc: usize,
    pub loop_hdr_pc: usize,
    pub loop_br_pc: usize,
    pub loop_br_pred: Pred,
    pub prod: PfLoopProdSites,
    pub wait_full_lbl_pc: usize,
    pub wait_full_pc: usize,
    pub wait_full_target: MbarTarget,
    pub wait_full_par: ParityOperand,
    pub wait_full_pred: Pred,
    pub arrive_empty_pc: usize,
    pub arrive_empty_target: MbarTarget,
    pub loop_back_pc: usize,
    pub loop_exit_pc: usize,
    pub ret_pc: usize,
    pub sym_at: Vec<PfSymFile>,
}

} // verus!
