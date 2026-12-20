//! End-to-end heterogeneous warp-specialized WGMMA contraction verifier proving
//! `verikernel_model::satisfaction::kernel_satisfies_spec` via a per-slot ghost
//! ownership frame (`SlotPhase`), $O(|PC_P| + |PC_C|)$ linear framing, and a
//! canonical finite drain schedule.
pub mod canonical_drain;
pub mod consumer_frame;
pub mod plan_cons_valid;
pub mod plan_extract;
pub mod plan_geo;
pub mod plan_valid;
pub mod producer_frame;
pub mod slot_inv_base;
pub mod slot_inv_cons;
pub mod slot_inv_ring;
pub mod slot_ownership;
mod stats_tests;
pub mod sym;
pub mod sym_alu_sound;
pub mod sym_eq;
pub mod sym_exec;
pub mod sym_sound;
pub mod sym_step;

use crate::advice;
use crate::concurrency::reg_budget::WarpgroupRegSplit;
use crate::tiled::contraction_eval::ContractionSpec;
use crate::tiled::dot_error::DotLoopErrorPlan;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::{FlatPtxLine, KernelProgram, Reg32, Reg64, RegF32, VerifiedPtxModule};
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::ThreadContext;
use verikernel_model::satisfaction::general;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Bundled immutable CTA verification context (`<= 6` args across all lemmas).
pub ghost struct WgCtx {
    pub s: OpSpec,
    pub p: KernelProgram,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub svc: AsyncService,
    pub c: int,
    pub members: Seq<ThreadContext>,
}

impl WgCtx {
    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        kernel_lines(&self.p)
    }

    pub open spec fn place(self) -> Placement {
        (self.svc.placements)(self.c)
    }

    pub open spec fn n_threads(self) -> nat {
        self.members.len()
    }

    pub open spec fn ctx0(self) -> ThreadContext {
        self.members[0]
    }

    /// Well-formedness bundle of the CTA verification environment.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& spec_valid(&self.s)
        &&& abi_valid(&self.s, &self.p, &self.l)
        &&& program_valid(&self.p, &self.l)
        &&& block_register_budget(&self.p, &self.l)
        &&& input_valid(&self.s, &self.inp)
        &&& grid_geometry(&self.s, &self.l, &self.inp)
        &&& binding(&self.s, &self.l, &self.inp, self.base, self.mem)
        &&& async_service_configured(&self.l, &self.inp, self.svc)
        &&& 0 <= self.c < grid_ctas(&self.l, &self.inp)
        &&& exists|choices: spec_fn(nat, nat) -> int|
            self.members == cta_members(
                &self.l,
                #[trigger] grid_contexts(&self.l, &self.inp, self.base, choices),
                self.c,
            )
    }
}

/// Static multi-warpgroup ring, register-split, and tile layout.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WgLayout {
    pub num_threads: u32,
    pub cons_wgs: u32,
    pub stages: u32,
    pub full_region: u32,
    pub empty_region: u32,
    pub arena_region: u32,
    pub slot_stride: u32,
    pub a_off: u32,
    pub a_bytes: u32,
    pub b_off: u32,
    pub b_bytes: u32,
    pub a_map_id: u32,
    pub a_param_id: u32,
    pub swizzle_a: SwizzleKind,
    pub b_map_id: u32,
    pub b_param_id: u32,
    pub swizzle_b: SwizzleKind,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub k_steps: u32,
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
    pub out_param_id: u32,
    pub out_dtype: Storage,
    pub base_regs: u32,
    pub prod_regs: u32,
    pub cons_regs: u32,
    pub m_val: u64,
    pub n_val: u64,
    pub k_val: u64,
}

impl WgLayout {
    pub open spec fn n_wgs(self) -> nat {
        1 + (self.cons_wgs as nat)
    }

    pub open spec fn cons_threads(self) -> nat {
        (self.cons_wgs as nat) * 128
    }

    pub open spec fn trips(self) -> nat {
        if self.tile_k > 0 {
            (self.k_val as nat) / (self.tile_k as nat)
        } else {
            0
        }
    }

    pub open spec fn num_acc(self) -> nat {
        (self.tile_n as nat) / 2
    }

    pub open spec fn wg_a_bytes(self) -> nat {
        64 * (self.tile_k as nat) * 2
    }

    pub open spec fn elem_bytes(self) -> u32 {
        match self.out_dtype {
            Storage::Bf16 => 2u32,
            _ => 4u32,
        }
    }

    pub open spec fn reg_split(self, l: &CoreLaunch) -> WarpgroupRegSplit {
        WarpgroupRegSplit {
            target_arch: l.target_arch,
            producer_wgs: 1,
            consumer_wgs: self.cons_wgs,
            base_regs: self.base_regs,
            dec_regs: (self.base_regs - self.prod_regs) as u32,
            inc_regs: (self.cons_regs - self.base_regs) as u32,
        }
    }

    pub open spec fn full_bar_addr(self, l: &CoreLaunch, place: Placement, s: nat) -> int {
        region_base_addr(l, place, self.full_region)->Some_0 + (s as int) * 8
    }

    pub open spec fn empty_bar_addr(self, l: &CoreLaunch, place: Placement, s: nat) -> int {
        region_base_addr(l, place, self.empty_region)->Some_0 + (s as int) * 8
    }

    pub open spec fn slot_a_addr(self, l: &CoreLaunch, place: Placement, s: nat) -> int {
        region_base_addr(l, place, self.arena_region)->Some_0 + (s as int) * (
        self.slot_stride as int) + (self.a_off as int)
    }

    pub open spec fn slot_wg_a_addr(
        self,
        l: &CoreLaunch,
        place: Placement,
        s: nat,
        cons_wg: nat,
    ) -> int {
        self.slot_a_addr(l, place, s) + (cons_wg as int) * (self.wg_a_bytes() as int)
    }

    pub open spec fn slot_b_addr(self, l: &CoreLaunch, place: Placement, s: nat) -> int {
        region_base_addr(l, place, self.arena_region)->Some_0 + (s as int) * (
        self.slot_stride as int) + (self.b_off as int)
    }
}

/// One static `MbarrierInit` site inside the prologue leader block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WgInitBarSite {
    pub pc: usize,
    pub stage: u32,
    pub is_full: bool,
}

/// One static global store site in the `GlobalStore` consumer epilogue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WgStoreSite {
    pub pc: usize,
    pub acc_idx: u32,
    pub row_off: u32,
    pub col_off: u32,
    pub addr_rd: Reg64,
    pub val_f: RegF32,
}

/// One static `StMatrixX4B16` chunk site in the `TmaStoreS2g` consumer epilogue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WgStMatrixSite {
    pub pc: usize,
    pub chunk: u32,
    pub addr_r: Reg32,
    pub vals: [Reg32; 4],
}

/// Consumer epilogue plan: direct global stores or shared `stmatrix` + `tma_store_s2g`.
#[derive(Debug, PartialEq, Eq)]
pub enum WgEpiloguePlan {
    GlobalStore { stores: Vec<WgStoreSite> },
    TmaStoreS2g {
        epi_bar_region: u32,
        epi_bar_init_pc: usize,
        epi_off: u32,
        epi_bytes: u32,
        epi_swizzle: SwizzleKind,
        c_map_id: u32,
        c_param_id: u32,
        stmatrix_sites: Vec<WgStMatrixSite>,
        fence_pc: usize,
        arr_pc: usize,
        wait_label_pc: usize,
        wait_pc: usize,
        wait_bra_pc: usize,
        leader_bra_pc: usize,
        s2g_pc: usize,
        commit_pc: usize,
        bulk_wait_pc: usize,
        skip_label_pc: usize,
    },
}

/// Lowered `FlatPtxLine` PC skeleton for prologue, producer WG 0, and consumer WG `1..W`.
#[derive(Debug, PartialEq, Eq)]
pub struct WgPcs {
    pub init_bra_pc: usize,
    pub init_sites: Vec<WgInitBarSite>,
    pub init_fence_pc: usize,
    pub init_join_pc: usize,
    pub bar_sync_pc: usize,
    pub split_bra_pc: usize,
    pub prod_dec_pc: usize,
    pub prod_hdr_pc: usize,
    pub prod_cond_bra_pc: usize,
    pub prod_wait_label_pc: usize,
    pub prod_wait_pc: usize,
    pub prod_wait_bra_pc: usize,
    pub prod_leader_bra_pc: usize,
    pub prod_tma_a_pc: usize,
    pub prod_tma_b_pc: usize,
    pub prod_tx_pc: usize,
    pub prod_skip_label_pc: usize,
    pub prod_back_bra_pc: usize,
    pub prod_exit_label_pc: usize,
    pub prod_done_bra_pc: usize,
    pub cons_label_pc: usize,
    pub cons_inc_pc: usize,
    pub cons_acc_regs: Vec<RegF32>,
    pub cons_hdr_pc: usize,
    pub cons_cond_bra_pc: usize,
    pub cons_wait_label_pc: usize,
    pub cons_wait_pc: usize,
    pub cons_wait_bra_pc: usize,
    pub cons_wgmma_fence_pc: usize,
    pub cons_wgmma_pcs: Vec<usize>,
    pub cons_commit_pc: usize,
    pub cons_wgmma_wait_pc: usize,
    pub cons_arr_empty_pc: usize,
    pub cons_back_bra_pc: usize,
    pub cons_exit_label_pc: usize,
    pub done_label_pc: usize,
    pub ret_pc: usize,
}

/// Complete extracted plan for a heterogeneous warp-specialized WGMMA contraction kernel.
pub struct WgPlan {
    pub cs: ContractionSpec,
    pub err: DotLoopErrorPlan,
    pub layout: WgLayout,
    pub pcs: WgPcs,
    pub epilogue: WgEpiloguePlan,
    pub sym_at: Ghost<Seq<sym::WgSymFile>>,
}

/// Deterministic extraction work counters for Concurrency Hint Ablation v2 (`#267`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WgExtractStats {
    pub used_hint_split: bool,
    pub used_hint_reads_from: bool,
    pub used_hint_scoped: bool,
    pub used_hint_track: bool,
    pub stmt_scans: u64,
    pub fallback_scans: u64,
}

impl WgExtractStats {
    pub fn empty() -> (out: Self) {
        Self {
            used_hint_split: false,
            used_hint_reads_from: false,
            used_hint_scoped: false,
            used_hint_track: false,
            stmt_scans: 0,
            fallback_scans: 0,
        }
    }
}

/// Verify a warp-specialized WGMMA contraction kernel using optional advisory
/// hints (`guided_only = false` on public `verify`, preserving strong Hint Erasure).
pub(crate) fn verify_warpgroup_pipeline(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    advice_plan: &advice::Plan,
) -> (ok: bool)
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        ok ==> verikernel_model::satisfaction::kernel_satisfies_spec(s, p, l),
{
    let (ok, _) = verify_warpgroup_pipeline_with_stats(s, p, l, ast, advice_plan, false);
    ok
}

/// Internal/benchmark entry point exposing deterministic extraction work counters
/// (`WgExtractStats`) and strict `guided_only` mode for Concurrency Hint Ablation v2.
pub(crate) fn verify_warpgroup_pipeline_with_stats(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    advice_plan: &advice::Plan,
    guided_only: bool,
) -> (res: (bool, WgExtractStats))
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        res.0 ==> verikernel_model::satisfaction::kernel_satisfies_spec(s, p, l),
{
    let (plan_opt, stats) = plan_extract::extract_warpgroup_plan(
        s,
        p,
        l,
        ast,
        advice_plan,
        guided_only,
    );
    let Some(plan) = plan_opt else {
        return (false, stats);
    };
    proof {
        canonical_drain::lemma_wg_plan_satisfies_spec(s, p, l, plan);
    }
    (true, stats)
}

} // verus!
