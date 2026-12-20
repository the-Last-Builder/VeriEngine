//! Static layout, prelude, PC skeleton, symbolic-flow, and epilogue validity
//! predicates (`wg_plan_valid`) shared across `slot_ownership`, `producer_frame`,
//! `consumer_frame`, and `canonical_drain`.
use super::plan_cons_valid::*;
use super::sym::*;
use super::sym_step::*;
use super::{WgEpiloguePlan, WgLayout, WgPlan};
use crate::concurrency::reg_budget::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::{DimSource, EpilogueOp};
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Access, OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Epilogue arena byte offset (`0` when `GlobalStore`).
pub open spec fn wg_plan_epi_off(plan: WgPlan) -> u32 {
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_off, .. } => epi_off,
        WgEpiloguePlan::GlobalStore { .. } => 0u32,
    }
}

/// Optional C-tile TensorMap parameter ID (`Some` when `TmaStoreS2g`).
pub open spec fn wg_plan_c_param_id(plan: WgPlan) -> Option<u32> {
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { c_param_id, .. } => Some(c_param_id),
        WgEpiloguePlan::GlobalStore { .. } => None,
    }
}

/// Entry compatibility at a ring loop header (`iter == 0`): every non-`Unknown`
/// slot in `hdr` either matches `pre` or promotes `Const(0)->LoopK/RingSlot` or
/// `Const(init_par)->RingParity`.
pub open spec fn wg_loop_entry_ok(pre: WgSymFile, hdr: WgSymFile, is_prod: bool) -> bool {
    let init_par: u32 = if is_prod {
        1u32
    } else {
        0u32
    };
    &&& pre.r.len() == hdr.r.len() && pre.rd.len() == hdr.rd.len() && pre.p.len() == hdr.p.len()
    &&& (forall|i: int|
        0 <= i < hdr.r.len() ==> match #[trigger] hdr.r[i] {
            WgSymU32::Unknown => true,
            WgSymU32::LoopK => pre.r[i] == WgSymU32::Const(0),
            WgSymU32::RingSlot => pre.r[i] == WgSymU32::Const(0),
            WgSymU32::RingParity => pre.r[i] == WgSymU32::Const(init_par),
            other => pre.r[i] == other,
        })
    &&& (forall|i: int| 0 <= i < hdr.rd.len() ==> hdr.rd[i] is Unknown || pre.rd[i] == hdr.rd[i])
    &&& (forall|i: int| 0 <= i < hdr.p.len() ==> hdr.p[i] is Unknown || pre.p[i] == hdr.p[i])
}

/// Whether a symbolic register does not depend on the ring loop iteration `iter`.
pub open spec fn wg_sym_u32_iter_inv(v: WgSymU32) -> bool {
    match v {
        WgSymU32::LoopK
        | WgSymU32::LoopKNext
        | WgSymU32::RingSlot
        | WgSymU32::RingSlotOff8
        | WgSymU32::RingSlotPlus1
        | WgSymU32::RingSlotAdv
        | WgSymU32::RingParity
        | WgSymU32::RingParityFlip
        | WgSymU32::RingParityAdv
        | WgSymU32::GmmaAddrShr4 { .. }
        | WgSymU32::GmmaAddrLo14 { .. } => false,
        WgSymU32::SmemAddr { slot_stride, .. } => slot_stride == 0,
        _ => true,
    }
}

pub open spec fn wg_sym_u64_iter_inv(v: WgSymU64) -> bool {
    match v {
        WgSymU64::GmmaDescLo { .. } | WgSymU64::GmmaDesc { .. } => false,
        _ => true,
    }
}

pub open spec fn wg_sym_pred_iter_inv(v: WgSymPred) -> bool {
    match v {
        WgSymPred::KCond | WgSymPred::WrapCond | WgSymPred::WaitReady => false,
        _ => true,
    }
}

/// Backedge compatibility from loop tail `back` to header `hdr` (`iter -> iter + 1`).
pub open spec fn wg_loop_backedge_ok(back: WgSymFile, hdr: WgSymFile) -> bool {
    &&& back.r.len() == hdr.r.len() && back.rd.len() == hdr.rd.len() && back.p.len() == hdr.p.len()
    &&& (forall|i: int|
        0 <= i < hdr.r.len() ==> match #[trigger] hdr.r[i] {
            WgSymU32::Unknown => true,
            WgSymU32::LoopK => back.r[i] == WgSymU32::LoopKNext,
            WgSymU32::RingSlot => back.r[i] == WgSymU32::RingSlotAdv,
            WgSymU32::RingParity => back.r[i] == WgSymU32::RingParityAdv,
            other => wg_sym_u32_iter_inv(other) && back.r[i] == other,
        })
    &&& (forall|i: int|
        0 <= i < hdr.rd.len() ==> hdr.rd[i] is Unknown || (wg_sym_u64_iter_inv(hdr.rd[i])
            && back.rd[i] == hdr.rd[i]))
    &&& (forall|i: int|
        0 <= i < hdr.p.len() ==> hdr.p[i] is Unknown || (wg_sym_pred_iter_inv(hdr.p[i]) && back.p[i]
            == hdr.p[i]))
}

/// Whether `r` is a valid shared declaration with `>= min_bytes` and `>= min_align`.
pub open spec fn wg_shared_region_ok(
    l: &CoreLaunch,
    region_id: u32,
    require_static: bool,
    min_align: nat,
    min_bytes: nat,
    max_bytes: nat,
) -> bool {
    exists|idx: int|
        0 <= idx < l.shared_regions@.len() && #[trigger] placement::names(
            l.shared_regions@,
            region_id,
            idx,
        ) && (!require_static || !l.shared_regions@[idx].is_extern) && (
        l.shared_regions@[idx].align_bytes as nat) >= min_align && placement::region_bytes(
            l,
            l.shared_regions@[idx],
        ) >= min_bytes && placement::region_bytes(l, l.shared_regions@[idx]) <= max_bytes
}

/// Whether a 2D `TensorMapDecl` bound to `param_id` matches buffer, box, and swizzle.
pub open spec fn wg_tensor_map_2d_ok(
    l: &CoreLaunch,
    map_id: u32,
    param_id: u32,
    buf_id: u32,
    box0: u32,
    box1: u32,
    swizzle: SwizzleKind,
) -> bool {
    &&& (map_id as int) < l.tensor_maps@.len()
    &&& (param_id as int) < l.params@.len()
    &&& l.params@[param_id as int].param_id == param_id
    &&& l.params@[param_id as int].kind == (CoreParamKind::TensorMap { map_id })
    &&& {
        let m = l.tensor_maps@[map_id as int];
        &&& m.map_id == map_id && m.buf_id == buf_id && m.swizzle == swizzle
        &&& m.box_dims@ == seq![box0, box1] && m.elem_strides@ == seq![1u32, 1u32]
    }
}

/// Sub-predicate (1): ABI, program validity, register budget, grid/binding realizability,
/// `ContractionSpec`, and O(1) `DotLoopErrorPlan::sound`.
#[verifier::opaque]
pub open spec fn wg_prelude_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
) -> bool {
    let lay = plan.layout;
    &&& spec_valid(s)
    &&& abi_valid(s, p, l)
    &&& program_valid(p, l)
    &&& block_register_budget(p, l)
    &&& (forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> grid_geometry(s, l, &inp))
    &&& (forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
            binding(s, l, &inp, base, mem))
    &&& plan.cs.valid(s)
    &&& plan.cs.batch_dims@.len() == 0
    &&& plan.cs.m_dim == DimSource::Const(lay.m_val)
    &&& plan.cs.n_dim == DimSource::Const(lay.n_val)
    &&& plan.cs.k_dim == DimSource::Const(lay.k_val)
    &&& plan.cs.lhs_buf == lay.lhs_buf && plan.cs.rhs_buf == lay.rhs_buf && plan.cs.out_buf
        == lay.out_buf
    &&& plan.cs.out_dtype == lay.out_dtype && plan.cs.epilogue is Identity
    &&& (lay.out_dtype is F32 || lay.out_dtype is Bf16)
    &&& (lay.out_buf as int) < s.domain.buffers@.len()
    &&& s.effects.access@[lay.out_buf as int] == Access::Out
    &&& !s.effects.null_slot_protected@[lay.out_buf as int]
    &&& (forall|b: int|
        0 <= b < s.domain.buffers@.len() && b != (lay.out_buf as int) ==> (
        #[trigger] s.effects.access@[b]) == Access::In)
    &&& plan.err.sound(
        l.target_arch,
        plan.cs.bound_lhs,
        plan.cs.bound_rhs,
        lay.out_dtype,
        lay.k_val,
        plan.cs.abs_tol,
        false,
        CoreDy { m: 1, e: 0 },
    )
}

/// Sub-predicate (2): `Sm90a` launch shape, net-neutral `SetMaxNReg` split,
/// disjoint shared regions, slot/epilogue arena geometry, and 2D TensorMaps.
#[verifier::opaque]
pub open spec fn wg_layout_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
) -> bool {
    let _ = (s, p);
    let lay = plan.layout;
    &&& l.target_arch == TargetArch::Sm90a
    &&& l.block[0] == lay.num_threads && l.block[1] == 1 && l.block[2] == 1
    &&& 1 <= lay.cons_wgs <= 16 && lay.num_threads == (1 + lay.cons_wgs) * 128
    &&& 2 <= lay.stages < 4096 && lay.tile_m == 64 * lay.cons_wgs
    &&& (lay.tile_n == 32 || lay.tile_n == 64)
    &&& 1 <= lay.k_steps <= 4 && lay.tile_k == 16 * lay.k_steps
    &&& lay.m_val > 0 && lay.n_val > 0 && lay.k_val > 0
    &&& lay.m_val % (lay.tile_m as u64) == 0 && lay.n_val % (lay.tile_n as u64) == 0
    &&& lay.k_val % (lay.tile_k as u64) == 0
    &&& l.grid[0] == (DimExpr::Const { val: lay.n_val / (lay.tile_n as u64) })
    &&& l.grid[1] == (DimExpr::Const { val: lay.m_val / (lay.tile_m as u64) })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& (lay.k_val as int) + (lay.tile_k as int) < 2147483648
    &&& (lay.m_val as int) < 4294967296 && (lay.n_val as int) < 4294967296
    &&& (lay.m_val as int) * (lay.n_val as int) * (lay.elem_bytes() as int) < 4294967296
    &&& lay.prod_regs < lay.base_regs && lay.base_regs < lay.cons_regs
    &&& l.maxnreg == Some(lay.base_regs)
    &&& spec_setmaxnreg_pair_valid(
        l,
        lay.reg_split(l),
        KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false },
        KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
    )
    &&& (lay.cons_wgs as int) * ((lay.cons_regs - lay.base_regs) as int) <= ((lay.base_regs
        - lay.prod_regs) as int)
    &&& lay.full_region != lay.empty_region && lay.full_region != lay.arena_region
    &&& lay.empty_region != lay.arena_region
    &&& wg_shared_region_ok(l, lay.full_region, true, 8, (lay.stages as nat) * 8, 1048576)
    &&& wg_shared_region_ok(l, lay.empty_region, true, 8, (lay.stages as nat) * 8, 1048576)
    &&& (lay.swizzle_a is Xor32B || lay.swizzle_a is Xor64B || lay.swizzle_a is Xor128B)
    &&& (lay.swizzle_b is Xor32B || lay.swizzle_b is Xor64B || lay.swizzle_b is Xor128B)
    &&& swizzle_period_bytes(lay.swizzle_a) == 2 * (lay.tile_k as int)
    &&& swizzle_period_bytes(lay.swizzle_b) == 2 * (lay.tile_k as int)
    &&& lay.a_off == 0 && (lay.a_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_k as int)
    &&& (lay.b_bytes as int) == 2 * (lay.tile_n as int) * (lay.tile_k as int)
    &&& lay.a_bytes <= lay.b_off && lay.b_off % 128 == 0
    &&& (lay.b_off as int) % (tma_swizzle_align(lay.swizzle_b) as int) == 0
    &&& (lay.b_off as int) + (lay.b_bytes as int) <= (lay.slot_stride as int)
    &&& lay.slot_stride % 128 == 0
    &&& (lay.slot_stride as int) % (tma_swizzle_align(lay.swizzle_a) as int) == 0
    &&& (lay.slot_stride as int) % (tma_swizzle_align(lay.swizzle_b) as int) == 0
    &&& (lay.a_bytes as int) + (lay.b_bytes as int) <= 1048575
    &&& (lay.stages as int) * (lay.slot_stride as int) <= 1048576
    &&& wg_shared_region_ok(
        l,
        lay.arena_region,
        false,
        if tma_swizzle_align(lay.swizzle_a) >= tma_swizzle_align(lay.swizzle_b) {
            tma_swizzle_align(lay.swizzle_a)
        } else {
            tma_swizzle_align(lay.swizzle_b)
        },
        (lay.stages as nat) * (lay.slot_stride as nat),
        1048576,
    )
    &&& lay.out_param_id == lay.out_buf
    &&& (lay.out_param_id as int) < l.params@.len()
    &&& l.params@[lay.out_param_id as int].param_id == lay.out_param_id
    &&& l.params@[lay.out_param_id as int].kind == (CoreParamKind::Ptr { buf_id: lay.out_buf })
    &&& wg_tensor_map_2d_ok(
        l,
        lay.a_map_id,
        lay.a_param_id,
        lay.lhs_buf,
        lay.tile_k,
        lay.tile_m,
        lay.swizzle_a,
    )
    &&& wg_tensor_map_2d_ok(
        l,
        lay.b_map_id,
        lay.b_param_id,
        lay.rhs_buf,
        lay.tile_k,
        lay.tile_n,
        lay.swizzle_b,
    )
    &&& match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => true,
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            ..
        } => {
            &&& lay.out_dtype is Bf16
            &&& epi_bar_region != lay.full_region && epi_bar_region != lay.empty_region
                && epi_bar_region != lay.arena_region
            &&& wg_shared_region_ok(l, epi_bar_region, true, 8, 8, 1048576)
            &&& (epi_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_n as int)
            &&& (lay.stages as int) * (lay.slot_stride as int) <= (epi_off as int)
            &&& (epi_off as int) + (epi_bytes as int) <= 1048576
            &&& epi_off % 128 == 0 && (epi_off as int) % (tma_swizzle_align(epi_swizzle) as int)
                == 0
            &&& (epi_off as int) % tma_base_align(epi_swizzle) == 0
            &&& (epi_swizzle is Linear || epi_swizzle is Xor32B || epi_swizzle is Xor64B
                || epi_swizzle is Xor128B)
            &&& tma_box_row_bytes_valid(epi_swizzle, 2 * (lay.tile_n as int))
            &&& wg_shared_region_ok(
                l,
                lay.arena_region,
                false,
                if tma_swizzle_align(epi_swizzle) >= (tma_base_align(epi_swizzle) as nat) {
                    tma_swizzle_align(epi_swizzle)
                } else {
                    tma_base_align(epi_swizzle) as nat
                },
                (epi_off as nat) + (epi_bytes as nat),
                1048576,
            )
            &&& wg_tensor_map_2d_ok(
                l,
                c_map_id,
                c_param_id,
                lay.out_buf,
                lay.tile_n,
                lay.tile_m,
                epi_swizzle,
            )
        },
    }
}

/// Whether a straight-line range `[lo, hi)` consists solely of pure symbolic steps
/// verified by `wg_step_sym_inst`.
pub open spec fn wg_pure_range_ok(
    lay: WgLayout,
    epi_off: u32,
    c_param_id: Option<u32>,
    lines: Seq<FlatPtxLine>,
    sym: Seq<WgSymFile>,
    lo: int,
    hi: int,
) -> bool {
    forall|pc: int|
        lo <= pc < hi ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                epi_off,
                c_param_id,
                sym[pc],
                inst,
                sym[pc + 1],
            ),
            _ => false,
        }
}

/// Whether `pc` is one of the prologue `MbarrierInit` sites in `plan.pcs.init_sites`.
pub open spec fn wg_is_ring_init_pc(plan: WgPlan, pc: int) -> bool {
    exists|k: int|
        0 <= k < plan.pcs.init_sites@.len() && (#[trigger] plan.pcs.init_sites@[k]).pc as int == pc
}

/// Sub-predicate (3): Lowered `FlatPtxLine` skeleton, symbolic snapshots `sym_at`,
/// loop entry/backedge subsumptions, and controlling-branch scope properties.
#[verifier::opaque]
pub open spec fn wg_pcs_valid(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, plan: WgPlan) -> bool {
    let _ = (s, l);
    let lines = kernel_lines(p);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let sym = plan.sym_at@;
    let epi_off = wg_plan_epi_off(plan);
    let c_pid = wg_plan_c_param_id(plan);
    let tx_bytes = (lay.a_bytes + lay.b_bytes) as u32;
    &&& sym.len() == lines.len()
    &&& (forall|pc: int|
        0 <= pc < lines.len() ==> {
            &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
            &&& sym[pc].rd.len() == p.reg_rd_count as nat
            &&& sym[pc].p.len() == p.reg_p_count as nat
            &&& wg_sym_file_wf(lay, epi_off, sym[pc])
        })
    &&& (forall|i: int| 0 <= i < sym[0].r.len() ==> sym[0].r[i] is Unknown)
    &&& (forall|i: int| 0 <= i < sym[0].rd.len() ==> sym[0].rd[i] is Unknown)
    &&& (forall|i: int|
        0 <= i < sym[0].p.len()
            ==> sym[0].p[i] is Unknown)
    // Strict monotone PC ordering across prologue -> producer -> consumer -> done -> ret
    &&& 0 < pcs.init_bra_pc < pcs.init_fence_pc
    &&& pcs.init_fence_pc + 1 == pcs.init_join_pc && pcs.init_join_pc + 1 == pcs.bar_sync_pc
    &&& pcs.bar_sync_pc < pcs.split_bra_pc && pcs.split_bra_pc + 1 == pcs.prod_dec_pc
    &&& pcs.prod_dec_pc < pcs.prod_leader_bra_pc && pcs.prod_leader_bra_pc < pcs.prod_hdr_pc
    &&& pcs.prod_hdr_pc + 2 == pcs.prod_cond_bra_pc
    &&& pcs.prod_cond_bra_pc < pcs.prod_wait_label_pc
    &&& pcs.prod_wait_label_pc + 1 == pcs.prod_wait_pc && pcs.prod_wait_pc + 1
        == pcs.prod_wait_bra_pc
    &&& pcs.prod_wait_bra_pc < pcs.prod_tma_a_pc
    &&& pcs.prod_tma_a_pc + 1 == pcs.prod_tma_b_pc
    &&& pcs.prod_tma_b_pc + 1 == pcs.prod_tx_pc
    &&& pcs.prod_tx_pc < pcs.prod_back_bra_pc
    &&& pcs.prod_back_bra_pc + 1 == pcs.prod_exit_label_pc
    &&& pcs.prod_exit_label_pc + 1 == pcs.prod_skip_label_pc
    &&& pcs.prod_skip_label_pc + 1 == pcs.prod_done_bra_pc
    &&& pcs.prod_done_bra_pc + 1 == pcs.cons_label_pc
    &&& pcs.cons_label_pc + 1 == pcs.cons_inc_pc
    &&& pcs.cons_inc_pc < pcs.cons_hdr_pc
    &&& pcs.cons_hdr_pc + 2 == pcs.cons_cond_bra_pc
    &&& pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc
    &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc && pcs.cons_wait_pc + 1
        == pcs.cons_wait_bra_pc
    &&& pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
    &&& pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
    &&& pcs.cons_commit_pc + 1 == pcs.cons_wgmma_wait_pc
    &&& pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc
    &&& pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
    &&& pcs.cons_back_bra_pc + 1 == pcs.cons_exit_label_pc
    &&& pcs.cons_exit_label_pc < pcs.done_label_pc
    &&& pcs.done_label_pc + 1 == pcs.ret_pc && pcs.ret_pc + 1
        == lines.len()
    // Prologue instructions & init sites
    &&& wg_pure_range_ok(lay, epi_off, c_pid, lines, sym, 0, pcs.init_bra_pc as int)
    &&& match lines[pcs.init_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[pcs.init_bra_pc as int].p.len() && sym[pcs.init_bra_pc as int].p[pred.id as int]
            == WgSymPred::IsLeader && spec_find_label(lines, target_label) == Some(
            pcs.init_join_pc as nat,
        ),
        _ => false,
    }
    &&& wg_sym_subsumes(sym[pcs.init_bra_pc as int], sym[pcs.init_bra_pc as int + 1])
    &&& wg_sym_subsumes(sym[pcs.init_bra_pc as int], sym[pcs.init_join_pc as int])
    &&& wg_sym_subsumes(sym[pcs.init_fence_pc as int], sym[pcs.init_join_pc as int])
    &&& pcs.init_sites@.len() == 2 * (lay.stages as nat)
    &&& (forall|k: int|
        0 <= k < pcs.init_sites@.len() ==> {
            let site = #[trigger] pcs.init_sites@[k];
            &&& (pcs.init_bra_pc as int) < (site.pc as int) < (pcs.init_fence_pc as int)
            &&& site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
            &&& (k > 0 ==> pcs.init_sites@[k - 1].pc < site.pc)
            &&& match lines[site.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr },
                        expected_arrivals,
                    },
                } => (addr.id as int) < sym[site.pc as int].r.len()
                    && sym[site.pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
                    region: if site.is_full {
                        lay.full_region
                    } else {
                        lay.empty_region
                    },
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: (site.stage * 8) as u32,
                } && expected_arrivals == (if site.is_full {
                    1u32
                } else {
                    lay.cons_threads() as u32
                }) && sym[site.pc as int + 1] == sym[site.pc as int],
                _ => false,
            }
        })
    &&& (forall|pc: int|
        (pcs.init_bra_pc as int) < pc < (pcs.init_fence_pc as int) && !wg_is_ring_init_pc(plan, pc)
            && match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_init_pc, .. } => pc != epi_bar_init_pc as int,
            _ => true,
        } ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                epi_off,
                c_pid,
                sym[pc],
                inst,
                sym[pc + 1],
            ),
            _ => false,
        })
    &&& lines[pcs.init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& lines[pcs.init_join_pc as int] is Label && sym[pcs.bar_sync_pc as int]
        == sym[pcs.init_join_pc as int]
    &&& lines[pcs.bar_sync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& sym[pcs.bar_sync_pc as int + 1] == sym[pcs.bar_sync_pc as int]
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.bar_sync_pc as int + 1,
        pcs.split_bra_pc as int,
    )
    &&& match lines[pcs.split_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[pcs.split_bra_pc as int].p.len() && sym[pcs.split_bra_pc as int].p[pred.id as int]
            == WgSymPred::IsProd && spec_find_label(lines, target_label) == Some(
            pcs.cons_label_pc as nat,
        ),
        _ => false,
    }
    &&& sym[pcs.prod_dec_pc as int] == sym[pcs.split_bra_pc as int]
    &&& sym[pcs.cons_label_pc as int]
        == sym[pcs.split_bra_pc as int]
    // Producer WG 0 skeleton (elected leader `t == 0` owns the entire producer ring loop)
    &&& lines[pcs.prod_dec_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false },
    })
    &&& sym[pcs.prod_dec_pc as int + 1] == sym[pcs.prod_dec_pc as int]
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_dec_pc as int + 1,
        pcs.prod_leader_bra_pc as int,
    )
    &&& match lines[pcs.prod_leader_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[pcs.prod_leader_bra_pc as int].p.len()
            && sym[pcs.prod_leader_bra_pc as int].p[pred.id as int] == WgSymPred::IsLeader
            && spec_find_label(lines, target_label) == Some(pcs.prod_skip_label_pc as nat),
        _ => false,
    }
    &&& sym[pcs.prod_leader_bra_pc as int + 1] == sym[pcs.prod_leader_bra_pc as int]
    &&& pcs.prod_leader_bra_pc + 1 < pcs.prod_hdr_pc
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_leader_bra_pc as int + 1,
        pcs.prod_hdr_pc as int - 1,
    )
    &&& match lines[pcs.prod_hdr_pc as int - 1] {
        FlatPtxLine::Inst { inst } => exists|pre_hdr: WgSymFile| #[trigger]
            wg_step_sym_inst(lay, epi_off, c_pid, sym[pcs.prod_hdr_pc as int - 1], inst, pre_hdr)
                && wg_loop_entry_ok(pre_hdr, sym[pcs.prod_hdr_pc as int], true),
        _ => false,
    }
    &&& lines[pcs.prod_hdr_pc as int] is Label
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_hdr_pc as int + 1,
        pcs.prod_cond_bra_pc as int,
    )
    &&& sym[pcs.prod_hdr_pc as int + 1] == sym[pcs.prod_hdr_pc as int]
    &&& match lines[pcs.prod_cond_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[pcs.prod_cond_bra_pc as int].p.len()
            && sym[pcs.prod_cond_bra_pc as int].p[pred.id as int] == WgSymPred::KCond
            && spec_find_label(lines, target_label) == Some(pcs.prod_exit_label_pc as nat),
        _ => false,
    }
    &&& sym[pcs.prod_cond_bra_pc as int + 1] == sym[pcs.prod_cond_bra_pc as int]
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_cond_bra_pc as int + 1,
        pcs.prod_wait_label_pc as int,
    )
    &&& lines[pcs.prod_wait_label_pc as int] is Label
    &&& sym[pcs.prod_wait_pc as int] == sym[pcs.prod_wait_label_pc as int]
    &&& match (lines[pcs.prod_wait_pc as int], lines[pcs.prod_wait_bra_pc as int]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr },
                    parity: ParityOperand::Reg { reg: pr },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) => (addr.id as int) < sym[pcs.prod_wait_pc as int].r.len()
            && sym[pcs.prod_wait_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.empty_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        } && (pr.id as int) < sym[pcs.prod_wait_pc as int].r.len()
            && sym[pcs.prod_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity && bp == pred
            && (pred.id as int) < sym[pcs.prod_wait_pc as int].p.len() && spec_find_label(
            lines,
            target_label,
        ) == Some(pcs.prod_wait_label_pc as nat) && sym[pcs.prod_wait_bra_pc as int] == WgSymFile {
            p: sym[pcs.prod_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
            ..sym[pcs.prod_wait_pc as int]
        } && wg_sym_subsumes(sym[pcs.prod_wait_bra_pc as int], sym[pcs.prod_wait_label_pc as int])
            && sym[pcs.prod_wait_bra_pc as int + 1] == sym[pcs.prod_wait_bra_pc as int],
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_wait_bra_pc as int + 1,
        pcs.prod_tma_a_pc as int,
    )
    &&& sym[pcs.prod_tma_b_pc as int] == sym[pcs.prod_tma_a_pc as int]
    &&& sym[pcs.prod_tx_pc as int] == sym[pcs.prod_tma_a_pc as int]
    &&& sym[pcs.prod_tx_pc as int + 1] == sym[pcs.prod_tx_pc as int]
    &&& match lines[pcs.prod_tma_a_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => map_id == lay.a_map_id && coords@.len() == 2 && (desc_rd.id as int)
            < sym[pcs.prod_tma_a_pc as int].rd.len()
            && sym[pcs.prod_tma_a_pc as int].rd[desc_rd.id as int] == WgSymU64::TensorMap(
            lay.a_param_id,
        ) && (dst_smem.id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
            && sym[pcs.prod_tma_a_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
            region: lay.arena_region,
            slot_stride: lay.slot_stride,
            wg_a_off: false,
            const_off: 0,
        } && (coords@[0].id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
            && sym[pcs.prod_tma_a_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK && (
        coords@[1].id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
            && sym[pcs.prod_tma_a_pc as int].r[coords@[1].id as int] == WgSymU32::MBase && (
        addr.id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
            && sym[pcs.prod_tma_a_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& match lines[pcs.prod_tma_b_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S {
                map_id,
                desc_rd,
                dst_smem,
                coords,
                mbar: MbarTarget::AddrReg { addr },
            },
        } => map_id == lay.b_map_id && coords@.len() == 2 && (desc_rd.id as int)
            < sym[pcs.prod_tma_b_pc as int].rd.len()
            && sym[pcs.prod_tma_b_pc as int].rd[desc_rd.id as int] == WgSymU64::TensorMap(
            lay.b_param_id,
        ) && (dst_smem.id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
            && sym[pcs.prod_tma_b_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
            region: lay.arena_region,
            slot_stride: lay.slot_stride,
            wg_a_off: false,
            const_off: lay.b_off,
        } && (coords@[0].id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
            && sym[pcs.prod_tma_b_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK && (
        coords@[1].id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
            && sym[pcs.prod_tma_b_pc as int].r[coords@[1].id as int] == WgSymU32::NBase && (
        addr.id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
            && sym[pcs.prod_tma_b_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& match lines[pcs.prod_tx_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx {
                target: MbarTarget::AddrReg { addr },
                tx_bytes: tb,
            },
        } => tb == tx_bytes && (addr.id as int) < sym[pcs.prod_tx_pc as int].r.len()
            && sym[pcs.prod_tx_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.prod_tx_pc as int + 1,
        pcs.prod_back_bra_pc as int,
    )
    &&& match lines[pcs.prod_back_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            pcs.prod_hdr_pc as nat,
        ),
        _ => false,
    }
    &&& wg_loop_backedge_ok(sym[pcs.prod_back_bra_pc as int], sym[pcs.prod_hdr_pc as int])
    &&& lines[pcs.prod_exit_label_pc as int] is Label
    &&& lines[pcs.prod_skip_label_pc as int] is Label
    &&& match lines[pcs.prod_done_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            pcs.done_label_pc as nat,
        ),
        _ => false,
    }
    &&& lines[pcs.done_label_pc as int] is Label
    &&& lines[pcs.ret_pc as int]
        == FlatPtxLine::Ret
    // Branch-scope non-interference for prologue and producer
    &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Warpgroup)
    &&& !branch_controls_scope(lines, pcs.split_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, pcs.prod_cond_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, pcs.prod_cond_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, pcs.prod_cond_bra_pc as int, CollectiveScope::Warpgroup)
    &&& !branch_controls_scope(lines, pcs.prod_leader_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, pcs.prod_leader_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, pcs.prod_leader_bra_pc as int, CollectiveScope::Warpgroup)
    &&& (forall|pc: int|
        0 <= pc < (pcs.cons_label_pc as int) ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst {
                inst: KernelInst::SubU32 { .. }
                | KernelInst::MovF32 { .. },
            } => false,
            _ => true,
        })
}

/// Top-level opaque validity predicate certifying an extracted `WgPlan`.
#[verifier::opaque]
pub open spec fn wg_plan_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
) -> bool {
    &&& wg_prelude_valid(s, p, l, plan)
    &&& wg_layout_valid(s, p, l, plan)
    &&& wg_pcs_valid(s, p, l, plan)
    &&& wg_cons_epi_valid(s, p, l, plan)
}

} // verus!
