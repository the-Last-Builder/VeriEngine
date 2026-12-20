//! Opaque control-flow, init, `stages - 1` prologue prefetch, and ring-loop
//! validity predicate (`PrefetchPlan::ctrl_valid`) for prefetched 2D contractions.
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Helper: every PC in `[lo, hi)` is a pure line stepping `sym_at[pc] -> sym_at[pc + 1]`.
pub open spec fn pf_pure_range(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    lo: int,
    hi: int,
) -> bool {
    forall|pc: int|
        lo <= pc < hi ==> pf_pure_line_ok(
            l,
            plan.env,
            #[trigger] lines[pc],
            plan.sym_at@[pc],
            plan.sym_at@[pc + 1],
        )
}

/// Helper: `BranchIf { pred, negated: true, target_label }` resolving to `target_pc`.
pub open spec fn pf_branch_if_neg(
    lines: Seq<FlatPtxLine>,
    pc: int,
    pred: Pred,
    target_pc: int,
) -> bool {
    exists|lbl: u32|
        lines[pc] == (FlatPtxLine::BranchIf { pred, negated: true, target_label: lbl })
            && spec_find_label(lines, lbl) == Some(target_pc as nat)
}

/// Helper: `MbarrierWaitParity` retry triple `(Label, MbarrierWaitParity, BranchIf(neg=true))`.
pub open spec fn pf_wait_triple_ok(
    plan: &PrefetchPlan,
    lines: Seq<FlatPtxLine>,
    lbl_pc: int,
    target: MbarTarget,
    par: ParityOperand,
    pred: Pred,
) -> bool {
    let wait_pc = lbl_pc + 1;
    let br_pc = lbl_pc + 2;
    &&& exists|lbl: u32|
        lines[lbl_pc] == (FlatPtxLine::Label { id: lbl }) && spec_find_label(lines, lbl) == Some(
            lbl_pc as nat,
        ) && lines[br_pc] == (FlatPtxLine::BranchIf { pred, negated: true, target_label: lbl })
    &&& lines[wait_pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity { target, parity: par, pred },
    })
    &&& (pred.id as int) < plan.sym_at@[wait_pc].p@.len()
    &&& pf_sym_subsumes(plan.sym_at@[lbl_pc], plan.sym_at@[wait_pc])
    &&& (forall|i: int|
        0 <= i < plan.sym_at@[wait_pc].r@.len() ==> plan.sym_at@[br_pc].r@[i]
            == plan.sym_at@[wait_pc].r@[i])
    &&& (forall|i: int|
        0 <= i < plan.sym_at@[wait_pc].rd@.len() ==> plan.sym_at@[br_pc].rd@[i]
            == plan.sym_at@[wait_pc].rd@[i])
    &&& (forall|i: int|
        0 <= i < plan.sym_at@[wait_pc].f@.len() ==> plan.sym_at@[br_pc].f@[i]
            == plan.sym_at@[wait_pc].f@[i])
    &&& (forall|i: int|
        0 <= i < plan.sym_at@[wait_pc].p@.len() ==> plan.sym_at@[br_pc].p@[i] == if i
            == pred.id as int {
            PfSymPred::Unknown
        } else {
            plan.sym_at@[wait_pc].p@[i]
        })
    &&& pf_sym_subsumes(plan.sym_at@[br_pc], plan.sym_at@[lbl_pc])
    &&& pf_sym_subsumes(plan.sym_at@[br_pc], plan.sym_at@[br_pc + 1])
}

/// Helper: whether `sites` contains an init entry for `(is_full, slot)`.
pub open spec fn pf_init_slot_present(sites: Seq<PfInitSite>, is_full: bool, si: u32) -> bool {
    exists|i: int|
        0 <= i < sites.len() && !sites[i].is_epi && sites[i].is_full == is_full && sites[i].slot
            == si
}

/// Opaque pairwise ordering & uniqueness of `init_sites` (kept opaque to prevent
/// quadratic `forall|i, j|` quantifier explosions whenever `pf_init_valid` is revealed).
#[verifier::opaque]
pub open spec fn pf_init_sites_ordered_unique(sites: Seq<PfInitSite>) -> bool {
    &&& (forall|i: int, j: int| 0 <= i < j < sites.len() ==> sites[i].pc < sites[j].pc)
    &&& (forall|i: int, j: int|
        0 <= i < j < sites.len() ==> !(sites[i].is_epi && sites[j].is_epi) && (sites[i].is_epi
            != sites[j].is_epi || sites[i].is_full != sites[j].is_full || sites[i].slot
            != sites[j].slot))
}

/// Init-block validity: leader-guarded `MbarrierInit`s (`epi_bar` if TMA + `full[0..S]` + `empty[0..S]`) + fence.
#[verifier::opaque]
pub open spec fn pf_init_valid(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    let stgs = plan.lay.stages as nat;
    let is_tma = plan.lay.is_tma_epi();
    let expected_sites: nat = 2 * stgs + (if is_tma {
        1nat
    } else {
        0nat
    });
    &&& plan.init_br_pc < plan.init_fence_pc < plan.init_join_pc
    &&& plan.barsync_pc == plan.init_join_pc + 1
    &&& pf_pure_range(plan, l, lines, 0, plan.init_br_pc as int)
    &&& (plan.init_br_pred.id as int) < plan.sym_at@[plan.init_br_pc as int].p@.len()
    &&& plan.sym_at@[plan.init_br_pc as int].p@[plan.init_br_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, plan.init_br_pc as int, plan.init_br_pred, plan.init_join_pc as int)
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.init_br_pc as int],
        plan.sym_at@[plan.init_br_pc as int + 1],
    )
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.init_br_pc as int],
        plan.sym_at@[plan.init_join_pc as int],
    )
    &&& plan.init_sites@.len() == expected_sites
    &&& pf_init_sites_ordered_unique(plan.init_sites@)
    &&& (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> {
            let st = #[trigger] plan.init_sites@[i];
            let (reg, off, exp) = if st.is_epi {
                (plan.lay.epi_bar_region->Some_0, 0u32, plan.lay.num_threads)
            } else if st.is_full {
                (plan.lay.full_region, (st.slot * 8) as u32, 1u32)
            } else {
                (plan.lay.empty_region, (st.slot * 8) as u32, plan.lay.num_threads)
            };
            &&& plan.init_br_pc < st.pc < plan.init_fence_pc
            &&& (st.is_epi ==> is_tma)
            &&& (!st.is_epi ==> (st.slot as nat) < stgs)
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: exp },
            })
            &&& pf_mbar_matches(plan.sym_at@[st.pc as int], st.target, reg, 0, 0, off)
            &&& pf_sym_subsumes(plan.sym_at@[st.pc as int], plan.sym_at@[st.pc as int + 1])
        })
    &&& (forall|si: u32|
        (si as nat) < stgs ==> #[trigger] pf_init_slot_present(plan.init_sites@, true, si)
            && pf_init_slot_present(plan.init_sites@, false, si))
    &&& (is_tma ==> exists|i: int| 0 <= i < plan.init_sites@.len() && plan.init_sites@[i].is_epi)
    &&& (forall|pc: int|
        plan.init_br_pc < pc < plan.init_fence_pc && !(exists|i: int|
            0 <= i < plan.init_sites@.len() && #[trigger] plan.init_sites@[i].pc == pc)
            ==> pf_pure_line_ok(
            l,
            plan.env,
            #[trigger] lines[pc],
            plan.sym_at@[pc],
            plan.sym_at@[pc + 1],
        ))
    &&& lines[plan.init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.init_fence_pc as int],
        plan.sym_at@[plan.init_fence_pc as int + 1],
    )
    &&& pf_pure_range(plan, l, lines, plan.init_fence_pc as int + 1, plan.barsync_pc as int)
    &&& lines[plan.barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.barsync_pc as int],
        plan.sym_at@[plan.barsync_pc as int + 1],
    )
}

/// Prologue `stages - 1` TMA prefetch validity.
#[verifier::opaque]
pub open spec fn pf_pro_valid(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    let pref = (plan.lay.stages - 1) as nat;
    &&& plan.barsync_pc < plan.pro_br_pc < plan.pro_join_pc < plan.loop_hdr_pc
    &&& pf_pure_range(plan, l, lines, plan.barsync_pc as int + 1, plan.pro_br_pc as int)
    &&& (plan.pro_br_pred.id as int) < plan.sym_at@[plan.pro_br_pc as int].p@.len()
    &&& plan.sym_at@[plan.pro_br_pc as int].p@[plan.pro_br_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, plan.pro_br_pc as int, plan.pro_br_pred, plan.pro_join_pc as int)
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.pro_br_pc as int],
        plan.sym_at@[plan.pro_br_pc as int + 1],
    )
    &&& pf_sym_subsumes(plan.sym_at@[plan.pro_br_pc as int], plan.sym_at@[plan.pro_join_pc as int])
    &&& plan.pro_slots@.len() == pref
    &&& (forall|s: int|
        0 <= s < pref ==> {
            let ps = #[trigger] plan.pro_slots@[s];
            &&& ps.slot == s as u32
            &&& plan.pro_br_pc < ps.a_pc < ps.b_pc < ps.expect_pc < plan.pro_join_pc
            &&& (s > 0 ==> plan.pro_slots@[s - 1].expect_pc < ps.a_pc)
            &&& (lines[ps.a_pc as int] matches FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } && map_id == plan.lay.a_map_id && desc_rd == ps.a_desc && dst_smem == ps.a_dst
                && coords@ == seq![ps.a_c0, ps.a_c1] && mbar == ps.mbar)
            &&& (lines[ps.b_pc as int] matches FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } && map_id == plan.lay.b_map_id && desc_rd == ps.b_desc && dst_smem == ps.b_dst
                && coords@ == seq![ps.b_c0, ps.b_c1] && mbar == ps.mbar)
            &&& lines[ps.expect_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx {
                    target: ps.mbar,
                    tx_bytes: plan.lay.tx_bytes,
                },
            })
            &&& plan.sym_at@[ps.a_pc as int].rd@[ps.a_desc.id as int] == (PfSymU64::TmaDesc {
                param_id: plan.lay.a_param_id,
                map_id: plan.lay.a_map_id,
            })
            &&& plan.sym_at@[ps.a_pc as int].r@[ps.a_dst.id as int] == (PfSymU32::SmemAddr {
                region: plan.lay.arena_region,
                slot_kind: 0,
                stride: 0,
                off: ((s as int) * (plan.lay.slot_stride as int)) as u32,
            })
            &&& plan.sym_at@[ps.a_pc as int].r@[ps.a_c0.id as int] == PfSymU32::Const(
                ((s as int) * 64) as u32,
            )
            &&& plan.sym_at@[ps.a_pc as int].r@[ps.a_c1.id as int] == PfSymU32::MBase(
                plan.lay.tile_m,
            )
            &&& pf_mbar_matches(
                plan.sym_at@[ps.a_pc as int],
                ps.mbar,
                plan.lay.full_region,
                0,
                0,
                ((s as int) * 8) as u32,
            )
            &&& plan.sym_at@[ps.b_pc as int].rd@[ps.b_desc.id as int] == (PfSymU64::TmaDesc {
                param_id: plan.lay.b_param_id,
                map_id: plan.lay.b_map_id,
            })
            &&& plan.sym_at@[ps.b_pc as int].r@[ps.b_dst.id as int] == (PfSymU32::SmemAddr {
                region: plan.lay.arena_region,
                slot_kind: 0,
                stride: 0,
                off: ((s as int) * (plan.lay.slot_stride as int) + (plan.lay.b_off as int)) as u32,
            })
            &&& plan.sym_at@[ps.b_pc as int].r@[ps.b_c0.id as int] == PfSymU32::Const(
                ((s as int) * 64) as u32,
            )
            &&& plan.sym_at@[ps.b_pc as int].r@[ps.b_c1.id as int] == (PfSymU32::NBasePlus {
                tile_n: plan.lay.tile_n,
                off: 0,
            })
            &&& pf_mbar_matches(
                plan.sym_at@[ps.b_pc as int],
                ps.mbar,
                plan.lay.full_region,
                0,
                0,
                ((s as int) * 8) as u32,
            )
            &&& pf_mbar_matches(
                plan.sym_at@[ps.expect_pc as int],
                ps.mbar,
                plan.lay.full_region,
                0,
                0,
                ((s as int) * 8) as u32,
            )
            &&& pf_sym_subsumes(plan.sym_at@[ps.a_pc as int], plan.sym_at@[ps.a_pc as int + 1])
            &&& pf_sym_subsumes(plan.sym_at@[ps.b_pc as int], plan.sym_at@[ps.b_pc as int + 1])
            &&& pf_sym_subsumes(
                plan.sym_at@[ps.expect_pc as int],
                plan.sym_at@[ps.expect_pc as int + 1],
            )
        })
    &&& (forall|pc: int|
        plan.pro_br_pc < pc < plan.pro_join_pc && !(exists|s: int|
            0 <= s < pref && (plan.pro_slots@[s].a_pc == pc || plan.pro_slots@[s].b_pc == pc
                || plan.pro_slots@[s].expect_pc == pc)) ==> pf_pure_line_ok(
            l,
            plan.env,
            #[trigger] lines[pc],
            plan.sym_at@[pc],
            plan.sym_at@[pc + 1],
        ))
    &&& pf_pure_range(plan, l, lines, plan.pro_join_pc as int, plan.loop_hdr_pc as int - 1)
    &&& exists|mid: PfSymFile|
        pf_pure_line_ok(
            l,
            plan.env,
            lines[plan.loop_hdr_pc as int - 1],
            plan.sym_at@[plan.loop_hdr_pc as int - 1],
            mid,
        ) && pf_sym_loop_entry_ok(
            plan.lay.stages,
            plan.acc_regs(),
            mid,
            plan.sym_at@[plan.loop_hdr_pc as int],
        )
}

/// Main loop header, producer prefetch (`p_slot`), consumer `wait_full`, `arrive_empty`, backedge.
#[verifier::opaque]
pub open spec fn pf_loop_ctrl_valid(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
) -> bool {
    let pr = plan.prod;
    &&& plan.loop_br_pc == plan.loop_hdr_pc + 2
    &&& plan.loop_br_pc < pr.outer_br_pc && pr.inner_br_pc == pr.outer_br_pc + 1
    &&& pr.inner_br_pc < pr.wait_empty_lbl_pc && pr.wait_empty_pc == pr.wait_empty_lbl_pc + 1
    &&& pr.wait_empty_pc + 1 < pr.a_pc < pr.b_pc < pr.expect_pc < pr.inner_join_pc
    &&& pr.outer_join_pc == pr.inner_join_pc + 1
    &&& pr.outer_join_pc < plan.wait_full_lbl_pc && plan.wait_full_pc == plan.wait_full_lbl_pc + 1
    &&& plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_back_pc
    &&& plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
    &&& exists|hlbl: u32|
        lines[plan.loop_hdr_pc as int] == (FlatPtxLine::Label { id: hlbl }) && spec_find_label(
            lines,
            hlbl,
        ) == Some(plan.loop_hdr_pc as nat) && lines[plan.loop_back_pc as int] == (
        FlatPtxLine::Branch { target_label: hlbl })
    &&& pf_pure_range(plan, l, lines, plan.loop_hdr_pc as int, plan.loop_br_pc as int)
    &&& (plan.loop_br_pred.id as int) < plan.sym_at@[plan.loop_br_pc as int].p@.len()
    &&& plan.sym_at@[plan.loop_br_pc as int].p@[plan.loop_br_pred.id as int] == PfSymPred::LoopCond
    &&& pf_branch_if_neg(lines, plan.loop_br_pc as int, plan.loop_br_pred, plan.loop_exit_pc as int)
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.loop_br_pc as int],
        plan.sym_at@[plan.loop_br_pc as int + 1],
    )
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.loop_br_pc as int],
        plan.sym_at@[plan.loop_exit_pc as int],
    )
    &&& pf_pure_range(plan, l, lines, plan.loop_br_pc as int + 1, pr.outer_br_pc as int)
    &&& (pr.outer_pred.id as int) < plan.sym_at@[pr.outer_br_pc as int].p@.len()
    &&& plan.sym_at@[pr.outer_br_pc as int].p@[pr.outer_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, pr.outer_br_pc as int, pr.outer_pred, pr.outer_join_pc as int)
    &&& pf_sym_subsumes(plan.sym_at@[pr.outer_br_pc as int], plan.sym_at@[pr.inner_br_pc as int])
    &&& pf_sym_subsumes(plan.sym_at@[pr.outer_br_pc as int], plan.sym_at@[pr.outer_join_pc as int])
    &&& (pr.inner_pred.id as int) < plan.sym_at@[pr.inner_br_pc as int].p@.len()
    &&& plan.sym_at@[pr.inner_br_pc as int].p@[pr.inner_pred.id as int] == PfSymPred::HasMore
    &&& pf_branch_if_neg(lines, pr.inner_br_pc as int, pr.inner_pred, pr.inner_join_pc as int)
    &&& pf_sym_subsumes(
        plan.sym_at@[pr.inner_br_pc as int],
        plan.sym_at@[pr.inner_br_pc as int + 1],
    )
    &&& pf_sym_subsumes(plan.sym_at@[pr.inner_br_pc as int], plan.sym_at@[pr.inner_join_pc as int])
    &&& pf_pure_range(plan, l, lines, pr.inner_br_pc as int + 1, pr.wait_empty_lbl_pc as int)
    &&& pf_wait_triple_ok(
        plan,
        lines,
        pr.wait_empty_lbl_pc as int,
        pr.wait_empty_target,
        pr.wait_empty_par,
        pr.wait_empty_pred,
    )
    &&& pf_mbar_matches(
        plan.sym_at@[pr.wait_empty_pc as int],
        pr.wait_empty_target,
        plan.lay.empty_region,
        2,
        8,
        0,
    )
    &&& (pr.wait_empty_par matches ParityOperand::Reg { reg } && (reg.id as int)
        < plan.sym_at@[pr.wait_empty_pc as int].r@.len()
        && plan.sym_at@[pr.wait_empty_pc as int].r@[reg.id as int] == PfSymU32::PPar)
    &&& pf_pure_range(plan, l, lines, pr.wait_empty_pc as int + 2, pr.a_pc as int)
    &&& (lines[pr.a_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == plan.lay.a_map_id && desc_rd == pr.a_desc && dst_smem == pr.a_dst && coords@
        == seq![pr.a_c0, pr.a_c1] && mbar == pr.full_target)
    &&& (lines[pr.b_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == plan.lay.b_map_id && desc_rd == pr.b_desc && dst_smem == pr.b_dst && coords@
        == seq![pr.b_c0, pr.b_c1] && mbar == pr.full_target)
    &&& lines[pr.expect_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx {
            target: pr.full_target,
            tx_bytes: plan.lay.tx_bytes,
        },
    })
    &&& plan.sym_at@[pr.a_pc as int].rd@[pr.a_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: plan.lay.a_param_id,
        map_id: plan.lay.a_map_id,
    })
    &&& plan.sym_at@[pr.a_pc as int].r@[pr.a_dst.id as int] == (PfSymU32::SmemAddr {
        region: plan.lay.arena_region,
        slot_kind: 2,
        stride: plan.lay.slot_stride,
        off: 0,
    })
    &&& plan.sym_at@[pr.a_pc as int].r@[pr.a_c0.id as int] == PfSymU32::LoopKProd
    &&& plan.sym_at@[pr.a_pc as int].r@[pr.a_c1.id as int] == PfSymU32::MBase(plan.lay.tile_m)
    &&& pf_mbar_matches(plan.sym_at@[pr.a_pc as int], pr.full_target, plan.lay.full_region, 2, 8, 0)
    &&& plan.sym_at@[pr.b_pc as int].rd@[pr.b_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: plan.lay.b_param_id,
        map_id: plan.lay.b_map_id,
    })
    &&& plan.sym_at@[pr.b_pc as int].r@[pr.b_dst.id as int] == (PfSymU32::SmemAddr {
        region: plan.lay.arena_region,
        slot_kind: 2,
        stride: plan.lay.slot_stride,
        off: plan.lay.b_off,
    })
    &&& plan.sym_at@[pr.b_pc as int].r@[pr.b_c0.id as int] == PfSymU32::LoopKProd
    &&& plan.sym_at@[pr.b_pc as int].r@[pr.b_c1.id as int] == (PfSymU32::NBasePlus {
        tile_n: plan.lay.tile_n,
        off: 0,
    })
    &&& pf_mbar_matches(plan.sym_at@[pr.b_pc as int], pr.full_target, plan.lay.full_region, 2, 8, 0)
    &&& pf_mbar_matches(
        plan.sym_at@[pr.expect_pc as int],
        pr.full_target,
        plan.lay.full_region,
        2,
        8,
        0,
    )
    &&& pf_sym_subsumes(plan.sym_at@[pr.a_pc as int], plan.sym_at@[pr.a_pc as int + 1])
    &&& pf_pure_range(plan, l, lines, pr.a_pc as int + 1, pr.b_pc as int)
    &&& pf_sym_subsumes(plan.sym_at@[pr.b_pc as int], plan.sym_at@[pr.b_pc as int + 1])
    &&& pf_pure_range(plan, l, lines, pr.b_pc as int + 1, pr.expect_pc as int)
    &&& pf_sym_subsumes(plan.sym_at@[pr.expect_pc as int], plan.sym_at@[pr.expect_pc as int + 1])
    &&& pf_pure_range(plan, l, lines, pr.expect_pc as int + 1, plan.wait_full_lbl_pc as int)
    &&& pf_wait_triple_ok(
        plan,
        lines,
        plan.wait_full_lbl_pc as int,
        plan.wait_full_target,
        plan.wait_full_par,
        plan.wait_full_pred,
    )
    &&& pf_mbar_matches(
        plan.sym_at@[plan.wait_full_pc as int],
        plan.wait_full_target,
        plan.lay.full_region,
        1,
        8,
        0,
    )
    &&& (plan.wait_full_par matches ParityOperand::Reg { reg } && (reg.id as int)
        < plan.sym_at@[plan.wait_full_pc as int].r@.len()
        && plan.sym_at@[plan.wait_full_pc as int].r@[reg.id as int] == PfSymU32::CPar)
    &&& lines[plan.arrive_empty_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: plan.arrive_empty_target },
    })
    &&& pf_mbar_matches(
        plan.sym_at@[plan.arrive_empty_pc as int],
        plan.arrive_empty_target,
        plan.lay.empty_region,
        1,
        8,
        0,
    )
    &&& pf_sym_subsumes(
        plan.sym_at@[plan.arrive_empty_pc as int],
        plan.sym_at@[plan.arrive_empty_pc as int + 1],
    )
    &&& pf_pure_range(plan, l, lines, plan.arrive_empty_pc as int + 1, plan.loop_back_pc as int)
    &&& pf_sym_loop_back_ok(
        plan.acc_regs(),
        plan.sym_at@[plan.loop_back_pc as int],
        plan.sym_at@[plan.loop_hdr_pc as int],
    )
}

} // verus!
