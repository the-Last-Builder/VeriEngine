//! Isolated quantifier-free extractors for `wg_pcs_valid` and `wg_cons_epi_valid`:
//! keeps `wg_pure_range_ok` (triggered on `lines[pc]`) strictly out of invariant
//! preservation queries so `bar_sync`, `reg_step`, `prologue_step`, and `prod_step`
//! stay under `< 2M` Z3 rlimit.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_step::*;
use super::super::{WgEpiloguePlan, WgPlan};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::kernel_lines;
use verikernel_model::spec_find_label;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Extract all scalar PC-ordering inequalities and `sym_at` / `init_sites` lengths
/// from `wg_plan_valid` without exposing any `wg_pure_range_ok` quantifiers.
pub proof fn lemma_wg_pcs_order(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, plan: WgPlan)
    requires
        wg_plan_valid(s, p, l, plan),
    ensures
        ({
            let lines = kernel_lines(p);
            let lay = plan.layout;
            let pcs = plan.pcs;
            let sym = plan.sym_at@;
            &&& sym.len() == lines.len()
            &&& pcs.init_sites@.len() == 2 * (lay.stages as nat)
            &&& 0 < pcs.init_bra_pc < pcs.init_fence_pc
            &&& pcs.init_fence_pc + 1 == pcs.init_join_pc && pcs.init_join_pc + 1 == pcs.bar_sync_pc
            &&& pcs.bar_sync_pc < pcs.split_bra_pc && pcs.split_bra_pc + 1 == pcs.prod_dec_pc
            &&& pcs.prod_dec_pc < pcs.prod_leader_bra_pc && pcs.prod_leader_bra_pc < pcs.prod_hdr_pc
            &&& pcs.prod_hdr_pc + 2 == pcs.prod_cond_bra_pc
            &&& pcs.prod_cond_bra_pc < pcs.prod_wait_label_pc
            &&& pcs.prod_wait_label_pc + 1 == pcs.prod_wait_pc
            &&& pcs.prod_wait_pc + 1 == pcs.prod_wait_bra_pc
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
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc
            &&& pcs.cons_wait_pc + 1 == pcs.cons_wait_bra_pc
            &&& pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
            &&& pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
            &&& pcs.cons_commit_pc + 1 == pcs.cons_wgmma_wait_pc
            &&& pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc
            &&& pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
            &&& pcs.cons_back_bra_pc + 1 == pcs.cons_exit_label_pc
            &&& pcs.cons_exit_label_pc < pcs.done_label_pc
            &&& pcs.done_label_pc + 1 == pcs.ret_pc && pcs.ret_pc + 1 == lines.len()
            &&& sym[pcs.bar_sync_pc as int + 1] == sym[pcs.bar_sync_pc as int]
            &&& sym[pcs.prod_dec_pc as int + 1] == sym[pcs.prod_dec_pc as int]
            &&& sym[pcs.prod_dec_pc as int] == sym[pcs.split_bra_pc as int]
            &&& sym[pcs.cons_label_pc as int] == sym[pcs.split_bra_pc as int]
            &&& sym[pcs.prod_leader_bra_pc as int + 1] == sym[pcs.prod_leader_bra_pc as int]
            &&& lines[pcs.bar_sync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
            &&& lines[pcs.prod_dec_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::SetMaxNReg { regs: lay.prod_regs, is_inc: false },
            })
            &&& lines[pcs.done_label_pc as int] is Label
            &&& lines[pcs.ret_pc as int] == FlatPtxLine::Ret
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
}

/// Extract exact site PC, stage, `is_full`, and `MbarrierInit` properties for
/// one ring barrier init site `0 <= k < 2 * stages`.
pub proof fn lemma_wg_init_site_at(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
    k: int,
)
    requires
        wg_plan_valid(s, p, l, plan),
        0 <= k < 2 * (plan.layout.stages as int),
    ensures
        ({
            let lines = kernel_lines(p);
            let lay = plan.layout;
            let pcs = plan.pcs;
            let site = pcs.init_sites@[k];
            &&& 0 <= k < pcs.init_sites@.len()
            &&& (pcs.init_bra_pc as int) < (site.pc as int) < (pcs.init_fence_pc as int)
            &&& site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
            &&& (k > 0 ==> pcs.init_sites@[k - 1].pc < site.pc)
            &&& match lines[site.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr },
                        expected_arrivals,
                    },
                } => (addr.id as int) < plan.sym_at@[site.pc as int].r.len()
                    && plan.sym_at@[site.pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
                    region: if site.is_full { lay.full_region } else { lay.empty_region },
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: (site.stage * 8) as u32,
                } && expected_arrivals == (if site.is_full {
                    1u32
                } else {
                    lay.cons_threads() as u32
                }) && plan.sym_at@[site.pc as int + 1] == plan.sym_at@[site.pc as int],
                _ => false,
            }
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    let _ = plan.pcs.init_sites@[k];
}

/// Extract epilogue barrier init PC and epilogue PC bounds for `TmaStoreS2g`
/// (and `stores` bounds for `GlobalStore`) without exposing `wg_pure_range_ok`.
pub proof fn lemma_wg_epi_pc_facts(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, plan: WgPlan)
    requires
        wg_plan_valid(s, p, l, plan),
    ensures
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { stores } => {
                &&& stores@.len() == plan.layout.num_acc()
                &&& (forall|k: int|
                    0 <= k < stores@.len() ==> (plan.pcs.cons_exit_label_pc as int) < (
                    #[trigger] stores@[k]).pc as int && (stores@[k].pc as int)
                        < (plan.pcs.done_label_pc as int))
            },
            WgEpiloguePlan::TmaStoreS2g {
                epi_bar_region,
                epi_bar_init_pc,
                stmatrix_sites,
                fence_pc,
                arr_pc,
                wait_label_pc,
                wait_pc,
                wait_bra_pc,
                leader_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                skip_label_pc,
                ..
            } => {
                let lines = kernel_lines(p);
                let pcs = plan.pcs;
                &&& (pcs.init_bra_pc as int) < (epi_bar_init_pc as int) < (pcs.init_fence_pc as int)
                &&& !wg_is_ring_init_pc(plan, epi_bar_init_pc as int)
                &&& lines[epi_bar_init_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::StaticRegion { region_id: epi_bar_region },
                        expected_arrivals: plan.layout.cons_threads() as u32,
                    },
                })
                &&& plan.sym_at@[epi_bar_init_pc as int + 1] == plan.sym_at@[epi_bar_init_pc as int]
                &&& (pcs.cons_exit_label_pc as int) < (fence_pc as int)
                &&& fence_pc + 1 == arr_pc && arr_pc + 1 == wait_label_pc
                &&& wait_label_pc + 1 == wait_pc && wait_pc + 1 == wait_bra_pc
                &&& wait_bra_pc < leader_bra_pc && leader_bra_pc + 1 == s2g_pc
                &&& s2g_pc + 1 == commit_pc && commit_pc + 1 == bulk_wait_pc
                &&& bulk_wait_pc + 1 == skip_label_pc && skip_label_pc + 1 == pcs.done_label_pc
                &&& stmatrix_sites@.len() == plan.layout.num_acc() / 8
                &&& (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> (pcs.cons_exit_label_pc as int) < (
                    #[trigger] stmatrix_sites@[ch]).pc as int && (stmatrix_sites@[ch].pc as int)
                        < (fence_pc as int))
            },
        },
{
    reveal(wg_plan_valid);
    reveal(wg_cons_epi_valid);
}

/// Any PC reachable in prologue (`0..=bar_sync_pc`) or Producer WG 0
/// (`(bar_sync_pc..=prod_done_bra_pc] union {done_label_pc, ret_pc}`) satisfies:
/// - `BarSync` occurs ONLY at `bar_sync_pc`,
/// - `CollectiveScope::Warpgroup` occurs ONLY at `prod_dec_pc`,
/// - `CollectiveScope::Warp` NEVER occurs.
pub proof fn lemma_wg_prod_pc_scope_facts(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
    pc: nat,
)
    requires
        wg_plan_valid(s, p, l, plan),
        pc <= plan.pcs.prod_done_bra_pc || pc == plan.pcs.done_label_pc || pc == plan.pcs.ret_pc,
    ensures
        ({
            let lines = kernel_lines(p);
            let pcs = plan.pcs;
            &&& pc < lines.len()
            &&& (lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) ==> pc
                == pcs.bar_sync_pc as nat)
            &&& (line_in_scope(lines[pc as int], CollectiveScope::Warpgroup) ==> pc
                == pcs.prod_dec_pc as nat)
            &&& !line_in_scope(lines[pc as int], CollectiveScope::Warp)
        }),
{
    lemma_wg_pcs_order(s, p, l, plan);
    lemma_wg_epi_pc_facts(s, p, l, plan);
    lemma_wg_prod_special_sites(s, p, l, plan);
    let pcs = plan.pcs;
    if pc < pcs.init_bra_pc {
        lemma_wg_prod_pure_line_at(s, p, l, plan, pc as int);
    } else if pcs.init_bra_pc < pc && pc < pcs.init_fence_pc {
        if wg_is_ring_init_pc(plan, pc as int) {
            let k = choose|k: int|
                0 <= k < pcs.init_sites@.len() && (#[trigger] pcs.init_sites@[k]).pc as int
                    == pc as int;
            lemma_wg_init_site_at(s, p, l, plan, k);
        } else {
            match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { epi_bar_init_pc, .. } => {
                    if pc != epi_bar_init_pc as nat {
                        lemma_wg_prod_pure_line_at(s, p, l, plan, pc as int);
                    }
                },
                WgEpiloguePlan::GlobalStore { .. } => {
                    lemma_wg_prod_pure_line_at(s, p, l, plan, pc as int);
                },
            }
        }
    } else if (pcs.bar_sync_pc < pc && pc < pcs.split_bra_pc) || (pcs.prod_dec_pc < pc && pc
        < pcs.prod_leader_bra_pc) || (pcs.prod_leader_bra_pc < pc && pc < pcs.prod_hdr_pc) || (
    pcs.prod_hdr_pc < pc && pc < pcs.prod_cond_bra_pc) || (pcs.prod_cond_bra_pc < pc && pc
        < pcs.prod_wait_label_pc) || (pcs.prod_wait_bra_pc < pc && pc < pcs.prod_tma_a_pc) || (
    pcs.prod_tx_pc < pc && pc < pcs.prod_back_bra_pc) {
        lemma_wg_prod_pure_line_at(s, p, l, plan, pc as int);
    }
}

/// Extract `wg_step_sym_inst` and `wg_sym_file_wf` for a single pure PC in prologue/producer.
pub proof fn lemma_wg_prod_pure_line_at(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
    pc: int,
)
    requires
        wg_plan_valid(s, p, l, plan),
        (0 <= pc < plan.pcs.init_bra_pc as int) || ((plan.pcs.init_bra_pc as int) < pc
            < (plan.pcs.init_fence_pc as int) && !wg_is_ring_init_pc(plan, pc)
            && match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_init_pc, .. } => pc != epi_bar_init_pc as int,
            WgEpiloguePlan::GlobalStore { .. } => true,
        }) || ((plan.pcs.bar_sync_pc as int) < pc < (plan.pcs.split_bra_pc as int)) || ((
        plan.pcs.prod_dec_pc as int) < pc < (plan.pcs.prod_leader_bra_pc as int)) || ((
        plan.pcs.prod_leader_bra_pc as int) < pc < (plan.pcs.prod_hdr_pc as int)) || ((
        plan.pcs.prod_hdr_pc as int) < pc < (plan.pcs.prod_cond_bra_pc as int)) || ((
        plan.pcs.prod_cond_bra_pc as int) < pc < (plan.pcs.prod_wait_label_pc as int)) || ((
        plan.pcs.prod_wait_bra_pc as int) < pc < (plan.pcs.prod_tma_a_pc as int)) || ((
        plan.pcs.prod_tx_pc as int) < pc < (plan.pcs.prod_back_bra_pc as int)),
    ensures
        ({
            let lines = kernel_lines(p);
            let sym = plan.sym_at@;
            &&& 0 <= pc < lines.len()
            &&& pc + 1 < sym.len()
            &&& wg_sym_file_wf(plan.layout, wg_plan_epi_off(plan), sym[pc])
            &&& lines[pc] is Inst
            &&& wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                sym[pc],
                lines[pc]->Inst_inst,
                sym[pc + 1],
            )
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    let lines = kernel_lines(p);
    let _ = lines[pc];
}

/// Extract producer/prologue control, branch-scope, wait, and TMA site shapes
/// for a specific named PC without leaking `wg_pure_range_ok`.
pub proof fn lemma_wg_prod_special_sites(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
)
    requires
        wg_plan_valid(s, p, l, plan),
    ensures
        ({
            let lines = kernel_lines(p);
            let lay = plan.layout;
            let pcs = plan.pcs;
            let sym = plan.sym_at@;
            let tx_bytes = (lay.a_bytes + lay.b_bytes) as u32;
            &&& match lines[pcs.init_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pcs.init_bra_pc as int].p.len()
                        && sym[pcs.init_bra_pc as int].p[pred.id as int] == WgSymPred::IsLeader
                        && spec_find_label(lines, target_label) == Some(pcs.init_join_pc as nat),
                _ => false,
            }
            &&& wg_sym_subsumes(sym[pcs.init_bra_pc as int], sym[pcs.init_bra_pc as int + 1])
            &&& wg_sym_subsumes(sym[pcs.init_bra_pc as int], sym[pcs.init_join_pc as int])
            &&& wg_sym_subsumes(sym[pcs.init_fence_pc as int + 1], sym[pcs.init_join_pc as int])
            &&& lines[pcs.init_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceMbarrierInitReleaseCluster,
            })
            &&& sym[pcs.init_fence_pc as int + 1] == sym[pcs.init_fence_pc as int]
            &&& lines[pcs.init_join_pc as int] is Label
            &&& sym[pcs.bar_sync_pc as int] == sym[pcs.init_join_pc as int]
            &&& match lines[pcs.split_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pcs.split_bra_pc as int].p.len()
                        && sym[pcs.split_bra_pc as int].p[pred.id as int] == WgSymPred::IsProd
                        && spec_find_label(lines, target_label) == Some(pcs.cons_label_pc as nat),
                _ => false,
            }
            &&& match lines[pcs.prod_leader_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pcs.prod_leader_bra_pc as int].p.len()
                        && sym[pcs.prod_leader_bra_pc as int].p[pred.id as int]
                            == WgSymPred::IsLeader
                        && spec_find_label(lines, target_label)
                            == Some(pcs.prod_skip_label_pc as nat),
                _ => false,
            }
            &&& lines[pcs.prod_hdr_pc as int] is Label
            &&& wg_loop_entry_ok(sym[pcs.prod_hdr_pc as int - 1], sym[pcs.prod_hdr_pc as int], true)
            &&& sym[pcs.prod_hdr_pc as int + 1] == sym[pcs.prod_hdr_pc as int]
            &&& match lines[pcs.prod_cond_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pcs.prod_cond_bra_pc as int].p.len()
                        && sym[pcs.prod_cond_bra_pc as int].p[pred.id as int] == WgSymPred::KCond
                        && spec_find_label(lines, target_label)
                            == Some(pcs.prod_exit_label_pc as nat),
                _ => false,
            }
            &&& sym[pcs.prod_cond_bra_pc as int + 1] == sym[pcs.prod_cond_bra_pc as int]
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
                    && sym[pcs.prod_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity
                    && bp == pred && (pred.id as int) < sym[pcs.prod_wait_pc as int].p.len()
                    && spec_find_label(lines, target_label) == Some(pcs.prod_wait_label_pc as nat)
                    && sym[pcs.prod_wait_bra_pc as int] == WgSymFile {
                    p: sym[pcs.prod_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
                    ..sym[pcs.prod_wait_pc as int]
                } && wg_sym_subsumes(
                    sym[pcs.prod_wait_bra_pc as int],
                    sym[pcs.prod_wait_label_pc as int],
                ) && sym[pcs.prod_wait_bra_pc as int + 1] == sym[pcs.prod_wait_bra_pc as int],
                _ => false,
            }
            &&& sym[pcs.prod_tma_b_pc as int] == sym[pcs.prod_tma_a_pc as int]
            &&& sym[pcs.prod_tx_pc as int] == sym[pcs.prod_tma_a_pc as int]
            &&& sym[pcs.prod_tx_pc as int + 1] == sym[pcs.prod_tma_a_pc as int]
            &&& match lines[pcs.prod_tma_a_pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaLoadG2S {
                        map_id,
                        desc_rd,
                        dst_smem,
                        coords,
                        mbar: MbarTarget::AddrReg { addr },
                    },
                } => map_id == lay.a_map_id && coords@.len() == 2
                    && (desc_rd.id as int) < sym[pcs.prod_tma_a_pc as int].rd.len()
                    && sym[pcs.prod_tma_a_pc as int].rd[desc_rd.id as int]
                        == WgSymU64::TensorMap(lay.a_param_id)
                    && (dst_smem.id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
                    && sym[pcs.prod_tma_a_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
                    region: lay.arena_region,
                    slot_stride: lay.slot_stride,
                    wg_a_off: false,
                    const_off: 0,
                } && (coords@[0].id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
                    && sym[pcs.prod_tma_a_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK
                    && (coords@[1].id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
                    && sym[pcs.prod_tma_a_pc as int].r[coords@[1].id as int] == WgSymU32::MBase
                    && (addr.id as int) < sym[pcs.prod_tma_a_pc as int].r.len()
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
                } => map_id == lay.b_map_id && coords@.len() == 2
                    && (desc_rd.id as int) < sym[pcs.prod_tma_b_pc as int].rd.len()
                    && sym[pcs.prod_tma_b_pc as int].rd[desc_rd.id as int]
                        == WgSymU64::TensorMap(lay.b_param_id)
                    && (dst_smem.id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
                    && sym[pcs.prod_tma_b_pc as int].r[dst_smem.id as int] == WgSymU32::SmemAddr {
                    region: lay.arena_region,
                    slot_stride: lay.slot_stride,
                    wg_a_off: false,
                    const_off: lay.b_off,
                } && (coords@[0].id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
                    && sym[pcs.prod_tma_b_pc as int].r[coords@[0].id as int] == WgSymU32::LoopK
                    && (coords@[1].id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
                    && sym[pcs.prod_tma_b_pc as int].r[coords@[1].id as int] == WgSymU32::NBase
                    && (addr.id as int) < sym[pcs.prod_tma_b_pc as int].r.len()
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
            &&& match lines[pcs.prod_back_bra_pc as int] {
                FlatPtxLine::Branch { target_label } =>
                    spec_find_label(lines, target_label) == Some(pcs.prod_hdr_pc as nat),
                _ => false,
            }
            &&& wg_loop_backedge_ok(sym[pcs.prod_back_bra_pc as int], sym[pcs.prod_hdr_pc as int])
            &&& lines[pcs.prod_exit_label_pc as int] is Label
            &&& lines[pcs.prod_skip_label_pc as int] is Label
            &&& match lines[pcs.prod_done_bra_pc as int] {
                FlatPtxLine::Branch { target_label } =>
                    spec_find_label(lines, target_label) == Some(pcs.done_label_pc as nat),
                _ => false,
            }
            &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Warp)
            &&& !branch_controls_scope(lines, pcs.init_bra_pc as int, CollectiveScope::Warpgroup)
            &&& !branch_controls_scope(lines, pcs.split_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, pcs.prod_cond_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, pcs.prod_cond_bra_pc as int, CollectiveScope::Warp)
            &&& !branch_controls_scope(
                lines,
                pcs.prod_cond_bra_pc as int,
                CollectiveScope::Warpgroup,
            )
            &&& !branch_controls_scope(lines, pcs.prod_leader_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, pcs.prod_leader_bra_pc as int, CollectiveScope::Warp)
            &&& !branch_controls_scope(
                lines,
                pcs.prod_leader_bra_pc as int,
                CollectiveScope::Warpgroup,
            )
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
}

} // verus!
