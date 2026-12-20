//! Consumer mainloop and epilogue (`GlobalStore` / `TmaStoreS2g`) validity
//! predicate (`wg_cons_epi_valid`) for `wg_plan_valid`.
use super::plan_valid::*;
use super::sym::*;
use super::sym_step::*;
use super::{WgEpiloguePlan, WgPlan};
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Sub-predicate (4): Consumer WG `1..W` mainloop (`SetMaxNReg(inc)`, zero-init
/// accumulators, `wait_full`, `WgmmaFence`, `k_steps` `WgmmaMmaAsyncSsBf16`,
/// `Commit`/`Wait(0)`, `MbarrierArrive(empty)`) and epilogue (`GlobalStore` / `TmaStoreS2g`).
#[verifier::opaque]
pub open spec fn wg_cons_epi_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
) -> bool {
    let _ = (s, l);
    let lines = kernel_lines(p);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let sym = plan.sym_at@;
    let epi_off = wg_plan_epi_off(plan);
    let c_pid = wg_plan_c_param_id(plan);
    &&& lines[pcs.cons_label_pc as int] is Label
    &&& sym[pcs.cons_inc_pc as int] == sym[pcs.cons_label_pc as int]
    &&& lines[pcs.cons_inc_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true },
    })
    &&& sym[pcs.cons_inc_pc as int + 1] == sym[pcs.cons_inc_pc as int]
    &&& pcs.cons_acc_regs@.len() == lay.num_acc()
    &&& (forall|a: int, b: int|
        0 <= a < b < pcs.cons_acc_regs@.len() ==> pcs.cons_acc_regs@[a].id
            != pcs.cons_acc_regs@[b].id)
    &&& (forall|a: int|
        0 <= a < pcs.cons_acc_regs@.len() ==> (pcs.cons_acc_regs@[a].id as int)
            < p.reg_f_count as int)
    // Every accumulator register is zero-initialized before `cons_hdr_pc` and untouched by `MovF32` inside the loop.
    &&& (forall|a: int|
        #![trigger pcs.cons_acc_regs@[a]]
        0 <= a < pcs.cons_acc_regs@.len() ==> exists|zpc: int|
            (pcs.cons_inc_pc as int) < zpc < (pcs.cons_hdr_pc as int) && #[trigger] lines[zpc] == (
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: pcs.cons_acc_regs@[a],
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }))
    &&& (forall|pc: int|
        (pcs.cons_hdr_pc as int) <= pc < (pcs.done_label_pc as int) ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
            _ => true,
        })
    &&& pcs.cons_inc_pc + 1 < pcs.cons_hdr_pc
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.cons_inc_pc as int + 1,
        pcs.cons_hdr_pc as int - 1,
    )
    &&& match lines[pcs.cons_hdr_pc as int - 1] {
        FlatPtxLine::Inst { inst } => exists|pre_hdr: WgSymFile| #[trigger]
            wg_step_sym_inst(lay, epi_off, c_pid, sym[pcs.cons_hdr_pc as int - 1], inst, pre_hdr)
                && wg_loop_entry_ok(pre_hdr, sym[pcs.cons_hdr_pc as int], false),
        _ => false,
    }
    &&& lines[pcs.cons_hdr_pc as int] is Label
    &&& sym[pcs.cons_hdr_pc as int + 1] == sym[pcs.cons_hdr_pc as int]
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.cons_hdr_pc as int + 1,
        pcs.cons_cond_bra_pc as int,
    )
    &&& match lines[pcs.cons_cond_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[pcs.cons_cond_bra_pc as int].p.len()
            && sym[pcs.cons_cond_bra_pc as int].p[pred.id as int] == WgSymPred::KCond
            && spec_find_label(lines, target_label) == Some(pcs.cons_exit_label_pc as nat),
        _ => false,
    }
    &&& sym[pcs.cons_cond_bra_pc as int + 1] == sym[pcs.cons_cond_bra_pc as int]
    &&& wg_sym_subsumes(sym[pcs.cons_cond_bra_pc as int], sym[pcs.cons_exit_label_pc as int])
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.cons_cond_bra_pc as int + 1,
        pcs.cons_wait_label_pc as int,
    )
    &&& lines[pcs.cons_wait_label_pc as int] is Label
    &&& sym[pcs.cons_wait_pc as int] == sym[pcs.cons_wait_label_pc as int]
    &&& match (lines[pcs.cons_wait_pc as int], lines[pcs.cons_wait_bra_pc as int]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::AddrReg { addr },
                    parity: ParityOperand::Reg { reg: pr },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) => (addr.id as int) < sym[pcs.cons_wait_pc as int].r.len()
            && sym[pcs.cons_wait_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.full_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        } && (pr.id as int) < sym[pcs.cons_wait_pc as int].r.len()
            && sym[pcs.cons_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity && bp == pred
            && (pred.id as int) < sym[pcs.cons_wait_pc as int].p.len() && spec_find_label(
            lines,
            target_label,
        ) == Some(pcs.cons_wait_label_pc as nat) && sym[pcs.cons_wait_bra_pc as int] == WgSymFile {
            p: sym[pcs.cons_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
            ..sym[pcs.cons_wait_pc as int]
        } && wg_sym_subsumes(sym[pcs.cons_wait_bra_pc as int], sym[pcs.cons_wait_label_pc as int])
            && sym[pcs.cons_wait_bra_pc as int + 1] == sym[pcs.cons_wait_bra_pc as int],
        _ => false,
    }
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.cons_wait_bra_pc as int + 1,
        pcs.cons_wgmma_fence_pc as int,
    )
    &&& lines[pcs.cons_wgmma_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaFence,
    })
    &&& sym[pcs.cons_wgmma_fence_pc as int + 1] == sym[pcs.cons_wgmma_fence_pc as int]
    &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
    &&& (forall|ks: int|
        0 <= ks < pcs.cons_wgmma_pcs@.len() ==> {
            let wpc = (#[trigger] pcs.cons_wgmma_pcs@[ks]) as int;
            &&& (pcs.cons_wgmma_fence_pc as int) < wpc < (pcs.cons_commit_pc as int)
            &&& (ks > 0 ==> pcs.cons_wgmma_pcs@[ks - 1] < pcs.cons_wgmma_pcs@[ks])
            &&& sym[wpc + 1] == sym[wpc]
            &&& match lines[wpc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                        n_dim,
                        d_regs,
                        desc_a,
                        desc_b,
                        scale_d: true,
                        trans_a: false,
                        trans_b: false,
                    },
                } => n_dim == lay.tile_n && d_regs@ == pcs.cons_acc_regs@ && (desc_a.id as int)
                    < sym[wpc].rd.len() && sym[wpc].rd[desc_a.id as int] == WgSymU64::GmmaDesc {
                    is_b: false,
                    byte_delta: (32 * ks) as u32,
                } && (desc_b.id as int) < sym[wpc].rd.len() && sym[wpc].rd[desc_b.id as int]
                    == WgSymU64::GmmaDesc { is_b: true, byte_delta: (32 * ks) as u32 },
                _ => false,
            }
        })
    &&& (forall|pc: int|
        (pcs.cons_wgmma_fence_pc as int) < pc < (pcs.cons_commit_pc as int) && (forall|ks: int|
            0 <= ks < pcs.cons_wgmma_pcs@.len() ==> pcs.cons_wgmma_pcs@[ks] as int != pc)
            ==> match #[trigger] lines[pc] {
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
    &&& lines[pcs.cons_commit_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaCommitGroup,
    })
    &&& sym[pcs.cons_wgmma_wait_pc as int] == sym[pcs.cons_commit_pc as int]
    &&& lines[pcs.cons_wgmma_wait_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    })
    &&& sym[pcs.cons_arr_empty_pc as int] == sym[pcs.cons_wgmma_wait_pc as int]
    &&& match lines[pcs.cons_arr_empty_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } },
        } => (addr.id as int) < sym[pcs.cons_arr_empty_pc as int].r.len()
            && sym[pcs.cons_arr_empty_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
            region: lay.empty_region,
            slot_stride: 8,
            wg_a_off: false,
            const_off: 0,
        },
        _ => false,
    }
    &&& sym[pcs.cons_arr_empty_pc as int + 1] == sym[pcs.cons_arr_empty_pc as int]
    &&& wg_pure_range_ok(
        lay,
        epi_off,
        c_pid,
        lines,
        sym,
        pcs.cons_arr_empty_pc as int + 1,
        pcs.cons_back_bra_pc as int,
    )
    &&& match lines[pcs.cons_back_bra_pc as int] {
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            pcs.cons_hdr_pc as nat,
        ),
        _ => false,
    }
    &&& wg_loop_backedge_ok(sym[pcs.cons_back_bra_pc as int], sym[pcs.cons_hdr_pc as int])
    &&& lines[pcs.cons_exit_label_pc as int] is Label
    &&& sym[pcs.cons_exit_label_pc as int + 1] == sym[pcs.cons_exit_label_pc as int]
    &&& !branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Block)
    &&& match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => {
            &&& stores@.len() == lay.num_acc()
            &&& (forall|k: int|
                0 <= k < stores@.len() ==> {
                    let st = #[trigger] stores@[k];
                    &&& (pcs.cons_exit_label_pc as int) < (st.pc as int) < (
                    pcs.done_label_pc as int)
                    &&& (k > 0 ==> stores@[k - 1].pc < st.pc)
                    &&& st.acc_idx == k as u32 && st.val_f == pcs.cons_acc_regs@[k]
                    &&& st.row_off == (8 * ((k % 4) / 2)) as u32
                    &&& st.col_off == (8 * (k / 4) + (k % 2)) as u32
                    &&& (st.addr_rd.id as int) < sym[st.pc as int].rd.len()
                    &&& sym[st.pc as int].rd[st.addr_rd.id as int] == WgSymU64::OutAddr {
                        row_off: st.row_off,
                        col_off: st.col_off,
                        elem_bytes: lay.elem_bytes(),
                    }
                    &&& sym[st.pc as int + 1] == sym[st.pc as int]
                    &&& match lines[st.pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                        } => lay.out_dtype is F32 && addr_rd == st.addr_rd && val_f == st.val_f,
                        FlatPtxLine::Inst {
                            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, .. },
                        } => lay.out_dtype is Bf16 && addr_rd == st.addr_rd && val_f == st.val_f,
                        _ => false,
                    }
                })
            &&& (forall|pc: int|
                (pcs.cons_exit_label_pc as int) < pc < (pcs.done_label_pc as int) && (forall|k: int|

                    0 <= k < stores@.len() ==> stores@[k].pc as int != pc)
                    ==> match #[trigger] lines[pc] {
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
        },
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_bar_init_pc,
            epi_swizzle,
            c_map_id,
            c_param_id,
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
            &&& (pcs.init_bra_pc as int) < (epi_bar_init_pc as int) < (pcs.init_fence_pc as int)
            &&& !wg_is_ring_init_pc(plan, epi_bar_init_pc as int)
            &&& lines[epi_bar_init_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::StaticRegion { region_id: epi_bar_region },
                    expected_arrivals: lay.cons_threads() as u32,
                },
            })
            &&& sym[epi_bar_init_pc as int + 1] == sym[epi_bar_init_pc as int]
            &&& (pcs.cons_exit_label_pc as int) < (fence_pc as int)
            &&& fence_pc + 1 == arr_pc && arr_pc + 1 == wait_label_pc
            &&& wait_label_pc + 1 == wait_pc && wait_pc + 1 == wait_bra_pc
            &&& wait_bra_pc < leader_bra_pc && leader_bra_pc + 1 == s2g_pc
            &&& s2g_pc + 1 == commit_pc && commit_pc + 1 == bulk_wait_pc
            &&& bulk_wait_pc + 1 == skip_label_pc && skip_label_pc + 1 == pcs.done_label_pc
            &&& stmatrix_sites@.len() == lay.num_acc() / 8
            &&& (forall|ch: int|
                0 <= ch < stmatrix_sites@.len() ==> {
                    let sm = #[trigger] stmatrix_sites@[ch];
                    &&& (pcs.cons_exit_label_pc as int) < (sm.pc as int) < (fence_pc as int)
                    &&& (ch > 0 ==> stmatrix_sites@[ch - 1].pc < sm.pc)
                    &&& sm.chunk == ch as u32
                    &&& (sm.addr_r.id as int) < sym[sm.pc as int].r.len()
                    &&& sym[sm.pc as int].r[sm.addr_r.id as int] == WgSymU32::EpiSwzAddr {
                        col_off: (32 * ch) as u32,
                        swizzle: epi_swizzle,
                    }
                    &&& (forall|j: int|
                        0 <= j < 4 ==> (sm.vals[j].id as int) < sym[sm.pc as int].r.len()
                            && sym[sm.pc as int].r[sm.vals[j].id as int] == WgSymU32::PackedBf16 {
                            lo_acc: (8 * ch + 2 * j) as u32,
                            hi_acc: (8 * ch + 2 * j + 1) as u32,
                        })
                    &&& lines[sm.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::StMatrixX4B16 {
                            addr_r: sm.addr_r,
                            vals_r4: sm.vals,
                            trans: false,
                        },
                    })
                    &&& sym[sm.pc as int + 1] == sym[sm.pc as int]
                })
            &&& (forall|pc: int|
                (pcs.cons_exit_label_pc as int) < pc < (fence_pc as int) && (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as int != pc)
                    ==> match #[trigger] lines[pc] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f },
                    } => (dst_r.id as int) < sym[pc].r.len() && exists|k: int|
                        #![trigger pcs.cons_acc_regs@[2 * k]]
                        0 <= 2 * k + 1 < pcs.cons_acc_regs@.len() && pcs.cons_acc_regs@[2 * k]
                            == lo_f && pcs.cons_acc_regs@[2 * k + 1] == hi_f && sym[pc + 1]
                            == WgSymFile {
                            r: sym[pc].r.update(
                                dst_r.id as int,
                                WgSymU32::PackedBf16 {
                                    lo_acc: (2 * k) as u32,
                                    hi_acc: (2 * k + 1) as u32,
                                },
                            ),
                            ..sym[pc]
                        },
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
            &&& lines[fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
            &&& sym[arr_pc as int] == sym[fence_pc as int]
            &&& lines[arr_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive {
                    target: MbarTarget::StaticRegion { region_id: epi_bar_region },
                },
            })
            &&& sym[wait_label_pc as int] == sym[arr_pc as int]
            &&& lines[wait_label_pc as int] is Label && sym[wait_pc as int]
                == sym[wait_label_pc as int]
            &&& match (lines[wait_pc as int], lines[wait_bra_pc as int]) {
                (
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierWaitParity {
                            target: MbarTarget::StaticRegion { region_id },
                            parity: ParityOperand::Imm { val: 0 },
                            pred,
                        },
                    },
                    FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
                ) => region_id == epi_bar_region && bp == pred && (pred.id as int)
                    < sym[wait_pc as int].p.len() && spec_find_label(lines, target_label) == Some(
                    wait_label_pc as nat,
                ) && sym[wait_bra_pc as int] == WgSymFile {
                    p: sym[wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
                    ..sym[wait_pc as int]
                } && wg_sym_subsumes(sym[wait_bra_pc as int], sym[wait_label_pc as int])
                    && sym[wait_bra_pc as int + 1] == sym[wait_bra_pc as int],
                _ => false,
            }
            &&& wg_pure_range_ok(
                lay,
                epi_off,
                c_pid,
                lines,
                sym,
                wait_bra_pc as int + 1,
                leader_bra_pc as int,
            )
            &&& match lines[leader_bra_pc as int] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                    < sym[leader_bra_pc as int].p.len()
                    && sym[leader_bra_pc as int].p[pred.id as int] == WgSymPred::IsConsLeader
                    && spec_find_label(lines, target_label) == Some(skip_label_pc as nat),
                _ => false,
            }
            &&& sym[s2g_pc as int] == sym[leader_bra_pc as int]
            &&& sym[commit_pc as int] == sym[s2g_pc as int]
            &&& sym[bulk_wait_pc as int] == sym[commit_pc as int]
            &&& sym[skip_label_pc as int] == sym[bulk_wait_pc as int]
            &&& match lines[s2g_pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
                } => map_id == c_map_id && coords@.len() == 2 && (desc_rd.id as int)
                    < sym[s2g_pc as int].rd.len() && sym[s2g_pc as int].rd[desc_rd.id as int]
                    == WgSymU64::TensorMap(c_param_id) && (coords@[0].id as int)
                    < sym[s2g_pc as int].r.len() && sym[s2g_pc as int].r[coords@[0].id as int]
                    == WgSymU32::NBase && (coords@[1].id as int) < sym[s2g_pc as int].r.len()
                    && sym[s2g_pc as int].r[coords@[1].id as int] == WgSymU32::MBase && (
                src_smem.id as int) < sym[s2g_pc as int].r.len()
                    && sym[s2g_pc as int].r[src_smem.id as int] == WgSymU32::SmemAddr {
                    region: lay.arena_region,
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: epi_off,
                },
                _ => false,
            }
            &&& lines[commit_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
            &&& lines[bulk_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })
            &&& lines[skip_label_pc as int] is Label
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Block)
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Warp)
            &&& !branch_controls_scope(lines, leader_bra_pc as int, CollectiveScope::Warpgroup)
        },
    }
}

} // verus!
