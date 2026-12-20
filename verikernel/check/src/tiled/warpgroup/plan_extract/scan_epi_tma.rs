//! Verified symbolic scanner for Consumer WG `1..W` `TmaStoreS2g` epilogue
//! (`CvtRnBf16x2F32` + `StMatrixX4B16` + `epi_bar` + `TmaStoreS2G` + `BulkWaitGroup`).
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::WgEpiloguePlan;
use super::helpers::*;
use super::prescan::*;
use super::scan_epi::*;
use super::scan_epi_tma_st::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

fn check_epi_tma_pcs_ordered(r: &RawWgSkeleton, et: &RawEpiTma) -> (ok: bool)
    ensures
        ok == (r.cons_exit_label_pc < et.fence_pc && et.fence_pc + 1 == et.arr_pc && et.arr_pc + 1
            == et.wait_label_pc && et.wait_label_pc + 1 == et.wait_pc && et.wait_pc + 1
            == et.wait_bra_pc && et.wait_bra_pc < et.leader_bra_pc && et.leader_bra_pc + 1
            == et.s2g_pc && et.s2g_pc + 1 == et.commit_pc && et.commit_pc + 1 == et.bulk_wait_pc
            && et.bulk_wait_pc + 1 == et.skip_label_pc && et.skip_label_pc + 1 == r.done_label_pc),
{
    let inc = r.cons_exit_label_pc < et.fence_pc && et.fence_pc < et.arr_pc && et.arr_pc
        < et.wait_label_pc && et.wait_label_pc < et.wait_pc && et.wait_pc < et.wait_bra_pc
        && et.wait_bra_pc < et.leader_bra_pc && et.leader_bra_pc < et.s2g_pc && et.s2g_pc
        < et.commit_pc && et.commit_pc < et.bulk_wait_pc && et.bulk_wait_pc < et.skip_label_pc
        && et.skip_label_pc < r.done_label_pc;
    if !inc {
        return false;
    }
    et.fence_pc + 1 == et.arr_pc && et.arr_pc + 1 == et.wait_label_pc && et.wait_label_pc + 1
        == et.wait_pc && et.wait_pc + 1 == et.wait_bra_pc && et.leader_bra_pc + 1 == et.s2g_pc
        && et.s2g_pc + 1 == et.commit_pc && et.commit_pc + 1 == et.bulk_wait_pc && et.bulk_wait_pc
        + 1 == et.skip_label_pc && et.skip_label_pc + 1 == r.done_label_pc
}

proof fn lemma_finish_epi_tma(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r_et: (RawWgSkeleton, RawEpiTma),
    acc_epi: (Seq<RegF32>, WgEpiloguePlan),
    syms_spre: (Seq<ExecWgSymFile>, Seq<ExecWgSymFile>),
)
    requires
        raw_pcs_ordered(r_et.0, lines.len()),
        r_et.0.epi_tma == Some(r_et.1),
        r_et.0.cons_exit_label_pc + 1 < r_et.1.fence_pc,
        r_et.1.fence_pc + 1 == r_et.1.arr_pc && r_et.1.arr_pc + 1 == r_et.1.wait_label_pc,
        r_et.1.wait_label_pc + 1 == r_et.1.wait_pc && r_et.1.wait_pc + 1 == r_et.1.wait_bra_pc,
        r_et.1.wait_bra_pc < r_et.1.leader_bra_pc && r_et.1.leader_bra_pc + 1 == r_et.1.s2g_pc,
        r_et.1.s2g_pc + 1 == r_et.1.commit_pc && r_et.1.commit_pc + 1 == r_et.1.bulk_wait_pc,
        r_et.1.bulk_wait_pc + 1 == r_et.1.skip_label_pc && r_et.1.skip_label_pc + 1
            == r_et.0.done_label_pc,
        syms_spre.0.len() == lines.len() && syms_spre.1.len() == r_et.1.fence_pc as nat,
        forall|k: int|
            0 <= k < r_et.1.fence_pc as int ==> #[trigger] syms_spre.0[k] == syms_spre.1[k],
        forall|pc: int|
            (r_et.0.cons_exit_label_pc as int) < pc < lines.len() ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms_spre.0[pc],
            ),
        syms_spre.0[r_et.0.cons_exit_label_pc as int + 1]@
            == syms_spre.0[r_et.0.cons_exit_label_pc as int]@,
        match acc_epi.1 {
            WgEpiloguePlan::TmaStoreS2g {
                epi_bar_region,
                epi_bar_init_pc,
                epi_off,
                epi_bytes,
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
            } => RawEpiTma {
                epi_bar_region,
                epi_bar_init_pc,
                epi_off,
                epi_bytes,
                epi_swizzle,
                c_map_id,
                c_param_id,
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
            } == r_et.1 && stmatrix_block_ok(
                ctx,
                lines,
                r_et,
                (acc_epi.0, stmatrix_sites@),
                syms_spre.1,
                syms_spre.0[fence_pc as int]@,
            ),
            _ => false,
        },
        lines[r_et.1.fence_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
        syms_spre.0[r_et.1.arr_pc as int]@ == syms_spre.0[r_et.1.fence_pc as int]@,
        lines[r_et.1.arr_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive {
                target: MbarTarget::StaticRegion { region_id: r_et.1.epi_bar_region },
            },
        }),
        syms_spre.0[r_et.1.wait_label_pc as int]@ == syms_spre.0[r_et.1.arr_pc as int]@,
        lines[r_et.1.wait_label_pc as int] is Label && syms_spre.0[r_et.1.wait_pc as int]@
            == syms_spre.0[r_et.1.wait_label_pc as int]@,
        match (lines[r_et.1.wait_pc as int], lines[r_et.1.wait_bra_pc as int]) {
            (
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierWaitParity {
                        target: MbarTarget::StaticRegion { region_id },
                        parity: ParityOperand::Imm { val: 0 },
                        pred,
                    },
                },
                FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
            ) => region_id == r_et.1.epi_bar_region && bp == pred && (pred.id as int)
                < syms_spre.0[r_et.1.wait_pc as int]@.p.len() && spec_find_label(
                lines,
                target_label,
            ) == Some(r_et.1.wait_label_pc as nat) && syms_spre.0[r_et.1.wait_bra_pc as int]@
                == WgSymFile {
                p: syms_spre.0[r_et.1.wait_pc as int]@.p.update(
                    pred.id as int,
                    WgSymPred::WaitReady,
                ),
                ..syms_spre.0[r_et.1.wait_pc as int]@
            } && wg_sym_subsumes(
                syms_spre.0[r_et.1.wait_bra_pc as int]@,
                syms_spre.0[r_et.1.wait_label_pc as int]@,
            ) && syms_spre.0[r_et.1.wait_bra_pc as int + 1]@
                == syms_spre.0[r_et.1.wait_bra_pc as int]@,
            _ => false,
        },
        wg_pure_range_ok(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            lines,
            sym_vec_view(syms_spre.0),
            r_et.1.wait_bra_pc as int + 1,
            r_et.1.leader_bra_pc as int,
        ),
        match lines[r_et.1.leader_bra_pc as int] {
            FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                < syms_spre.0[r_et.1.leader_bra_pc as int]@.p.len()
                && syms_spre.0[r_et.1.leader_bra_pc as int]@.p[pred.id as int]
                == WgSymPred::IsConsLeader && spec_find_label(lines, target_label) == Some(
                r_et.1.skip_label_pc as nat,
            ),
            _ => false,
        },
        syms_spre.0[r_et.1.s2g_pc as int]@ == syms_spre.0[r_et.1.leader_bra_pc as int]@,
        syms_spre.0[r_et.1.commit_pc as int]@ == syms_spre.0[r_et.1.s2g_pc as int]@,
        syms_spre.0[r_et.1.bulk_wait_pc as int]@ == syms_spre.0[r_et.1.commit_pc as int]@,
        syms_spre.0[r_et.1.skip_label_pc as int]@ == syms_spre.0[r_et.1.bulk_wait_pc as int]@,
        match lines[r_et.1.s2g_pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
            } => map_id == r_et.1.c_map_id && coords@.len() == 2 && (desc_rd.id as int)
                < syms_spre.0[r_et.1.s2g_pc as int]@.rd.len()
                && syms_spre.0[r_et.1.s2g_pc as int]@.rd[desc_rd.id as int] == WgSymU64::TensorMap(
                r_et.1.c_param_id,
            ) && (coords@[0].id as int) < syms_spre.0[r_et.1.s2g_pc as int]@.r.len()
                && syms_spre.0[r_et.1.s2g_pc as int]@.r[coords@[0].id as int] == WgSymU32::NBase
                && (coords@[1].id as int) < syms_spre.0[r_et.1.s2g_pc as int]@.r.len()
                && syms_spre.0[r_et.1.s2g_pc as int]@.r[coords@[1].id as int] == WgSymU32::MBase
                && (src_smem.id as int) < syms_spre.0[r_et.1.s2g_pc as int]@.r.len()
                && syms_spre.0[r_et.1.s2g_pc as int]@.r[src_smem.id as int] == WgSymU32::SmemAddr {
                region: ctx.lay.arena_region,
                slot_stride: 0,
                wg_a_off: false,
                const_off: r_et.1.epi_off,
            },
            _ => false,
        },
        lines[r_et.1.commit_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup }),
        lines[r_et.1.bulk_wait_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
        }),
        lines[r_et.1.skip_label_pc as int] is Label,
        !branch_controls_scope(lines, r_et.1.leader_bra_pc as int, CollectiveScope::Block),
        !branch_controls_scope(lines, r_et.1.leader_bra_pc as int, CollectiveScope::Warp),
        !branch_controls_scope(lines, r_et.1.leader_bra_pc as int, CollectiveScope::Warpgroup),
    ensures
        cons_epi_ok(ctx, p, lines, r_et.0, sym_vec_view(syms_spre.0), acc_epi),
{
    reveal(stmatrix_block_ok);
    reveal(epi_tma_non_st_ok);
    reveal(cons_epi_ok);
}

/// Verified scanner for Consumer WG `1..W` `TmaStoreS2g` epilogue.
pub(super) fn scan_tma_s2g_epilogue(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
    syms: &mut Vec<ExecWgSymFile>,
    acc_regs: &Vec<RegF32>,
) -> (out: Option<WgEpiloguePlan>)
    requires
        scan_ctx_wf(ctx),
        raw_pcs_ordered(*r, lines@.len()),
        r.epi_tma is Some,
        old(syms)@.len() == r.cons_exit_label_pc as nat + 1,
        exec_sym_dims_wf(ctx, p, old(syms)@[r.cons_exit_label_pc as int]),
        acc_regs@.len() == ctx.lay.num_acc(),
    ensures
        out is Some ==> {
            &&& final(syms)@.len() == lines@.len()
            &&& (forall|k: int|
                0 <= k <= r.cons_exit_label_pc as int ==> #[trigger] final(syms)@[k] == old(
                    syms,
                )@[k])
            &&& epi_matches_raw(r.epi_tma, out->Some_0)
            &&& cons_epi_ok(
                ctx,
                p,
                lines@,
                *r,
                sym_vec_view(final(syms)@),
                (acc_regs@, out->Some_0),
            )
        },
{
    let lay = ctx.lay;
    let Some(et) = r.epi_tma else {
        return None;
    };
    if !check_epi_tma_pcs_ordered(r, &et) {
        return None;
    }
    let (stmatrix_sites, cur) = scan_stmatrix_block(ctx, p, lines, r, syms, acc_regs)?;
    let ghost s_pre = syms@;
    if !matches!(lines[et.fence_pc], FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta }) {
        return None;
    }
    match &lines[et.arr_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::StaticRegion { region_id } },
        } if *region_id == et.epi_bar_region => {},
        _ => return None,
    }
    if !matches!(lines[et.wait_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let wait_pred = match (&lines[et.wait_pc], &lines[et.wait_bra_pc]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: MbarTarget::StaticRegion { region_id },
                    parity: ParityOperand::Imm { val: 0 },
                    pred,
                },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label },
        ) if *region_id == et.epi_bar_region && bp.id == pred.id && (pred.id as usize) < cur.p.len()
            && exec_find_label(lines, *target_label) == Some(et.wait_label_pc) => *pred,
        _ => return None,
    };
    let after_wait = exec_set_wait_ready(ctx, p, &cur, wait_pred);
    if !exec_sym_subsumes(&after_wait, &cur) {
        return None;
    }
    syms.push(cur.clone_file());
    syms.push(cur.clone_file());
    syms.push(cur.clone_file());
    syms.push(cur);
    syms.push(after_wait.clone_file());
    let at_ldr = exec_step_pure_range(
        ctx,
        p,
        lines,
        syms,
        after_wait,
        (et.wait_bra_pc + 1, et.leader_bra_pc),
    )?;
    match &lines[et.leader_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= at_ldr.p.len() || !sym_pred_eq(
                at_ldr.p[pred.id as usize],
                WgSymPred::IsConsLeader,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(et.skip_label_pc) {
                return None;
            }
        },
        _ => return None,
    }
    match &lines[et.s2g_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem },
        } => {
            let want_e = WgSymU32::SmemAddr {
                region: lay.arena_region,
                slot_stride: 0,
                wg_a_off: false,
                const_off: et.epi_off,
            };
            if *map_id != et.c_map_id || coords.len() != 2 {
                return None;
            }
            if (desc_rd.id as usize) >= at_ldr.rd.len() || !sym_u64_eq(
                at_ldr.rd[desc_rd.id as usize],
                WgSymU64::TensorMap(et.c_param_id),
            ) {
                return None;
            }
            if (coords[0].id as usize) >= at_ldr.r.len() || !sym_u32_eq(
                at_ldr.r[coords[0].id as usize],
                WgSymU32::NBase,
            ) {
                return None;
            }
            if (coords[1].id as usize) >= at_ldr.r.len() || !sym_u32_eq(
                at_ldr.r[coords[1].id as usize],
                WgSymU32::MBase,
            ) {
                return None;
            }
            if (src_smem.id as usize) >= at_ldr.r.len() || !sym_u32_eq(
                at_ldr.r[src_smem.id as usize],
                want_e,
            ) {
                return None;
            }
        },
        _ => return None,
    }
    if !matches!(lines[et.commit_pc], FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup }) {
        return None;
    }
    if !matches!(lines[et.bulk_wait_pc], FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false } }) {
        return None;
    }
    if !matches!(lines[et.skip_label_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    if !exec_check_no_scope(lines, et.leader_bra_pc, CollectiveScope::Block)
        || !exec_check_no_scope(lines, et.leader_bra_pc, CollectiveScope::Warp)
        || !exec_check_no_scope(lines, et.leader_bra_pc, CollectiveScope::Warpgroup) {
        return None;
    }
    syms.push(at_ldr.clone_file());
    let ghost s_ldr = syms@;
    proof {
        lemma_close_range(ctx, lines@, s_ldr, (et.wait_bra_pc as int + 1, et.leader_bra_pc as int));
    }
    syms.push(at_ldr.clone_file());
    syms.push(at_ldr.clone_file());
    syms.push(at_ldr.clone_file());
    syms.push(at_ldr.clone_file());
    syms.push(at_ldr.clone_file());
    syms.push(at_ldr);
    let epi = WgEpiloguePlan::TmaStoreS2g {
        epi_bar_region: et.epi_bar_region,
        epi_bar_init_pc: et.epi_bar_init_pc,
        epi_off: et.epi_off,
        epi_bytes: et.epi_bytes,
        epi_swizzle: et.epi_swizzle,
        c_map_id: et.c_map_id,
        c_param_id: et.c_param_id,
        stmatrix_sites,
        fence_pc: et.fence_pc,
        arr_pc: et.arr_pc,
        wait_label_pc: et.wait_label_pc,
        wait_pc: et.wait_pc,
        wait_bra_pc: et.wait_bra_pc,
        leader_bra_pc: et.leader_bra_pc,
        s2g_pc: et.s2g_pc,
        commit_pc: et.commit_pc,
        bulk_wait_pc: et.bulk_wait_pc,
        skip_label_pc: et.skip_label_pc,
    };
    proof {
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            s_ldr,
            syms@,
            (et.wait_bra_pc as int + 1, et.leader_bra_pc as int),
        );
        assert(forall|k: int| 0 <= k < et.fence_pc as int ==> #[trigger] syms@[k] == s_pre[k]);
        assert(forall|k: int|
            0 <= k <= et.leader_bra_pc as int ==> #[trigger] syms@[k] == s_ldr[k]);
        assert(forall|pc: int|
            (r.cons_exit_label_pc as int) < pc < lines@.len() ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms@[pc],
            ));
        lemma_finish_epi_tma(ctx, p, lines@, (*r, et), (acc_regs@, epi), (syms@, s_pre));
    }
    Some(epi)
}

} // verus!
