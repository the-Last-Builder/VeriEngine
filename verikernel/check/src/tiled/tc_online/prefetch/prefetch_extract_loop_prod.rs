//! Verified executable extractor for the in-loop producer prefetch block
//! `[loop_br_pc + 1 .. outer_join_pc + 1)`.
use super::prefetch_extract_init::*;
use super::prefetch_extract_scan::*;
use super::prefetch_extract_tma::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Opaque postcondition bundle for `pf_extract_loop_prod`.
#[verifier::opaque]
pub open spec fn pf_loop_prod_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    pr: PfLoopProdSites,
    start: usize,
    cur_after: PfSymFile,
) -> bool {
    &&& start <= pr.outer_br_pc && pr.inner_br_pc == pr.outer_br_pc + 1
    &&& pr.inner_br_pc < pr.wait_empty_lbl_pc && pr.wait_empty_pc == pr.wait_empty_lbl_pc + 1
    &&& pr.wait_empty_pc + 1 < pr.a_pc < pr.b_pc < pr.expect_pc < pr.inner_join_pc
    &&& pr.outer_join_pc == pr.inner_join_pc + 1
    &&& (forall|pc: int|
        start <= pc < pr.outer_br_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (pr.outer_pred.id as int) < sa[pr.outer_br_pc as int].p@.len()
    &&& sa[pr.outer_br_pc as int].p@[pr.outer_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, pr.outer_br_pc as int, pr.outer_pred, pr.outer_join_pc as int)
    &&& pf_sym_subsumes(sa[pr.outer_br_pc as int], sa[pr.inner_br_pc as int])
    &&& pf_sym_subsumes(sa[pr.outer_br_pc as int], sa[pr.outer_join_pc as int])
    &&& (pr.inner_pred.id as int) < sa[pr.inner_br_pc as int].p@.len()
    &&& sa[pr.inner_br_pc as int].p@[pr.inner_pred.id as int] == PfSymPred::HasMore
    &&& pf_branch_if_neg(lines, pr.inner_br_pc as int, pr.inner_pred, pr.inner_join_pc as int)
    &&& pf_sym_subsumes(sa[pr.inner_br_pc as int], sa[pr.inner_br_pc as int + 1])
    &&& pf_sym_subsumes(sa[pr.inner_br_pc as int], sa[pr.inner_join_pc as int])
    &&& (forall|pc: int|
        pr.inner_br_pc < pc < pr.wait_empty_lbl_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (exists|lbl: u32|
        lines[pr.wait_empty_lbl_pc as int] == (FlatPtxLine::Label { id: lbl }) && spec_find_label(
            lines,
            lbl,
        ) == Some(pr.wait_empty_lbl_pc as nat) && lines[pr.wait_empty_lbl_pc as int + 2] == (
        FlatPtxLine::BranchIf { pred: pr.wait_empty_pred, negated: true, target_label: lbl }))
    &&& lines[pr.wait_empty_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity {
            target: pr.wait_empty_target,
            parity: pr.wait_empty_par,
            pred: pr.wait_empty_pred,
        },
    })
    &&& (pr.wait_empty_pred.id as int) < sa[pr.wait_empty_pc as int].p@.len()
    &&& pf_sym_subsumes(sa[pr.wait_empty_lbl_pc as int], sa[pr.wait_empty_pc as int])
    &&& (forall|i: int|
        0 <= i < sa[pr.wait_empty_pc as int].r@.len() ==> (#[trigger] sa[pr.wait_empty_pc as int
            + 1].r@[i]) == sa[pr.wait_empty_pc as int].r@[i])
    &&& (forall|i: int|
        0 <= i < sa[pr.wait_empty_pc as int].rd@.len() ==> (#[trigger] sa[pr.wait_empty_pc as int
            + 1].rd@[i]) == sa[pr.wait_empty_pc as int].rd@[i])
    &&& (forall|i: int|
        0 <= i < sa[pr.wait_empty_pc as int].f@.len() ==> (#[trigger] sa[pr.wait_empty_pc as int
            + 1].f@[i]) == sa[pr.wait_empty_pc as int].f@[i])
    &&& (forall|i: int|
        0 <= i < sa[pr.wait_empty_pc as int].p@.len() ==> (#[trigger] sa[pr.wait_empty_pc as int
            + 1].p@[i]) == if i == pr.wait_empty_pred.id as int {
            PfSymPred::Unknown
        } else {
            sa[pr.wait_empty_pc as int].p@[i]
        })
    &&& pf_sym_subsumes(sa[pr.wait_empty_pc as int + 1], sa[pr.wait_empty_lbl_pc as int])
    &&& pf_sym_subsumes(sa[pr.wait_empty_pc as int + 1], sa[pr.wait_empty_pc as int + 2])
    &&& pf_mbar_matches(
        sa[pr.wait_empty_pc as int],
        pr.wait_empty_target,
        lay.empty_region,
        2,
        8,
        0,
    )
    &&& (pr.wait_empty_par matches ParityOperand::Reg { reg } && (reg.id as int)
        < sa[pr.wait_empty_pc as int].r@.len() && sa[pr.wait_empty_pc as int].r@[reg.id as int]
        == PfSymU32::PPar)
    &&& (forall|pc: int|
        pr.wait_empty_pc + 1 < pc < pr.a_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (lines[pr.a_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == lay.a_map_id && desc_rd == pr.a_desc && dst_smem == pr.a_dst && coords@ == seq![
        pr.a_c0,
        pr.a_c1,
    ] && mbar == pr.full_target)
    &&& (lines[pr.b_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
    } && map_id == lay.b_map_id && desc_rd == pr.b_desc && dst_smem == pr.b_dst && coords@ == seq![
        pr.b_c0,
        pr.b_c1,
    ] && mbar == pr.full_target)
    &&& lines[pr.expect_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArriveExpectTx { target: pr.full_target, tx_bytes: lay.tx_bytes },
    })
    &&& sa[pr.a_pc as int].rd@[pr.a_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.a_param_id,
        map_id: lay.a_map_id,
    })
    &&& sa[pr.a_pc as int].r@[pr.a_dst.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 2,
        stride: lay.slot_stride,
        off: 0,
    })
    &&& sa[pr.a_pc as int].r@[pr.a_c0.id as int] == PfSymU32::LoopKProd
    &&& sa[pr.a_pc as int].r@[pr.a_c1.id as int] == PfSymU32::MBase(lay.tile_m)
    &&& pf_mbar_matches(sa[pr.a_pc as int], pr.full_target, lay.full_region, 2, 8, 0)
    &&& sa[pr.b_pc as int].rd@[pr.b_desc.id as int] == (PfSymU64::TmaDesc {
        param_id: lay.b_param_id,
        map_id: lay.b_map_id,
    })
    &&& sa[pr.b_pc as int].r@[pr.b_dst.id as int] == (PfSymU32::SmemAddr {
        region: lay.arena_region,
        slot_kind: 2,
        stride: lay.slot_stride,
        off: lay.b_off,
    })
    &&& sa[pr.b_pc as int].r@[pr.b_c0.id as int] == PfSymU32::LoopKProd
    &&& sa[pr.b_pc as int].r@[pr.b_c1.id as int] == (PfSymU32::NBasePlus {
        tile_n: lay.tile_n,
        off: 0,
    })
    &&& pf_mbar_matches(sa[pr.b_pc as int], pr.full_target, lay.full_region, 2, 8, 0)
    &&& pf_mbar_matches(sa[pr.expect_pc as int], pr.full_target, lay.full_region, 2, 8, 0)
    &&& pf_sym_subsumes(sa[pr.a_pc as int], sa[pr.a_pc as int + 1])
    &&& (forall|pc: int|
        pr.a_pc < pc < pr.b_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& pf_sym_subsumes(sa[pr.b_pc as int], sa[pr.b_pc as int + 1])
    &&& (forall|pc: int|
        pr.b_pc < pc < pr.expect_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& pf_sym_subsumes(sa[pr.expect_pc as int], sa[pr.expect_pc as int + 1])
    &&& (forall|pc: int|
        pr.expect_pc < pc <= pr.outer_join_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            if pc == pr.outer_join_pc {
                cur_after
            } else {
                sa[pc + 1]
            },
        ))
}

/// Extract producer block `[start .. outer_join_pc + 1)` inside the K-loop.
pub(super) fn pf_extract_loop_prod(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
    lim: usize,
) -> (out: Option<(PfLoopProdSites, PfSymFile)>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let (pr, cur_after) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= pr.outer_br_pc && pr.inner_br_pc == pr.outer_br_pc + 1
            &&& pr.inner_br_pc < pr.wait_empty_lbl_pc && pr.wait_empty_pc == pr.wait_empty_lbl_pc
                + 1
            &&& pr.wait_empty_pc + 1 < pr.a_pc < pr.b_pc < pr.expect_pc < pr.inner_join_pc
            &&& pr.outer_join_pc == pr.inner_join_pc + 1 && pr.outer_join_pc + 1 < lim
            &&& sa.len() == pr.outer_join_pc + 1
            &&& pf_sym_dims_ok(cur_after, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                start <= k <= pr.outer_join_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_loop_prod_ok(l, *lay, *env, lines@, sa, pr, start, cur_after)
        },
{
    let (outer_br_pc, outer_pred, outer_join_pc, cur_outer) = pf_step_until_branch_if(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_in,
        start,
    )?;
    if outer_join_pc >= lim - 1 || outer_join_pc <= outer_br_pc || outer_join_pc - outer_br_pc < 8
        || (outer_pred.id as usize) >= cur_outer.p.len() || !eq_pf_pred(
        cur_outer.p[outer_pred.id as usize],
        PfSymPred::IsLeader,
    ) {
        return None;
    }
    let inner_br_pc = outer_br_pc + 1;
    let (inner_pred, inner_lbl) = match lines[inner_br_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred, target_label),
        _ => return None,
    };
    let inner_join_pc = pf_find_label(lines, inner_lbl)?;
    if inner_join_pc >= outer_join_pc || inner_join_pc + 1 != outer_join_pc || (
    inner_pred.id as usize) >= cur_outer.p.len() || !eq_pf_pred(
        cur_outer.p[inner_pred.id as usize],
        PfSymPred::HasMore,
    ) || !matches!(
        lines[inner_join_pc],
        FlatPtxLine::Label { .. }
    )
        || !matches!(lines[outer_join_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let outer_saved = cur_outer.clone_file();
    let cur_inner = cur_outer.clone_file();
    let cur_body = cur_outer.clone_file();
    sym_at.push(cur_outer);
    sym_at.push(cur_inner);
    let (we_lbl_pc, we_tgt, we_par, we_pred, cur_after_we) = pf_step_until_wait_triple(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_body,
        inner_br_pc + 1,
        inner_join_pc,
    )?;
    let we_pc = we_lbl_pc + 1;
    if !pf_check_mbar(&sym_at[we_pc], we_tgt, lay.empty_region, 2, 8, 0) || we_pc + 2
        >= inner_join_pc {
        return None;
    }
    match we_par {
        ParityOperand::Reg { reg } => {
            if (reg.id as usize) >= sym_at[we_pc].r.len() || !eq_pf_u32(
                sym_at[we_pc].r[reg.id as usize],
                PfSymU32::PPar,
            ) {
                return None;
            }
        },
        _ => return None,
    }
    let (a_pc, a_mid, a_desc, a_dst, a_c0, a_c1, full_target, cur_a) = pf_step_until_tma_load(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_we,
        we_pc + 2,
        inner_join_pc,
    )?;
    if a_mid != lay.a_map_id || (a_desc.id as usize) >= cur_a.rd.len() || (a_dst.id as usize)
        >= cur_a.r.len() || (a_c0.id as usize) >= cur_a.r.len() || (a_c1.id as usize)
        >= cur_a.r.len() || !eq_pf_u64(
        cur_a.rd[a_desc.id as usize],
        PfSymU64::TmaDesc { param_id: lay.a_param_id, map_id: lay.a_map_id },
    ) || !eq_pf_u32(
        cur_a.r[a_dst.id as usize],
        PfSymU32::SmemAddr {
            region: lay.arena_region,
            slot_kind: 2,
            stride: lay.slot_stride,
            off: 0,
        },
    ) || !eq_pf_u32(cur_a.r[a_c0.id as usize], PfSymU32::LoopKProd) || !eq_pf_u32(
        cur_a.r[a_c1.id as usize],
        PfSymU32::MBase(lay.tile_m),
    ) || !pf_check_mbar(&cur_a, full_target, lay.full_region, 2, 8, 0) || a_pc + 1
        >= inner_join_pc {
        return None;
    }
    let after_a = cur_a.clone_file();
    sym_at.push(cur_a);
    let (b_pc, b_mid, b_desc, b_dst, b_c0, b_c1, full_b, cur_b) = pf_step_until_tma_load(
        p,
        l,
        env,
        lines,
        sym_at,
        after_a,
        a_pc + 1,
        inner_join_pc,
    )?;
    if b_mid != lay.b_map_id || !eq_mbar_target(full_b, full_target) || (b_desc.id as usize)
        >= cur_b.rd.len() || (b_dst.id as usize) >= cur_b.r.len() || (b_c0.id as usize)
        >= cur_b.r.len() || (b_c1.id as usize) >= cur_b.r.len() || !eq_pf_u64(
        cur_b.rd[b_desc.id as usize],
        PfSymU64::TmaDesc { param_id: lay.b_param_id, map_id: lay.b_map_id },
    ) || !eq_pf_u32(
        cur_b.r[b_dst.id as usize],
        PfSymU32::SmemAddr {
            region: lay.arena_region,
            slot_kind: 2,
            stride: lay.slot_stride,
            off: lay.b_off,
        },
    ) || !eq_pf_u32(cur_b.r[b_c0.id as usize], PfSymU32::LoopKProd) || !eq_pf_u32(
        cur_b.r[b_c1.id as usize],
        PfSymU32::NBasePlus { tile_n: lay.tile_n, off: 0 },
    ) || !pf_check_mbar(&cur_b, full_target, lay.full_region, 2, 8, 0) || b_pc + 1
        >= inner_join_pc {
        return None;
    }
    let after_b = cur_b.clone_file();
    sym_at.push(cur_b);
    let (expect_pc, e_tgt, e_tx, cur_e) = pf_step_until_expect_tx(
        p,
        l,
        env,
        lines,
        sym_at,
        after_b,
        b_pc + 1,
        inner_join_pc,
    )?;
    if !eq_mbar_target(e_tgt, full_target) || e_tx != lay.tx_bytes || !pf_check_mbar(
        &cur_e,
        full_target,
        lay.full_region,
        2,
        8,
        0,
    ) || expect_pc + 1 != inner_join_pc {
        return None;
    }
    let join_sym = pf_sym_meet(&outer_saved, &cur_e);
    let outer_sym = join_sym.clone_file();
    let after_join = join_sym.clone_file();
    sym_at.push(cur_e);
    sym_at.push(join_sym);
    sym_at.push(outer_sym);
    let pr = PfLoopProdSites {
        outer_br_pc,
        outer_pred,
        inner_br_pc,
        inner_pred,
        wait_empty_lbl_pc: we_lbl_pc,
        wait_empty_pc: we_pc,
        wait_empty_target: we_tgt,
        wait_empty_par: we_par,
        wait_empty_pred: we_pred,
        a_pc,
        b_pc,
        expect_pc,
        a_dst,
        b_dst,
        a_desc,
        b_desc,
        a_c0,
        a_c1,
        b_c0,
        b_c1,
        full_target,
        inner_join_pc,
        outer_join_pc,
    };
    proof {
        reveal(pf_pure_line_ok);
        reveal(pf_loop_prod_ok);
    }
    Some((pr, after_join))
}

} // verus!
