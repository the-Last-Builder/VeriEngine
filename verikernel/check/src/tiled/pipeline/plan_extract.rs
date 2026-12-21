//! End-to-end linear-time `PipelinePlan` extractor combining untrusted landmark
//! pre-scanning with verified geometry, ring, symbolic-stepper, compute, and
//! epilogue checkers (`ensures out is Some ==> out->Some_0.valid(s, p, l, lines@)`).
use super::plan::*;
use super::plan_extract_compute::*;
use super::plan_extract_mma::*;
use super::plan_extract_walk::*;
use super::plan_geo::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, CoreParamKind};
use verikernel_model::operational::*;
use verimath_model::number::CoreDy;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

struct RawSkeleton {
    stages: u32,
    full_region: u32,
    empty_region: u32,
    arena_region: u32,
    slot_stride: u32,
    a_off: u32,
    b_off: u32,
    scale_bits_cand: Option<u32>,
    init_br_pc: usize,
    init_fence_pc: usize,
    init_join_pc: usize,
    barsync_pc: usize,
    loop_hdr_pc: usize,
    prod_br_pc: usize,
    wait_empty_pc: usize,
    prod_join_pc: usize,
    wait_full_pc: usize,
    arrive_empty_pc: usize,
    loop_back_pc: usize,
    iv_r: u32,
    slot_r: u32,
    full_par_r: u32,
    empty_par_r: Option<u32>,
    acc_regs: Vec<RegF32>,
}

/// Untrusted pre-scanner locating candidate regions, offsets, landmarks, and loop registers.
/// Every returned value is independently verified by `validate_pipeline_geo` and the walkers.
fn prescan_skeleton(
    p: &KernelProgram,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    lines: &Vec<FlatPtxLine>,
) -> Option<RawSkeleton> {
    if lines.len() < 16 || lines.len() > 1_000_000 || p.reg_r_count == 0 || p.reg_r_count > 4096
        || p.reg_f_count > 4096 || p.reg_p_count == 0 || p.reg_p_count > 4096 || p.reg_rd_count == 0
        || p.reg_rd_count > 4096 {
        return None;
    }
    let nr = p.reg_r_count as usize;
    let mut reg_base: Vec<Option<(u32, u32, u32)>> = vec![None; nr];
    let mut reg_stride: Vec<Option<u32>> = vec![None; nr];
    let mut full_region: Option<u32> = None;
    let mut empty_region: Option<u32> = None;
    let mut full_cnt: u32 = 0;
    let mut arena_info: Option<(u32, u32, u32)> = None;
    let mut b_off_opt: Option<u32> = None;
    let mut scale_bits_cand: Option<u32> = None;
    let mut init_fence_pc: Option<usize> = None;
    let mut barsync_pc: Option<usize> = None;
    let mut loop_back_pc: Option<usize> = None;
    let mut loop_hdr_label: Option<u32> = None;
    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            0 <= pc <= lines@.len(),
            reg_base@.len() == nr && reg_stride@.len() == nr && nr == p.reg_r_count as usize,
        decreases lines@.len() - pc,
    {
        match &lines[pc] {
            FlatPtxLine::Branch { target_label } => {
                if barsync_pc.is_some() && loop_back_pc.is_none() {
                    loop_back_pc = Some(pc);
                    loop_hdr_label = Some(*target_label);
                }
            },
            FlatPtxLine::Inst { inst } => match inst {
                KernelInst::SmemBase { dst_r, region_id } => {
                    if (dst_r.id as usize) < nr {
                        reg_base.set(dst_r.id as usize, Some((*region_id, 0u32, 0u32)));
                        reg_stride.set(dst_r.id as usize, None);
                    }
                },
                KernelInst::MulLoU32 { dst_r, rhs_u32: U32Operand::Imm { val }, .. } => {
                    if (dst_r.id as usize) < nr {
                        reg_base.set(dst_r.id as usize, None);
                        reg_stride.set(
                            dst_r.id as usize,
                            if *val >= 128 {
                                Some(*val)
                            } else {
                                None
                            },
                        );
                    }
                },
                KernelInst::ShlB32 { dst_r, shift, .. } => {
                    if (dst_r.id as usize) < nr {
                        reg_base.set(dst_r.id as usize, None);
                        if *shift >= 7 && *shift <= 20 {
                            reg_stride.set(dst_r.id as usize, Some(1u32 << *shift));
                        } else {
                            reg_stride.set(dst_r.id as usize, None);
                        }
                    }
                },
                KernelInst::MadLoU32 { dst_r, b_u32: U32Operand::Imm { val }, c_r, .. } => {
                    if (dst_r.id as usize) < nr {
                        let res = if (c_r.id as usize) < nr {
                            match reg_base[c_r.id as usize] {
                                Some((rid, 0, off)) if *val >= 128 => Some((rid, *val, off)),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        reg_base.set(dst_r.id as usize, res);
                        reg_stride.set(dst_r.id as usize, None);
                    }
                },
                KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => {
                    if (dst_r.id as usize) < nr && (lhs_r.id as usize) < nr {
                        let lb = reg_base[lhs_r.id as usize];
                        let ls = reg_stride[lhs_r.id as usize];
                        let res = match rhs_u32 {
                            U32Operand::Imm { val } => match lb {
                                Some((rid, st, off)) => match off.checked_add(*val) {
                                    Some(no) => Some((rid, st, no)),
                                    None => None,
                                },
                                None => None,
                            },
                            U32Operand::Reg { reg } if (reg.id as usize) < nr => {
                                let rb = reg_base[reg.id as usize];
                                let rs = reg_stride[reg.id as usize];
                                match (lb, rs, ls, rb) {
                                    (Some((rid, 0, off)), Some(st), _, _) => Some((rid, st, off)),
                                    (_, _, Some(st), Some((rid, 0, off))) => Some((rid, st, off)),
                                    _ => None,
                                }
                            },
                            _ => None,
                        };
                        reg_base.set(dst_r.id as usize, res);
                        reg_stride.set(dst_r.id as usize, None);
                    }
                },
                KernelInst::MbarrierInit { target, expected_arrivals } => {
                    let rid_opt = match target {
                        MbarTarget::StaticRegion { region_id } => Some(*region_id),
                        MbarTarget::AddrReg { addr } if (addr.id as usize)
                            < nr => match reg_base[addr.id as usize] {
                            Some((rid, _, _)) => Some(rid),
                            None => None,
                        },
                        _ => None,
                    };
                    if let Some(rid) = rid_opt {
                        if *expected_arrivals == 1 {
                            full_region = Some(rid);
                            if full_cnt < 100 {
                                full_cnt += 1;
                            }
                        } else if *expected_arrivals == l.block[0] {
                            empty_region = Some(rid);
                        }
                    }
                },
                KernelInst::FenceMbarrierInitReleaseCluster => {
                    if init_fence_pc.is_none() {
                        init_fence_pc = Some(pc);
                    }
                },
                KernelInst::BarSync => {
                    if barsync_pc.is_none() {
                        barsync_pc = Some(pc);
                    }
                },
                KernelInst::TmaLoadG2S { map_id, dst_smem, .. } => {
                    if (*map_id as usize) < l.tensor_maps.len() && (dst_smem.id as usize) < nr {
                        let bid = l.tensor_maps[*map_id as usize].buf_id;
                        if let Some((rid, st, off)) = reg_base[dst_smem.id as usize] {
                            if bid == cs.lhs_buf && arena_info.is_none() {
                                arena_info = Some((rid, st, off));
                            } else if bid == cs.rhs_buf && b_off_opt.is_none() {
                                b_off_opt = Some(off);
                            }
                        }
                    }
                },
                KernelInst::MulRnF32 {
                    rhs_f32: F32Operand::Bits { bits },
                    ..
                } if scale_bits_cand.is_none() => {
                    scale_bits_cand = Some(*bits);
                },
                _ => {},
            },
            _ => {},
        }
        pc += 1;
    }
    let full_region = full_region?;
    let empty_region = empty_region?;
    let (arena_region, slot_stride, a_off) = arena_info?;
    let b_off = b_off_opt?;
    let init_fence_pc = init_fence_pc?;
    let barsync_pc = barsync_pc?;
    let loop_back_pc = loop_back_pc?;
    let loop_hdr_pc = find_label_exec(lines, loop_hdr_label?)?;
    if !(0 < init_fence_pc && init_fence_pc < barsync_pc && barsync_pc < loop_hdr_pc && loop_hdr_pc
        < lines.len() && loop_back_pc < lines.len() && loop_hdr_pc + 4 < loop_back_pc
        && loop_back_pc + 1 < lines.len()) {
        return None;
    }
    // Locate init_br_pc (last BranchIf before init_fence_pc).

    let mut init_br_opt: Option<(usize, usize)> = None;
    let mut q: usize = 0;
    while q < init_fence_pc
        invariant
            0 <= q <= init_fence_pc < lines@.len(),
        decreases init_fence_pc - q,
    {
        if let FlatPtxLine::BranchIf { negated: true, target_label, .. } = lines[q] {
            if let Some(jpc) = find_label_exec(lines, target_label) {
                init_br_opt = Some((q, jpc));
            }
        }
        q += 1;
    }
    let (init_br_pc, init_join_pc) = init_br_opt?;
    // Locate wait_empty_pc, wait_full_pc, arrive_empty_pc inside (loop_hdr_pc + 2 .. loop_back_pc).
    let mut wait_empty_opt: Option<(usize, Option<u32>)> = None;
    let mut wait_full_opt: Option<(usize, u32)> = None;
    let mut arrive_empty_opt: Option<usize> = None;
    let mut q = loop_hdr_pc + 3;
    while q < loop_back_pc
        invariant
            loop_hdr_pc + 3 <= q <= loop_back_pc < lines@.len(),
        decreases loop_back_pc - q,
    {
        match &lines[q] {
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity { parity: ParityOperand::Reg { reg }, .. },
            } => {
                if wait_empty_opt.is_none() {
                    wait_empty_opt = Some((q, Some(reg.id)));
                } else if wait_full_opt.is_none() {
                    wait_full_opt = Some((q, reg.id));
                }
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { .. },
            } if arrive_empty_opt.is_none() => {
                arrive_empty_opt = Some(q);
            },
            _ => {},
        }
        q += 1;
    }
    let (wait_empty_pc, empty_par_cand) = wait_empty_opt?;
    let (wait_full_pc, full_par_r) = wait_full_opt?;
    let arrive_empty_pc = arrive_empty_opt?;
    if wait_empty_pc < loop_hdr_pc + 3 || arrive_empty_pc < loop_hdr_pc + 3 || wait_empty_pc
        >= lines.len() || arrive_empty_pc >= lines.len() || wait_full_pc >= lines.len()
        || wait_full_pc + 2 > arrive_empty_pc {
        return None;
    }
    // Locate prod_br_pc (last BranchIf before wait_empty_pc in loop body).

    let mut prod_br_opt: Option<(usize, usize)> = None;
    let mut q = loop_hdr_pc + 3;
    while q < wait_empty_pc
        invariant
            loop_hdr_pc + 3 <= q <= wait_empty_pc < lines@.len(),
        decreases wait_empty_pc - q,
    {
        if let FlatPtxLine::BranchIf { negated: true, target_label, .. } = lines[q] {
            if let Some(jpc) = find_label_exec(lines, target_label) {
                prod_br_opt = Some((q, jpc));
            }
        }
        q += 1;
    }
    let (prod_br_pc, prod_join_pc) = prod_br_opt?;
    // Discover iv_r at loop_hdr_pc + 1.
    let iv_r = match &lines[loop_hdr_pc + 1] {
        FlatPtxLine::Inst { inst: KernelInst::SetpU32 { lhs_r, .. } } => lhs_r.id,
        _ => return None,
    };
    // Discover slot_r (operand of shl(..., 3) or mul/mad by slot_stride in loop body).
    let mut slot_r_opt: Option<u32> = None;
    let mut q = loop_hdr_pc + 3;
    while q < arrive_empty_pc
        invariant
            loop_hdr_pc + 3 <= q <= arrive_empty_pc < lines@.len(),
        decreases arrive_empty_pc - q,
    {
        match &lines[q] {
            FlatPtxLine::Inst {
                inst: KernelInst::ShlB32 { src_r, shift: 3, .. },
            } if slot_r_opt.is_none() => {
                slot_r_opt = Some(src_r.id);
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MulLoU32 { lhs_r, rhs_u32: U32Operand::Imm { val }, .. },
            } if *val == slot_stride && slot_r_opt.is_none() => {
                slot_r_opt = Some(lhs_r.id);
            },
            _ => {},
        }
        q += 1;
    }
    let slot_r = slot_r_opt?;
    let empty_par_r = match empty_par_cand {
        Some(r) if r != full_par_r => Some(r),
        _ => None,
    };
    // Discover acc_regs from WGMMA or MMA compute instructions.
    let mut acc_regs: Vec<RegF32> = Vec::new();
    let mut seen_f: Vec<bool> = vec![false; p.reg_f_count as usize];
    let mut q = wait_full_pc + 2;
    while q < arrive_empty_pc
        invariant
            wait_full_pc + 2 <= q <= arrive_empty_pc < lines@.len(),
            seen_f@.len() == p.reg_f_count as usize,
        decreases arrive_empty_pc - q,
    {
        match &lines[q] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } } => {
                if acc_regs.is_empty() {
                    let mut di: usize = 0;
                    while di < d_regs.len()
                        invariant
                            0 <= di <= d_regs@.len(),
                        decreases d_regs@.len() - di,
                    {
                        acc_regs.push(d_regs[di]);
                        di += 1;
                    }
                }
            },
            FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, .. } } => {
                let f0 = d_f4[0].id as usize;
                if f0 < seen_f.len() && !seen_f[f0] {
                    let mut di: usize = 0;
                    while di < 4
                        invariant
                            0 <= di <= 4 && seen_f@.len() == p.reg_f_count as usize,
                        decreases 4 - di,
                    {
                        let fid = d_f4[di].id as usize;
                        if fid >= seen_f.len() || seen_f[fid] {
                            return None;
                        }
                        seen_f.set(fid, true);
                        acc_regs.push(d_f4[di]);
                        di += 1;
                    }
                }
            },
            _ => {},
        }
        q += 1;
    }
    Some(
        RawSkeleton {
            stages: full_cnt,
            full_region,
            empty_region,
            arena_region,
            slot_stride,
            a_off,
            b_off,
            scale_bits_cand,
            init_br_pc,
            init_fence_pc,
            init_join_pc,
            barsync_pc,
            loop_hdr_pc,
            prod_br_pc,
            wait_empty_pc,
            prod_join_pc,
            wait_full_pc,
            arrive_empty_pc,
            loop_back_pc,
            iv_r,
            slot_r,
            full_par_r,
            empty_par_r,
            acc_regs,
        },
    )
}

fn check_acc_regs_distinct(acc_regs: &Vec<RegF32>, f_count: u32) -> (ok: bool)
    ensures
        ok ==> (forall|i: int|
            0 <= i < acc_regs@.len() ==> (acc_regs@[i].id as int) < f_count as int)
            && acc_regs_distinct(acc_regs@),
{
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            forall|k: int| 0 <= k < i ==> (acc_regs@[k].id as int) < f_count as int,
            forall|a: int, b: int|
                0 <= a < b < i ==> (#[trigger] acc_regs@[a]).id != (#[trigger] acc_regs@[b]).id,
        decreases acc_regs@.len() - i,
    {
        if acc_regs[i].id >= f_count {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i < acc_regs@.len(),
                forall|a: int| 0 <= a < j ==> acc_regs@[a].id != acc_regs@[i as int].id,
            decreases i - j,
        {
            if acc_regs[j].id == acc_regs[i].id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(acc_regs_distinct);
    }
    true
}

/// Verify a `MbarrierWaitParity` spin loop `[Label, MbarrierWaitParity, BranchIf]` and push
/// `sym_at[wpc - 1 ..= wpc + 1]`.
fn walk_wait_spin(
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_in: SymRegFile,
    wpc: usize,
    region: u32,
    want_par: SymU32,
) -> (out: Option<SymRegFile>)
    requires
        1 <= wpc && wpc + 2 < lines@.len() && lines@.len() <= 1_000_000,
        old(sym_at)@.len() == wpc - 1,
        sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let cur_out = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == wpc + 2
            &&& sym_dims_ok(cur_out, p)
            &&& sa[(wpc - 1) as int] == cur_in
            &&& (forall|k: int| 0 <= k < wpc - 1 ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| wpc - 1 <= k < wpc + 2 ==> sym_dims_ok(#[trigger] sa[k], p))
            &&& match (lines@[(wpc - 1) as int], lines@[wpc as int], lines@[(wpc + 1) as int]) {
                (
                    FlatPtxLine::Label { id: l_w },
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                    },
                    FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_w2 },
                ) => l_w == l_w2 && pred == pred2 && spec_find_label(lines@, l_w) == Some(
                    (wpc - 1) as nat,
                ) && (pred.id as int) < p.reg_p_count as int && mbar_target_matches(
                    sa[wpc as int],
                    target,
                    region,
                    8,
                    0,
                ) && parity_matches(sa[wpc as int], parity, want_par) && sym_subsumes(
                    sa[(wpc - 1) as int],
                    sa[wpc as int],
                ) && sym_subsumes(sa[(wpc + 1) as int], sa[(wpc - 1) as int]) && sym_subsumes(
                    sa[(wpc + 1) as int],
                    cur_out,
                ) && sa[(wpc + 1) as int].r@ == sa[wpc as int].r@ && sa[(wpc + 1) as int].rd@
                    == sa[wpc as int].rd@ && sa[(wpc + 1) as int].f@ == sa[wpc as int].f@ && (
                forall|k: int|
                    0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                        sa[wpc as int],
                        sa[(wpc + 1) as int],
                        pred.id,
                        k,
                    )),
                _ => false,
            }
        },
{
    let l_w = match lines[wpc - 1] {
        FlatPtxLine::Label { id } => id,
        _ => return None,
    };
    if find_label_exec(lines, l_w) != Some(wpc - 1) {
        return None;
    }
    let (target, parity, pred) = match &lines[wpc] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } } => {
            (*target, *parity, *pred)
        },
        _ => return None,
    };
    match lines[wpc + 1] {
        FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_w2 } if pred2.id
            == pred.id && l_w2 == l_w => {},
        _ => return None,
    }
    if (pred.id as usize) >= cur_in.p.len() {
        return None;
    }
    if !matches!(cur_in.p[pred.id as usize], SymPred::Unknown) {
        return None;
    }
    if !check_mbar_target_exec(&cur_in, target, region, 8, 0) || !check_parity_exec(
        &cur_in,
        parity,
        want_par,
    ) {
        return None;
    }
    let at_w = cur_in.clone_file();
    let mut after_w = at_w.clone_file();
    after_w.p.set(pred.id as usize, SymPred::Unknown);
    let cur_out = after_w.clone_file();
    proof {
        reveal(sym_subsumes);
    }
    sym_at.push(cur_in);
    sym_at.push(at_w);
    sym_at.push(after_w);
    Some(cur_out)
}

/// Build the loop-header symbolic register file from pre-loop `cur` and verify `sym_entry_compat`.
fn build_loop_hdr_sym(
    pre: &SymRegFile,
    acc_regs: &Vec<RegF32>,
    iv_r: u32,
    slot_r: u32,
    full_par_r: u32,
    empty_par_r: Option<u32>,
) -> (out: Option<SymRegFile>)
    ensures
        out is Some ==> {
            let hdr = out->Some_0;
            &&& hdr.r@.len() == pre.r@.len()
            &&& hdr.rd@.len() == pre.rd@.len()
            &&& hdr.p@.len() == pre.p@.len()
            &&& hdr.f@.len() == pre.f@.len()
            &&& sym_entry_compat(*pre, hdr)
            &&& (forall|i: int|
                0 <= i < acc_regs@.len() ==> (acc_regs@[i].id as int) < hdr.f@.len() && hdr.f@[(
                #[trigger] acc_regs@[i]).id as int] == SymF32::Acc(i as u32))
        },
{
    let mut hdr = pre.clone_file();
    if (iv_r as usize) >= hdr.r.len() || (slot_r as usize) >= hdr.r.len() || (full_par_r as usize)
        >= hdr.r.len() {
        return None;
    }
    hdr.r.set(iv_r as usize, SymU32::LoopK);
    hdr.r.set(slot_r as usize, SymU32::RingSlot);
    hdr.r.set(full_par_r as usize, SymU32::RingParity);
    if let Some(ep) = empty_par_r {
        if (ep as usize) >= hdr.r.len() {
            return None;
        }
        hdr.r.set(ep as usize, SymU32::RingParityFlip);
    }
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            hdr.f@.len() == pre.f@.len(),
            forall|k: int| 0 <= k < i ==> (acc_regs@[k].id as int) < hdr.f@.len(),
        decreases acc_regs@.len() - i,
    {
        let fid = acc_regs[i].id as usize;
        if fid >= hdr.f.len() {
            return None;
        }
        hdr.f.set(fid, SymF32::Acc(i as u32));
        i += 1;
    }
    if !check_sym_entry_compat(pre, &hdr) {
        return None;
    }
    // Re-check exact Acc(i) mapping (guarantees distinct acc_regs didn't overwrite each other).

    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            forall|k: int|
                0 <= k < i ==> (acc_regs@[k].id as int) < hdr.f@.len() && hdr.f@[(
                #[trigger] acc_regs@[k]).id as int] == SymF32::Acc(k as u32),
        decreases acc_regs@.len() - i,
    {
        let fid = acc_regs[i].id as usize;
        if fid >= hdr.f.len() || !eq_sym_f32(hdr.f[fid], SymF32::Acc(i as u32)) {
            return None;
        }
        i += 1;
    }
    Some(hdr)
}

fn is_ret_line(line: &FlatPtxLine) -> (ok: bool)
    ensures
        ok <==> (*line == FlatPtxLine::Ret),
{
    matches!(*line, FlatPtxLine::Ret)
}

fn match_neg_branch_if(line: &FlatPtxLine) -> (out: Option<(Pred, u32)>)
    ensures
        out is Some ==> *line == (FlatPtxLine::BranchIf {
            pred: out->Some_0.0,
            negated: true,
            target_label: out->Some_0.1,
        }),
{
    match *line {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => Some((pred, target_label)),
        _ => None,
    }
}

fn is_fence_init_line(line: &FlatPtxLine) -> (ok: bool)
    ensures
        ok <==> (*line == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        })),
{
    matches!(*line, FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster })
}

fn is_barsync_line(line: &FlatPtxLine) -> (ok: bool)
    ensures
        ok <==> (*line == (FlatPtxLine::Inst { inst: KernelInst::BarSync })),
{
    matches!(*line, FlatPtxLine::Inst { inst: KernelInst::BarSync })
}

fn match_label_line(line: &FlatPtxLine) -> (out: Option<u32>)
    ensures
        out is Some ==> *line == (FlatPtxLine::Label { id: out->Some_0 }),
{
    match *line {
        FlatPtxLine::Label { id } => Some(id),
        _ => None,
    }
}

fn match_mbar_arrive_line(line: &FlatPtxLine) -> (out: Option<MbarTarget>)
    ensures
        out is Some ==> *line == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: out->Some_0 },
        }),
{
    match *line {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => Some(target),
        _ => None,
    }
}

fn match_branch_line(line: &FlatPtxLine) -> (out: Option<u32>)
    ensures
        out is Some ==> *line == (FlatPtxLine::Branch { target_label: out->Some_0 }),
{
    match *line {
        FlatPtxLine::Branch { target_label } => Some(target_label),
        _ => None,
    }
}

#[verifier::opaque]
spec fn prefix_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    acc_regs: Seq<RegF32>,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    init_sites: Seq<InitBarSite>,
    pre_loop_sym: SymRegFile,
    loop_br_sym: SymRegFile,
    cur_body: SymRegFile,
    init_br_pc: usize,
    init_fence_pc: usize,
    init_join_pc: usize,
    barsync_pc: usize,
    loop_hdr_pc: usize,
    loop_br_pc: usize,
    loop_exit_pc: usize,
    l_hdr: u32,
    l_exit: u32,
) -> bool {
    &&& sym_at.len() == loop_br_pc + 1
    &&& sym_dims_ok(pre_loop_sym, p) && sym_dims_ok(loop_br_sym, p) && sym_dims_ok(cur_body, p)
    &&& (forall|k: int| 0 <= k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& (forall|i: int| 0 <= i < p.reg_r_count as int ==> sym_at[0].r@[i] == SymU32::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_rd_count as int ==> sym_at[0].rd@[i] == SymU64::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_p_count as int ==> sym_at[0].p@[i] == SymPred::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_f_count as int ==> sym_at[0].f@[i] == SymF32::Unknown)
    &&& match (lines[init_br_pc as int], lines[init_join_pc as int]) {
        (
            FlatPtxLine::BranchIf { pred, negated: true, target_label },
            FlatPtxLine::Label { id },
        ) => target_label == id && spec_find_label(lines, target_label) == Some(init_join_pc as nat)
            && (pred.id as int) < p.reg_p_count as int
            && sym_at[init_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero && sym_subsumes(
            sym_at[init_br_pc as int],
            sym_at[(init_br_pc + 1) as int],
        ) && sym_subsumes(sym_at[init_br_pc as int], sym_at[init_join_pc as int]) && sym_subsumes(
            sym_at[init_join_pc as int],
            sym_at[(init_join_pc + 1) as int],
        ),
        _ => false,
    }
    &&& init_sites.len() == 2 * (rl.stages as nat)
    &&& init_sites_sorted(init_sites)
    &&& (forall|i: int|
        0 <= i < init_sites.len() ==> {
            let st = #[trigger] init_sites[i];
            let expected = if st.is_full {
                1u32
            } else {
                rl.num_threads
            };
            let reg = if st.is_full {
                rl.full_region
            } else {
                rl.empty_region
            };
            &&& init_br_pc < st.pc < init_fence_pc
            &&& (st.slot as nat) < rl.stages as nat
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
            })
            &&& mbar_target_matches(
                sym_at[st.pc as int],
                st.target,
                reg,
                0,
                ((st.slot as int) * 8) as u32,
            )
            &&& sym_subsumes(sym_at[st.pc as int], sym_at[(st.pc + 1) as int])
        })
    &&& (forall|si: u32, is_full: bool|
        (si as nat) < rl.stages as nat ==> #[trigger] has_init_site(init_sites, si, is_full))
    &&& lines[init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& sym_subsumes(sym_at[init_fence_pc as int], sym_at[(init_fence_pc + 1) as int])
    &&& lines[barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& sym_subsumes(
        sym_at[barsync_pc as int],
        if barsync_pc + 1 == loop_hdr_pc {
            pre_loop_sym
        } else {
            sym_at[(barsync_pc + 1) as int]
        },
    )
    &&& sym_entry_compat(pre_loop_sym, sym_at[loop_hdr_pc as int])
    &&& (forall|i: int|
        0 <= i < acc_regs.len() ==> sym_at[loop_hdr_pc as int].f@[(
        #[trigger] acc_regs[i]).id as int] == SymF32::Acc(i as u32))
    &&& lines[loop_hdr_pc as int] == (FlatPtxLine::Label { id: l_hdr })
    &&& spec_find_label(lines, l_hdr) == Some(loop_hdr_pc as nat)
    &&& lines[loop_exit_pc as int] == (FlatPtxLine::Label { id: l_exit })
    &&& spec_find_label(lines, l_exit) == Some(loop_exit_pc as nat)
    &&& match lines[loop_br_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => target_label == l_exit && (
        pred.id as int) < p.reg_p_count as int && sym_at[loop_br_pc as int].p@[pred.id as int]
            == SymPred::LoopCond,
        _ => false,
    }
    &&& sym_subsumes(sym_at[loop_hdr_pc as int], sym_at[(loop_hdr_pc + 1) as int])
    &&& sym_subsumes(sym_at[loop_br_pc as int], cur_body)
    &&& sym_subsumes(sym_at[loop_br_pc as int], loop_br_sym)
    &&& (forall|q: int|
        0 <= q < loop_br_pc && q != init_br_pc && q != init_fence_pc && q != init_join_pc && q
            != barsync_pc && q != loop_hdr_pc && !(exists|i: int|
            0 <= i < init_sites.len() && (#[trigger] init_sites[i]).pc == q) ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            if q + 1 == loop_hdr_pc {
                pre_loop_sym
            } else {
                sym_at[q + 1]
            },
            false,
        ))
}

#[verifier::opaque]
spec fn init_phase_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    init_sites: Seq<InitBarSite>,
    cur_after_bar: SymRegFile,
    init_br_pc: usize,
    init_fence_pc: usize,
    init_join_pc: usize,
    barsync_pc: usize,
) -> bool {
    &&& sym_at.len() == barsync_pc + 1
    &&& sym_dims_ok(cur_after_bar, p)
    &&& (forall|k: int| 0 <= k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& (forall|i: int| 0 <= i < p.reg_r_count as int ==> sym_at[0].r@[i] == SymU32::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_rd_count as int ==> sym_at[0].rd@[i] == SymU64::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_p_count as int ==> sym_at[0].p@[i] == SymPred::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_f_count as int ==> sym_at[0].f@[i] == SymF32::Unknown)
    &&& match (lines[init_br_pc as int], lines[init_join_pc as int]) {
        (
            FlatPtxLine::BranchIf { pred, negated: true, target_label },
            FlatPtxLine::Label { id },
        ) => target_label == id && spec_find_label(lines, target_label) == Some(init_join_pc as nat)
            && (pred.id as int) < p.reg_p_count as int
            && sym_at[init_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero && sym_subsumes(
            sym_at[init_br_pc as int],
            sym_at[(init_br_pc + 1) as int],
        ) && sym_subsumes(sym_at[init_br_pc as int], sym_at[init_join_pc as int]) && sym_subsumes(
            sym_at[init_join_pc as int],
            sym_at[(init_join_pc + 1) as int],
        ),
        _ => false,
    }
    &&& init_sites.len() == 2 * (rl.stages as nat)
    &&& init_sites_sorted(init_sites)
    &&& (forall|i: int|
        0 <= i < init_sites.len() ==> {
            let st = #[trigger] init_sites[i];
            let expected = if st.is_full {
                1u32
            } else {
                rl.num_threads
            };
            let reg = if st.is_full {
                rl.full_region
            } else {
                rl.empty_region
            };
            &&& init_br_pc < st.pc < init_fence_pc
            &&& (st.slot as nat) < rl.stages as nat
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
            })
            &&& mbar_target_matches(
                sym_at[st.pc as int],
                st.target,
                reg,
                0,
                ((st.slot as int) * 8) as u32,
            )
            &&& sym_subsumes(sym_at[st.pc as int], sym_at[(st.pc + 1) as int])
        })
    &&& (forall|si: u32, is_full: bool|
        (si as nat) < rl.stages as nat ==> #[trigger] has_init_site(init_sites, si, is_full))
    &&& lines[init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& sym_subsumes(sym_at[init_fence_pc as int], sym_at[(init_fence_pc + 1) as int])
    &&& lines[barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& sym_subsumes(sym_at[barsync_pc as int], cur_after_bar)
    &&& (forall|q: int|
        0 <= q < barsync_pc && q != init_br_pc && q != init_fence_pc && q != init_join_pc && !(
        exists|i: int| 0 <= i < init_sites.len() && (#[trigger] init_sites[i]).pc == q)
            ==> pure_line_at(l, env, #[trigger] lines[q], sym_at[q], sym_at[q + 1], false))
}

#[verifier::opaque]
spec fn init_bars_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    init_sites: Seq<InitBarSite>,
    init_br_sym: SymRegFile,
    cur_after_fence: SymRegFile,
    init_br_pc: usize,
    init_fence_pc: usize,
    init_join_pc: usize,
) -> bool {
    &&& sym_at.len() == init_fence_pc + 1
    &&& sym_dims_ok(init_br_sym, p) && sym_dims_ok(cur_after_fence, p)
    &&& sym_subsumes(sym_at[init_br_pc as int], init_br_sym)
    &&& (forall|k: int| 0 <= k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& (forall|i: int| 0 <= i < p.reg_r_count as int ==> sym_at[0].r@[i] == SymU32::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_rd_count as int ==> sym_at[0].rd@[i] == SymU64::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_p_count as int ==> sym_at[0].p@[i] == SymPred::Unknown)
    &&& (forall|i: int| 0 <= i < p.reg_f_count as int ==> sym_at[0].f@[i] == SymF32::Unknown)
    &&& match (lines[init_br_pc as int], lines[init_join_pc as int]) {
        (
            FlatPtxLine::BranchIf { pred, negated: true, target_label },
            FlatPtxLine::Label { id },
        ) => target_label == id && spec_find_label(lines, target_label) == Some(init_join_pc as nat)
            && (pred.id as int) < p.reg_p_count as int
            && sym_at[init_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero && sym_subsumes(
            sym_at[init_br_pc as int],
            sym_at[(init_br_pc + 1) as int],
        ),
        _ => false,
    }
    &&& init_sites.len() == 2 * (rl.stages as nat)
    &&& init_sites_sorted(init_sites)
    &&& (forall|i: int|
        0 <= i < init_sites.len() ==> {
            let st = #[trigger] init_sites[i];
            let expected = if st.is_full {
                1u32
            } else {
                rl.num_threads
            };
            let reg = if st.is_full {
                rl.full_region
            } else {
                rl.empty_region
            };
            &&& init_br_pc < st.pc < init_fence_pc
            &&& (st.slot as nat) < rl.stages as nat
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
            })
            &&& mbar_target_matches(
                sym_at[st.pc as int],
                st.target,
                reg,
                0,
                ((st.slot as int) * 8) as u32,
            )
            &&& sym_subsumes(sym_at[st.pc as int], sym_at[(st.pc + 1) as int])
        })
    &&& (forall|si: u32, is_full: bool|
        (si as nat) < rl.stages as nat ==> #[trigger] has_init_site(init_sites, si, is_full))
    &&& lines[init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& sym_subsumes(sym_at[init_fence_pc as int], cur_after_fence)
    &&& (forall|q: int|
        0 <= q < init_fence_pc && q != init_br_pc && !(exists|i: int|
            0 <= i < init_sites.len() && (#[trigger] init_sites[i]).pc == q) ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_at[q + 1],
            false,
        ))
}

fn extract_init_bars(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<(Vec<SymRegFile>, Vec<InitBarSite>, SymRegFile, SymRegFile)>)
    requires
        16 <= lines@.len() <= 1_000_000,
        2 <= rl.stages <= 16 && 32 <= rl.num_threads <= 128 && rl.full_region != rl.empty_region,
        0 < sk.init_br_pc < sk.init_fence_pc && sk.init_fence_pc < sk.init_join_pc
            && sk.init_join_pc < lines@.len(),
    ensures
        out is Some ==> {
            let (sa, init_sites, init_br_sym, cur_after_fence) = out->Some_0;
            &&& sa@.len() == sk.init_fence_pc + 1
            &&& sym_dims_ok(init_br_sym, p) && sym_dims_ok(cur_after_fence, p)
            &&& init_bars_ok(
                p,
                l,
                *env,
                *rl,
                lines@,
                sa@,
                init_sites@,
                init_br_sym,
                cur_after_fence,
                sk.init_br_pc,
                sk.init_fence_pc,
                sk.init_join_pc,
            )
        },
{
    let mut sym_at: Vec<SymRegFile> = Vec::with_capacity(lines.len());
    let cur = SymRegFile::empty(
        p.reg_r_count as usize,
        p.reg_rd_count as usize,
        p.reg_p_count as usize,
        p.reg_f_count as usize,
    );
    let cur = step_pure_range(p, l, env, lines, &mut sym_at, cur, 0, sk.init_br_pc, false)?;
    let ghost sa0 = sym_at@;
    let (init_pred, init_lbl) = match_neg_branch_if(&lines[sk.init_br_pc])?;
    if (init_pred.id as usize) >= cur.p.len() || !eq_sym_pred(
        cur.p[init_pred.id as usize],
        SymPred::TidIsZero,
    ) || find_label_exec(lines, init_lbl) != Some(sk.init_join_pc) {
        return None;
    }
    let init_br_sym = cur.clone_file();
    let cur_init = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, init_br_sym);
        lemma_sym_subsumes_eq(cur, cur_init);
    }
    sym_at.push(cur);
    let ghost sa1 = sym_at@;
    let (cur, init_sites) = walk_init_sites(
        p,
        l,
        env,
        rl,
        lines,
        &mut sym_at,
        cur_init,
        sk.init_br_pc + 1,
        sk.init_fence_pc,
    )?;
    let ghost sa2 = sym_at@;
    if !is_fence_init_line(&lines[sk.init_fence_pc]) {
        return None;
    }
    let cur_after_fence = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, cur_after_fence);
    }
    sym_at.push(cur);
    proof {
        assert(sym_at@[0] == sa0[0] && sym_at@[sk.init_br_pc as int] == sa1[sk.init_br_pc as int]);
        assert(init_sites@.len() >= 4 && sk.init_br_pc < init_sites@[0].pc < sk.init_fence_pc);
        assert(sym_at@[(sk.init_br_pc + 1) as int] == sa2[(sk.init_br_pc + 1) as int]);
        assert forall|i: int| 0 <= i < init_sites@.len() implies {
            let st = #[trigger] init_sites@[i];
            sym_at@[st.pc as int] == sa2[st.pc as int] && sym_subsumes(
                sym_at@[st.pc as int],
                sym_at@[(st.pc + 1) as int],
            )
        } by {
            let st = init_sites@[i];
            assert(sym_at@[st.pc as int] == sa2[st.pc as int]);
            if st.pc + 1 < sk.init_fence_pc {
                assert(sym_at@[(st.pc + 1) as int] == sa2[(st.pc + 1) as int]);
            }
        }
        assert forall|k: int| 0 <= k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < sk.init_br_pc as int {
                assert(sym_at@[k] == sa0[k]);
            } else if k < sk.init_fence_pc as int {
                assert(sym_at@[k] == sa2[k]);
            }
        }
        assert forall|q: int|
            0 <= q < sk.init_fence_pc && q != sk.init_br_pc && !(exists|i: int|
                0 <= i < init_sites@.len() && (#[trigger] init_sites@[i]).pc
                    == q) implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.init_br_pc as int {
                assert(sym_at@[q] == sa0[q]);
                if q + 1 < sk.init_br_pc as int {
                    assert(sym_at@[q + 1] == sa0[q + 1]);
                } else {
                    assert(sym_at@[q + 1] == sa1[sk.init_br_pc as int]);
                }
            } else {
                assert(sym_at@[q] == sa2[q]);
                if q + 1 < sk.init_fence_pc as int {
                    assert(sym_at@[q + 1] == sa2[q + 1]);
                }
            }
        }
        reveal(init_bars_ok);
    }
    Some((sym_at, init_sites, init_br_sym, cur_after_fence))
}

fn extract_init_phase(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<(Vec<SymRegFile>, Vec<InitBarSite>, SymRegFile)>)
    requires
        16 <= lines@.len() <= 1_000_000,
        2 <= rl.stages <= 16 && 32 <= rl.num_threads <= 128 && rl.full_region != rl.empty_region,
        0 < sk.init_br_pc < sk.init_fence_pc && sk.init_fence_pc < sk.init_join_pc
            && sk.init_join_pc < sk.barsync_pc && sk.barsync_pc + 1 < lines@.len(),
    ensures
        out is Some ==> {
            let (sa, init_sites, cur_after_bar) = out->Some_0;
            &&& sa@.len() == sk.barsync_pc + 1
            &&& sym_dims_ok(cur_after_bar, p)
            &&& init_phase_ok(
                p,
                l,
                *env,
                *rl,
                lines@,
                sa@,
                init_sites@,
                cur_after_bar,
                sk.init_br_pc,
                sk.init_fence_pc,
                sk.init_join_pc,
                sk.barsync_pc,
            )
        },
{
    let (mut sym_at, init_sites, init_br_sym, cur_after_fence) = extract_init_bars(
        p,
        l,
        env,
        rl,
        sk,
        lines,
    )?;
    let ghost sa_fence = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        &mut sym_at,
        cur_after_fence,
        sk.init_fence_pc + 1,
        sk.init_join_pc,
        false,
    )?;
    let ghost sa_fj = sym_at@;
    let cur_join = sym_intersect(&init_br_sym, &cur);
    let cur_next = cur_join.clone_file();
    proof {
        reveal(init_bars_ok);
        lemma_sym_subsumes_eq(cur_join, cur_next);
        assert(sym_at@[sk.init_br_pc as int] == sa_fence[sk.init_br_pc as int]);
        assert(sym_subsumes(init_br_sym, cur_join) && sym_subsumes(cur, cur_join)) by {
            reveal(sym_subsumes);
        }
        lemma_sym_subsumes_trans(sym_at@[sk.init_br_pc as int], init_br_sym, cur_join);
        if sk.init_fence_pc + 1 == sk.init_join_pc {
            lemma_sym_subsumes_trans(sym_at@[sk.init_fence_pc as int], cur, cur_join);
        } else {
            lemma_pure_line_at_weaken(
                l,
                *env,
                lines@[(sk.init_join_pc - 1) as int],
                sym_at@[(sk.init_join_pc - 1) as int],
                cur,
                cur_join,
                false,
            );
        }
    }
    sym_at.push(cur_join);
    let ghost sa_join = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        &mut sym_at,
        cur_next,
        sk.init_join_pc + 1,
        sk.barsync_pc,
        false,
    )?;
    if !is_barsync_line(&lines[sk.barsync_pc]) {
        return None;
    }
    let cur_after_bar = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, cur_after_bar);
    }
    sym_at.push(cur);
    proof {
        reveal(init_bars_ok);
        assert forall|k: int| 0 <= k <= sk.init_fence_pc implies sym_at@[k] == sa_fence[k] by {
            assert(sa_fj[k] == sa_fence[k] && sa_join[k] == sa_fj[k]);
        }
        assert forall|k: int| 0 <= k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k <= sk.init_fence_pc as int {
                assert(sym_at@[k] == sa_fence[k]);
            } else if k < sk.init_join_pc as int {
                assert(sym_at@[k] == sa_fj[k]);
            }
        }
        assert forall|q: int|
            0 <= q < sk.barsync_pc && q != sk.init_br_pc && q != sk.init_fence_pc && q
                != sk.init_join_pc && !(exists|i: int|
                0 <= i < init_sites@.len() && (#[trigger] init_sites@[i]).pc
                    == q) implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.init_fence_pc as int {
                assert(sym_at@[q] == sa_fence[q] && sym_at@[q + 1] == sa_fence[q + 1]);
            } else if q < sk.init_join_pc as int {
                assert(sym_at@[q] == sa_fj[q]);
                if q + 1 < sk.init_join_pc as int {
                    assert(sym_at@[q + 1] == sa_fj[q + 1]);
                } else {
                    assert(sym_at@[q + 1] == cur_join);
                }
            }
        }
        reveal(init_phase_ok);
    }
    Some((sym_at, init_sites, cur_after_bar))
}

type PipelinePrefixOut = (
    Vec<SymRegFile>,
    Vec<InitBarSite>,
    SymRegFile,
    SymRegFile,
    SymRegFile,
    u32,
    u32,
);

fn extract_pipeline_prefix(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    loop_br_pc: usize,
    loop_exit_pc: usize,
) -> (out: Option<PipelinePrefixOut>)
    requires
        16 <= lines@.len() <= 1_000_000,
        2 <= rl.stages <= 16 && 32 <= rl.num_threads <= 128 && rl.full_region != rl.empty_region,
        loop_br_pc == sk.loop_hdr_pc + 2,
        0 < sk.init_br_pc < sk.init_fence_pc && sk.init_fence_pc < sk.init_join_pc
            && sk.init_join_pc < sk.barsync_pc && sk.barsync_pc < sk.loop_hdr_pc && loop_br_pc
            < loop_exit_pc < lines@.len(),
    ensures
        out is Some ==> {
            let (sa, init_sites, pre_loop_sym, loop_br_sym, cur_body, l_hdr, l_exit) = out->Some_0;
            &&& sa@.len() == loop_br_pc + 1
            &&& sym_dims_ok(pre_loop_sym, p) && sym_dims_ok(loop_br_sym, p) && sym_dims_ok(
                cur_body,
                p,
            )
            &&& prefix_ok(
                p,
                l,
                *env,
                *rl,
                sk.acc_regs@,
                lines@,
                sa@,
                init_sites@,
                pre_loop_sym,
                loop_br_sym,
                cur_body,
                sk.init_br_pc,
                sk.init_fence_pc,
                sk.init_join_pc,
                sk.barsync_pc,
                sk.loop_hdr_pc,
                loop_br_pc,
                loop_exit_pc,
                l_hdr,
                l_exit,
            )
        },
{
    let (mut sym_at, init_sites, cur_after_bar) = extract_init_phase(p, l, env, rl, sk, lines)?;
    let ghost sa_bar = sym_at@;
    let pre_loop_sym = step_pure_range(
        p,
        l,
        env,
        lines,
        &mut sym_at,
        cur_after_bar,
        sk.barsync_pc + 1,
        sk.loop_hdr_pc,
        false,
    )?;
    let ghost sa_pre = sym_at@;
    let l_hdr = match_label_line(&lines[sk.loop_hdr_pc])?;
    if find_label_exec(lines, l_hdr) != Some(sk.loop_hdr_pc) {
        return None;
    }
    let hdr_sym = build_loop_hdr_sym(
        &pre_loop_sym,
        &sk.acc_regs,
        sk.iv_r,
        sk.slot_r,
        sk.full_par_r,
        sk.empty_par_r,
    )?;
    let cur_cmp = hdr_sym.clone_file();
    proof {
        lemma_sym_subsumes_eq(hdr_sym, cur_cmp);
    }
    sym_at.push(hdr_sym);
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        &mut sym_at,
        cur_cmp,
        sk.loop_hdr_pc + 1,
        loop_br_pc,
        false,
    )?;
    let (loop_pred, l_exit) = match_neg_branch_if(&lines[loop_br_pc])?;
    if (loop_pred.id as usize) >= cur.p.len() || !eq_sym_pred(
        cur.p[loop_pred.id as usize],
        SymPred::LoopCond,
    ) || find_label_exec(lines, l_exit) != Some(loop_exit_pc) {
        return None;
    }
    let loop_br_sym = cur.clone_file();
    let cur_body = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, cur_body);
        lemma_sym_subsumes_eq(cur, loop_br_sym);
    }
    sym_at.push(cur);
    proof {
        reveal(init_phase_ok);
        assert forall|k: int| 0 <= k <= sk.barsync_pc implies sym_at@[k] == sa_bar[k] by {
            assert(sa_pre[k] == sa_bar[k]);
        }
        assert forall|q: int|
            0 <= q < loop_br_pc && q != sk.init_br_pc && q != sk.init_fence_pc && q
                != sk.init_join_pc && q != sk.barsync_pc && q != sk.loop_hdr_pc && !(exists|i: int|
                0 <= i < init_sites@.len() && (#[trigger] init_sites@[i]).pc
                    == q) implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            if q + 1 == sk.loop_hdr_pc {
                pre_loop_sym
            } else {
                sym_at@[q + 1]
            },
            false,
        ) by {
            if q < sk.barsync_pc as int {
                assert(sym_at@[q] == sa_bar[q] && sym_at@[q + 1] == sa_bar[q + 1]);
            } else if q < sk.loop_hdr_pc as int {
                assert(sym_at@[q] == sa_pre[q]);
                if q + 1 < sk.loop_hdr_pc as int {
                    assert(sym_at@[q + 1] == sa_pre[q + 1]);
                }
            }
        }
        reveal(prefix_ok);
    }
    Some((sym_at, init_sites, pre_loop_sym, loop_br_sym, cur_body, l_hdr, l_exit))
}

#[verifier::opaque]
spec fn prod_and_wait_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    cur_comp: SymRegFile,
    prod_sites: [ProducerSite; 3],
    loop_br_pc: usize,
    prod_br_pc: usize,
    wait_empty_pc: usize,
    prod_join_pc: usize,
    wait_full_pc: usize,
) -> bool {
    &&& sym_at.len() == wait_full_pc + 2
    &&& sym_dims_ok(cur_comp, p)
    &&& (forall|k: int| loop_br_pc < k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& match (lines[prod_br_pc as int], lines[prod_join_pc as int]) {
        (
            FlatPtxLine::BranchIf { pred, negated: true, target_label },
            FlatPtxLine::Label { id },
        ) => target_label == id && spec_find_label(lines, target_label) == Some(prod_join_pc as nat)
            && (pred.id as int) < p.reg_p_count as int
            && sym_at[prod_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero && sym_subsumes(
            sym_at[prod_br_pc as int],
            sym_at[(prod_br_pc + 1) as int],
        ) && sym_subsumes(sym_at[prod_br_pc as int], sym_at[prod_join_pc as int]) && sym_subsumes(
            sym_at[prod_join_pc as int],
            sym_at[(prod_join_pc + 1) as int],
        ),
        _ => false,
    }
    &&& match (
        lines[(wait_empty_pc - 1) as int],
        lines[wait_empty_pc as int],
        lines[(wait_empty_pc + 1) as int],
    ) {
        (
            FlatPtxLine::Label { id: l_we },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } },
            FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_we2 },
        ) => l_we == l_we2 && pred == pred2 && spec_find_label(lines, l_we) == Some(
            (wait_empty_pc - 1) as nat,
        ) && (pred.id as int) < p.reg_p_count as int && mbar_target_matches(
            sym_at[wait_empty_pc as int],
            target,
            rl.empty_region,
            8,
            0,
        ) && parity_matches(sym_at[wait_empty_pc as int], parity, SymU32::RingParityFlip)
            && sym_subsumes(sym_at[(wait_empty_pc - 1) as int], sym_at[wait_empty_pc as int])
            && sym_subsumes(sym_at[(wait_empty_pc + 1) as int], sym_at[(wait_empty_pc - 1) as int])
            && sym_subsumes(sym_at[(wait_empty_pc + 1) as int], sym_at[(wait_empty_pc + 2) as int])
            && sym_at[(wait_empty_pc + 1) as int].r@ == sym_at[wait_empty_pc as int].r@ && sym_at[(
        wait_empty_pc + 1) as int].rd@ == sym_at[wait_empty_pc as int].rd@ && sym_at[(wait_empty_pc
            + 1) as int].f@ == sym_at[wait_empty_pc as int].f@ && (forall|k: int|
            0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                sym_at[wait_empty_pc as int],
                sym_at[(wait_empty_pc + 1) as int],
                pred.id,
                k,
            )),
        _ => false,
    }
    &&& wait_empty_pc + 1 < prod_sites[0].pc && prod_sites[0].pc < prod_sites[1].pc
        && prod_sites[1].pc < prod_sites[2].pc && prod_sites[2].pc < prod_join_pc
    &&& prod_sites[0].op != prod_sites[1].op && prod_sites[0].op != prod_sites[2].op
        && prod_sites[1].op != prod_sites[2].op
    &&& (forall|i: int|
        0 <= i < 3 ==> {
            let ps = #[trigger] prod_sites@[i];
            let sym = sym_at[ps.pc as int];
            &&& sym_subsumes(sym, sym_at[(ps.pc + 1) as int])
            &&& match (ps.op, lines[ps.pc as int]) {
                (
                    ProducerOp::TmaA,
                    FlatPtxLine::Inst {
                        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                    },
                ) => map_id == rl.a_map_id && (desc_rd.id as int) < sym.rd@.len()
                    && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
                    param_id: rl.a_param_id,
                    map_id: rl.a_map_id,
                }) && (dst_smem.id as int) < sym.r@.len() && sym.r@[dst_smem.id as int] == (
                SymU32::SmemAddr {
                    region: rl.arena_region,
                    slot_stride: rl.slot_stride,
                    const_off: rl.a_off,
                }) && mbar_target_matches(sym, mbar, rl.full_region, 8, 0) && match rl.batch_dim {
                    None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len() && (
                    coords@[1].id as int) < sym.r@.len() && sym.r@[coords@[0].id as int]
                        == SymU32::LoopK && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                        axis: rl.m_axis,
                        tile: rl.tile_m,
                    }),
                    Some((ba, _)) => coords@.len() == 3 && (coords@[0].id as int) < sym.r@.len()
                        && (coords@[1].id as int) < sym.r@.len() && (coords@[2].id as int)
                        < sym.r@.len() && sym.r@[coords@[0].id as int] == SymU32::LoopK
                        && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                        axis: rl.m_axis,
                        tile: rl.tile_m,
                    }) && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
                },
                (
                    ProducerOp::TmaB,
                    FlatPtxLine::Inst {
                        inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
                    },
                ) => map_id == rl.b_map_id && (desc_rd.id as int) < sym.rd@.len()
                    && sym.rd@[desc_rd.id as int] == (SymU64::TmaDesc {
                    param_id: rl.b_param_id,
                    map_id: rl.b_map_id,
                }) && (dst_smem.id as int) < sym.r@.len() && sym.r@[dst_smem.id as int] == (
                SymU32::SmemAddr {
                    region: rl.arena_region,
                    slot_stride: rl.slot_stride,
                    const_off: rl.b_off,
                }) && mbar_target_matches(sym, mbar, rl.full_region, 8, 0) && match rl.batch_dim {
                    None => coords@.len() == 2 && (coords@[0].id as int) < sym.r@.len() && (
                    coords@[1].id as int) < sym.r@.len() && sym.r@[coords@[0].id as int]
                        == SymU32::LoopK && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                        axis: rl.n_axis,
                        tile: rl.tile_n,
                    }),
                    Some((ba, _)) => coords@.len() == 3 && (coords@[0].id as int) < sym.r@.len()
                        && (coords@[1].id as int) < sym.r@.len() && (coords@[2].id as int)
                        < sym.r@.len() && sym.r@[coords@[0].id as int] == SymU32::LoopK
                        && sym.r@[coords@[1].id as int] == (SymU32::TileBase {
                        axis: rl.n_axis,
                        tile: rl.tile_n,
                    }) && sym.r@[coords@[2].id as int] == SymU32::Cta(ba),
                },
                (
                    ProducerOp::ExpectTx,
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
                    },
                ) => tx_bytes == rl.a_bytes + rl.b_bytes && mbar_target_matches(
                    sym,
                    target,
                    rl.full_region,
                    8,
                    0,
                ),
                _ => false,
            }
        })
    &&& match (
        lines[(wait_full_pc - 1) as int],
        lines[wait_full_pc as int],
        lines[(wait_full_pc + 1) as int],
    ) {
        (
            FlatPtxLine::Label { id: l_wf },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } },
            FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_wf2 },
        ) => l_wf == l_wf2 && pred == pred2 && spec_find_label(lines, l_wf) == Some(
            (wait_full_pc - 1) as nat,
        ) && (pred.id as int) < p.reg_p_count as int && mbar_target_matches(
            sym_at[wait_full_pc as int],
            target,
            rl.full_region,
            8,
            0,
        ) && parity_matches(sym_at[wait_full_pc as int], parity, SymU32::RingParity)
            && sym_subsumes(sym_at[(wait_full_pc - 1) as int], sym_at[wait_full_pc as int])
            && sym_subsumes(sym_at[(wait_full_pc + 1) as int], sym_at[(wait_full_pc - 1) as int])
            && sym_subsumes(sym_at[(wait_full_pc + 1) as int], cur_comp) && sym_at[(wait_full_pc
            + 1) as int].r@ == sym_at[wait_full_pc as int].r@ && sym_at[(wait_full_pc
            + 1) as int].rd@ == sym_at[wait_full_pc as int].rd@ && sym_at[(wait_full_pc
            + 1) as int].f@ == sym_at[wait_full_pc as int].f@ && (forall|k: int|
            0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                sym_at[wait_full_pc as int],
                sym_at[(wait_full_pc + 1) as int],
                pred.id,
                k,
            )),
        _ => false,
    }
    &&& (forall|q: int|
        loop_br_pc < q < wait_full_pc - 1 && q != prod_br_pc && q != wait_empty_pc - 1 && q
            != wait_empty_pc && q != wait_empty_pc + 1 && q != prod_sites[0].pc && q
            != prod_sites[1].pc && q != prod_sites[2].pc && q != prod_join_pc ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_at[q + 1],
            false,
        ))
}

#[verifier::opaque]
spec fn prod_we_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    prod_br_sym: SymRegFile,
    cur_after_we: SymRegFile,
    loop_br_pc: usize,
    prod_br_pc: usize,
    wait_empty_pc: usize,
    prod_join_pc: usize,
) -> bool {
    &&& sym_at.len() == wait_empty_pc + 2
    &&& sym_dims_ok(prod_br_sym, p) && sym_dims_ok(cur_after_we, p)
    &&& sym_subsumes(sym_at[prod_br_pc as int], prod_br_sym)
    &&& (forall|k: int| loop_br_pc < k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& match (lines[prod_br_pc as int], lines[prod_join_pc as int]) {
        (
            FlatPtxLine::BranchIf { pred, negated: true, target_label },
            FlatPtxLine::Label { id },
        ) => target_label == id && spec_find_label(lines, target_label) == Some(prod_join_pc as nat)
            && (pred.id as int) < p.reg_p_count as int
            && sym_at[prod_br_pc as int].p@[pred.id as int] == SymPred::TidIsZero && sym_subsumes(
            sym_at[prod_br_pc as int],
            sym_at[(prod_br_pc + 1) as int],
        ),
        _ => false,
    }
    &&& match (
        lines[(wait_empty_pc - 1) as int],
        lines[wait_empty_pc as int],
        lines[(wait_empty_pc + 1) as int],
    ) {
        (
            FlatPtxLine::Label { id: l_we },
            FlatPtxLine::Inst { inst: KernelInst::MbarrierWaitParity { target, parity, pred } },
            FlatPtxLine::BranchIf { pred: pred2, negated: true, target_label: l_we2 },
        ) => l_we == l_we2 && pred == pred2 && spec_find_label(lines, l_we) == Some(
            (wait_empty_pc - 1) as nat,
        ) && (pred.id as int) < p.reg_p_count as int && mbar_target_matches(
            sym_at[wait_empty_pc as int],
            target,
            rl.empty_region,
            8,
            0,
        ) && parity_matches(sym_at[wait_empty_pc as int], parity, SymU32::RingParityFlip)
            && sym_subsumes(sym_at[(wait_empty_pc - 1) as int], sym_at[wait_empty_pc as int])
            && sym_subsumes(sym_at[(wait_empty_pc + 1) as int], sym_at[(wait_empty_pc - 1) as int])
            && sym_subsumes(sym_at[(wait_empty_pc + 1) as int], cur_after_we) && sym_at[(
        wait_empty_pc + 1) as int].r@ == sym_at[wait_empty_pc as int].r@ && sym_at[(wait_empty_pc
            + 1) as int].rd@ == sym_at[wait_empty_pc as int].rd@ && sym_at[(wait_empty_pc
            + 1) as int].f@ == sym_at[wait_empty_pc as int].f@ && (forall|k: int|
            0 <= k < p.reg_p_count as int ==> #[trigger] wait_pred_slot_ok(
                sym_at[wait_empty_pc as int],
                sym_at[(wait_empty_pc + 1) as int],
                pred.id,
                k,
            )),
        _ => false,
    }
    &&& (forall|q: int|
        loop_br_pc < q < wait_empty_pc - 1 && q != prod_br_pc ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_at[q + 1],
            false,
        ))
}

fn extract_prod_wait_empty(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_body: SymRegFile,
    loop_br_pc: usize,
) -> (out: Option<(SymRegFile, SymRegFile)>)
    requires
        16 <= lines@.len() <= 1_000_000,
        old(sym_at)@.len() == loop_br_pc + 1,
        sym_dims_ok(cur_body, p),
        loop_br_pc < sk.prod_br_pc && sk.prod_br_pc + 1 < sk.wait_empty_pc && sk.wait_empty_pc + 2
            < sk.prod_join_pc && sk.prod_join_pc < lines@.len(),
    ensures
        out is Some ==> {
            let (prod_br_sym, cur_after_we) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == sk.wait_empty_pc + 2
            &&& sym_dims_ok(prod_br_sym, p) && sym_dims_ok(cur_after_we, p)
            &&& sa[(loop_br_pc + 1) as int] == cur_body
            &&& (forall|k: int| 0 <= k <= loop_br_pc ==> sa[k] == old(sym_at)@[k])
            &&& prod_we_ok(
                p,
                l,
                *env,
                *rl,
                lines@,
                sa,
                prod_br_sym,
                cur_after_we,
                loop_br_pc,
                sk.prod_br_pc,
                sk.wait_empty_pc,
                sk.prod_join_pc,
            )
        },
{
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_body,
        loop_br_pc + 1,
        sk.prod_br_pc,
        false,
    )?;
    let ghost sa0 = sym_at@;
    let (prod_pred, l_prod_join) = match_neg_branch_if(&lines[sk.prod_br_pc])?;
    if (prod_pred.id as usize) >= cur.p.len() || !eq_sym_pred(
        cur.p[prod_pred.id as usize],
        SymPred::TidIsZero,
    ) || find_label_exec(lines, l_prod_join) != Some(sk.prod_join_pc) {
        return None;
    }
    let prod_br_sym = cur.clone_file();
    let cur_prod = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, prod_br_sym);
        lemma_sym_subsumes_eq(cur, cur_prod);
    }
    sym_at.push(cur);
    let ghost sa_pb = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_prod,
        sk.prod_br_pc + 1,
        sk.wait_empty_pc - 1,
        false,
    )?;
    let ghost sa_pre_we = sym_at@;
    let cur = walk_wait_spin(
        p,
        lines,
        sym_at,
        cur,
        sk.wait_empty_pc,
        rl.empty_region,
        SymU32::RingParityFlip,
    )?;
    proof {
        assert forall|k: int| 0 <= k <= sk.prod_br_pc implies sym_at@[k] == sa_pb[k] by {
            assert(sa_pre_we[k] == sa_pb[k]);
        }
        assert forall|k: int| 0 <= k <= loop_br_pc implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sa_pb[k] == sa0[k] && sa0[k] == old(sym_at)@[k]);
        }
        assert(sym_at@[(loop_br_pc + 1) as int] == cur_body) by {
            assert(sym_at@[(loop_br_pc + 1) as int] == sa_pb[(loop_br_pc + 1) as int]);
            if loop_br_pc + 1 < sk.prod_br_pc {
                assert(sa_pb[(loop_br_pc + 1) as int] == sa0[(loop_br_pc + 1) as int]);
            }
        }
        assert forall|k: int| loop_br_pc < k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < sk.prod_br_pc as int {
                assert(sym_at@[k] == sa_pb[k] && sa_pb[k] == sa0[k]);
            } else if k == sk.prod_br_pc as int {
                assert(sym_at@[k] == sa_pb[k]);
            } else if k < sk.wait_empty_pc as int - 1 {
                assert(sym_at@[k] == sa_pre_we[k]);
            }
        }
        assert(sym_at@[sk.prod_br_pc as int] == sa_pb[sk.prod_br_pc as int]);
        assert(sym_subsumes(sym_at@[sk.prod_br_pc as int], sym_at@[(sk.prod_br_pc + 1) as int]))
            by {
            if sk.prod_br_pc + 1 < sk.wait_empty_pc - 1 {
                assert(sym_at@[(sk.prod_br_pc + 1) as int] == sa_pre_we[(sk.prod_br_pc
                    + 1) as int]);
            }
        }
        assert forall|q: int|
            loop_br_pc < q < sk.wait_empty_pc - 1 && q != sk.prod_br_pc implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.prod_br_pc as int {
                assert(sym_at@[q] == sa0[q]);
                if q + 1 < sk.prod_br_pc as int {
                    assert(sym_at@[q + 1] == sa0[q + 1]);
                } else {
                    assert(sym_at@[q + 1] == sa_pb[sk.prod_br_pc as int]);
                }
            } else {
                assert(sym_at@[q] == sa_pre_we[q]);
                if q + 1 < sk.wait_empty_pc as int - 1 {
                    assert(sym_at@[q + 1] == sa_pre_we[q + 1]);
                }
            }
        }
        reveal(prod_we_ok);
    }
    Some((prod_br_sym, cur))
}

fn extract_pipeline_prod(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_body: SymRegFile,
    loop_br_pc: usize,
) -> (out: Option<(SymRegFile, [ProducerSite; 3])>)
    requires
        16 <= lines@.len() <= 1_000_000,
        old(sym_at)@.len() == loop_br_pc + 1,
        sym_dims_ok(cur_body, p),
        loop_br_pc < sk.prod_br_pc && sk.prod_br_pc + 1 < sk.wait_empty_pc && sk.wait_empty_pc + 1
            < sk.prod_join_pc && sk.prod_join_pc + 1 < sk.wait_full_pc && sk.wait_full_pc + 2
            < lines@.len(),
        (rl.a_bytes as int) + (rl.b_bytes as int) <= 1_048_575,
    ensures
        out is Some ==> {
            let (cur_comp, prod_sites) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == sk.wait_full_pc + 2
            &&& sym_dims_ok(cur_comp, p)
            &&& sa[(loop_br_pc + 1) as int] == cur_body
            &&& (forall|k: int| 0 <= k <= loop_br_pc ==> sa[k] == old(sym_at)@[k])
            &&& prod_and_wait_ok(
                p,
                l,
                *env,
                *rl,
                lines@,
                sa,
                cur_comp,
                prod_sites,
                loop_br_pc,
                sk.prod_br_pc,
                sk.wait_empty_pc,
                sk.prod_join_pc,
                sk.wait_full_pc,
            )
        },
{
    if sk.wait_empty_pc + 2 >= sk.prod_join_pc {
        return None;
    }
    let (prod_br_sym, cur) = extract_prod_wait_empty(
        p,
        l,
        env,
        rl,
        sk,
        lines,
        sym_at,
        cur_body,
        loop_br_pc,
    )?;
    let ghost sa_we = sym_at@;
    let (cur, prod_sites) = walk_prod_sites(
        p,
        l,
        env,
        rl,
        lines,
        sym_at,
        cur,
        sk.wait_empty_pc + 2,
        sk.prod_join_pc,
    )?;
    let ghost sa_ps = sym_at@;
    let cur_pjoin = sym_intersect(&prod_br_sym, &cur);
    let cur_next = cur_pjoin.clone_file();
    proof {
        reveal(prod_we_ok);
        lemma_sym_subsumes_eq(cur_pjoin, cur_next);
        assert(sym_at@[sk.prod_br_pc as int] == sa_we[sk.prod_br_pc as int]);
        assert(sym_subsumes(prod_br_sym, cur_pjoin) && sym_subsumes(cur, cur_pjoin)) by {
            reveal(sym_subsumes);
        }
        lemma_sym_subsumes_trans(sym_at@[sk.prod_br_pc as int], prod_br_sym, cur_pjoin);
        if prod_sites[2].pc + 1 == sk.prod_join_pc {
            lemma_sym_subsumes_trans(sym_at@[prod_sites[2].pc as int], cur, cur_pjoin);
        } else {
            lemma_pure_line_at_weaken(
                l,
                *env,
                lines@[(sk.prod_join_pc - 1) as int],
                sym_at@[(sk.prod_join_pc - 1) as int],
                cur,
                cur_pjoin,
                false,
            );
        }
    }
    sym_at.push(cur_pjoin);
    let ghost sa_pj = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_next,
        sk.prod_join_pc + 1,
        sk.wait_full_pc - 1,
        false,
    )?;
    let ghost sa_pre_wf = sym_at@;
    let cur = walk_wait_spin(
        p,
        lines,
        sym_at,
        cur,
        sk.wait_full_pc,
        rl.full_region,
        SymU32::RingParity,
    )?;
    proof {
        reveal(prod_we_ok);
        assert forall|k: int| 0 <= k <= sk.prod_join_pc implies sym_at@[k] == sa_pj[k] by {
            assert(sa_pre_wf[k] == sa_pj[k]);
        }
        assert forall|k: int| 0 <= k < sk.prod_join_pc implies sym_at@[k] == sa_ps[k] by {
            assert(sa_pj[k] == sa_ps[k]);
        }
        assert forall|k: int| 0 <= k <= sk.wait_empty_pc + 1 implies sym_at@[k] == sa_we[k] by {
            assert(sa_ps[k] == sa_we[k]);
        }
        assert(sym_at@[(loop_br_pc + 1) as int] == cur_body);
        assert(sym_at@[sk.prod_br_pc as int] == sa_we[sk.prod_br_pc as int] && sym_at@[(
        sk.prod_br_pc + 1) as int] == sa_we[(sk.prod_br_pc + 1) as int] && sym_at@[(sk.wait_empty_pc
            - 1) as int] == sa_we[(sk.wait_empty_pc - 1) as int] && sym_at@[sk.wait_empty_pc as int]
            == sa_we[sk.wait_empty_pc as int] && sym_at@[(sk.wait_empty_pc + 1) as int] == sa_we[(
        sk.wait_empty_pc + 1) as int] && sym_at@[sk.prod_join_pc as int] == cur_pjoin);
        assert forall|k: int| loop_br_pc < k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k <= sk.wait_empty_pc as int + 1 {
                assert(sym_at@[k] == sa_we[k]);
            } else if k < sk.prod_join_pc as int {
                assert(sym_at@[k] == sa_ps[k]);
            } else if k == sk.prod_join_pc as int {
                assert(sym_at@[k] == sa_pj[k]);
            } else if k < sk.wait_full_pc as int - 1 {
                assert(sym_at@[k] == sa_pre_wf[k]);
            }
        }
        assert(sym_subsumes(sym_at@[sk.prod_join_pc as int], sym_at@[(sk.prod_join_pc + 1) as int]))
            by {
            if sk.prod_join_pc + 1 < sk.wait_full_pc - 1 {
                assert(sym_at@[(sk.prod_join_pc + 1) as int] == sa_pre_wf[(sk.prod_join_pc
                    + 1) as int]);
            }
        }
        assert(sym_subsumes(
            sym_at@[(sk.wait_empty_pc + 1) as int],
            sym_at@[(sk.wait_empty_pc + 2) as int],
        )) by {
            assert(sym_at@[(sk.wait_empty_pc + 2) as int] == sa_ps[(sk.wait_empty_pc + 2) as int]);
        }
        assert forall|i: int| 0 <= i < 3 implies {
            let ps = #[trigger] prod_sites@[i];
            &&& sym_at@[ps.pc as int] == sa_ps[ps.pc as int]
            &&& sym_subsumes(sym_at@[ps.pc as int], sym_at@[(ps.pc + 1) as int])
        } by {
            let ps = prod_sites@[i];
            assert(sym_at@[ps.pc as int] == sa_ps[ps.pc as int]);
            if ps.pc + 1 < sk.prod_join_pc {
                assert(sym_at@[(ps.pc + 1) as int] == sa_ps[(ps.pc + 1) as int]);
            } else {
                assert(ps.pc == prod_sites[2].pc && sym_at@[(ps.pc + 1) as int] == cur_pjoin);
            }
        }
        assert forall|q: int|
            loop_br_pc < q < sk.wait_full_pc - 1 && q != sk.prod_br_pc && q != sk.wait_empty_pc - 1
                && q != sk.wait_empty_pc && q != sk.wait_empty_pc + 1 && q != prod_sites[0].pc && q
                != prod_sites[1].pc && q != prod_sites[2].pc && q
                != sk.prod_join_pc implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.wait_empty_pc as int - 1 {
                assert(sym_at@[q] == sa_we[q] && sym_at@[q + 1] == sa_we[q + 1]);
            } else if q < sk.prod_join_pc as int {
                assert(sym_at@[q] == sa_ps[q]);
                if q + 1 < sk.prod_join_pc as int {
                    assert(sym_at@[q + 1] == sa_ps[q + 1]);
                } else {
                    assert(sym_at@[q + 1] == cur_pjoin);
                }
            } else {
                assert(sym_at@[q] == sa_pre_wf[q]);
                if q + 1 < sk.wait_full_pc as int - 1 {
                    assert(sym_at@[q + 1] == sa_pre_wf[q + 1]);
                }
            }
        }
        reveal(prod_and_wait_ok);
    }
    Some((cur, prod_sites))
}

#[verifier::opaque]
spec fn tail_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    cs: ContractionSpec,
    rl: RingLayout,
    kind: PipelineKind,
    acc_regs: Seq<RegF32>,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    compute: ComputeSites,
    store_sites: Seq<OutStoreSite>,
    loop_hdr_pc: usize,
    wait_full_pc: usize,
    arrive_empty_pc: usize,
    loop_back_pc: usize,
    loop_exit_pc: usize,
    ret_pc: usize,
    l_hdr: u32,
) -> bool {
    &&& sym_at.len() == lines.len()
    &&& (forall|k: int| loop_exit_pc <= k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& compute_back_ok(
        p,
        l,
        env,
        rl,
        kind,
        acc_regs,
        lines,
        sym_at.subrange(0, loop_back_pc + 1),
        compute,
        loop_hdr_pc,
        wait_full_pc,
        arrive_empty_pc,
        loop_back_pc,
        l_hdr,
    )
    &&& sym_subsumes(sym_at[loop_exit_pc as int], sym_at[(loop_exit_pc + 1) as int])
    &&& store_sites.len() == kind.num_acc()
    &&& store_sites_sorted(store_sites)
    &&& (forall|i: int|
        0 <= i < store_sites.len() ==> {
            let st = #[trigger] store_sites[i];
            let sym = sym_at[st.pc as int];
            let (want_r, want_c) = kind.acc_offset(st.acc_idx as nat);
            let expected_f = match env.scale_bits {
                None => SymF32::Acc(st.acc_idx),
                Some(sb) => SymF32::ScaledAcc { idx: st.acc_idx, factor_bits: sb },
            };
            let want_warp_mul: u32 = match kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            };
            &&& loop_exit_pc < st.pc < ret_pc
            &&& (st.acc_idx as nat) < kind.num_acc()
            &&& sym_subsumes(sym, sym_at[(st.pc + 1) as int])
            &&& (st.addr_rd.id as int) < sym.rd@.len()
            &&& (st.val_f.id as int) < sym.f@.len()
            &&& sym.f@[st.val_f.id as int] == expected_f
            &&& match cs.out_dtype {
                Storage::F32 => lines[st.pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32 { addr_rd: st.addr_rd, val_f: st.val_f },
                }),
                Storage::Bf16 => match lines[st.pc as int] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
                    } => addr_rd == st.addr_rd && val_f == st.val_f && (tmp_h.id as int)
                        < p.reg_h_count as int,
                    _ => false,
                },
                _ => false,
            }
            &&& match sym.rd@[st.addr_rd.id as int] {
                SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                    let eb = env.out_elem_bytes as int;
                    let dr = want_r - (elem.row.extra_row as int);
                    let dc = want_c - (elem.col.extra_col as int);
                    &&& buf_id == rl.out_buf && elem_bytes == env.out_elem_bytes
                    &&& flat_out_in_bounds_spec(env, elem)
                    &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                    &&& elem.col.use_pair
                    &&& dr >= 0 && dc >= 0
                    &&& if dr == 0 {
                        extra_bytes as int == dc * eb
                    } else {
                        match cs.n_dim {
                            DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc)
                                * eb,
                            _ => false,
                        }
                    }
                },
                _ => false,
            }
        })
    &&& (forall|ai: u32|
        (ai as nat) < kind.num_acc() ==> #[trigger] has_store_site(store_sites, ai))
    &&& (forall|q: int|
        loop_exit_pc < q < ret_pc && !(exists|i: int|
            0 <= i < store_sites.len() && (#[trigger] store_sites[i]).pc == q) ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_at[q + 1],
            true,
        ))
}

#[verifier::opaque]
spec fn compute_back_ok(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: SymEnv,
    rl: RingLayout,
    kind: PipelineKind,
    acc_regs: Seq<RegF32>,
    lines: Seq<FlatPtxLine>,
    sym_at: Seq<SymRegFile>,
    compute: ComputeSites,
    loop_hdr_pc: usize,
    wait_full_pc: usize,
    arrive_empty_pc: usize,
    loop_back_pc: usize,
    l_hdr: u32,
) -> bool {
    &&& sym_at.len() == loop_back_pc + 1
    &&& (forall|k: int|
        wait_full_pc + 2 <= k < sym_at.len() ==> sym_dims_ok(#[trigger] sym_at[k], p))
    &&& match (kind, &compute) {
        (
            PipelineKind::WgmmaSs { n_dim, k_steps },
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc },
        ) => {
            &&& wait_full_pc + 1 < *fence_pc && *commit_pc < *wait_pc && *wait_pc < arrive_empty_pc
            &&& step_pcs@.len() == k_steps as nat
            &&& *fence_pc < step_pcs@[0] && step_pcs@[0] <= step_pcs@[(k_steps - 1) as int]
            &&& step_pcs@[(k_steps - 1) as int] < *commit_pc
            &&& wgmma_pcs_sorted(step_pcs@)
            &&& lines[*fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })
            &&& sym_subsumes(sym_at[*fence_pc as int], sym_at[(*fence_pc + 1) as int])
            &&& lines[*commit_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            })
            &&& sym_subsumes(sym_at[*commit_pc as int], sym_at[(*commit_pc + 1) as int])
            &&& lines[*wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            })
            &&& f_slots_exact_acc(sym_at[step_pcs@[0] as int], acc_regs)
            &&& f_slots_exact_acc(sym_at[*wait_pc as int], acc_regs)
            &&& (forall|q: int|
                *fence_pc < q < *wait_pc && !is_compute_pc(&compute, q as usize)
                    ==> !line_is_mov_f32(#[trigger] lines[q]))
            &&& sym_subsumes(sym_at[*wait_pc as int], sym_at[(*wait_pc + 1) as int])
            &&& (forall|ks: int|
                0 <= ks < step_pcs@.len() ==> {
                    let pc = #[trigger] step_pcs@[ks];
                    let sym = sym_at[pc as int];
                    &&& sym_subsumes(sym, sym_at[(pc + 1) as int])
                    &&& match lines[pc as int] {
                        FlatPtxLine::Inst {
                            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                                d_regs,
                                desc_a,
                                desc_b,
                                n_dim: nd,
                                scale_d,
                                trans_a,
                                trans_b,
                            },
                        } => nd == n_dim && scale_d && !trans_a && !trans_b && d_regs@ == acc_regs
                            && (desc_a.id as int) < sym.rd@.len() && (desc_b.id as int)
                            < sym.rd@.len() && sym.rd@[desc_a.id as int] == (SymU64::GmmaDesc {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.a_off,
                            sub_off: (32 * ks) as u32,
                            swizzle: rl.swizzle_a,
                        }) && sym.rd@[desc_b.id as int] == (SymU64::GmmaDesc {
                            region: rl.arena_region,
                            slot_stride: rl.slot_stride,
                            tile_off: rl.b_off,
                            sub_off: (32 * ks) as u32,
                            swizzle: rl.swizzle_b,
                        }),
                        _ => false,
                    }
                })
        },
        (
            PipelineKind::MmaSync { m_panels, n_panels, k_steps },
            ComputeSites::Mma { loads, steps },
        ) => {
            &&& loads@.len() > 0 && steps@.len() == (m_panels as nat) * (n_panels as nat) * (
            k_steps as nat)
            &&& wait_full_pc + 1 < loads@[0].pc < arrive_empty_pc
            &&& wait_full_pc + 1 < steps@.last().pc < arrive_empty_pc
            &&& mma_compute_sites_ok(
                rl,
                m_panels,
                n_panels,
                k_steps,
                acc_regs,
                lines,
                sym_at,
                (wait_full_pc + 2) as usize,
                arrive_empty_pc,
                loads@,
                steps@,
            )
        },
        _ => false,
    }
    &&& match lines[arrive_empty_pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => mbar_target_matches(
            sym_at[arrive_empty_pc as int],
            target,
            rl.empty_region,
            8,
            0,
        ) && sym_subsumes(sym_at[arrive_empty_pc as int], sym_at[(arrive_empty_pc + 1) as int]),
        _ => false,
    }
    &&& lines[loop_back_pc as int] == (FlatPtxLine::Branch { target_label: l_hdr })
    &&& sym_backedge_compat(sym_at[loop_back_pc as int], sym_at[loop_hdr_pc as int])
    &&& (forall|q: int|
        wait_full_pc + 1 < q < loop_back_pc && !is_compute_pc(&compute, q as usize) && q
            != arrive_empty_pc ==> pure_line_at(
            l,
            env,
            #[trigger] lines[q],
            sym_at[q],
            sym_at[q + 1],
            false,
        ))
}

fn extract_compute_back_wgmma(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    n_dim: u32,
    k_steps: u32,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_comp: SymRegFile,
    l_hdr: u32,
) -> (out: Option<ComputeSites>)
    requires
        16 <= lines@.len() <= 1_000_000,
        old(sym_at)@.len() == sk.wait_full_pc + 2,
        sym_dims_ok(cur_comp, p),
        sk.loop_hdr_pc < sk.wait_full_pc && sk.wait_full_pc + 2 < sk.arrive_empty_pc
            && sk.arrive_empty_pc < sk.loop_back_pc && sk.loop_back_pc + 1 < lines@.len(),
        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
            && rl.slot_stride <= 1_048_576,
        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
        rl.tile_m == 64 && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim
            == 64) && (k_steps == 1 || k_steps == 2 || k_steps == 4) && rl.tile_k == 16 * k_steps,
        sk.acc_regs@.len() == (PipelineKind::WgmmaSs { n_dim, k_steps }).num_acc(),
    ensures
        out is Some ==> {
            let compute = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == sk.loop_back_pc + 1
            &&& sa[(sk.wait_full_pc + 2) as int] == cur_comp
            &&& (forall|k: int| 0 <= k < sk.wait_full_pc + 2 ==> sa[k] == old(sym_at)@[k])
            &&& compute_back_ok(
                p,
                l,
                *env,
                *rl,
                PipelineKind::WgmmaSs { n_dim, k_steps },
                sk.acc_regs@,
                lines@,
                sa,
                compute,
                sk.loop_hdr_pc,
                sk.wait_full_pc,
                sk.arrive_empty_pc,
                sk.loop_back_pc,
                l_hdr,
            )
        },
{
    let (cur, compute) = walk_compute_wgmma(
        p,
        l,
        env,
        rl,
        &sk.acc_regs,
        n_dim,
        k_steps,
        lines,
        sym_at,
        cur_comp,
        sk.wait_full_pc + 2,
        sk.arrive_empty_pc,
    )?;
    let ghost sa_comp = sym_at@;
    let arr_target = match_mbar_arrive_line(&lines[sk.arrive_empty_pc])?;
    if !check_mbar_target_exec(&cur, arr_target, rl.empty_region, 8, 0) {
        return None;
    }
    let cur_after_arr = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, cur_after_arr);
    }
    sym_at.push(cur);
    let ghost sa_arr = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_arr,
        sk.arrive_empty_pc + 1,
        sk.loop_back_pc,
        false,
    )?;
    let ghost sa_pre_back = sym_at@;
    if match_branch_line(&lines[sk.loop_back_pc]) != Some(l_hdr) {
        return None;
    }
    if !check_sym_backedge_compat(&cur, &sym_at[sk.loop_hdr_pc]) {
        return None;
    }
    sym_at.push(cur);
    proof {
        assert forall|k: int| 0 <= k < sk.arrive_empty_pc implies sym_at@[k] == sa_comp[k] by {
            assert(sa_pre_back[k] == sa_arr[k] && sa_arr[k] == sa_comp[k]);
        }
        assert forall|k: int| 0 <= k < sk.wait_full_pc + 2 implies sym_at@[k] == old(
            sym_at,
        )@[k] by {
            assert(sym_at@[k] == sa_comp[k] && sa_comp[k] == old(sym_at)@[k]);
        }
        assert(sym_at@[(sk.wait_full_pc + 2) as int] == cur_comp
            && sym_at@[sk.arrive_empty_pc as int] == sa_arr[sk.arrive_empty_pc as int]
            && sym_at@[sk.loop_hdr_pc as int] == sa_pre_back[sk.loop_hdr_pc as int]);
        assert(sym_subsumes(
            sym_at@[sk.arrive_empty_pc as int],
            sym_at@[(sk.arrive_empty_pc + 1) as int],
        )) by {
            if sk.arrive_empty_pc + 1 < sk.loop_back_pc {
                assert(sym_at@[(sk.arrive_empty_pc + 1) as int] == sa_pre_back[(sk.arrive_empty_pc
                    + 1) as int]);
            }
        }
        assert forall|k: int| sk.wait_full_pc + 2 <= k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < sk.arrive_empty_pc as int {
                assert(sym_at@[k] == sa_comp[k]);
            } else if k < sk.loop_back_pc as int {
                assert(sym_at@[k] == sa_pre_back[k]);
            }
        }
        match &compute {
            ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc } => {
                reveal(wgmma_pcs_sorted);
                assert(sym_at@[*fence_pc as int] == sa_comp[*fence_pc as int] && sym_at@[(*fence_pc
                    + 1) as int] == sa_comp[(*fence_pc + 1) as int] && sym_at@[*commit_pc as int]
                    == sa_comp[*commit_pc as int] && sym_at@[(*commit_pc + 1) as int] == sa_comp[(
                *commit_pc + 1) as int] && sym_at@[*wait_pc as int] == sa_comp[*wait_pc as int]);
                if *wait_pc + 1 < sk.arrive_empty_pc {
                    assert(sym_at@[(*wait_pc + 1) as int] == sa_comp[(*wait_pc + 1) as int]);
                }
                assert forall|ks: int| 0 <= ks < step_pcs@.len() implies {
                    let pc = #[trigger] step_pcs@[ks];
                    sym_at@[pc as int] == sa_comp[pc as int] && sym_at@[(pc + 1) as int]
                        == sa_comp[(pc + 1) as int]
                } by {
                    let pc = step_pcs@[ks];
                    assert(sym_at@[pc as int] == sa_comp[pc as int]);
                    assert(sym_at@[(pc + 1) as int] == sa_comp[(pc + 1) as int]);
                }
            },
            ComputeSites::Mma { .. } => {},
        }
        assert forall|q: int|
            sk.wait_full_pc + 1 < q < sk.loop_back_pc && !is_compute_pc(&compute, q as usize) && q
                != sk.arrive_empty_pc implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.arrive_empty_pc as int {
                assert(sym_at@[q] == sa_comp[q]);
                if q + 1 < sk.arrive_empty_pc as int {
                    assert(sym_at@[q + 1] == sa_comp[q + 1]);
                }
            } else {
                assert(sym_at@[q] == sa_pre_back[q]);
                if q + 1 < sk.loop_back_pc as int {
                    assert(sym_at@[q + 1] == sa_pre_back[q + 1]);
                }
            }
        }
        reveal(compute_back_ok);
    }
    Some(compute)
}

fn extract_compute_back_mma(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_comp: SymRegFile,
    l_hdr: u32,
) -> (out: Option<ComputeSites>)
    requires
        16 <= lines@.len() <= 1_000_000,
        old(sym_at)@.len() == sk.wait_full_pc + 2,
        sym_dims_ok(cur_comp, p),
        sk.loop_hdr_pc < sk.wait_full_pc && sk.wait_full_pc + 2 < sk.arrive_empty_pc
            && sk.arrive_empty_pc < sk.loop_back_pc && sk.loop_back_pc + 1 < lines@.len(),
        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
            && rl.slot_stride <= 1_048_576,
        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
        1 <= m_panels <= 2 && (n_panels == 1 || n_panels == 2 || n_panels == 4) && 1 <= k_steps <= 4
            && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels && rl.tile_k == 16 * k_steps,
        sk.acc_regs@.len() == (PipelineKind::MmaSync { m_panels, n_panels, k_steps }).num_acc(),
    ensures
        out is Some ==> {
            let compute = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == sk.loop_back_pc + 1
            &&& sa[(sk.wait_full_pc + 2) as int] == cur_comp
            &&& (forall|k: int| 0 <= k < sk.wait_full_pc + 2 ==> sa[k] == old(sym_at)@[k])
            &&& compute_back_ok(
                p,
                l,
                *env,
                *rl,
                PipelineKind::MmaSync { m_panels, n_panels, k_steps },
                sk.acc_regs@,
                lines@,
                sa,
                compute,
                sk.loop_hdr_pc,
                sk.wait_full_pc,
                sk.arrive_empty_pc,
                sk.loop_back_pc,
                l_hdr,
            )
        },
{
    let (cur, compute) = walk_compute_mma(
        p,
        l,
        env,
        rl,
        &sk.acc_regs,
        m_panels,
        n_panels,
        k_steps,
        lines,
        sym_at,
        cur_comp,
        sk.wait_full_pc + 2,
        sk.arrive_empty_pc,
    )?;
    let ghost sa_comp = sym_at@;
    let arr_target = match_mbar_arrive_line(&lines[sk.arrive_empty_pc])?;
    if !check_mbar_target_exec(&cur, arr_target, rl.empty_region, 8, 0) {
        return None;
    }
    let cur_after_arr = cur.clone_file();
    proof {
        lemma_sym_subsumes_eq(cur, cur_after_arr);
    }
    sym_at.push(cur);
    let ghost sa_arr = sym_at@;
    let cur = step_pure_range(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_arr,
        sk.arrive_empty_pc + 1,
        sk.loop_back_pc,
        false,
    )?;
    let ghost sa_pre_back = sym_at@;
    if match_branch_line(&lines[sk.loop_back_pc]) != Some(l_hdr) {
        return None;
    }
    if !check_sym_backedge_compat(&cur, &sym_at[sk.loop_hdr_pc]) {
        return None;
    }
    sym_at.push(cur);
    proof {
        assert forall|k: int| 0 <= k < sk.arrive_empty_pc implies sym_at@[k] == sa_comp[k] by {
            assert(sa_pre_back[k] == sa_arr[k] && sa_arr[k] == sa_comp[k]);
        }
        assert forall|k: int| 0 <= k < sk.wait_full_pc + 2 implies sym_at@[k] == old(
            sym_at,
        )@[k] by {
            assert(sym_at@[k] == sa_comp[k] && sa_comp[k] == old(sym_at)@[k]);
        }
        assert(sym_at@[(sk.wait_full_pc + 2) as int] == cur_comp
            && sym_at@[sk.arrive_empty_pc as int] == sa_arr[sk.arrive_empty_pc as int]
            && sym_at@[sk.loop_hdr_pc as int] == sa_pre_back[sk.loop_hdr_pc as int]);
        assert(sym_subsumes(
            sym_at@[sk.arrive_empty_pc as int],
            sym_at@[(sk.arrive_empty_pc + 1) as int],
        )) by {
            if sk.arrive_empty_pc + 1 < sk.loop_back_pc {
                assert(sym_at@[(sk.arrive_empty_pc + 1) as int] == sa_pre_back[(sk.arrive_empty_pc
                    + 1) as int]);
            }
        }
        assert forall|k: int| sk.wait_full_pc + 2 <= k < sym_at@.len() implies sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < sk.arrive_empty_pc as int {
                assert(sym_at@[k] == sa_comp[k]);
            } else if k < sk.loop_back_pc as int {
                assert(sym_at@[k] == sa_pre_back[k]);
            }
        }
        match &compute {
            ComputeSites::Mma { loads, steps } => {
                assert(forall|k: int|
                    sk.wait_full_pc + 2 <= k <= sk.arrive_empty_pc ==> sym_at@[k] == sa_arr[k]) by {
                    assert forall|k: int|
                        sk.wait_full_pc + 2 <= k <= sk.arrive_empty_pc implies sym_at@[k]
                        == sa_arr[k] by {
                        if k < sk.arrive_empty_pc as int {
                            assert(sym_at@[k] == sa_comp[k] && sa_arr[k] == sa_comp[k]);
                        }
                    }
                }
                lemma_mma_compute_sites_frame(
                    *rl,
                    m_panels,
                    n_panels,
                    k_steps,
                    sk.acc_regs@,
                    lines@,
                    sa_arr,
                    sym_at@,
                    (sk.wait_full_pc + 2) as usize,
                    sk.arrive_empty_pc,
                    loads@,
                    steps@,
                );
            },
            ComputeSites::Wgmma { .. } => {},
        }
        assert forall|q: int|
            sk.wait_full_pc + 1 < q < sk.loop_back_pc && !is_compute_pc(&compute, q as usize) && q
                != sk.arrive_empty_pc implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            false,
        ) by {
            if q < sk.arrive_empty_pc as int {
                assert(sym_at@[q] == sa_comp[q]);
                if q + 1 < sk.arrive_empty_pc as int {
                    assert(sym_at@[q + 1] == sa_comp[q + 1]);
                }
            } else {
                assert(sym_at@[q] == sa_pre_back[q]);
                if q + 1 < sk.loop_back_pc as int {
                    assert(sym_at@[q + 1] == sa_pre_back[q + 1]);
                }
            }
        }
        reveal(compute_back_ok);
    }
    Some(compute)
}

fn extract_compute_and_back(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    rl: &RingLayout,
    kind: PipelineKind,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_comp: SymRegFile,
    l_hdr: u32,
) -> (out: Option<ComputeSites>)
    requires
        16 <= lines@.len() <= 1_000_000,
        old(sym_at)@.len() == sk.wait_full_pc + 2,
        sym_dims_ok(cur_comp, p),
        sk.loop_hdr_pc < sk.wait_full_pc && sk.wait_full_pc + 2 < sk.arrive_empty_pc
            && sk.arrive_empty_pc < sk.loop_back_pc && sk.loop_back_pc + 1 < lines@.len(),
        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
            && rl.slot_stride <= 1_048_576,
        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
        sk.acc_regs@.len() == kind.num_acc(),
        match kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => rl.tile_m == 64 && rl.tile_n == n_dim && (
            n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64) && (k_steps == 1 || k_steps
                == 2 || k_steps == 4) && rl.tile_k == 16 * k_steps,
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => 1 <= m_panels <= 2 && (n_panels
                == 1 || n_panels == 2 || n_panels == 4) && 1 <= k_steps <= 4 && rl.tile_m == 16
                * m_panels && rl.tile_n == 8 * n_panels && rl.tile_k == 16 * k_steps,
        },
    ensures
        out is Some ==> {
            let compute = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == sk.loop_back_pc + 1
            &&& sa[(sk.wait_full_pc + 2) as int] == cur_comp
            &&& (forall|k: int| 0 <= k < sk.wait_full_pc + 2 ==> sa[k] == old(sym_at)@[k])
            &&& compute_back_ok(
                p,
                l,
                *env,
                *rl,
                kind,
                sk.acc_regs@,
                lines@,
                sa,
                compute,
                sk.loop_hdr_pc,
                sk.wait_full_pc,
                sk.arrive_empty_pc,
                sk.loop_back_pc,
                l_hdr,
            )
        },
{
    match kind {
        PipelineKind::WgmmaSs { n_dim, k_steps } => extract_compute_back_wgmma(
            p,
            l,
            env,
            rl,
            n_dim,
            k_steps,
            sk,
            lines,
            sym_at,
            cur_comp,
            l_hdr,
        ),
        PipelineKind::MmaSync { m_panels, n_panels, k_steps } => extract_compute_back_mma(
            p,
            l,
            env,
            rl,
            m_panels,
            n_panels,
            k_steps,
            sk,
            lines,
            sym_at,
            cur_comp,
            l_hdr,
        ),
    }
}

fn extract_pipeline_tail(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &SymEnv,
    cs: &ContractionSpec,
    rl: &RingLayout,
    kind: PipelineKind,
    sk: &RawSkeleton,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<SymRegFile>,
    cur_comp: SymRegFile,
    loop_br_sym: SymRegFile,
    loop_exit_pc: usize,
    ret_pc: usize,
    l_hdr: u32,
) -> (out: Option<(ComputeSites, Vec<OutStoreSite>)>)
    requires
        16 <= lines@.len() <= 1_000_000,
        ret_pc == lines@.len() - 1,
        old(sym_at)@.len() == sk.wait_full_pc + 2,
        sym_dims_ok(cur_comp, p) && sym_dims_ok(loop_br_sym, p),
        sk.loop_hdr_pc < sk.wait_full_pc && sk.wait_full_pc + 2 < sk.arrive_empty_pc
            && sk.arrive_empty_pc < sk.loop_back_pc && loop_exit_pc == sk.loop_back_pc + 1
            && loop_exit_pc < ret_pc,
        32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
        rl.a_off + rl.a_bytes <= rl.b_off && rl.b_off + rl.b_bytes <= rl.slot_stride
            && rl.slot_stride <= 1_048_576,
        rl.a_bytes == 2 * rl.tile_m * rl.tile_k && rl.b_bytes == 2 * rl.tile_n * rl.tile_k,
        sk.acc_regs@.len() == kind.num_acc(),
        env.out_buf == rl.out_buf && env.tile_m == rl.tile_m && env.tile_n == rl.tile_n
            && env.m_axis == rl.m_axis && env.n_axis == rl.n_axis && env.batch_dim == rl.batch_dim,
        match kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => rl.tile_m == 64 && rl.tile_n == n_dim && (
            n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64) && (k_steps == 1 || k_steps
                == 2 || k_steps == 4) && rl.tile_k == 16 * k_steps,
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => 1 <= m_panels <= 2 && (n_panels
                == 1 || n_panels == 2 || n_panels == 4) && 1 <= k_steps <= 4 && rl.tile_m == 16
                * m_panels && rl.tile_n == 8 * n_panels && rl.tile_k == 16 * k_steps,
        },
    ensures
        out is Some ==> {
            let (compute, store_sites) = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == lines@.len()
            &&& sa[(sk.wait_full_pc + 2) as int] == cur_comp
            &&& sa[loop_exit_pc as int] == loop_br_sym
            &&& (forall|k: int| 0 <= k < sk.wait_full_pc + 2 ==> sa[k] == old(sym_at)@[k])
            &&& tail_ok(
                p,
                l,
                *env,
                *cs,
                *rl,
                kind,
                sk.acc_regs@,
                lines@,
                sa,
                compute,
                store_sites@,
                sk.loop_hdr_pc,
                sk.wait_full_pc,
                sk.arrive_empty_pc,
                sk.loop_back_pc,
                loop_exit_pc,
                ret_pc,
                l_hdr,
            )
        },
{
    let compute = extract_compute_and_back(
        p,
        l,
        env,
        rl,
        kind,
        sk,
        lines,
        sym_at,
        cur_comp,
        l_hdr,
    )?;
    let ghost sa_back = sym_at@;
    let cur_exit = loop_br_sym.clone_file();
    proof {
        lemma_sym_subsumes_eq(loop_br_sym, cur_exit);
    }
    sym_at.push(loop_br_sym);
    let (cur_ret, store_sites) = walk_epilogue_stores(
        p,
        l,
        env,
        cs,
        kind,
        lines,
        sym_at,
        cur_exit,
        loop_exit_pc + 1,
        ret_pc,
    )?;
    let ghost sa_st = sym_at@;
    sym_at.push(cur_ret);
    proof {
        assert(sym_at@.subrange(0, sk.loop_back_pc + 1) =~= sa_back);
        assert(sym_at@[loop_exit_pc as int] == loop_br_sym);
        assert(store_sites@.len() >= 1 && loop_exit_pc < store_sites@[0].pc < ret_pc);
        assert(sym_at@[(loop_exit_pc + 1) as int] == sa_st[(loop_exit_pc + 1) as int]);
        assert(sym_subsumes(sym_at@[loop_exit_pc as int], sym_at@[(loop_exit_pc + 1) as int]));
        assert forall|i: int| 0 <= i < store_sites@.len() implies {
            let st = #[trigger] store_sites@[i];
            sym_at@[st.pc as int] == sa_st[st.pc as int] && sym_subsumes(
                sym_at@[st.pc as int],
                sym_at@[(st.pc + 1) as int],
            )
        } by {
            let st = store_sites@[i];
            assert(sym_at@[st.pc as int] == sa_st[st.pc as int]);
            if st.pc + 1 < ret_pc {
                assert(sym_at@[(st.pc + 1) as int] == sa_st[(st.pc + 1) as int]);
            }
        }
        assert forall|q: int|
            loop_exit_pc < q < ret_pc && !(exists|i: int|
                0 <= i < store_sites@.len() && (#[trigger] store_sites@[i]).pc
                    == q) implies pure_line_at(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
            true,
        ) by {
            assert(sym_at@[q] == sa_st[q]);
            if q + 1 < ret_pc as int {
                assert(sym_at@[q + 1] == sa_st[q + 1]);
            }
        }
        reveal(tail_ok);
    }
    Some((compute, store_sites))
}

proof fn lemma_finalize_compute(
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    l_hdr: u32,
)
    requires
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => l.target_arch.spec_supports_wgmma()
                && plan.rl.num_threads == 128 && plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim
                && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64) && (k_steps == 1
                || k_steps == 2 || k_steps == 4) && plan.rl.tile_k == 16 * k_steps && (
            plan.rl.swizzle_a is Xor32B || plan.rl.swizzle_a is Xor64B
                || plan.rl.swizzle_a is Xor128B) && (plan.rl.swizzle_b is Xor32B
                || plan.rl.swizzle_b is Xor64B || plan.rl.swizzle_b is Xor128B)
                && swizzle_period_bytes(plan.rl.swizzle_a) == 2 * (plan.rl.tile_k as int)
                && swizzle_period_bytes(plan.rl.swizzle_b) == 2 * (plan.rl.tile_k as int),
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => (l.target_arch.spec_is_hopper()
                || l.target_arch.spec_is_blackwell()) && plan.rl.num_threads == 32 && (m_panels == 1
                || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4) && (k_steps
                == 1 || k_steps == 2 || k_steps == 4) && plan.rl.tile_m == 16 * m_panels
                && plan.rl.tile_n == 8 * n_panels && plan.rl.tile_k == 16 * k_steps,
        },
        plan.wait_full_pc + 2 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
            && plan.loop_back_pc < lines.len(),
        plan.sym_at@.len() == lines.len(),
        tail_ok(
            p,
            l,
            plan.env,
            plan.cs,
            plan.rl,
            plan.kind,
            plan.acc_regs@,
            lines,
            plan.sym_at@,
            plan.compute,
            plan.store_sites@,
            plan.loop_hdr_pc,
            plan.wait_full_pc,
            plan.arrive_empty_pc,
            plan.loop_back_pc,
            plan.loop_exit_pc,
            plan.ret_pc,
            l_hdr,
        ),
    ensures
        plan.compute_valid(l, lines),
{
    reveal(tail_ok);
    reveal(compute_back_ok);
    reveal(PipelinePlan::compute_valid);
    let sa_cb = plan.sym_at@.subrange(0, plan.loop_back_pc + 1);
    match &plan.compute {
        ComputeSites::Wgmma { fence_pc, step_pcs, commit_pc, wait_pc } => {
            reveal(wgmma_pcs_sorted);
            assert(sa_cb[*fence_pc as int] == plan.sym_at@[*fence_pc as int] && sa_cb[(*fence_pc
                + 1) as int] == plan.sym_at@[(*fence_pc + 1) as int] && sa_cb[*commit_pc as int]
                == plan.sym_at@[*commit_pc as int] && sa_cb[(*commit_pc + 1) as int]
                == plan.sym_at@[(*commit_pc + 1) as int] && sa_cb[*wait_pc as int]
                == plan.sym_at@[*wait_pc as int] && sa_cb[(*wait_pc + 1) as int] == plan.sym_at@[(
            *wait_pc + 1) as int]);
            assert forall|ks: int| 0 <= ks < step_pcs@.len() implies {
                let pc = #[trigger] step_pcs@[ks];
                sa_cb[pc as int] == plan.sym_at@[pc as int] && sa_cb[(pc + 1) as int]
                    == plan.sym_at@[(pc + 1) as int]
            } by {}
        },
        ComputeSites::Mma { loads, steps } => {
            match plan.kind {
                PipelineKind::MmaSync { m_panels, n_panels, k_steps } => {
                    lemma_mma_compute_sites_frame(
                        plan.rl,
                        m_panels,
                        n_panels,
                        k_steps,
                        plan.acc_regs@,
                        lines,
                        sa_cb,
                        plan.sym_at@,
                        (plan.wait_full_pc + 2) as usize,
                        plan.arrive_empty_pc,
                        loads@,
                        steps@,
                    );
                },
                PipelineKind::WgmmaSs { .. } => {},
            }
        },
    }
}

proof fn lemma_finalize_pure(
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    pref_sa: Seq<SymRegFile>,
    mid_sa: Seq<SymRegFile>,
    cur_body: SymRegFile,
    cur_comp: SymRegFile,
    loop_br_sym: SymRegFile,
    l_hdr: u32,
    l_exit: u32,
)
    requires
        16 <= lines.len() <= 1_000_000,
        0 < plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
            && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
            && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
            && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 2 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
            && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
            && plan.ret_pc == lines.len() - 1,
        plan.sym_at@.len() == lines.len(),
        forall|k: int| 0 <= k <= plan.loop_br_pc ==> plan.sym_at@[k] == pref_sa[k],
        forall|k: int| 0 <= k < plan.wait_full_pc + 2 ==> plan.sym_at@[k] == mid_sa[k],
        prefix_ok(
            p,
            l,
            plan.env,
            plan.rl,
            plan.acc_regs@,
            lines,
            pref_sa,
            plan.init_sites@,
            plan.pre_loop_sym,
            loop_br_sym,
            cur_body,
            plan.init_br_pc,
            plan.init_fence_pc,
            plan.init_join_pc,
            plan.barsync_pc,
            plan.loop_hdr_pc,
            plan.loop_br_pc,
            plan.loop_exit_pc,
            l_hdr,
            l_exit,
        ),
        prod_and_wait_ok(
            p,
            l,
            plan.env,
            plan.rl,
            lines,
            mid_sa,
            cur_comp,
            plan.prod_sites,
            plan.loop_br_pc,
            plan.prod_br_pc,
            plan.wait_empty_pc,
            plan.prod_join_pc,
            plan.wait_full_pc,
        ),
        tail_ok(
            p,
            l,
            plan.env,
            plan.cs,
            plan.rl,
            plan.kind,
            plan.acc_regs@,
            lines,
            plan.sym_at@,
            plan.compute,
            plan.store_sites@,
            plan.loop_hdr_pc,
            plan.wait_full_pc,
            plan.arrive_empty_pc,
            plan.loop_back_pc,
            plan.loop_exit_pc,
            plan.ret_pc,
            l_hdr,
        ),
    ensures
        plan.pure_lines_valid(l, lines),
{
    reveal(PipelinePlan::pure_lines_valid);
    assert forall|pc: usize| #[trigger] plan.is_pure_pc(pc) implies (pc as int) + 1 < lines.len()
        && pure_line_at(
        l,
        plan.env,
        lines[pc as int],
        plan.sym_at@[pc as int],
        plan.next_sym_after(pc),
        (pc as int) >= (plan.loop_exit_pc as int),
    ) by {
        let q = pc as int;
        if q < plan.loop_br_pc as int {
            reveal(prefix_ok);
            assert(pref_sa[q] == plan.sym_at@[q]);
            if q + 1 != plan.loop_hdr_pc as int {
                assert(pref_sa[q + 1] == plan.sym_at@[q + 1]);
            }
        } else if q < plan.wait_full_pc as int - 1 {
            reveal(prod_and_wait_ok);
            assert(mid_sa[q] == plan.sym_at@[q] && mid_sa[q + 1] == plan.sym_at@[q + 1]);
        } else if q < plan.loop_back_pc as int {
            reveal(tail_ok);
            reveal(compute_back_ok);
            let sa_cb = plan.sym_at@.subrange(0, plan.loop_back_pc + 1);
            assert(sa_cb[q] == plan.sym_at@[q] && sa_cb[q + 1] == plan.sym_at@[q + 1]);
        } else {
            reveal(tail_ok);
        }
    }
}

proof fn lemma_finalize_sites(
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    pref_sa: Seq<SymRegFile>,
    mid_sa: Seq<SymRegFile>,
    cur_body: SymRegFile,
    cur_comp: SymRegFile,
    loop_br_sym: SymRegFile,
    l_hdr: u32,
    l_exit: u32,
)
    requires
        16 <= lines.len() <= 1_000_000,
        plan.acc_regs@.len() == plan.kind.num_acc(),
        acc_regs_distinct(plan.acc_regs@),
        forall|i: int|
            0 <= i < plan.acc_regs@.len() ==> (plan.acc_regs@[i].id as int) < p.reg_f_count as int,
        0 < plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
            && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
            && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
            && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 2 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
            && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
            && plan.ret_pc == lines.len() - 1,
        lines[plan.ret_pc as int] == FlatPtxLine::Ret,
        plan.sym_at@.len() == lines.len(),
        plan.sym_at@[(plan.loop_br_pc + 1) as int] == cur_body,
        plan.sym_at@[(plan.wait_full_pc + 2) as int] == cur_comp,
        plan.sym_at@[plan.loop_exit_pc as int] == loop_br_sym,
        forall|k: int| 0 <= k <= plan.loop_br_pc ==> plan.sym_at@[k] == pref_sa[k],
        forall|k: int| 0 <= k < plan.wait_full_pc + 2 ==> plan.sym_at@[k] == mid_sa[k],
        prefix_ok(
            p,
            l,
            plan.env,
            plan.rl,
            plan.acc_regs@,
            lines,
            pref_sa,
            plan.init_sites@,
            plan.pre_loop_sym,
            loop_br_sym,
            cur_body,
            plan.init_br_pc,
            plan.init_fence_pc,
            plan.init_join_pc,
            plan.barsync_pc,
            plan.loop_hdr_pc,
            plan.loop_br_pc,
            plan.loop_exit_pc,
            l_hdr,
            l_exit,
        ),
        prod_and_wait_ok(
            p,
            l,
            plan.env,
            plan.rl,
            lines,
            mid_sa,
            cur_comp,
            plan.prod_sites,
            plan.loop_br_pc,
            plan.prod_br_pc,
            plan.wait_empty_pc,
            plan.prod_join_pc,
            plan.wait_full_pc,
        ),
        tail_ok(
            p,
            l,
            plan.env,
            plan.cs,
            plan.rl,
            plan.kind,
            plan.acc_regs@,
            lines,
            plan.sym_at@,
            plan.compute,
            plan.store_sites@,
            plan.loop_hdr_pc,
            plan.wait_full_pc,
            plan.arrive_empty_pc,
            plan.loop_back_pc,
            plan.loop_exit_pc,
            plan.ret_pc,
            l_hdr,
        ),
        plan.compute_valid(l, lines),
    ensures
        plan.sites_valid(p, l, lines),
{
    assert(forall|k: int|
        0 <= k < plan.sym_at@.len() ==> sym_dims_ok(#[trigger] plan.sym_at@[k], p)) by {
        assert forall|k: int| 0 <= k < plan.sym_at@.len() implies sym_dims_ok(
            #[trigger] plan.sym_at@[k],
            p,
        ) by {
            if k <= plan.loop_br_pc as int {
                reveal(prefix_ok);
                assert(plan.sym_at@[k] == pref_sa[k]);
            } else if k < plan.wait_full_pc as int + 2 {
                reveal(prod_and_wait_ok);
                assert(plan.sym_at@[k] == mid_sa[k]);
            } else if k <= plan.loop_back_pc as int {
                reveal(tail_ok);
                reveal(compute_back_ok);
                assert(plan.sym_at@.subrange(0, plan.loop_back_pc + 1)[k] == plan.sym_at@[k]);
            } else {
                reveal(tail_ok);
            }
        }
    }
    assert(match lines[plan.arrive_empty_pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => mbar_target_matches(
            plan.sym_at@[plan.arrive_empty_pc as int],
            target,
            plan.rl.empty_region,
            8,
            0,
        ) && sym_subsumes(
            plan.sym_at@[plan.arrive_empty_pc as int],
            plan.sym_at@[(plan.arrive_empty_pc + 1) as int],
        ),
        _ => false,
    } && lines[plan.loop_back_pc as int] == (FlatPtxLine::Branch { target_label: l_hdr })
        && sym_backedge_compat(
        plan.sym_at@[plan.loop_back_pc as int],
        plan.sym_at@[plan.loop_hdr_pc as int],
    )) by {
        reveal(tail_ok);
        reveal(compute_back_ok);
        let sa_cb = plan.sym_at@.subrange(0, plan.loop_back_pc + 1);
        assert(sa_cb[plan.arrive_empty_pc as int] == plan.sym_at@[plan.arrive_empty_pc as int]
            && sa_cb[(plan.arrive_empty_pc + 1) as int] == plan.sym_at@[(plan.arrive_empty_pc
            + 1) as int] && sa_cb[plan.loop_back_pc as int]
            == plan.sym_at@[plan.loop_back_pc as int] && sa_cb[plan.loop_hdr_pc as int]
            == plan.sym_at@[plan.loop_hdr_pc as int]);
    }
    assert(plan.sym_at@.subrange(0, plan.loop_br_pc + 1) =~= pref_sa) by {
        reveal(prefix_ok);
    }
    assert(plan.sym_at@.subrange(0, plan.wait_full_pc + 2) =~= mid_sa) by {
        reveal(prod_and_wait_ok);
    }
    let sa_pref = plan.sym_at@.subrange(0, plan.loop_br_pc + 1);
    let sa_mid = plan.sym_at@.subrange(0, plan.wait_full_pc + 2);
    reveal(prefix_ok);
    reveal(prod_and_wait_ok);
    reveal(tail_ok);
    reveal(PipelinePlan::sites_valid);
    assert(sa_pref[0] == plan.sym_at@[0]);
    assert(sa_pref[plan.init_br_pc as int] == plan.sym_at@[plan.init_br_pc as int]);
    assert(sa_pref[(plan.init_br_pc + 1) as int] == plan.sym_at@[(plan.init_br_pc + 1) as int]);
    assert(sa_pref[plan.init_fence_pc as int] == plan.sym_at@[plan.init_fence_pc as int]);
    assert(sa_pref[(plan.init_fence_pc + 1) as int] == plan.sym_at@[(plan.init_fence_pc
        + 1) as int]);
    assert(sa_pref[plan.init_join_pc as int] == plan.sym_at@[plan.init_join_pc as int]);
    assert(sa_pref[(plan.init_join_pc + 1) as int] == plan.sym_at@[(plan.init_join_pc + 1) as int]);
    assert(sa_pref[plan.barsync_pc as int] == plan.sym_at@[plan.barsync_pc as int]);
    assert(sa_pref[plan.loop_hdr_pc as int] == plan.sym_at@[plan.loop_hdr_pc as int]);
    assert(sa_pref[(plan.loop_hdr_pc + 1) as int] == plan.sym_at@[(plan.loop_hdr_pc + 1) as int]);
    assert(sa_pref[plan.loop_br_pc as int] == plan.sym_at@[plan.loop_br_pc as int]);
    assert(sa_mid[plan.prod_br_pc as int] == plan.sym_at@[plan.prod_br_pc as int]);
    assert(sa_mid[(plan.prod_br_pc + 1) as int] == plan.sym_at@[(plan.prod_br_pc + 1) as int]);
    assert(sa_mid[plan.prod_join_pc as int] == plan.sym_at@[plan.prod_join_pc as int]);
    assert(sa_mid[(plan.prod_join_pc + 1) as int] == plan.sym_at@[(plan.prod_join_pc + 1) as int]);
    assert(sa_mid[(plan.wait_empty_pc - 1) as int] == plan.sym_at@[(plan.wait_empty_pc
        - 1) as int]);
    assert(sa_mid[plan.wait_empty_pc as int] == plan.sym_at@[plan.wait_empty_pc as int]);
    assert(sa_mid[(plan.wait_empty_pc + 1) as int] == plan.sym_at@[(plan.wait_empty_pc
        + 1) as int]);
    assert(sa_mid[(plan.wait_empty_pc + 2) as int] == plan.sym_at@[(plan.wait_empty_pc
        + 2) as int]);
    assert(sa_mid[(plan.wait_full_pc - 1) as int] == plan.sym_at@[(plan.wait_full_pc - 1) as int]);
    assert(sa_mid[plan.wait_full_pc as int] == plan.sym_at@[plan.wait_full_pc as int]);
    assert(sa_mid[(plan.wait_full_pc + 1) as int] == plan.sym_at@[(plan.wait_full_pc + 1) as int]);
    assert forall|i: int| 0 <= i < plan.init_sites@.len() implies {
        let pc = (#[trigger] plan.init_sites@[i]).pc;
        sa_pref[pc as int] == plan.sym_at@[pc as int] && sa_pref[(pc + 1) as int] == plan.sym_at@[(
        pc + 1) as int]
    } by {}
    assert forall|i: int| 0 <= i < 3 implies {
        let pc = (#[trigger] plan.prod_sites@[i]).pc;
        sa_mid[pc as int] == plan.sym_at@[pc as int] && sa_mid[(pc + 1) as int] == plan.sym_at@[(pc
            + 1) as int]
    } by {}
}

proof fn lemma_finalize_pipeline_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    plan: &PipelinePlan,
    pref_sa: Seq<SymRegFile>,
    mid_sa: Seq<SymRegFile>,
    cur_body: SymRegFile,
    cur_comp: SymRegFile,
    loop_br_sym: SymRegFile,
    l_hdr: u32,
    l_exit: u32,
)
    requires
        16 <= lines.len() <= 1_000_000,
        plan.cs.valid(s),
        plan.rl.valid(s, l, &plan.cs),
        grid_matches_ring(s, l, &plan.cs, plan.rl, plan.kind, plan.err),
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        plan.env_matches(),
        match plan.kind {
            PipelineKind::WgmmaSs { n_dim, k_steps } => l.target_arch.spec_supports_wgmma()
                && plan.rl.num_threads == 128 && plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim
                && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64) && (k_steps == 1
                || k_steps == 2 || k_steps == 4) && plan.rl.tile_k == 16 * k_steps && (
            plan.rl.swizzle_a is Xor32B || plan.rl.swizzle_a is Xor64B
                || plan.rl.swizzle_a is Xor128B) && (plan.rl.swizzle_b is Xor32B
                || plan.rl.swizzle_b is Xor64B || plan.rl.swizzle_b is Xor128B)
                && swizzle_period_bytes(plan.rl.swizzle_a) == 2 * (plan.rl.tile_k as int)
                && swizzle_period_bytes(plan.rl.swizzle_b) == 2 * (plan.rl.tile_k as int),
            PipelineKind::MmaSync { m_panels, n_panels, k_steps } => (l.target_arch.spec_is_hopper()
                || l.target_arch.spec_is_blackwell()) && plan.rl.num_threads == 32 && (m_panels == 1
                || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4) && (k_steps
                == 1 || k_steps == 2 || k_steps == 4) && plan.rl.tile_m == 16 * m_panels
                && plan.rl.tile_n == 8 * n_panels && plan.rl.tile_k == 16 * k_steps,
        },
        plan.acc_regs@.len() == plan.kind.num_acc(),
        acc_regs_distinct(plan.acc_regs@),
        forall|i: int|
            0 <= i < plan.acc_regs@.len() ==> (plan.acc_regs@[i].id as int) < p.reg_f_count as int,
        0 < plan.init_br_pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
            && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.loop_hdr_pc
            && plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod_br_pc
            && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
            < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc
            + 2 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
            && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
            && plan.ret_pc == lines.len() - 1,
        lines[plan.ret_pc as int] == FlatPtxLine::Ret,
        plan.sym_at@.len() == lines.len(),
        plan.sym_at@[(plan.loop_br_pc + 1) as int] == cur_body,
        plan.sym_at@[(plan.wait_full_pc + 2) as int] == cur_comp,
        plan.sym_at@[plan.loop_exit_pc as int] == loop_br_sym,
        forall|k: int| 0 <= k <= plan.loop_br_pc ==> plan.sym_at@[k] == pref_sa[k],
        forall|k: int| 0 <= k < plan.wait_full_pc + 2 ==> plan.sym_at@[k] == mid_sa[k],
        prefix_ok(
            p,
            l,
            plan.env,
            plan.rl,
            plan.acc_regs@,
            lines,
            pref_sa,
            plan.init_sites@,
            plan.pre_loop_sym,
            loop_br_sym,
            cur_body,
            plan.init_br_pc,
            plan.init_fence_pc,
            plan.init_join_pc,
            plan.barsync_pc,
            plan.loop_hdr_pc,
            plan.loop_br_pc,
            plan.loop_exit_pc,
            l_hdr,
            l_exit,
        ),
        prod_and_wait_ok(
            p,
            l,
            plan.env,
            plan.rl,
            lines,
            mid_sa,
            cur_comp,
            plan.prod_sites,
            plan.loop_br_pc,
            plan.prod_br_pc,
            plan.wait_empty_pc,
            plan.prod_join_pc,
            plan.wait_full_pc,
        ),
        tail_ok(
            p,
            l,
            plan.env,
            plan.cs,
            plan.rl,
            plan.kind,
            plan.acc_regs@,
            lines,
            plan.sym_at@,
            plan.compute,
            plan.store_sites@,
            plan.loop_hdr_pc,
            plan.wait_full_pc,
            plan.arrive_empty_pc,
            plan.loop_back_pc,
            plan.loop_exit_pc,
            plan.ret_pc,
            l_hdr,
        ),
    ensures
        plan.valid(s, p, l, lines),
{
    assert(plan.geo_valid(s, l)) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_finalize_compute(p, l, lines, plan, l_hdr);
    lemma_finalize_pure(
        p,
        l,
        lines,
        plan,
        pref_sa,
        mid_sa,
        cur_body,
        cur_comp,
        loop_br_sym,
        l_hdr,
        l_exit,
    );
    lemma_finalize_sites(
        p,
        l,
        lines,
        plan,
        pref_sa,
        mid_sa,
        cur_body,
        cur_comp,
        loop_br_sym,
        l_hdr,
        l_exit,
    );
}

/// Extract and fully verify a `PipelinePlan` from `(s, p, l, lines, cs)`.
pub(super) fn extract_pipeline_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
    cs: ContractionSpec,
) -> (out: Option<PipelinePlan>)
    requires
        cs.valid(s),
    ensures
        out is Some ==> out->Some_0.valid(s, p, l, lines@),
{
    if lines.len() < 16 || lines.len() > 1_000_000 {
        return None;
    }
    let sk = prescan_skeleton(p, l, &cs, lines)?;
    let (rl, env, kind, err) = validate_pipeline_geo(
        s,
        l,
        &cs,
        sk.stages,
        sk.full_region,
        sk.empty_region,
        sk.arena_region,
        sk.slot_stride,
        sk.a_off,
        sk.b_off,
        sk.scale_bits_cand,
    )?;
    let num_acc: usize = match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => (n_dim / 2) as usize,
        PipelineKind::MmaSync { m_panels, n_panels, .. } => (4 * m_panels * n_panels) as usize,
    };
    if sk.acc_regs.len() != num_acc || !check_acc_regs_distinct(&sk.acc_regs, p.reg_f_count) {
        return None;
    }
    let ret_pc = lines.len() - 1;
    if !is_ret_line(&lines[ret_pc]) {
        return None;
    }
    if sk.loop_hdr_pc >= ret_pc || sk.loop_back_pc >= ret_pc || sk.prod_br_pc >= ret_pc
        || sk.wait_empty_pc >= ret_pc || sk.prod_join_pc >= ret_pc || sk.wait_full_pc >= ret_pc
        || sk.arrive_empty_pc >= ret_pc || sk.init_br_pc >= ret_pc || sk.init_fence_pc >= ret_pc
        || sk.init_join_pc >= ret_pc || sk.barsync_pc >= ret_pc {
        return None;
    }
    let loop_br_pc = sk.loop_hdr_pc + 2;
    let loop_exit_pc = sk.loop_back_pc + 1;
    if !(0 < sk.init_br_pc && sk.init_br_pc < sk.init_fence_pc && sk.init_fence_pc < sk.init_join_pc
        && sk.init_join_pc < sk.barsync_pc && sk.barsync_pc < sk.loop_hdr_pc && loop_br_pc
        < sk.prod_br_pc && sk.prod_br_pc + 1 < sk.wait_empty_pc && sk.wait_empty_pc + 1
        < sk.prod_join_pc && sk.prod_join_pc + 1 < sk.wait_full_pc && sk.wait_full_pc + 2
        < sk.arrive_empty_pc && sk.arrive_empty_pc < sk.loop_back_pc && loop_exit_pc < ret_pc) {
        return None;
    }
    let (mut sym_at, init_sites, pre_loop_sym, loop_br_sym, cur_body, l_hdr, l_exit) =
        extract_pipeline_prefix(p, l, &env, &rl, &sk, lines, loop_br_pc, loop_exit_pc)?;
    let ghost pref_sa = sym_at@;
    let ghost cur_body_g = cur_body;
    let ghost loop_br_sym_g = loop_br_sym;
    let (cur_comp, prod_sites) = extract_pipeline_prod(
        p,
        l,
        &env,
        &rl,
        &sk,
        lines,
        &mut sym_at,
        cur_body,
        loop_br_pc,
    )?;
    let ghost mid_sa = sym_at@;
    let ghost cur_comp_g = cur_comp;
    proof {
        assert(rl.slot_stride <= 1_048_576) by {
            let i = choose|i: int|
                verikernel_model::launch::placement::names(l.shared_regions@, rl.arena_region, i)
                    && verikernel_model::launch::placement::region_bytes(l, l.shared_regions@[i])
                    >= (rl.stages as nat) * (rl.slot_stride as nat)
                    && verikernel_model::launch::placement::region_bytes(l, l.shared_regions@[i])
                    <= 1_048_576;
            assert((rl.stages as int) * (rl.slot_stride as int) <= 1_048_576);
            assert(rl.slot_stride <= 1_048_576) by (nonlinear_arith)
                requires
                    rl.stages >= 2,
                    (rl.stages as int) * (rl.slot_stride as int) <= 1_048_576,
            ;
        }
    }
    let (compute, store_sites) = extract_pipeline_tail(
        p,
        l,
        &env,
        &cs,
        &rl,
        kind,
        &sk,
        lines,
        &mut sym_at,
        cur_comp,
        loop_br_sym,
        loop_exit_pc,
        ret_pc,
        l_hdr,
    )?;
    let plan = PipelinePlan {
        cs,
        rl,
        env,
        err,
        kind,
        acc_regs: sk.acc_regs,
        init_br_pc: sk.init_br_pc,
        init_sites,
        init_fence_pc: sk.init_fence_pc,
        init_join_pc: sk.init_join_pc,
        barsync_pc: sk.barsync_pc,
        loop_hdr_pc: sk.loop_hdr_pc,
        loop_br_pc,
        prod_br_pc: sk.prod_br_pc,
        wait_empty_pc: sk.wait_empty_pc,
        prod_sites,
        prod_join_pc: sk.prod_join_pc,
        wait_full_pc: sk.wait_full_pc,
        compute,
        arrive_empty_pc: sk.arrive_empty_pc,
        loop_back_pc: sk.loop_back_pc,
        loop_exit_pc,
        store_sites,
        ret_pc,
        pre_loop_sym,
        sym_at,
    };
    proof {
        lemma_finalize_pipeline_plan(
            s,
            p,
            l,
            lines@,
            &plan,
            pref_sa,
            mid_sa,
            cur_body_g,
            cur_comp_g,
            loop_br_sym_g,
            l_hdr,
            l_exit,
        );
    }
    Some(plan)
}

} // verus!
