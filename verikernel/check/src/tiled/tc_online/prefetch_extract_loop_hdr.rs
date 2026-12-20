//! Verified loop-header discovery and symbolic loop-carry construction
//! (`pf_discover_loop_hdr`) for `stages - 1` prefetched contractions.
use super::prefetch_extract_scan::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Output of `pf_discover_loop_hdr`.
pub(super) struct PfLoopHdrOut {
    pub loop_br_pc: usize,
    pub loop_br_pred: Pred,
    pub loop_back_pc: usize,
    pub loop_exit_pc: usize,
    pub acc_regs: Vec<RegF32>,
    pub hdr_sym: PfSymFile,
}

fn pf_inst_dst_rd(inst: &KernelInst) -> Option<u32> {
    match *inst {
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. }
        | KernelInst::CvtU64U32 { dst_rd, .. }
        | KernelInst::OrB64Imm { dst_rd, .. }
        | KernelInst::AddU64 { dst_rd, .. }
        | KernelInst::AddU64Imm { dst_rd, .. }
        | KernelInst::MulWideU32 { dst_rd, .. } => Some(dst_rd.id),
        _ => None,
    }
}

fn pf_inst_dst_p(inst: &KernelInst) -> Option<u32> {
    match *inst {
        KernelInst::SetpU32 { dst_p, .. } | KernelInst::MbarrierWaitParity { pred: dst_p, .. } => {
            Some(dst_p.id)
        },
        _ => None,
    }
}

/// Verified check that `acc_regs` are pairwise distinct and `< reg_f_count`.
fn pf_check_acc_regs(acc_regs: &Vec<RegF32>, expected_len: usize, reg_f_count: u32) -> (ok: bool)
    ensures
        ok ==> {
            &&& acc_regs@.len() == expected_len
            &&& (forall|i: int| 0 <= i < acc_regs@.len() ==> (acc_regs@[i].id as int) < reg_f_count)
            &&& (forall|i: int, j: int|
                0 <= i < acc_regs@.len() && 0 <= j < acc_regs@.len() && i != j ==> acc_regs@[i].id
                    != acc_regs@[j].id)
        },
{
    if acc_regs.len() != expected_len {
        return false;
    }
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            forall|a: int| 0 <= a < i ==> (acc_regs@[a].id as int) < reg_f_count,
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < acc_regs@.len() && a != b ==> acc_regs@[a].id
                    != acc_regs@[b].id,
        decreases acc_regs@.len() - i,
    {
        if acc_regs[i].id >= reg_f_count {
            return false;
        }
        let mut j: usize = 0;
        while j < acc_regs.len()
            invariant
                0 <= i < acc_regs@.len() && 0 <= j <= acc_regs@.len(),
                forall|b: int| 0 <= b < j && b != i ==> acc_regs@[i as int].id != acc_regs@[b].id,
            decreases acc_regs@.len() - j,
        {
            if j != i && acc_regs[j].id == acc_regs[i].id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Discover loop skeleton, accumulator registers, and verified `hdr_sym` at `loop_hdr_pc`.
pub(super) fn pf_discover_loop_hdr(
    p: &KernelProgram,
    lay: &PrefetchLayout,
    lines: &Vec<FlatPtxLine>,
    loop_hdr_pc: usize,
    mid_at_hdr: &PfSymFile,
) -> (out: Option<PfLoopHdrOut>)
    requires
        loop_hdr_pc < lines@.len(),
        pf_sym_dims_ok(*mid_at_hdr, p),
        2 <= lay.stages <= 16,
        lay.is_tma_epi() ==> (lay.tile_n == 64 || lay.tile_n == 128 || lay.tile_n == 256),
        !lay.is_tma_epi() ==> (lay.tile_m == 32 && lay.tile_n == 32),
        p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            &&& o.loop_br_pc == loop_hdr_pc + 2
            &&& o.loop_br_pc < o.loop_back_pc && o.loop_exit_pc == o.loop_back_pc + 1
            &&& o.loop_exit_pc < lines@.len()
            &&& (exists|hlbl: u32|
                lines@[loop_hdr_pc as int] == (FlatPtxLine::Label { id: hlbl }) && spec_find_label(
                    lines@,
                    hlbl,
                ) == Some(loop_hdr_pc as nat) && lines@[o.loop_back_pc as int] == (
                FlatPtxLine::Branch { target_label: hlbl }))
            &&& pf_branch_if_neg(lines@, o.loop_br_pc as int, o.loop_br_pred, o.loop_exit_pc as int)
            &&& pf_sym_dims_ok(o.hdr_sym, p)
            &&& o.acc_regs@.len() == lay.num_acc()
            &&& (forall|i: int|
                0 <= i < o.acc_regs@.len() ==> (o.acc_regs@[i].id as int) < p.reg_f_count)
            &&& (forall|i: int, j: int|
                0 <= i < o.acc_regs@.len() && 0 <= j < o.acc_regs@.len() && i != j
                    ==> o.acc_regs@[i].id != o.acc_regs@[j].id)
            &&& pf_sym_loop_entry_ok(lay.stages, o.acc_regs@, *mid_at_hdr, o.hdr_sym)
        },
{
    if lines.len() - loop_hdr_pc < 10 {
        return None;
    }
    let hlbl = match lines[loop_hdr_pc] {
        FlatPtxLine::Label { id } => id,
        _ => return None,
    };
    if pf_find_label(lines, hlbl)? != loop_hdr_pc {
        return None;
    }
    let loop_br_pc = loop_hdr_pc + 2;
    let (loop_br_pred, exit_lbl) = match lines[loop_br_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred, target_label),
        _ => return None,
    };
    let loop_exit_pc = pf_find_label(lines, exit_lbl)?;
    if loop_exit_pc <= loop_br_pc + 4 {
        return None;
    }
    let loop_back_pc = loop_exit_pc - 1;
    if !matches!(lines[loop_back_pc], FlatPtxLine::Branch { target_label } if target_label == hlbl) {
        return None;
    }
    let iv_r = match lines[loop_hdr_pc + 1] {
        FlatPtxLine::Inst { inst: KernelInst::SetpU32 { op: CmpOp::Lt, lhs_r, .. } } => lhs_r,
        _ => return None,
    };
    let mut kp_opt: Option<Reg32> = None;
    let mut ps_opt: Option<Reg32> = None;
    let mut pp_opt: Option<Reg32> = None;
    let mut cs_opt: Option<Reg32> = None;
    let mut cp_opt: Option<Reg32> = None;
    let mut acc_regs: Vec<RegF32> = Vec::new();
    let mut mma_seen: usize = 0;
    let mut hdr = mid_at_hdr.clone_file();
    let mut pc = loop_hdr_pc + 1;
    while pc < loop_back_pc
        invariant
            loop_hdr_pc < pc <= loop_back_pc < lines@.len(),
            pf_sym_dims_ok(hdr, p),
        decreases loop_back_pc - pc,
    {
        if let FlatPtxLine::Inst { ref inst } = lines[pc] {
            if pc > loop_br_pc {
                match *inst {
                    KernelInst::SetpU32 { op: CmpOp::Lt, lhs_r, .. } if kp_opt.is_none() => {
                        kp_opt = Some(lhs_r);
                    },
                    KernelInst::ShlB32 { src_r, shift: 3, .. } => {
                        if ps_opt.is_none() {
                            ps_opt = Some(src_r);
                        } else if pp_opt.is_some() && cs_opt.is_none() {
                            cs_opt = Some(src_r);
                        }
                    },
                    KernelInst::MbarrierWaitParity { parity: ParityOperand::Reg { reg }, .. } => {
                        if pp_opt.is_none() {
                            pp_opt = Some(reg);
                        } else if cp_opt.is_none() {
                            cp_opt = Some(reg);
                        }
                    },
                    KernelInst::WgmmaMmaAsyncSsBf16 {
                        ref d_regs,
                        ..
                    } if lay.epi_bar_region.is_some() && acc_regs.is_empty() => {
                        let mut k: usize = 0;
                        while k < d_regs.len()
                            invariant
                                0 <= k <= d_regs@.len(),
                            decreases d_regs@.len() - k,
                        {
                            acc_regs.push(d_regs[k]);
                            k += 1;
                        }
                    },
                    KernelInst::MmaSyncBf16M16N8K16 { d_f4, .. } if lay.epi_bar_region.is_none()
                        && mma_seen < 8 => {
                        acc_regs.push(d_f4[0]);
                        acc_regs.push(d_f4[1]);
                        acc_regs.push(d_f4[2]);
                        acc_regs.push(d_f4[3]);
                        mma_seen += 1;
                    },
                    _ => {},
                }
            }
            let mut rid: usize = 0;
            while rid < hdr.r.len() && rid <= u32::MAX as usize
                invariant
                    0 <= rid <= hdr.r@.len(),
                    pf_sym_dims_ok(hdr, p),
                decreases hdr.r@.len() - rid,
            {
                if pf_exec_inst_writes_r(inst, rid as u32) {
                    hdr.r.set(rid, PfSymU32::Unknown);
                }
                rid += 1;
            }
            if let Some(rd_id) = pf_inst_dst_rd(inst) {
                if (rd_id as usize) < hdr.rd.len() {
                    hdr.rd.set(rd_id as usize, PfSymU64::Unknown);
                }
            }
            if let Some(p_id) = pf_inst_dst_p(inst) {
                if (p_id as usize) < hdr.p.len() {
                    hdr.p.set(p_id as usize, PfSymPred::Unknown);
                }
            }
        }
        pc += 1;
    }
    let exp_acc: usize = if lay.epi_bar_region.is_some() {
        (lay.tile_n / 2) as usize
    } else {
        32
    };
    if !pf_check_acc_regs(&acc_regs, exp_acc, p.reg_f_count) {
        return None;
    }
    let (kp_r, ps_r, pp_r, cs_r, cp_r) = (kp_opt?, ps_opt?, pp_opt?, cs_opt?, cp_opt?);
    if (iv_r.id as usize) >= hdr.r.len() || (kp_r.id as usize) >= hdr.r.len() || (cs_r.id as usize)
        >= hdr.r.len() || (cp_r.id as usize) >= hdr.r.len() || (ps_r.id as usize) >= hdr.r.len()
        || (pp_r.id as usize) >= hdr.r.len() {
        return None;
    }
    hdr.r.set(iv_r.id as usize, PfSymU32::LoopK);
    hdr.r.set(kp_r.id as usize, PfSymU32::LoopKProd);
    hdr.r.set(cs_r.id as usize, PfSymU32::CSlot);
    hdr.r.set(cp_r.id as usize, PfSymU32::CPar);
    hdr.r.set(ps_r.id as usize, PfSymU32::PSlot);
    hdr.r.set(pp_r.id as usize, PfSymU32::PPar);
    let mut fi: usize = 0;
    while fi < hdr.f.len()
        invariant
            0 <= fi <= hdr.f@.len(),
            pf_sym_dims_ok(hdr, p),
        decreases hdr.f@.len() - fi,
    {
        hdr.f.set(fi, PfSymF32::Unknown);
        fi += 1;
    }
    let mut ai: usize = 0;
    while ai < acc_regs.len()
        invariant
            0 <= ai <= acc_regs@.len() == exp_acc <= 128,
            pf_sym_dims_ok(hdr, p),
            forall|k: int| 0 <= k < acc_regs@.len() ==> (acc_regs@[k].id as int) < p.reg_f_count,
        decreases acc_regs@.len() - ai,
    {
        hdr.f.set(acc_regs[ai].id as usize, PfSymF32::Acc(ai as u32));
        ai += 1;
    }
    if !pf_check_loop_entry(lay.stages, &acc_regs, mid_at_hdr, &hdr) {
        return None;
    }
    Some(
        PfLoopHdrOut {
            loop_br_pc,
            loop_br_pred,
            loop_back_pc,
            loop_exit_pc,
            acc_regs,
            hdr_sym: hdr,
        },
    )
}

} // verus!
