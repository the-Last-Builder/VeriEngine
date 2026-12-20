//! Hint-free top-level plan extractor (`extract_tc_online_plan`) unifying
//! geometry extraction, prologue discovery & symbolic certification,
//! Hopper/Blackwell loop matching, epilogue matching, and bank disjointness.
use super::plan_disjoint::*;
use super::plan_epi::*;
use super::plan_epi_exec::*;
use super::plan_geo::*;
use super::plan_mma::*;
use super::plan_mma_exec::*;
use super::plan_prologue::*;
use super::plan_prologue_exec::*;
use super::plan_sym::*;
use super::plan_sym_exec::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::plan_wgmma_exec::*;
use super::spec_nd::*;
use super::spec_nd_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Complete static plan validity predicate unifying geometry, register bank
/// disjointness, prologue, loop body (Hopper or Blackwell), and epilogue.
#[verifier::opaque]
pub open spec fn tc_plan_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    plan: &TcOnlinePlan,
    pm: &TcPrologueMeta,
) -> bool {
    &&& plan.geo.valid(s, l, &plan.sp)
    &&& tc_regs_disjoint(p, &plan.geo, &plan.regs, &plan.lp, &plan.epi)
    &&& pm.init_if_pc == plan.pcs.init_if_pc
    &&& pm.bar0_pc == plan.pcs.bar0_pc
    &&& pm.load_if_pc == plan.pcs.load_if_pc
    &&& pm.q_wait_pc == plan.pcs.q_wait_pc
    &&& pm.loop_hdr_pc == plan.pcs.loop_hdr_pc
    &&& tc_prologue_valid(p, lines, plan.geo, &plan.regs, pm)
    &&& (match plan.geo.backend {
        TcBackend::Wgmma => tc_wgmma_loop_valid(lines, plan.geo, &plan.regs, &plan.pcs, &plan.lp),
        TcBackend::MmaSync => tc_mma_loop_valid(lines, plan.geo, &plan.regs, &plan.pcs, &plan.lp),
    })
    &&& tc_epilogue_valid(lines, plan.geo, &plan.regs, &plan.pcs, &plan.epi)
}

fn find_branch_if(lines: &Vec<FlatPtxLine>, start: usize) -> (out: Option<(usize, Pred, u32)>)
    ensures
        out is Some ==> (out->Some_0).0 < lines@.len(),
{
    if start > lines.len() {
        return None;
    }
    let mut i = start;
    while i < lines.len()
        invariant
            i <= lines@.len(),
        decreases lines.len() - i,
    {
        if let FlatPtxLine::BranchIf { pred, negated: true, target_label } = &lines[i] {
            return Some((i, *pred, *target_label));
        }
        i += 1;
    }
    None
}

fn find_label_from(lines: &Vec<FlatPtxLine>, start: usize, target: u32) -> (out: Option<usize>)
    ensures
        out is Some ==> out->Some_0 < lines@.len(),
{
    if start > lines.len() {
        return None;
    }
    let mut i = start;
    while i < lines.len()
        invariant
            i <= lines@.len(),
        decreases lines.len() - i,
    {
        if let FlatPtxLine::Label { id } = &lines[i] {
            if *id == target {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn find_any_label(lines: &Vec<FlatPtxLine>, start: usize) -> (out: Option<usize>)
    ensures
        out is Some ==> out->Some_0 < lines@.len(),
{
    if start > lines.len() {
        return None;
    }
    let mut i = start;
    while i < lines.len()
        invariant
            i <= lines@.len(),
        decreases lines.len() - i,
    {
        if matches!(&lines[i], FlatPtxLine::Label { .. }) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_sym_r(sf: &TcSymFile, target: TcSymU32) -> (out: Option<Reg32>) {
    let mut i: usize = 0;
    while i < sf.r.len()
        invariant
            i <= sf.r@.len(),
        decreases sf.r.len() - i,
    {
        if sf.r[i] == target && i <= u32::MAX as usize {
            return Some(Reg32 { id: i as u32 });
        }
        i += 1;
    }
    None
}

fn find_sym_rd(sf: &TcSymFile, target: TcSymU64) -> (out: Option<Reg64>) {
    let mut i: usize = 0;
    while i < sf.rd.len()
        invariant
            i <= sf.rd@.len(),
        decreases sf.rd.len() - i,
    {
        if sf.rd[i] == target && i <= u32::MAX as usize {
            return Some(Reg64 { id: i as u32 });
        }
        i += 1;
    }
    None
}

fn try_extract_with_geo(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
    sp: TcOnlineSpec,
    geo: TcGeo,
) -> (out: Option<(TcOnlinePlan, TcPrologueMeta)>)
    requires
        geo.valid(s, l, &sp),
    ensures
        out is Some ==> tc_plan_valid(s, p, l, lines@, &out->Some_0.0, &out->Some_0.1),
{
    proof {
        reveal(TcGeo::valid);
    }
    if lines.len() >= 1_000_000 || geo.slot_stride > 1_048_576 {
        return None;
    }
    let (init_if_pc, is_leader, init_lbl) = find_branch_if(lines, 0)?;
    let init_end = find_label_from(lines, init_if_pc + 1, init_lbl)?;
    let bar0_pc = init_end + 1;
    let (load_if_pc, _, load_lbl) = find_branch_if(lines, bar0_pc + 1)?;
    let load_end = find_label_from(lines, load_if_pc + 1, load_lbl)?;
    let q_wait_pc = load_end + 1;
    let loop_hdr_pc = find_any_label(lines, q_wait_pc + 3)?;
    if loop_hdr_pc + 12 >= lines.len() {
        return None;
    }
    let (cond_pred, kv_j) = match &lines[loop_hdr_pc + 1] {
        FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, lhs_r, .. } } => (*dst_p, *lhs_r),
        _ => return None,
    };
    let exit_lbl = match &lines[loop_hdr_pc + 2] {
        FlatPtxLine::BranchIf { target_label, .. } => *target_label,
        _ => return None,
    };
    let loop_exit_pc = find_label_from(lines, loop_hdr_pc + 3, exit_lbl)?;
    if loop_exit_pc < loop_hdr_pc + 20 || loop_exit_pc + 4 >= lines.len() {
        return None;
    }
    let loop_latch_pc = loop_exit_pc - 2;
    let loop_body_pc = loop_hdr_pc + 3;
    let pref_span: usize = if geo.d_halves == 1 {
        16
    } else {
        20
    };
    if loop_body_pc + pref_span + 12 >= loop_exit_pc {
        return None;
    }
    let pref_inner_end = loop_body_pc + pref_span - 1;
    let pref_if_end = loop_body_pc + pref_span;
    let wait_full_pc = pref_if_end + 1;
    let stage1_pc = wait_full_pc + 9;
    let (loop_p, k_prod) = match &lines[loop_body_pc] {
        FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, lhs_r, .. } } => (*dst_p, *lhs_r),
        _ => return None,
    };
    let p_slot = match &lines[loop_body_pc + 3] {
        FlatPtxLine::Inst { inst: KernelInst::ShlB32 { src_r, .. } } => *src_r,
        _ => return None,
    };
    let p_par = match &lines[loop_body_pc + 7] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { parity: ParityOperand::Reg { reg }, .. },
        } => *reg,
        _ => return None,
    };
    let c_slot = match &lines[wait_full_pc] {
        FlatPtxLine::Inst { inst: KernelInst::ShlB32 { src_r, .. } } => *src_r,
        _ => return None,
    };
    let c_par = match &lines[wait_full_pc + 4] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity { parity: ParityOperand::Reg { reg }, .. },
        } => *reg,
        _ => return None,
    };
    let o_len: usize = if geo.feat_dim == 64 {
        32
    } else {
        64
    };
    if loop_exit_pc + 4 + o_len >= lines.len() {
        return None;
    }
    let l0 = match &lines[loop_exit_pc + 2] {
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { src_f, .. } } => *src_f,
        _ => return None,
    };
    let l1 = match &lines[loop_exit_pc + 3] {
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { src_f, .. } } => *src_f,
        _ => return None,
    };
    let mut o_regs: Vec<RegF32> = Vec::new();
    let mut oi: usize = 0;
    while oi < o_len
        invariant
            oi <= o_len,
            (loop_exit_pc as int) + 4 + (o_len as int) < lines@.len(),
            lines@.len() <= usize::MAX,
        decreases o_len - oi,
    {
        match &lines[loop_exit_pc + 4 + oi] {
            FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f, .. } } => o_regs.push(*dst_f),
            _ => return None,
        }
        oi += 1;
    }
    let wgmma = matches!(geo.backend, TcBackend::Wgmma);
    let after_s1_pc = if wgmma {
        stage1_pc + if geo.d_halves == 1 {
            16
        } else {
            31
        }
    } else {
        stage1_pc + if geo.d_halves == 1 {
            123
        } else {
            232
        }
    };
    let (
        vt_bar_pre_pc,
        vt_start_pc,
        vt_fence_pc,
        vt_bar_post_pc,
        wgmma_wait_s1_pc,
        arrive_ce_pc,
        scale_pc,
        max_shfl0_pc,
    ) = if wgmma {
        let vt_bar = if geo.n_wgs == 2 {
            Some(after_s1_pc)
        } else {
            None
        };
        let vt0 = after_s1_pc + if geo.n_wgs == 2 {
            1
        } else {
            0
        };
        let vf = vt0 + if geo.feat_dim == 128 && geo.n_wgs == 1 {
            142
        } else {
            70
        };
        let arr = vf + 3;
        let sc = arr + 1;
        (vt_bar, vt0, vf, vf + 1, vf + 2, arr, sc, sc + 163)
    } else {
        (None, 0, 0, 0, 0, 0, after_s1_pc, after_s1_pc + 79)
    };
    let max_shfl1_pc = max_shfl0_pc + 4;
    let rescale_pc = max_shfl0_pc + 8;
    let ex2_pc = rescale_pc + 12 + o_len;
    let sum_shfl0_pc = ex2_pc + if wgmma {
        228
    } else {
        112
    };
    let sum_shfl1_pc = sum_shfl0_pc + 5;
    let pack_pc = sum_shfl0_pc + 10;
    let n_pack: usize = if wgmma {
        16
    } else {
        8
    };
    let stage2_pc = pack_pc + n_pack;
    let (arrive_ce_final, advance_pc, wgmma_wait_s2_pc) = if wgmma {
        (arrive_ce_pc, stage2_pc + 10, stage2_pc + 9)
    } else {
        let arr = stage2_pc + if geo.d_halves == 1 {
            79
        } else {
            159
        };
        (arr, arr + 1, 0)
    };
    if rescale_pc + 7 >= lines.len() || stage2_pc + 10 >= lines.len() {
        return None;
    }
    let (f0, m0) = match &lines[rescale_pc] {
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, .. } } => (*dst_f, *lhs_f),
        _ => return None,
    };
    let (f1, m1) = match &lines[rescale_pc + 1] {
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, .. } } => (*dst_f, *lhs_f),
        _ => return None,
    };
    let f2 = match &lines[rescale_pc + 2] {
        FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, .. } } => *dst_f,
        _ => return None,
    };
    let f3 = match &lines[rescale_pc + 5] {
        FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, .. } } => *dst_f,
        _ => return None,
    };
    let mut lsc: Vec<Reg32> = Vec::new();
    let mut s_regs: Vec<RegF32> = Vec::new();
    let mut r_i: usize = 0;
    while r_i < n_pack
        invariant
            r_i <= n_pack,
            (pack_pc as int) + (n_pack as int) < lines@.len(),
            lines@.len() <= usize::MAX,
        decreases n_pack - r_i,
    {
        match &lines[pack_pc + r_i] {
            FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => {
                lsc.push(*dst_r);
                s_regs.push(*lo_f);
                s_regs.push(*hi_f);
            },
            _ => return None,
        }
        r_i += 1;
    }
    if !wgmma {
        match &lines[stage2_pc + 6] {
            FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, .. } } => {
                lsc.push(dst_r4[0]);
                lsc.push(dst_r4[1]);
                lsc.push(dst_r4[2]);
                lsc.push(dst_r4[3]);
            },
            _ => return None,
        }
        if stage1_pc + 22 >= lines.len() {
            return None;
        }
        match &lines[stage1_pc + 21] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => lsc.push(*dst_r),
            _ => return None,
        }
        match &lines[wait_full_pc + 7] {
            FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, .. } } => lsc.push(*dst_r),
            _ => return None,
        }
        match &lines[wait_full_pc + 8] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => lsc.push(*dst_r),
            _ => return None,
        }
        match &lines[wait_full_pc + 1] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => lsc.push(*dst_r),
            _ => return None,
        }
    }
    let (is_diag_p, dk0, dk1, da_s, db_s, m1_if, m1_end, m2_if, m2_end) = if wgmma {
        let dp = match &lines[scale_pc + 32] {
            FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, .. } } => *dst_p,
            _ => return None,
        };
        let k0 = match &lines[stage1_pc + 2] {
            FlatPtxLine::Inst { inst: KernelInst::CvtU64U32 { dst_rd, .. } } => *dst_rd,
            _ => return None,
        };
        let k1 = if geo.d_halves == 2 {
            match &lines[stage1_pc + 7] {
                FlatPtxLine::Inst { inst: KernelInst::CvtU64U32 { dst_rd, .. } } => Some(*dst_rd),
                _ => return None,
            }
        } else {
            None
        };
        let pf = stage1_pc + if geo.d_halves == 1 {
            4
        } else {
            9
        };
        let da = match &lines[pf + 2] {
            FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, .. } } => *dst_rd,
            _ => return None,
        };
        let db = match &lines[pf + 3] {
            FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, .. } } => *dst_rd,
            _ => return None,
        };
        (
            Some(dp),
            Some(k0),
            k1,
            Some(da),
            Some(db),
            Some(scale_pc + 33),
            Some(scale_pc + 130),
            Some(ex2_pc + 96),
            Some(ex2_pc + 193),
        )
    } else {
        (None, None, None, None, None, None, None, None, None)
    };
    let mut sf1 = tc_sym_init(p);
    if !tc_sym_run_exec(geo, lines, 0, init_if_pc, &mut sf1) {
        return None;
    }
    let desc_q = find_sym_rd(&sf1, TcSymU64::TensorMapParam { param_id: geo.q_param_id })?;
    let desc_k = find_sym_rd(&sf1, TcSymU64::TensorMapParam { param_id: geo.k_param_id })?;
    let desc_v = find_sym_rd(&sf1, TcSymU64::TensorMapParam { param_id: geo.v_param_id })?;
    let head = find_sym_r(&sf1, TcSymU32::Head)?;
    let batch = find_sym_r(&sf1, TcSymU32::Batch)?;
    let kv_head = find_sym_r(
        &sf1,
        if geo.g_shift == 0 {
            TcSymU32::Head
        } else {
            TcSymU32::KvHead
        },
    )?;
    let q_cta_row0 = find_sym_r(&sf1, TcSymU32::QCtaRow0)?;
    let kv_limit = find_sym_r(&sf1, TcSymU32::KvLimit)?;
    let q_wg_row0 = find_sym_r(
        &sf1,
        if geo.n_wgs == 1 {
            TcSymU32::QCtaRow0
        } else {
            TcSymU32::QWgRow0
        },
    )?;
    let arena_base = find_sym_r(&sf1, TcSymU32::SmemOff { region: geo.arena_region, off: 0 })?;
    let full_base = find_sym_r(&sf1, TcSymU32::SmemOff { region: geo.full_region, off: 0 })?;
    let empty_base = find_sym_r(&sf1, TcSymU32::SmemOff { region: geo.empty_region, off: 0 })?;
    let q_wg_smem = find_sym_r(
        &sf1,
        if geo.n_wgs == 1 {
            TcSymU32::SmemOff { region: geo.arena_region, off: 0 }
        } else {
            TcSymU32::QWgSmemOff { off: 0 }
        },
    )?;
    let row0_glob = find_sym_r(&sf1, TcSymU32::Row0Glob)?;
    let pair = find_sym_r(&sf1, TcSymU32::Pair)?;
    let lane_lo16 = find_sym_r(&sf1, TcSymU32::LaneLo16)?;
    let col_lane = find_sym_r(&sf1, TcSymU32::ColLane)?;
    let (warp, gwarp, dst_row_lane, dst_col_lane, row1_glob, warp_row) = if wgmma {
        (
            Some(find_sym_r(&sf1, TcSymU32::Warp)?),
            Some(
                find_sym_r(
                    &sf1,
                    if geo.n_wgs == 1 {
                        TcSymU32::Warp
                    } else {
                        TcSymU32::Gwarp
                    },
                )?,
            ),
            Some(find_sym_r(&sf1, TcSymU32::DstRowLane)?),
            Some(find_sym_r(&sf1, TcSymU32::DstColLane)?),
            None,
            None,
        )
    } else {
        (
            None,
            None,
            None,
            None,
            Some(find_sym_r(&sf1, TcSymU32::Row1Glob)?),
            Some(find_sym_r(&sf1, TcSymU32::WarpRow)?),
        )
    };
    if !tc_sym_run_exec(geo, lines, bar0_pc + 1, load_if_pc, &mut sf1) {
        return None;
    }
    let d0 = find_sym_r(&sf1, TcSymU32::Const { val: 0 })?;
    let d64 = if geo.d_halves == 2 {
        Some(find_sym_r(&sf1, TcSymU32::Const { val: 64 })?)
    } else {
        None
    };
    if !tc_sym_run_exec(geo, lines, q_wait_pc + 3, loop_hdr_pc, &mut sf1) {
        return None;
    }
    let (dq0, dq1, dvt0) = if wgmma {
        (
            Some(find_sym_rd(&sf1, TcSymU64::WgmmaDescQWg { off: 0 })?),
            if geo.d_halves == 2 {
                Some(find_sym_rd(&sf1, TcSymU64::WgmmaDescQWg { off: 8192 })?)
            } else {
                None
            },
            Some(find_sym_rd(&sf1, TcSymU64::WgmmaDescArena { off: geo.vt_off })?),
        )
    } else {
        (None, None, None)
    };
    let regs = TcRegs {
        desc_k,
        desc_v,
        dq0,
        dq1,
        dvt0,
        head,
        batch,
        kv_head,
        q_cta_row0,
        kv_limit,
        q_wg_row0,
        warp,
        gwarp,
        arena_base,
        full_base,
        empty_base,
        q_wg_smem,
        d0,
        d64,
        row0_glob,
        row1_glob,
        pair,
        lane_lo16,
        col_lane,
        dst_row_lane,
        dst_col_lane,
        warp_row,
        is_leader,
        kv_j,
        c_slot,
        c_par,
        p_slot,
        p_par,
        k_prod,
        m0,
        m1,
        l0,
        l1,
        o_regs,
    };
    if init_if_pc + 4 >= lines.len() || load_if_pc + 10 >= q_wait_pc {
        return None;
    }
    let init_addr_r = match &lines[init_if_pc + 4] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let w0_len: usize = if geo.d_halves == 1 {
        1
    } else {
        3
    };
    let w1_len: usize = if geo.n_wgs == 1 {
        0
    } else if geo.d_halves == 1 {
        3
    } else {
        5
    };
    let q_load_end_pc = load_if_pc + 1 + w0_len + w1_len + 1;
    if q_load_end_pc + 10 >= q_wait_pc {
        return None;
    }
    let q_row_r = if geo.n_wgs == 2 {
        match &lines[load_if_pc + 1 + w0_len] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        init_addr_r
    };
    let q_dst_r = if geo.d_halves == 2 {
        match &lines[load_if_pc + 2] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else if geo.n_wgs == 2 {
        match &lines[load_if_pc + 2 + w0_len] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        init_addr_r
    };
    let kv_ring_p_r = match &lines[q_load_end_pc] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let pref0 = q_load_end_pc + 1;
    let pref_j_r = match &lines[pref0] {
        FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let top_p = match &lines[pref0 + 1] {
        FlatPtxLine::Inst { inst: KernelInst::SetpU32 { dst_p, .. } } => *dst_p,
        _ => return None,
    };
    let pref_s_r = match &lines[pref0 + 3] {
        FlatPtxLine::Inst { inst: KernelInst::MovU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let pref_f_r = match &lines[pref0 + 4] {
        FlatPtxLine::Inst { inst: KernelInst::ShlB32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let pref_e_r = match &lines[pref0 + 5] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let pref_v_r = match &lines[pref0 + 7] {
        FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
        _ => return None,
    };
    let h1_extra: usize = if geo.d_halves == 1 {
        0
    } else {
        4
    };
    let pref_h1_r = if geo.d_halves == 2 && pref0 + 10 < lines.len() {
        match &lines[pref0 + 10] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        init_addr_r
    };
    let mut kv_pref_pcs: Vec<usize> = Vec::new();
    let mut kv_pref_ends: Vec<usize> = Vec::new();
    let pref_cnt = (geo.stages - 1) as usize;
    let mut cur_pc = pref0;
    let mut ps: usize = 0;
    while ps < pref_cnt
        invariant
            ps <= pref_cnt,
            kv_pref_pcs@.len() == ps,
            h1_extra <= 4,
            lines@.len() <= usize::MAX,
        decreases pref_cnt - ps,
    {
        let span: usize = (if ps == 0 {
            7
        } else {
            8
        }) + 3 + h1_extra + 1;
        if cur_pc > lines.len() || lines.len() - cur_pc <= span {
            return None;
        }
        kv_pref_pcs.push(cur_pc);
        kv_pref_ends.push(cur_pc + span);
        cur_pc = cur_pc + span + 1;
        ps += 1;
    }
    let pref_k_r = if pref_cnt >= 2 && kv_pref_pcs[1] < lines.len() && lines.len() - kv_pref_pcs[1]
        > 7 {
        match &lines[kv_pref_pcs[1] + 7] {
            FlatPtxLine::Inst { inst: KernelInst::AddU32 { dst_r, .. } } => *dst_r,
            _ => return None,
        }
    } else {
        init_addr_r
    };
    let pm = TcPrologueMeta {
        desc_q,
        top_p,
        init_addr_r,
        q_row_r,
        q_dst_r,
        kv_ring_p_r,
        pref_j_r,
        pref_s_r,
        pref_f_r,
        pref_e_r,
        pref_k_r,
        pref_v_r,
        pref_h1_r,
        q_load_end_pc,
        kv_pref_pcs,
        kv_pref_ends,
        init_if_pc,
        bar0_pc,
        load_if_pc,
        q_wait_pc,
        loop_hdr_pc,
    };
    if !verify_tc_prologue(p, lines, geo, &regs, &pm) {
        return None;
    }
    let (
        epi,
        epi_rcp_pc,
        epi_bar0_pc,
        epi_st_pc,
        epi_fence_pc,
        epi_bar1_pc,
        epi_store_if_pc,
        ret_pc,
    ) = extract_tc_epilogue(lines, geo, &regs, loop_exit_pc)?;
    let pcs = TcPcs {
        init_if_pc,
        bar0_pc,
        load_if_pc,
        q_wait_pc,
        loop_hdr_pc,
        loop_body_pc,
        wait_full_pc,
        stage1_pc,
        after_s1_pc,
        arrive_ce_pc: arrive_ce_final,
        scale_pc,
        max_shfl0_pc,
        max_shfl1_pc,
        rescale_pc,
        ex2_pc,
        sum_shfl0_pc,
        sum_shfl1_pc,
        pack_pc,
        stage2_pc,
        advance_pc,
        loop_latch_pc,
        loop_exit_pc,
        epi_rcp_pc,
        epi_bar0_pc,
        epi_st_pc,
        epi_fence_pc,
        epi_bar1_pc,
        epi_store_if_pc,
        ret_pc,
    };
    let lp = TcLoopPlan {
        cond_pred,
        loop_p,
        is_diag_p,
        lsc,
        dk0,
        dk1,
        da_s,
        db_s,
        s_regs,
        f_sc: [f0, f1, f2, f3],
        pref_if_end,
        pref_inner_end,
        vt_bar_pre_pc,
        vt_start_pc,
        vt_fence_pc,
        vt_bar_post_pc,
        wgmma_wait_s1_pc,
        mask1_if_pc: m1_if,
        mask1_end_pc: m1_end,
        mask2_if_pc: m2_if,
        mask2_end_pc: m2_end,
        wgmma_wait_s2_pc,
    };
    if !check_regs_disjoint(p, &geo, &regs, &lp, &epi) {
        return None;
    }
    let loop_ok = if wgmma {
        match_wgmma_loop(lines, geo, &regs, &pcs, &lp)
    } else {
        match_mma_loop(lines, geo, &regs, &pcs, &lp)
    };
    if !loop_ok {
        return None;
    }
    let plan = TcOnlinePlan { sp, geo, regs, pcs, lp, epi };
    proof {
        reveal(tc_plan_valid);
    }
    Some((plan, pm))
}

/// Hint-free top-level plan extractor trying both `[Q_tiles, H, B]` and
/// `[H, Q_tiles, B]` grid layouts with zero user hints.
pub fn extract_tc_online_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<(TcOnlinePlan, TcPrologueMeta)>)
    ensures
        out is Some ==> tc_plan_valid(s, p, l, lines@, &out->Some_0.0, &out->Some_0.1),
{
    let sp = extract_tc_online_spec(s)?;
    if let Some(geo) = extract_tc_geo(s, l, &sp, lines, false) {
        if let Some(res) = try_extract_with_geo(s, p, l, lines, sp, geo) {
            return Some(res);
        }
    }
    let sp2 = extract_tc_online_spec(s)?;
    if let Some(geo) = extract_tc_geo(s, l, &sp2, lines, true) {
        return try_extract_with_geo(s, p, l, lines, sp2, geo);
    }
    None
}

} // verus!
