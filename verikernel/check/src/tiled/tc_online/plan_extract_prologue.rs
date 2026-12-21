//! Control-flow landmarks, symbolic register recovery, and prologue metadata.
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_sym_exec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use vstd::prelude::*;

verus! {

pub(super) fn find_branch_if(lines: &Vec<FlatPtxLine>, start: usize) -> (out: Option<
    (usize, Pred, u32),
>)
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

pub(super) fn find_label_from(lines: &Vec<FlatPtxLine>, start: usize, target: u32) -> (out: Option<
    usize,
>)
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

pub(super) fn find_any_label(lines: &Vec<FlatPtxLine>, start: usize) -> (out: Option<usize>)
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
        if tc_sym_u32_eq(sf.r[i], target) && i <= u32::MAX as usize {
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
        if tc_sym_u64_eq(sf.rd[i], target) && i <= u32::MAX as usize {
            return Some(Reg64 { id: i as u32 });
        }
        i += 1;
    }
    None
}

/// Recover the persistent registers and the Q descriptor from the three setup segments.
pub(super) fn extract_tc_regs(
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    (init_if_pc, bar0_pc, load_if_pc, q_wait_pc, loop_hdr_pc): (usize, usize, usize, usize, usize),
    (is_leader, kv_j, c_slot, c_par, p_slot, p_par, k_prod): (
        Pred,
        Reg32,
        Reg32,
        Reg32,
        Reg32,
        Reg32,
        Reg32,
    ),
    (m0, m1, l0, l1, o_regs): (RegF32, RegF32, RegF32, RegF32, Vec<RegF32>),
) -> Option<(TcRegs, Reg64)>
    requires
        lines@.len() < 1_000_000,
        bar0_pc <= lines@.len(),
        q_wait_pc <= lines@.len(),
{
    let wgmma = matches!(geo.backend, TcBackend::Wgmma);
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
    Some((regs, desc_q))
}

/// Recover the Q load registers and the bounds of each guarded prefetch.
pub(super) fn extract_prologue_meta(
    lines: &Vec<FlatPtxLine>,
    geo: TcGeo,
    desc_q: Reg64,
    (init_if_pc, bar0_pc, load_if_pc, q_wait_pc, loop_hdr_pc): (usize, usize, usize, usize, usize),
) -> (out: Option<TcPrologueMeta>)
    requires
        lines@.len() < 1_000_000,
        init_if_pc < lines@.len(),
        load_if_pc < lines@.len(),
        q_wait_pc <= lines@.len(),
        geo.stages >= 2,
    ensures
        out is Some ==> {
            let pm = out->Some_0;
            &&& pm.init_if_pc == init_if_pc && pm.bar0_pc == bar0_pc
            &&& pm.load_if_pc == load_if_pc && pm.q_wait_pc == q_wait_pc
            &&& pm.loop_hdr_pc == loop_hdr_pc
        },
{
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
    Some(pm)
}

} // verus!
