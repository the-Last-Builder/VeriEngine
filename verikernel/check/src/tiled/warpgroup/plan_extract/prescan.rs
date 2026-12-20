//! Untrusted single-pass landmark & layout pre-scanner for warp-specialized
//! WGMMA kernels (`prescan_skeleton`). Every extracted parameter and PC is
//! independently certified by verified walkers in `scan_prod`, `scan_cons`,
//! and `plan_extract`.
use super::super::WgLayout;
use super::helpers::exec_find_label;
use crate::tiled::contraction_eval::{ContractionSpec, DimSource};
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, CoreParamKind, SwizzleKind};
use vstd::prelude::*;

verus! {

/// Monotone PC ordering check across the entire lowered program.
pub(super) open spec fn raw_pcs_ordered(r: RawWgSkeleton, n_lines: nat) -> bool {
    &&& 0 < r.init_bra_pc < r.init_fence_pc
    &&& r.init_fence_pc + 1 == r.init_join_pc && r.init_join_pc + 1 == r.bar_sync_pc
    &&& r.bar_sync_pc < r.split_bra_pc && r.split_bra_pc + 1 == r.prod_dec_pc
    &&& r.prod_dec_pc < r.prod_leader_bra_pc && r.prod_leader_bra_pc + 1 < r.prod_hdr_pc
    &&& r.prod_hdr_pc + 2 == r.prod_cond_bra_pc && r.prod_cond_bra_pc < r.prod_wait_label_pc
    &&& r.prod_wait_label_pc + 1 == r.prod_wait_pc && r.prod_wait_pc + 1 == r.prod_wait_bra_pc
    &&& r.prod_wait_bra_pc < r.prod_tma_a_pc && r.prod_tma_a_pc + 1 == r.prod_tma_b_pc
    &&& r.prod_tma_b_pc + 1 == r.prod_tx_pc && r.prod_tx_pc < r.prod_back_bra_pc
    &&& r.prod_back_bra_pc + 1 == r.prod_exit_label_pc
    &&& r.prod_exit_label_pc + 1 == r.prod_skip_label_pc
    &&& r.prod_skip_label_pc + 1 == r.prod_done_bra_pc
    &&& r.prod_done_bra_pc + 1 == r.cons_label_pc
    &&& r.cons_label_pc + 1 == r.cons_inc_pc && r.cons_inc_pc + 1 < r.cons_hdr_pc
    &&& r.cons_hdr_pc + 2 == r.cons_cond_bra_pc && r.cons_cond_bra_pc < r.cons_wait_label_pc
    &&& r.cons_wait_label_pc + 1 == r.cons_wait_pc && r.cons_wait_pc + 1 == r.cons_wait_bra_pc
    &&& r.cons_wait_bra_pc < r.cons_wgmma_fence_pc && r.cons_wgmma_fence_pc < r.cons_commit_pc
    &&& r.cons_commit_pc + 1 == r.cons_wgmma_wait_pc && r.cons_wgmma_wait_pc + 1
        == r.cons_arr_empty_pc
    &&& r.cons_arr_empty_pc < r.cons_back_bra_pc && r.cons_back_bra_pc + 1 == r.cons_exit_label_pc
    &&& r.cons_exit_label_pc < r.done_label_pc && r.done_label_pc + 1 == r.ret_pc
    &&& r.ret_pc + 1 == n_lines
}

/// Verified executable check of `raw_pcs_ordered`.
pub(super) fn check_raw_pcs_ordered(r: &RawWgSkeleton, n_lines: usize) -> (ok: bool)
    ensures
        ok == raw_pcs_ordered(*r, n_lines as nat),
{
    let inc = 0 < r.init_bra_pc && r.init_bra_pc < r.init_fence_pc && r.init_fence_pc
        < r.init_join_pc && r.init_join_pc < r.bar_sync_pc && r.bar_sync_pc < r.split_bra_pc
        && r.split_bra_pc < r.prod_dec_pc && r.prod_dec_pc < r.prod_leader_bra_pc
        && r.prod_leader_bra_pc < r.prod_hdr_pc && r.prod_hdr_pc < r.prod_cond_bra_pc
        && r.prod_cond_bra_pc < r.prod_wait_label_pc && r.prod_wait_label_pc < r.prod_wait_pc
        && r.prod_wait_pc < r.prod_wait_bra_pc && r.prod_wait_bra_pc < r.prod_tma_a_pc
        && r.prod_tma_a_pc < r.prod_tma_b_pc && r.prod_tma_b_pc < r.prod_tx_pc && r.prod_tx_pc
        < r.prod_back_bra_pc && r.prod_back_bra_pc < r.prod_exit_label_pc && r.prod_exit_label_pc
        < r.prod_skip_label_pc && r.prod_skip_label_pc < r.prod_done_bra_pc && r.prod_done_bra_pc
        < r.cons_label_pc && r.cons_label_pc < r.cons_inc_pc && r.cons_inc_pc < r.cons_hdr_pc
        && r.cons_hdr_pc < r.cons_cond_bra_pc && r.cons_cond_bra_pc < r.cons_wait_label_pc
        && r.cons_wait_label_pc < r.cons_wait_pc && r.cons_wait_pc < r.cons_wait_bra_pc
        && r.cons_wait_bra_pc < r.cons_wgmma_fence_pc && r.cons_wgmma_fence_pc < r.cons_commit_pc
        && r.cons_commit_pc < r.cons_wgmma_wait_pc && r.cons_wgmma_wait_pc < r.cons_arr_empty_pc
        && r.cons_arr_empty_pc < r.cons_back_bra_pc && r.cons_back_bra_pc < r.cons_exit_label_pc
        && r.cons_exit_label_pc < r.done_label_pc && r.done_label_pc < r.ret_pc && r.ret_pc
        < n_lines;
    if !inc {
        return false;
    }
    r.init_fence_pc + 1 == r.init_join_pc && r.init_join_pc + 1 == r.bar_sync_pc && r.split_bra_pc
        + 1 == r.prod_dec_pc && r.prod_leader_bra_pc + 1 < r.prod_hdr_pc && r.prod_hdr_pc + 2
        == r.prod_cond_bra_pc && r.prod_wait_label_pc + 1 == r.prod_wait_pc && r.prod_wait_pc + 1
        == r.prod_wait_bra_pc && r.prod_tma_a_pc + 1 == r.prod_tma_b_pc && r.prod_tma_b_pc + 1
        == r.prod_tx_pc && r.prod_back_bra_pc + 1 == r.prod_exit_label_pc && r.prod_exit_label_pc
        + 1 == r.prod_skip_label_pc && r.prod_skip_label_pc + 1 == r.prod_done_bra_pc
        && r.prod_done_bra_pc + 1 == r.cons_label_pc && r.cons_label_pc + 1 == r.cons_inc_pc
        && r.cons_inc_pc + 1 < r.cons_hdr_pc && r.cons_hdr_pc + 2 == r.cons_cond_bra_pc
        && r.cons_wait_label_pc + 1 == r.cons_wait_pc && r.cons_wait_pc + 1 == r.cons_wait_bra_pc
        && r.cons_commit_pc + 1 == r.cons_wgmma_wait_pc && r.cons_wgmma_wait_pc + 1
        == r.cons_arr_empty_pc && r.cons_back_bra_pc + 1 == r.cons_exit_label_pc && r.done_label_pc
        + 1 == r.ret_pc && r.ret_pc + 1 == n_lines
}

/// Candidate landmarks and loop carry registers for verified scanning.
pub(super) struct RawWgSkeleton {
    pub layout: WgLayout,
    pub init_bra_pc: usize,
    pub init_fence_pc: usize,
    pub init_join_pc: usize,
    pub bar_sync_pc: usize,
    pub split_bra_pc: usize,
    pub prod_dec_pc: usize,
    pub prod_leader_bra_pc: usize,
    pub prod_hdr_pc: usize,
    pub prod_cond_bra_pc: usize,
    pub prod_wait_label_pc: usize,
    pub prod_wait_pc: usize,
    pub prod_wait_bra_pc: usize,
    pub prod_tma_a_pc: usize,
    pub prod_tma_b_pc: usize,
    pub prod_tx_pc: usize,
    pub prod_back_bra_pc: usize,
    pub prod_exit_label_pc: usize,
    pub prod_skip_label_pc: usize,
    pub prod_done_bra_pc: usize,
    pub cons_label_pc: usize,
    pub cons_inc_pc: usize,
    pub cons_hdr_pc: usize,
    pub cons_cond_bra_pc: usize,
    pub cons_wait_label_pc: usize,
    pub cons_wait_pc: usize,
    pub cons_wait_bra_pc: usize,
    pub cons_wgmma_fence_pc: usize,
    pub cons_commit_pc: usize,
    pub cons_wgmma_wait_pc: usize,
    pub cons_arr_empty_pc: usize,
    pub cons_back_bra_pc: usize,
    pub cons_exit_label_pc: usize,
    pub done_label_pc: usize,
    pub ret_pc: usize,
    pub prod_carries: (u32, u32, u32),
    pub cons_carries: (u32, u32, u32),
    pub epi_tma: Option<RawEpiTma>,
}

/// Candidate `TmaStoreS2g` epilogue landmarks.
#[derive(Copy, Clone)]
pub(super) struct RawEpiTma {
    pub epi_bar_region: u32,
    pub epi_bar_init_pc: usize,
    pub epi_off: u32,
    pub epi_bytes: u32,
    pub epi_swizzle: SwizzleKind,
    pub c_map_id: u32,
    pub c_param_id: u32,
    pub fence_pc: usize,
    pub arr_pc: usize,
    pub wait_label_pc: usize,
    pub wait_pc: usize,
    pub wait_bra_pc: usize,
    pub leader_bra_pc: usize,
    pub s2g_pc: usize,
    pub commit_pc: usize,
    pub bulk_wait_pc: usize,
    pub skip_label_pc: usize,
}

fn find_tma_map(l: &CoreLaunch, buf_id: u32) -> Option<(u32, u32, u32, u32, SwizzleKind)> {
    let mut mi: usize = 0;
    while mi < l.tensor_maps.len()
        invariant
            0 <= mi <= l.tensor_maps@.len(),
        decreases l.tensor_maps@.len() - mi,
    {
        let m = &l.tensor_maps[mi];
        if m.buf_id == buf_id && m.box_dims.len() == 2 {
            let mut pi: usize = 0;
            while pi < l.params.len()
                invariant
                    0 <= pi <= l.params@.len(),
                    m.box_dims@.len() == 2,
                decreases l.params@.len() - pi,
            {
                if let CoreParamKind::TensorMap { map_id } = l.params[pi].kind {
                    if map_id == m.map_id {
                        return Some(
                            (
                                m.map_id,
                                l.params[pi].param_id,
                                m.box_dims[0],
                                m.box_dims[1],
                                m.swizzle,
                            ),
                        );
                    }
                }
                pi += 1;
            }
        }
        mi += 1;
    }
    None
}

fn find_extern_region(l: &CoreLaunch) -> Option<u32> {
    let mut i: usize = 0;
    while i < l.shared_regions.len()
        invariant
            0 <= i <= l.shared_regions@.len(),
        decreases l.shared_regions@.len() - i,
    {
        if l.shared_regions[i].is_extern {
            return Some(l.shared_regions[i].region_id);
        }
        i += 1;
    }
    None
}

fn prescan_find_label(lines: &Vec<FlatPtxLine>, target: u32, scans: &mut u64) -> Option<usize> {
    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            0 <= pc <= lines@.len(),
        decreases lines@.len() - pc,
    {
        *scans = scans.saturating_add(1);
        if let FlatPtxLine::Label { id } = lines[pc] {
            if id == target {
                return Some(pc);
            }
        }
        pc += 1;
    }
    None
}

fn find_loop_carries(
    lines: &Vec<FlatPtxLine>,
    lo: usize,
    hi: usize,
    tile_k: u32,
    iv_hint: Option<u32>,
    scans: &mut u64,
) -> Option<(u32, u32, u32)> {
    if lo >= hi || hi > lines.len() {
        return None;
    }
    let mut iv_r: Option<u32> = iv_hint;
    let mut slot_r: Option<u32> = None;
    let mut par_r: Option<u32> = None;
    let mut pc = lo;
    while pc < hi
        invariant
            lo <= pc <= hi <= lines@.len(),
        decreases hi - pc,
    {
        *scans = scans.saturating_add(1);
        if let FlatPtxLine::Inst { inst } = &lines[pc] {
            match inst {
                KernelInst::AddU32 {
                    dst_r,
                    lhs_r,
                    rhs_u32: U32Operand::Imm { val },
                } if iv_r.is_none() && dst_r.id == lhs_r.id && *val == tile_k => {
                    iv_r = Some(dst_r.id);
                },
                KernelInst::SelpU32 { dst_r, a_u32: U32Operand::Imm { val: 0 }, .. } => {
                    slot_r = Some(dst_r.id);
                },
                KernelInst::SelpU32 {
                    dst_r,
                    a_u32: U32Operand::Reg { .. },
                    b_u32: U32Operand::Reg { .. },
                    ..
                } => {
                    par_r = Some(dst_r.id);
                },
                _ => {},
            }
        }
        if iv_r.is_some() && slot_r.is_some() && par_r.is_some() {
            break;
        }
        pc += 1;
    }
    Some((iv_r?, slot_r?, par_r?))
}

/// Single-pass untrusted structural pre-scan of `(p, l, cs, lines)`.
pub(super) fn prescan_skeleton(
    p: &KernelProgram,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    lines: &Vec<FlatPtxLine>,
    cons_iv_hint: Option<u32>,
    scans: &mut u64,
) -> Option<RawWgSkeleton> {
    if lines.len() < 32 || p.reg_r_count == 0 || p.reg_r_count > 4096 || p.reg_p_count == 0 {
        return None;
    }
    let (m_val, n_val, k_val) = match (cs.m_dim, cs.n_dim, cs.k_dim) {
        (DimSource::Const(m), DimSource::Const(n), DimSource::Const(k)) => (m, n, k),
        _ => return None,
    };
    let num_threads = l.block[0];
    if num_threads < 256 || num_threads % 128 != 0 {
        return None;
    }
    let cons_wgs = (num_threads / 128) - 1;
    let tile_m = cons_wgs.checked_mul(64)?;
    let base_regs = l.maxnreg?;
    let (a_map_id, a_param_id, tile_k, a_box1, swizzle_a) = find_tma_map(l, cs.lhs_buf)?;
    let (b_map_id, b_param_id, b_box0, tile_n, swizzle_b) = find_tma_map(l, cs.rhs_buf)?;
    if a_box1 != tile_m || b_box0 != tile_k || tile_k == 0 || tile_k % 16 != 0 {
        return None;
    }
    let k_steps = tile_k / 16;
    let a_bytes = tile_m.checked_mul(tile_k)?.checked_mul(2)?;
    let b_bytes = tile_n.checked_mul(tile_k)?.checked_mul(2)?;
    let arena_region = find_extern_region(l)?;
    let c_map_opt = find_tma_map(l, cs.out_buf);

    let nr = p.reg_r_count as usize;
    let mut reg_reg: Vec<Option<u32>> = vec![None; nr];
    let mut init_bra_pc: Option<usize> = None;
    let mut init_fence_pc: Option<usize> = None;
    let mut bar_sync_pc: Option<usize> = None;
    let mut split_bra_pc: Option<usize> = None;
    let mut prod_dec_pc: Option<usize> = None;
    let mut prod_regs: u32 = 0;
    let mut prod_leader_bra_pc: Option<usize> = None;
    let mut prod_wait_pc: Option<usize> = None;
    let mut prod_tma_a_pc: Option<usize> = None;
    let mut prod_back_bra_pc: Option<usize> = None;
    let mut prod_hdr_lbl: Option<u32> = None;
    let mut cons_inc_pc: Option<usize> = None;
    let mut cons_regs: u32 = 0;
    let mut cons_wait_pc: Option<usize> = None;
    let mut cons_wgmma_fence_pc: Option<usize> = None;
    let mut cons_commit_pc: Option<usize> = None;
    let mut cons_back_bra_pc: Option<usize> = None;
    let mut cons_hdr_lbl: Option<u32> = None;
    let mut full_region: Option<u32> = None;
    let mut empty_region: Option<u32> = None;
    let mut ring_inits: u32 = 0;
    let mut epi_bar_info: Option<(u32, usize)> = None;
    let mut slot_stride: Option<u32> = None;
    let mut b_off: Option<u32> = None;
    let mut epi_off: Option<u32> = None;
    let mut epi_fence_pc: Option<usize> = None;
    let mut epi_leader_bra_pc: Option<usize> = None;

    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            0 <= pc <= lines@.len(),
            reg_reg@.len() == nr,
        decreases lines@.len() - pc,
    {
        *scans = scans.saturating_add(1);
        match &lines[pc] {
            FlatPtxLine::BranchIf { .. } => {
                if bar_sync_pc.is_none() && init_bra_pc.is_none() {
                    init_bra_pc = Some(pc);
                } else if bar_sync_pc.is_some() && split_bra_pc.is_none() {
                    split_bra_pc = Some(pc);
                } else if prod_dec_pc.is_some() && prod_leader_bra_pc.is_none() {
                    prod_leader_bra_pc = Some(pc);
                } else if epi_fence_pc.is_some() {
                    if let Some(fp) = epi_fence_pc {
                        if let Some(fp4) = fp.checked_add(4) {
                            if pc > fp4 && epi_leader_bra_pc.is_none() {
                                epi_leader_bra_pc = Some(pc);
                            }
                        }
                    }
                }
            },
            FlatPtxLine::Branch { target_label } => {
                if prod_tma_a_pc.is_some() && prod_back_bra_pc.is_none() {
                    prod_back_bra_pc = Some(pc);
                    prod_hdr_lbl = Some(*target_label);
                } else if cons_commit_pc.is_some() && cons_back_bra_pc.is_none() {
                    cons_back_bra_pc = Some(pc);
                    cons_hdr_lbl = Some(*target_label);
                }
            },
            FlatPtxLine::Inst { inst } => match inst {
                KernelInst::SmemBase { dst_r, region_id } => {
                    if (dst_r.id as usize) < nr {
                        reg_reg.set(dst_r.id as usize, Some(*region_id));
                    }
                },
                KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
                    let lr = if (lhs_r.id as usize) < nr {
                        reg_reg[lhs_r.id as usize]
                    } else {
                        None
                    };
                    if (dst_r.id as usize) < nr {
                        reg_reg.set(dst_r.id as usize, lr);
                    }
                    if prod_wait_pc.is_some() && prod_tma_a_pc.is_none() && slot_stride.is_some() {
                        b_off = Some(*val);
                    } else if cons_back_bra_pc.is_some() && epi_off.is_none() && lr == Some(
                        arena_region,
                    ) {
                        epi_off = Some(*val);
                    }
                },
                KernelInst::MadLoU32 { dst_r, b_u32: U32Operand::Imm { val }, c_r, .. } => {
                    let cr = if (c_r.id as usize) < nr {
                        reg_reg[c_r.id as usize]
                    } else {
                        None
                    };
                    if (dst_r.id as usize) < nr {
                        reg_reg.set(dst_r.id as usize, cr);
                    }
                    if prod_wait_pc.is_some() && prod_tma_a_pc.is_none() && cr == Some(
                        arena_region,
                    ) {
                        slot_stride = Some(*val);
                    }
                },
                KernelInst::MbarrierInit {
                    target,
                    expected_arrivals,
                } if init_fence_pc.is_none() => {
                    match target {
                        MbarTarget::StaticRegion { region_id } => {
                            epi_bar_info = Some((*region_id, pc));
                        },
                        MbarTarget::AddrReg { addr } => {
                            let rg = if (addr.id as usize) < nr {
                                reg_reg[addr.id as usize]
                            } else {
                                None
                            };
                            if *expected_arrivals == 1 && full_region.is_none() {
                                full_region = rg;
                            }
                            if *expected_arrivals > 1 && empty_region.is_none() {
                                empty_region = rg;
                            }
                            ring_inits = ring_inits.checked_add(1)?;
                        },
                    }
                },
                KernelInst::FenceMbarrierInitReleaseCluster if init_fence_pc.is_none() => {
                    init_fence_pc = Some(pc);
                },
                KernelInst::BarSync if bar_sync_pc.is_none() => {
                    bar_sync_pc = Some(pc);
                },
                KernelInst::SetMaxNReg { regs, is_inc: false } if prod_dec_pc.is_none() => {
                    prod_dec_pc = Some(pc);
                    prod_regs = *regs;
                },
                KernelInst::SetMaxNReg { regs, is_inc: true } if cons_inc_pc.is_none() => {
                    cons_inc_pc = Some(pc);
                    cons_regs = *regs;
                },
                KernelInst::MbarrierWaitParity { .. } => {
                    if prod_leader_bra_pc.is_some() && prod_wait_pc.is_none() {
                        prod_wait_pc = Some(pc);
                    } else if cons_inc_pc.is_some() && cons_wait_pc.is_none() {
                        cons_wait_pc = Some(pc);
                    }
                },
                KernelInst::TmaLoadG2S { .. } if prod_tma_a_pc.is_none() => {
                    prod_tma_a_pc = Some(pc);
                },
                KernelInst::WgmmaFence if cons_wgmma_fence_pc.is_none() => {
                    cons_wgmma_fence_pc = Some(pc);
                },
                KernelInst::WgmmaCommitGroup if cons_commit_pc.is_none() => {
                    cons_commit_pc = Some(pc);
                },
                KernelInst::FenceProxyAsyncSharedCta if cons_back_bra_pc.is_some()
                    && epi_fence_pc.is_none() => {
                    epi_fence_pc = Some(pc);
                },
                _ => {},
            },
            _ => {},
        }
        pc += 1;
    }

    if ring_inits < 4 || ring_inits % 2 != 0 {
        return None;
    }
    let stages = ring_inits / 2;
    let init_fence = init_fence_pc?;
    let prod_wait = prod_wait_pc?;
    let prod_tma_a = prod_tma_a_pc?;
    let prod_back = prod_back_bra_pc?;
    let cons_wait = cons_wait_pc?;
    let cons_commit = cons_commit_pc?;
    let cons_back = cons_back_bra_pc?;
    let prod_hdr = prescan_find_label(lines, prod_hdr_lbl?, scans)?;
    let cons_hdr = prescan_find_label(lines, cons_hdr_lbl?, scans)?;
    if prod_wait == 0 || cons_wait == 0 || lines.len() < 4 {
        return None;
    }
    let prod_carries = find_loop_carries(
        lines,
        prod_tma_a.checked_add(3)?,
        prod_back,
        tile_k,
        None,
        scans,
    )?;
    let cons_carries = find_loop_carries(
        lines,
        cons_commit.checked_add(3)?,
        cons_back,
        tile_k,
        cons_iv_hint,
        scans,
    )?;

    let epi_tma = match (c_map_opt, epi_bar_info, epi_fence_pc, epi_leader_bra_pc) {
        (
            Some((c_map_id, c_param_id, _, _, epi_swizzle)),
            Some((epi_bar_region, epi_bar_init_pc)),
            Some(fp),
            Some(lp),
        ) => {
            let epi_bytes = tile_m.checked_mul(tile_n)?.checked_mul(2)?;
            Some(
                RawEpiTma {
                    epi_bar_region,
                    epi_bar_init_pc,
                    epi_off: epi_off?,
                    epi_bytes,
                    epi_swizzle,
                    c_map_id,
                    c_param_id,
                    fence_pc: fp,
                    arr_pc: fp.checked_add(1)?,
                    wait_label_pc: fp.checked_add(2)?,
                    wait_pc: fp.checked_add(3)?,
                    wait_bra_pc: fp.checked_add(4)?,
                    leader_bra_pc: lp,
                    s2g_pc: lp.checked_add(1)?,
                    commit_pc: lp.checked_add(2)?,
                    bulk_wait_pc: lp.checked_add(3)?,
                    skip_label_pc: lp.checked_add(4)?,
                },
            )
        },
        (None, None, None, None) => None,
        _ => return None,
    };

    let layout = WgLayout {
        num_threads,
        cons_wgs,
        stages,
        full_region: full_region?,
        empty_region: empty_region?,
        arena_region,
        slot_stride: slot_stride?,
        a_off: 0,
        a_bytes,
        b_off: b_off?,
        b_bytes,
        a_map_id,
        a_param_id,
        swizzle_a,
        b_map_id,
        b_param_id,
        swizzle_b,
        tile_m,
        tile_n,
        tile_k,
        k_steps,
        lhs_buf: cs.lhs_buf,
        rhs_buf: cs.rhs_buf,
        out_buf: cs.out_buf,
        out_param_id: cs.out_buf,
        out_dtype: cs.out_dtype,
        base_regs,
        prod_regs,
        cons_regs,
        m_val,
        n_val,
        k_val,
    };
    Some(
        RawWgSkeleton {
            layout,
            init_bra_pc: init_bra_pc?,
            init_fence_pc: init_fence,
            init_join_pc: init_fence.checked_add(1)?,
            bar_sync_pc: bar_sync_pc?,
            split_bra_pc: split_bra_pc?,
            prod_dec_pc: prod_dec_pc?,
            prod_leader_bra_pc: prod_leader_bra_pc?,
            prod_hdr_pc: prod_hdr,
            prod_cond_bra_pc: prod_hdr.checked_add(2)?,
            prod_wait_label_pc: prod_wait - 1,
            prod_wait_pc: prod_wait,
            prod_wait_bra_pc: prod_wait.checked_add(1)?,
            prod_tma_a_pc: prod_tma_a,
            prod_tma_b_pc: prod_tma_a.checked_add(1)?,
            prod_tx_pc: prod_tma_a.checked_add(2)?,
            prod_back_bra_pc: prod_back,
            prod_exit_label_pc: prod_back.checked_add(1)?,
            prod_skip_label_pc: prod_back.checked_add(2)?,
            prod_done_bra_pc: prod_back.checked_add(3)?,
            cons_label_pc: prod_back.checked_add(4)?,
            cons_inc_pc: cons_inc_pc?,
            cons_hdr_pc: cons_hdr,
            cons_cond_bra_pc: cons_hdr.checked_add(2)?,
            cons_wait_label_pc: cons_wait - 1,
            cons_wait_pc: cons_wait,
            cons_wait_bra_pc: cons_wait.checked_add(1)?,
            cons_wgmma_fence_pc: cons_wgmma_fence_pc?,
            cons_commit_pc: cons_commit,
            cons_wgmma_wait_pc: cons_commit.checked_add(1)?,
            cons_arr_empty_pc: cons_commit.checked_add(2)?,
            cons_back_bra_pc: cons_back,
            cons_exit_label_pc: cons_back.checked_add(1)?,
            done_label_pc: lines.len() - 2,
            ret_pc: lines.len() - 1,
            prod_carries,
            cons_carries,
            epi_tma,
        },
    )
}

} // verus!
