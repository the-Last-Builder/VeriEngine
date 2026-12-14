//! Async copy staging (`cp.async`), TMA linear/tiled bulk transfers (`cp.async.bulk`,
//! `cp.async.bulk.tensor` with `Swizzle<B,4,3>`), and `mbarrier` phase tracking.

use super::alu::{EvalCtx, RegState};
use super::exec::TraceRecorder;
use super::memory::{
    CLUSTER_SMEM_STRIDE, GlobalMemory, ResolvedTensorMap, SimError, SimErrorKind, SmemState,
    apply_tma_swizzle, decode_smem_addr, eval_smem_addr_u32, req_op, req_reg,
};
use crate::ptx::ast::{Operand, PtxInst};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
struct PendingCopy {
    dst_smem: usize,
    data: Vec<u8>,
}

/// Per-thread `cp.async` commit/wait FIFO state.
#[derive(Clone, Debug, Default)]
pub(super) struct CpAsyncState {
    open_cp: Vec<PendingCopy>,
    cp_fifo: Vec<Vec<PendingCopy>>,
}

#[derive(Clone, Debug, Default)]
struct MbarrierObj {
    initialized: bool,
    expected_arrivals: u32,
    current_arrivals: u32,
    completed_phases: u32,
    expected_tx: u32,
    completed_tx: u32,
}

impl MbarrierObj {
    fn maybe_complete_phase(&mut self) {
        if self.initialized
            && self.expected_arrivals > 0
            && self.current_arrivals >= self.expected_arrivals
            && self.completed_tx >= self.expected_tx
        {
            self.current_arrivals -= self.expected_arrivals;
            self.completed_tx -= self.expected_tx;
            self.expected_tx = 0;
            self.completed_phases = self.completed_phases.saturating_add(1);
        }
    }
}

#[derive(Clone, Debug)]
struct PendingGlobalWrite {
    buf_idx: usize,
    byte_off: usize,
    bytes: Vec<u8>,
    cta: [u32; 3],
    tid: [u32; 3],
}

/// Per-CTA `mbarrier` table and TMA S2G commit/wait FIFO state.
#[derive(Default)]
pub(super) struct TmaCtaState {
    mbarriers: BTreeMap<usize, MbarrierObj>,
    open_bulk_s2g: Vec<PendingGlobalWrite>,
    bulk_s2g_fifo: Vec<Vec<PendingGlobalWrite>>,
}

impl TmaCtaState {
    /// Credits `tx_bytes` of completed async transfer traffic to the mbarrier at `mb_off`.
    pub(super) fn credit_mbarrier(&mut self, mb_off: usize, tx_bytes: u32) {
        let mb = self.mbarriers.entry(mb_off).or_default();
        mb.completed_tx = mb.completed_tx.saturating_add(tx_bytes);
        mb.maybe_complete_phase();
    }
}

/// Immutable per-thread view passed to `cp.async` and TMA execution helpers.
pub(super) struct TmaThreadView<'a> {
    pub(super) regs: &'a RegState,
    pub(super) pdl_waited: bool,
    pub(super) cta_idx: usize,
    pub(super) tidx: usize,
    pub(super) cta_id: [u32; 3],
}

/// Executes `mbarrier.{init,arrive.expect_tx,expect_tx,try_wait}` on a single thread, returning
/// `Some(mb_off)` iff `mbarrier.try_wait` observed a completed phase on `mb_off`.
pub(super) fn execute_mbarrier(
    inst: &PtxInst,
    regs: &mut RegState,
    tma: &mut TmaCtaState,
    ctx: &EvalCtx<'_>,
) -> Result<Option<usize>, SimError> {
    if inst.has_modifier("init") {
        let mb_u64 = ctx.eval_mem_addr(req_op(inst, 0)?, regs, inst.line)?;
        let mb_off = eval_smem_addr_u32(mb_u64, inst.line)? as usize;
        let arrive_cnt = ctx.eval_u64(req_op(inst, 1)?, regs, inst.line)?;
        if arrive_cnt == 0 || arrive_cnt > u64::from(u32::MAX) {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::MbarrierProtocol,
                message: format!(
                    "canonical mbarrier.init expects positive 32-bit arrive count, got {arrive_cnt}"
                ),
            });
        }
        tma.mbarriers.insert(
            mb_off,
            MbarrierObj {
                initialized: true,
                expected_arrivals: arrive_cnt as u32,
                current_arrivals: 0,
                completed_phases: 0,
                expected_tx: 0,
                completed_tx: 0,
            },
        );
    } else if inst.has_modifier("expect_tx") {
        let is_arrive = inst.has_modifier("arrive");
        let (mb_op_idx, tx_op_idx) = if is_arrive {
            (1usize, 2usize)
        } else {
            (0usize, 1usize)
        };
        let mb_u64 = ctx.eval_mem_addr(req_op(inst, mb_op_idx)?, regs, inst.line)?;
        let mb_off = eval_smem_addr_u32(mb_u64, inst.line)? as usize;
        let tx = ctx.eval_u64(req_op(inst, tx_op_idx)?, regs, inst.line)? as u32;
        let mb = tma.mbarriers.get_mut(&mb_off).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::MbarrierProtocol,
            message: "mbarrier.arrive.expect_tx on uninitialized barrier".to_string(),
        })?;
        mb.expected_tx = mb.expected_tx.saturating_add(tx);
        if is_arrive {
            mb.current_arrivals = mb.current_arrivals.saturating_add(1);
        }
        mb.maybe_complete_phase();
    } else if inst.has_modifier("arrive") {
        let mb_op = inst
            .operands
            .iter()
            .find(|o| matches!(o, Operand::Mem { .. }))
            .or_else(|| inst.operands.get(1))
            .ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::InvalidOperand,
                message: "mbarrier.arrive missing shared address operand".to_string(),
            })?;
        let mb_u64 = ctx.eval_mem_addr(mb_op, regs, inst.line)?;
        let mb_off = eval_smem_addr_u32(mb_u64, inst.line)? as usize;
        let count = if inst.operands.len() >= 3 {
            ctx.eval_u64(req_op(inst, 2)?, regs, inst.line)? as u32
        } else {
            1
        };
        let mb = tma.mbarriers.get_mut(&mb_off).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::MbarrierProtocol,
            message: "mbarrier.arrive on uninitialized barrier".to_string(),
        })?;
        let phase_before = mb.completed_phases;
        mb.current_arrivals = mb.current_arrivals.saturating_add(count);
        mb.maybe_complete_phase();
        if let Some(Operand::Reg(dst)) = inst.operands.first()
            && dst != "_"
        {
            regs.set_u64(dst, u64::from(phase_before & 1));
        }
    } else if inst.has_modifier("try_wait") {
        let pred_dst = req_reg(inst, 0)?.to_string();
        let mb_u64 = ctx.eval_mem_addr(req_op(inst, 1)?, regs, inst.line)?;
        let mb_off = eval_smem_addr_u32(mb_u64, inst.line)? as usize;
        let want_parity = (ctx.eval_u64(req_op(inst, 2)?, regs, inst.line)? & 1) as u8;
        let ready = match tma.mbarriers.get(&mb_off) {
            Some(mb) if mb.initialized => ((mb.completed_phases & 1) as u8) != want_parity,
            _ => false,
        };
        regs.preds.insert(pred_dst, ready);
        return Ok(ready.then_some(mb_off));
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported mbarrier `{}`", inst.full_mnemonic()),
        });
    }
    Ok(None)
}

/// Executes non-bulk `cp.async.{ca,cg,commit_group,wait_group,wait_all}` staging.
pub(super) fn execute_cp_async(
    inst: &PtxInst,
    cp: &mut CpAsyncState,
    th: TmaThreadView<'_>,
    smem: &mut SmemState,
    gmem: &GlobalMemory,
    ctx: &EvalCtx<'_>,
    mut trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    if inst.has_modifier("commit_group") {
        let grp = std::mem::take(&mut cp.open_cp);
        if !grp.is_empty() {
            cp.cp_fifo.push(grp);
        }
    } else if inst.has_modifier("wait_group") || inst.has_modifier("wait_all") {
        let keep = if inst.has_modifier("wait_all") {
            0usize
        } else {
            ctx.eval_u64(req_op(inst, 0)?, th.regs, inst.line)? as usize
        };
        while cp.cp_fifo.len() > keep {
            let grp = cp.cp_fifo.remove(0);
            for item in grp {
                smem.write_slice(
                    item.dst_smem,
                    &item.data,
                    "cp.async dst smem",
                    false,
                    inst.line,
                )?;
                if let Some(tr) = trace.as_deref_mut() {
                    tr.record_shared_write(
                        th.cta_idx,
                        item.dst_smem,
                        item.data.len(),
                        th.cta_idx,
                        th.tidx,
                        None,
                        th.cta_id,
                        th.regs.tid,
                    );
                }
            }
        }
    } else {
        let dst_u64 = ctx.eval_mem_addr(req_op(inst, 0)?, th.regs, inst.line)?;
        let dst = eval_smem_addr_u32(dst_u64, inst.line)? as usize;
        let src = ctx.eval_mem_addr(req_op(inst, 1)?, th.regs, inst.line)?;
        let cp_size = ctx.eval_u64(req_op(inst, 2)?, th.regs, inst.line)? as usize;
        let src_size = match inst.operands.get(3) {
            Some(o) => ctx.eval_u64(o, th.regs, inst.line)? as usize,
            None => cp_size,
        };
        let mut data = vec![0u8; cp_size];
        let copy_len = src_size.min(cp_size);
        if copy_len > 0 {
            let (buf_idx, off) = gmem.resolve_addr(src, inst.line)?;
            let loaded =
                gmem.read_bytes_region(buf_idx, off, copy_len, th.pdl_waited, inst.line)?;
            data[..loaded.len()].copy_from_slice(&loaded);
            if let Some(tr) = trace
                && let Some(reg) = gmem.regions.get(buf_idx)
            {
                tr.record_global(
                    &reg.name,
                    off as u64,
                    copy_len as u32,
                    false,
                    false,
                    th.cta_id,
                    th.regs.tid,
                );
            }
        }
        cp.open_cp.push(PendingCopy {
            dst_smem: dst,
            data,
        });
    }
    Ok(())
}

struct TmaTileLayout {
    tile_counts: Vec<usize>,
    t_strides: Vec<usize>,
    g_strides: Vec<usize>,
    total_elems: usize,
    tile_bytes: usize,
}

impl TmaTileLayout {
    fn from_tmap(tmap: &ResolvedTensorMap) -> Self {
        let rank = tmap.dims.len();
        let mut tile_counts = Vec::with_capacity(rank);
        let mut t_strides = Vec::with_capacity(rank);
        let mut g_strides = Vec::with_capacity(rank);
        let mut total_elems: usize = 1;
        let mut g_stride: usize = 1;
        for d in 0..rank {
            let stride = tmap.elem_strides[d].max(1);
            let cnt = tmap.box_dims[d].div_ceil(stride);
            tile_counts.push(cnt);
            t_strides.push(total_elems);
            g_strides.push(g_stride);
            total_elems = total_elems.saturating_mul(cnt);
            g_stride = g_stride.saturating_mul(tmap.dims[d]);
        }
        let tile_bytes = total_elems.saturating_mul(tmap.elem_bytes);
        Self {
            tile_counts,
            t_strides,
            g_strides,
            total_elems,
            tile_bytes,
        }
    }

    fn resolve_global_elem(
        &self,
        idx: usize,
        coord_vals: &[i64],
        tmap: &ResolvedTensorMap,
    ) -> Option<usize> {
        let mut g_elem_idx: usize = 0;
        for (d, &coord_val) in coord_vals.iter().enumerate() {
            let i_d = (idx / self.t_strides[d]) % self.tile_counts[d];
            let g_d = coord_val + (i_d * tmap.elem_strides[d]) as i64;
            if g_d < 0 || (g_d as usize) >= tmap.dims[d] {
                return None;
            }
            g_elem_idx = g_elem_idx.saturating_add((g_d as usize) * self.g_strides[d]);
        }
        Some(g_elem_idx)
    }
}

/// Executes TMA `cp.async.bulk` (linear and tiled `.tensor.{1..5}d` G2S/S2G, prefetch, commit/wait).
pub(super) fn execute_cp_async_bulk(
    inst: &PtxInst,
    th: TmaThreadView<'_>,
    smems: &mut [SmemState],
    tmas: &mut [TmaCtaState],
    gmem: &mut GlobalMemory,
    ctx: &EvalCtx<'_>,
    mut trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    if inst.has_modifier("prefetch") {
        return Ok(());
    }
    if inst.has_modifier("commit_group") {
        let grp = std::mem::take(&mut tmas[th.cta_idx].open_bulk_s2g);
        tmas[th.cta_idx].bulk_s2g_fifo.push(grp);
        return Ok(());
    }
    if inst.has_modifier("wait_group") {
        let keep = ctx.eval_u64(req_op(inst, 0)?, th.regs, inst.line)? as usize;
        while tmas[th.cta_idx].bulk_s2g_fifo.len() > keep {
            let grp = tmas[th.cta_idx].bulk_s2g_fifo.remove(0);
            for w in grp {
                gmem.write_bytes_region(w.buf_idx, w.byte_off, &w.bytes, inst.line)?;
                if let Some(tr) = trace.as_deref_mut()
                    && let Some(reg) = gmem.regions.get(w.buf_idx)
                {
                    tr.record_global(
                        &reg.name,
                        w.byte_off as u64,
                        w.bytes.len() as u32,
                        true,
                        false,
                        w.cta,
                        w.tid,
                    );
                }
            }
        }
        return Ok(());
    }

    if inst.has_modifier("tensor") {
        return execute_tma_tensor(inst, th, smems, tmas, gmem, ctx, trace);
    }

    execute_tma_linear(inst, th, smems, tmas, gmem, ctx, trace)
}

fn execute_tma_tensor(
    inst: &PtxInst,
    th: TmaThreadView<'_>,
    smems: &mut [SmemState],
    tmas: &mut [TmaCtaState],
    gmem: &GlobalMemory,
    ctx: &EvalCtx<'_>,
    mut trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    let is_s2g = matches!(inst.operands.first(), Some(Operand::TensorCoord { .. }));
    let is_g2s = matches!(inst.operands.get(1), Some(Operand::TensorCoord { .. }));
    if !is_s2g && !is_g2s {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "malformed TMA tensor instruction `{}` (missing tensor-map coordinate operand)",
                inst.full_mnemonic()
            ),
        });
    }
    let tc_op = if is_s2g {
        req_op(inst, 0)?
    } else {
        req_op(inst, 1)?
    };
    let Operand::TensorCoord { base, coords } = tc_op else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: "expected tensor-map coordinate operand".to_string(),
        });
    };
    let tmap_idx = ctx.resolve_tmap_idx(base, th.regs, inst.line)?;
    let tmap = &ctx.tmaps[tmap_idx];
    let rank = tmap.dims.len();
    if coords.len() != rank {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "TMA tensor coordinate rank ({}) disagrees with descriptor rank ({rank})",
                coords.len()
            ),
        });
    }
    let mut coord_vals = Vec::with_capacity(rank);
    for c_op in coords {
        let raw = ctx.eval_u64(c_op, th.regs, inst.line)?;
        coord_vals.push(i64::from(raw as i32));
    }

    let layout = TmaTileLayout::from_tmap(tmap);

    if is_g2s {
        let dst_u64 = ctx.eval_mem_addr(req_op(inst, 0)?, th.regs, inst.line)?;
        let dst_raw = eval_smem_addr_u32(dst_u64, inst.line)?;
        let is_cluster = inst.has_modifier("shared::cluster");
        let mb_u64 = ctx.eval_mem_addr(req_op(inst, 2)?, th.regs, inst.line)?;
        let mb_raw = eval_smem_addr_u32(mb_u64, inst.line)?;
        let target_ctas: Vec<(usize, usize, usize)> = if inst
            .modifiers
            .iter()
            .any(|m| m.starts_with("multicast"))
            && inst.operands.len() >= 4
        {
            let mask_u64 = ctx.eval_u64(req_op(inst, 3)?, th.regs, inst.line)?;
            if mask_u64 == 0
                || (smems.len() < 64 && mask_u64 >= (1u64 << smems.len()))
                || mask_u64 > u64::from(u32::MAX)
            {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!(
                        "invalid TMA multicast CTA mask 0x{mask_u64:x} for cluster size {}",
                        smems.len()
                    ),
                });
            }
            let mask = mask_u64 as u32;
            let off = (dst_raw % CLUSTER_SMEM_STRIDE) as usize;
            let mb_off = (mb_raw % CLUSTER_SMEM_STRIDE) as usize;
            (0..smems.len())
                .filter(|&r| (mask & (1u32 << r)) != 0)
                .map(|r| (r, off, mb_off))
                .collect()
        } else {
            let (t_cta, off) =
                decode_smem_addr(dst_raw, th.cta_idx, smems.len(), is_cluster, inst.line)?;
            let (_mb_cta, mb_off) =
                decode_smem_addr(mb_raw, th.cta_idx, smems.len(), is_cluster, inst.line)?;
            vec![(t_cta, off, mb_off)]
        };

        let reg = gmem.regions.get(tmap.buf_idx).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::GlobalOob,
            message: "TMA G2S targets unmapped global buffer".to_string(),
        })?;
        if reg.pdl_dep && !th.pdl_waited {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::PdlReadBeforeWait,
                message: format!(
                    "TMA load from PDL-dependent `{}` before griddepcontrol.wait",
                    reg.name
                ),
            });
        }

        // Materialize unswizzled logical tile buffer once (recording global reads once), then apply
        // hardware physical-address TMA swizzling `apply_tma_swizzle(smem_base + lin_off, swizzle)`
        // per target CTA and credit its mbarrier.
        let mut linear_buf = vec![0u8; layout.tile_bytes];
        for idx in 0..layout.total_elems {
            let lin_off = idx * tmap.elem_bytes;
            let dst_slice = linear_buf
                .get_mut(lin_off..lin_off.saturating_add(tmap.elem_bytes))
                .ok_or_else(|| SimError {
                    line: inst.line,
                    kind: SimErrorKind::SharedOob,
                    message: "TMA linear offset exceeds tile buffer".to_string(),
                })?;
            if let Some(g_elem_idx) = layout.resolve_global_elem(idx, &coord_vals, tmap) {
                let g_off = g_elem_idx.saturating_mul(tmap.elem_bytes);
                let src_slice = reg
                    .data
                    .get(g_off..g_off.saturating_add(tmap.elem_bytes))
                    .ok_or_else(|| SimError {
                        line: inst.line,
                        kind: SimErrorKind::GlobalOob,
                        message: format!("TMA G2S read OOB on `{}` at byte {g_off}", reg.name),
                    })?;
                dst_slice.copy_from_slice(src_slice);
                if let Some(tr) = trace.as_deref_mut() {
                    tr.record_global(
                        &reg.name,
                        g_off as u64,
                        tmap.elem_bytes as u32,
                        false,
                        false,
                        th.cta_id,
                        th.regs.tid,
                    );
                }
            } else if !tmap.oob_zero_fill {
                match tmap.elem_bytes {
                    4 => dst_slice.copy_from_slice(&0x7fc0_0000u32.to_le_bytes()),
                    2 => dst_slice.copy_from_slice(&0x7e00u16.to_le_bytes()),
                    1 => dst_slice.fill(0x7f),
                    _ => dst_slice.fill(0),
                }
            }
        }

        for (target_cta, smem_base, mb_off) in target_ctas {
            if !smem_base.is_multiple_of(16) {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::SharedOob,
                    message: format!(
                        "TMA G2S shared destination {smem_base} is not 16-byte aligned"
                    ),
                });
            }
            let mut tile_buf = vec![0u8; layout.tile_bytes];
            for idx in 0..layout.total_elems {
                let lin_off = idx * tmap.elem_bytes;
                let phys_dst = apply_tma_swizzle(smem_base + lin_off, tmap.swizzle);
                let rel_dst = phys_dst
                    .checked_sub(smem_base)
                    .filter(|&r| r.saturating_add(tmap.elem_bytes) <= layout.tile_bytes)
                    .ok_or_else(|| SimError {
                        line: inst.line,
                        kind: SimErrorKind::SharedOob,
                        message: format!(
                            "TMA G2S physical swizzle destination {phys_dst} escapes tile [{smem_base}..{})",
                            smem_base + layout.tile_bytes
                        ),
                    })?;
                tile_buf[rel_dst..rel_dst + tmap.elem_bytes]
                    .copy_from_slice(&linear_buf[lin_off..lin_off + tmap.elem_bytes]);
            }
            smems[target_cta].write_slice(
                smem_base,
                &tile_buf,
                "TMA G2S shared write",
                false,
                inst.line,
            )?;
            if let Some(tr) = trace.as_deref_mut() {
                tr.record_shared_write(
                    target_cta,
                    smem_base,
                    layout.tile_bytes,
                    th.cta_idx,
                    th.tidx,
                    Some((target_cta, mb_off)),
                    th.cta_id,
                    th.regs.tid,
                );
            }
            tmas[target_cta].credit_mbarrier(mb_off, layout.tile_bytes as u32);
        }
        return Ok(());
    }

    // Tiled TMA S2G: fail closed if CTA async proxy fence is missing after shared writes!
    if smems[th.cta_idx].async_proxy_dirty {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::MbarrierProtocol,
            message:
                "TMA S2G store executed without fence.proxy.async.shared::cta after shared write"
                    .to_string(),
        });
    }
    let src_u64 = ctx.eval_mem_addr(req_op(inst, 1)?, th.regs, inst.line)?;
    let smem_base = eval_smem_addr_u32(src_u64, inst.line)? as usize;
    if !smem_base.is_multiple_of(16) {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::SharedOob,
            message: format!("TMA S2G shared source {smem_base} is not 16-byte aligned"),
        });
    }
    let smem_len = smems[th.cta_idx].len();
    if smem_base.saturating_add(layout.tile_bytes) > smem_len {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::SharedOob,
            message: format!(
                "TMA S2G shared read OOB [{smem_base}..{}) > {smem_len}",
                smem_base + layout.tile_bytes
            ),
        });
    }
    let reg = gmem.regions.get(tmap.buf_idx).ok_or_else(|| SimError {
        line: inst.line,
        kind: SimErrorKind::GlobalOob,
        message: "TMA S2G targets unmapped global buffer".to_string(),
    })?;
    if reg.read_only {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::GlobalOob,
            message: format!("TMA S2G write to read-only static symbol `{}`", reg.name),
        });
    }

    let mut writes = Vec::new();
    for idx in 0..layout.total_elems {
        let Some(g_elem_idx) = layout.resolve_global_elem(idx, &coord_vals, tmap) else {
            // TMA S2G clips out-of-bounds coordinates silently.
            continue;
        };
        let src_off = apply_tma_swizzle(smem_base + idx * tmap.elem_bytes, tmap.swizzle);
        if src_off < smem_base
            || src_off.saturating_add(tmap.elem_bytes) > smem_base.saturating_add(layout.tile_bytes)
        {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::SharedOob,
                message: format!(
                    "TMA S2G physical swizzle source {src_off} escapes tile [{smem_base}..{})",
                    smem_base + layout.tile_bytes
                ),
            });
        }
        let bytes = smems[th.cta_idx]
            .bytes
            .get(src_off..src_off.saturating_add(tmap.elem_bytes))
            .ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::SharedOob,
                message: "TMA S2G unswizzled offset OOB".to_string(),
            })?
            .to_vec();
        if let Some(tr) = trace.as_deref_mut() {
            tr.record_shared_read(
                th.cta_idx,
                src_off,
                tmap.elem_bytes,
                th.cta_idx,
                th.tidx,
                th.cta_id,
                th.regs.tid,
            );
        }
        writes.push(PendingGlobalWrite {
            buf_idx: tmap.buf_idx,
            byte_off: g_elem_idx.saturating_mul(tmap.elem_bytes),
            bytes,
            cta: th.cta_id,
            tid: th.regs.tid,
        });
    }
    tmas[th.cta_idx].open_bulk_s2g.extend(writes);
    Ok(())
}

fn execute_tma_linear(
    inst: &PtxInst,
    th: TmaThreadView<'_>,
    smems: &mut [SmemState],
    tmas: &mut [TmaCtaState],
    gmem: &GlobalMemory,
    ctx: &EvalCtx<'_>,
    trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    // Linear `cp.async.bulk` G2S or S2G (distinguished by modifier order `.shared.*` vs `.global`).
    let pos_shared = inst
        .modifiers
        .iter()
        .position(|m| m == "shared" || m.starts_with("shared::"));
    let pos_global = inst.modifiers.iter().position(|m| m == "global");
    match (pos_shared, pos_global) {
        (Some(ps), Some(pg)) if ps < pg => {
            // Linear G2S: [dst_smem], [src_global], size_bytes, [mbar][, ctaMask]
            let dst_u64 = ctx.eval_mem_addr(req_op(inst, 0)?, th.regs, inst.line)?;
            let dst_raw = eval_smem_addr_u32(dst_u64, inst.line)?;
            let src_global = ctx.eval_mem_addr(req_op(inst, 1)?, th.regs, inst.line)?;
            let size_bytes = ctx.eval_u64(req_op(inst, 2)?, th.regs, inst.line)? as usize;
            let mb_u64 = ctx.eval_mem_addr(req_op(inst, 3)?, th.regs, inst.line)?;
            let mb_raw = eval_smem_addr_u32(mb_u64, inst.line)?;
            let is_cluster = inst.has_modifier("shared::cluster");
            let target_ctas: Vec<(usize, usize, usize, usize)> = if inst
                .modifiers
                .iter()
                .any(|m| m.starts_with("multicast"))
                && inst.operands.len() >= 5
            {
                let mask_u64 = ctx.eval_u64(req_op(inst, 4)?, th.regs, inst.line)?;
                if mask_u64 == 0
                    || (smems.len() < 64 && mask_u64 >= (1u64 << smems.len()))
                    || mask_u64 > u64::from(u32::MAX)
                {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!(
                            "invalid linear TMA multicast CTA mask 0x{mask_u64:x} for cluster size {}",
                            smems.len()
                        ),
                    });
                }
                let mask = mask_u64 as u32;
                let off = (dst_raw % CLUSTER_SMEM_STRIDE) as usize;
                let mb_off = (mb_raw % CLUSTER_SMEM_STRIDE) as usize;
                (0..smems.len())
                    .filter(|&r| (mask & (1u32 << r)) != 0)
                    .map(|r| (r, off, r, mb_off))
                    .collect()
            } else {
                let (target_cta, smem_base) =
                    decode_smem_addr(dst_raw, th.cta_idx, smems.len(), is_cluster, inst.line)?;
                let (mb_cta, mb_off) =
                    decode_smem_addr(mb_raw, th.cta_idx, smems.len(), is_cluster, inst.line)?;
                vec![(target_cta, smem_base, mb_cta, mb_off)]
            };
            let (buf_idx, off) = gmem.resolve_addr(src_global, inst.line)?;
            let loaded =
                gmem.read_bytes_region(buf_idx, off, size_bytes, th.pdl_waited, inst.line)?;
            let mut trace = trace;
            if let Some(tr) = trace.as_deref_mut()
                && let Some(reg) = gmem.regions.get(buf_idx)
            {
                tr.record_global(
                    &reg.name,
                    off as u64,
                    size_bytes as u32,
                    false,
                    false,
                    th.cta_id,
                    th.regs.tid,
                );
            }
            for (target_cta, smem_base, mb_cta, mb_off) in target_ctas {
                smems[target_cta].write_slice(
                    smem_base,
                    &loaded,
                    "linear cp.async.bulk G2S",
                    false,
                    inst.line,
                )?;
                if let Some(tr) = trace.as_deref_mut() {
                    tr.record_shared_write(
                        target_cta,
                        smem_base,
                        size_bytes,
                        th.cta_idx,
                        th.tidx,
                        Some((mb_cta, mb_off)),
                        th.cta_id,
                        th.regs.tid,
                    );
                }
                tmas[mb_cta].credit_mbarrier(mb_off, size_bytes as u32);
            }
            Ok(())
        }
        (Some(ps), Some(pg)) if pg < ps => {
            // Linear S2G: [dst_global], [src_smem], size_bytes
            if smems[th.cta_idx].async_proxy_dirty {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::MbarrierProtocol,
                    message:
                        "linear cp.async.bulk S2G executed without fence.proxy.async.shared::cta"
                            .to_string(),
                });
            }
            let dst_global = ctx.eval_mem_addr(req_op(inst, 0)?, th.regs, inst.line)?;
            let src_u64 = ctx.eval_mem_addr(req_op(inst, 1)?, th.regs, inst.line)?;
            let smem_base = eval_smem_addr_u32(src_u64, inst.line)? as usize;
            let size_bytes = ctx.eval_u64(req_op(inst, 2)?, th.regs, inst.line)? as usize;
            let bytes = smems[th.cta_idx]
                .read_slice(
                    smem_base,
                    size_bytes,
                    "linear cp.async.bulk S2G read",
                    inst.line,
                )?
                .to_vec();
            let (buf_idx, byte_off) = gmem.resolve_addr(dst_global, inst.line)?;
            if gmem.regions[buf_idx].read_only {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "linear cp.async.bulk S2G write to read-only static symbol `{}`",
                        gmem.regions[buf_idx].name
                    ),
                });
            }
            if let Some(tr) = trace {
                tr.record_shared_read(
                    th.cta_idx,
                    smem_base,
                    size_bytes,
                    th.cta_idx,
                    th.tidx,
                    th.cta_id,
                    th.regs.tid,
                );
            }
            tmas[th.cta_idx].open_bulk_s2g.push(PendingGlobalWrite {
                buf_idx,
                byte_off,
                bytes,
                cta: th.cta_id,
                tid: th.regs.tid,
            });
            Ok(())
        }
        _ => Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!(
                "unsupported cp.async.bulk form `{}` in simulator",
                inst.full_mnemonic()
            ),
        }),
    }
}
