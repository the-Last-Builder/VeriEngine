//! Deterministic bit-accurate `sm_120`/`sm_120a` CTA and Multi-CTA Cluster PTX simulator.
//!
//! Calibrated bit-for-bit against real Blackwell (`sm_120`) silicon (`tests/silicon_calibration.rs`)
//! and used for concrete counterexample witness replay.

use super::alu::{EvalCtx, RegState, read_store_operand, try_execute_alu, write_loaded_operand};
use super::memory::{
    AtomicAccess, GlobalMemory, ResolvedTensorMap, SMEM_GENERIC_BASE, SmemState, TMAP_HANDLE_BASE,
    decode_smem_addr, eval_cvta, eval_mapa, eval_smem_addr_u32, execute_atomic_or_red,
    has_shared_modifier, req_op, req_reg,
};
use super::tma::{
    CpAsyncState, TmaCtaState, TmaThreadView, execute_cp_async, execute_cp_async_bulk,
    execute_mbarrier,
};
use super::warp::{
    execute_bar_warp_sync, execute_elect, execute_ldmatrix, execute_mma, execute_shfl,
};
use crate::ptx::ast::{
    Operand, PtxInst, PtxModule, PtxStmt, ptx_elem_bytes, ptx_type_bytes, ptx_vec_len,
};
use crate::ptx::cfg::build_and_validate_cfg;
use crate::ptx::lower::{ResolvedParamTarget, resolve_entry_params};
use crate::ptx::normalize::normalize_entry;
use crate::spec::{LaunchBinding, OpSpec};
use std::collections::{BTreeMap, BTreeSet};

pub use super::memory::{
    SimConfig, SimError, SimErrorKind, SimOutput, SimTensorMap, apply_tma_swizzle,
    build_sim_tensor_maps,
};

/// Immutable per-CTA execution context pairing operand evaluation with parameter/label tables.
struct ExecCtx<'a> {
    eval: EvalCtx<'a>,
    param_vals: &'a BTreeMap<String, u64>,
    labels: &'a BTreeMap<String, usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ThreadCtrl {
    pc: usize,
    done: bool,
    pdl_waited: bool,
}

struct CtaState {
    ctaid: [u32; 3],
    cluster_rank: u32,
    ctrl: Vec<ThreadCtrl>,
    regs: Vec<RegState>,
    cp_async: Vec<CpAsyncState>,
}

struct ClusterState {
    ctas: Vec<CtaState>,
    smems: Vec<SmemState>,
    tmas: Vec<TmaCtaState>,
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster.
pub fn simulate_grid(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
) -> Result<SimOutput, SimError> {
    simulate_grid_with_tensor_maps(module, entry_name, cfg, &BTreeMap::new())
}

/// Executes a parsed `PtxModule`'s target entry with full `OpSpec` + `LaunchBinding` ABI/TMA
/// resolution (`launch.tensor_maps` and `launch.arg_map`).
pub fn simulate_grid_with_spec(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    cfg: &SimConfig,
) -> Result<SimOutput, SimError> {
    let raw_entry = module.entry(&launch.entry).ok_or_else(|| SimError {
        line: 1,
        kind: SimErrorKind::InvalidOperand,
        message: format!("PTX module does not contain `.entry {}`", launch.entry),
    })?;
    let tensor_maps = build_sim_tensor_maps(raw_entry, spec, launch, dims)?;
    let resolved = resolve_entry_params(raw_entry, spec, launch).map_err(|e| SimError {
        line: e.line,
        kind: SimErrorKind::InvalidOperand,
        message: e.message,
    })?;
    if launch.arg_map.is_empty() {
        return simulate_grid_with_tensor_maps(module, &launch.entry, cfg, &tensor_maps);
    }
    // Remap `OpSpec`-keyed buffers/scalars onto PTX entry parameter names for `arg_map` kernels.
    let mut remapped = cfg.clone();
    let mut ptx_to_spec_buf: BTreeMap<String, String> = BTreeMap::new();
    for rp in &resolved {
        match &rp.target {
            ResolvedParamTarget::SpecParam { spec_idx } => {
                let sname = spec.params[*spec_idx].name();
                if sname != rp.ptx_name {
                    if let Some(bytes) = cfg.buffers.get(sname) {
                        remapped.buffers.insert(rp.ptx_name.clone(), bytes.clone());
                        ptx_to_spec_buf.insert(rp.ptx_name.clone(), sname.to_string());
                    } else if let Some(&sv) = cfg.scalars.get(sname) {
                        remapped.scalars.insert(rp.ptx_name.clone(), sv);
                    }
                    if cfg.pdl_dependent_params.contains(sname) {
                        remapped.pdl_dependent_params.insert(rp.ptx_name.clone());
                    }
                }
            }
            ResolvedParamTarget::ZeroConst { .. } => {
                remapped.scalars.insert(rp.ptx_name.clone(), 0);
            }
            ResolvedParamTarget::TensorMap { .. } => {}
        }
    }
    let mut out = simulate_grid_with_tensor_maps(module, &launch.entry, &remapped, &tensor_maps)?;
    for (ptx_name, spec_name) in ptx_to_spec_buf {
        if let Some(bytes) = out.buffers.remove(&ptx_name) {
            out.buffers.insert(spec_name, bytes);
        }
    }
    Ok(out)
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster
/// with optional TMA `CUtensorMap` bindings keyed by PTX parameter name.
pub fn simulate_grid_with_tensor_maps(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
) -> Result<SimOutput, SimError> {
    let raw_entry = module.entry(entry_name).ok_or_else(|| SimError {
        line: 1,
        kind: SimErrorKind::InvalidOperand,
        message: format!("PTX module does not contain `.entry {entry_name}`"),
    })?;

    let mut seen_params: BTreeSet<&str> = BTreeSet::new();
    for p in &raw_entry.params {
        if !seen_params.insert(p.name.as_str()) {
            return Err(SimError {
                line: 1,
                kind: SimErrorKind::ParameterAlias,
                message: format!("duplicate PTX entry parameter `{}`", p.name),
            });
        }
    }

    let normalized = normalize_entry(module, raw_entry).map_err(|e| SimError {
        line: e.line,
        kind: SimErrorKind::InvalidOperand,
        message: e.message,
    })?;
    let entry = &normalized.entry;

    // Validate `.reqntid` and `.maxntid` launch geometry against `cfg.block`.
    if let Some([rx, ry, rz]) = entry.reqntid
        && [rx, ry, rz] != cfg.block
    {
        return Err(SimError {
            line: 1,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "PTX `.reqntid {rx},{ry},{rz}` disagrees with launch block {:?}",
                cfg.block
            ),
        });
    }
    if let Some([mx, my, mz]) = entry.maxntid {
        let block_threads = cfg.block[0]
            .saturating_mul(cfg.block[1])
            .saturating_mul(cfg.block[2]);
        let max_threads = mx.saturating_mul(my).saturating_mul(mz);
        if block_threads > max_threads {
            return Err(SimError {
                line: 1,
                kind: SimErrorKind::InvalidOperand,
                message: format!(
                    "launch block threads ({block_threads}) exceed PTX `.maxntid` ({max_threads})"
                ),
            });
        }
    }

    let _cfg_validated = build_and_validate_cfg(entry).map_err(|e| SimError {
        line: e.line,
        kind: SimErrorKind::InvalidOperand,
        message: e.message,
    })?;

    let mut gmem = GlobalMemory::from_config(cfg, &normalized.data_decls)?;
    let mut insts: Vec<&PtxInst> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    for st in &entry.stmts {
        match st {
            PtxStmt::Label { name, .. } => {
                labels.insert(name.clone(), insts.len());
            }
            PtxStmt::Inst(inst) => insts.push(inst),
            PtxStmt::Pragma { .. } | PtxStmt::Scope(_) => {}
        }
    }

    // Resolve `SimTensorMap` descriptors against mapped `GlobalMemory` buffers.
    let mut resolved_tmaps: Vec<ResolvedTensorMap> = Vec::new();
    let mut tmap_syms: BTreeMap<String, usize> = BTreeMap::new();
    for (param_name, tm) in tensor_maps {
        let &buf_idx = gmem.name_to_idx.get(&tm.buf_name).ok_or_else(|| SimError {
            line: 1,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "tensor map `{param_name}` references unmapped buffer `{}`",
                tm.buf_name
            ),
        })?;
        let idx = resolved_tmaps.len();
        resolved_tmaps.push(ResolvedTensorMap {
            buf_idx,
            elem_bytes: tm.elem_bytes.max(1) as usize,
            dims: tm.dims.clone(),
            box_dims: tm.box_dims.clone(),
            elem_strides: if tm.elem_strides.is_empty() {
                vec![1; tm.dims.len()]
            } else {
                tm.elem_strides.clone()
            },
            swizzle: tm.swizzle,
            oob_zero_fill: tm.oob_zero_fill,
        });
        tmap_syms.insert(param_name.clone(), idx);
    }

    // Allocate CTA shared memory solely from `normalized.entry.shared` (static decls first, then
    // the single unified `.extern .shared` dynamic slab).
    let mut smem_syms: BTreeMap<String, u32> = BTreeMap::new();
    let mut smem_cursor: u32 = 0;
    let mut extern_decl: Option<(String, u32)> = None;
    for sm in &entry.shared {
        if sm.is_extern {
            extern_decl = Some((sm.name.clone(), sm.align.max(128)));
            continue;
        }
        let align = sm.align.max(1);
        smem_cursor = (smem_cursor.saturating_add(align - 1)) & !(align - 1);
        smem_syms.insert(sm.name.clone(), smem_cursor);
        let elem_sz = ptx_type_bytes(&sm.elem_type).unwrap_or(4);
        let bytes = sm.count.unwrap_or(0).saturating_mul(elem_sz);
        smem_cursor = smem_cursor.saturating_add(bytes);
    }
    let dyn_align = extern_decl.as_ref().map_or(128, |(_, a)| *a);
    let dyn_smem_base = (smem_cursor.saturating_add(dyn_align - 1)) & !(dyn_align - 1);
    if let Some((ext_name, _)) = extern_decl {
        smem_syms.insert(ext_name, dyn_smem_base);
    }

    let data_syms = gmem.data_syms.clone();
    let mut param_vals: BTreeMap<String, u64> = BTreeMap::new();
    for p in &entry.params {
        if let Some(&tidx) = tmap_syms.get(&p.name) {
            param_vals.insert(p.name.clone(), TMAP_HANDLE_BASE + tidx as u64);
        } else if let Some(&base) = gmem.name_to_base.get(&p.name) {
            param_vals.insert(p.name.clone(), base);
        } else if let Some(&v) = cfg.scalars.get(&p.name) {
            param_vals.insert(p.name.clone(), v);
        } else {
            param_vals.insert(p.name.clone(), 0);
        }
    }

    let cluster_size = cfg.cluster_ctas.max(1);
    let mut all_ctas = Vec::new();
    for bz in 0..cfg.grid[2] {
        for by in 0..cfg.grid[1] {
            for bx in 0..cfg.grid[0] {
                all_ctas.push([bx, by, bz]);
            }
        }
    }

    let smem_alloc_bytes = cfg.smem_bytes.max(dyn_smem_base as usize + 4096);
    let mut total_instructions = 0usize;
    for cluster_chunk in all_ctas.chunks(cluster_size as usize) {
        let nrank = cluster_chunk.len() as u32;
        let mut cluster = init_cluster_state(cluster_chunk, cfg.block, smem_alloc_bytes);

        let mut step = 0usize;
        while cluster.ctas.iter().any(|c| c.ctrl.iter().any(|t| !t.done)) {
            step += 1;
            if step > cfg.max_steps_per_cta {
                return Err(SimError {
                    line: 0,
                    kind: SimErrorKind::StepLimitExceeded,
                    message: format!("exceeded {} steps per CTA", cfg.max_steps_per_cta),
                });
            }

            // Cluster-wide barrier wait: ALL threads across ALL CTAs must reach `barrier.cluster.wait`
            // without any CTA/thread having exited early!
            if try_advance_cluster_wait(&mut cluster.ctas, &insts, &mut total_instructions)? {
                continue;
            }

            let mut any_progress = false;
            for c_idx in 0..cluster.ctas.len() {
                if try_advance_cta_barrier(
                    &mut cluster.ctas[c_idx],
                    &insts,
                    &mut total_instructions,
                )? {
                    any_progress = true;
                    continue;
                }

                let ctx = ExecCtx {
                    eval: EvalCtx {
                        ctaid: cluster.ctas[c_idx].ctaid,
                        nctaid: cfg.grid,
                        ntid: cfg.block,
                        rank: cluster.ctas[c_idx].cluster_rank,
                        nrank,
                        smem_syms: &smem_syms,
                        data_syms: &data_syms,
                        tmap_syms: &tmap_syms,
                        tmaps: &resolved_tmaps,
                    },
                    param_vals: &param_vals,
                    labels: &labels,
                };

                let n_threads = cluster.ctas[c_idx].ctrl.len();
                let n_warps = n_threads.div_ceil(32);
                for w in 0..n_warps {
                    let w_start = w * 32;
                    let w_end = (w_start + 32).min(n_threads);

                    let Some(min_pc) = cluster.ctas[c_idx].ctrl[w_start..w_end]
                        .iter()
                        .filter(|t| !t.done)
                        .map(|t| t.pc)
                        .min()
                    else {
                        continue;
                    };
                    let Some(inst) = insts.get(min_pc).copied() else {
                        for t in &mut cluster.ctas[c_idx].ctrl[w_start..w_end] {
                            if !t.done && t.pc == min_pc {
                                t.done = true;
                            }
                        }
                        any_progress = true;
                        continue;
                    };

                    if (inst.opcode == "bar"
                        && inst.has_modifier("sync")
                        && !inst.has_modifier("warp"))
                        || (inst.opcode == "barrier"
                            && (inst.has_modifier("sync") || inst.has_modifier("wait")))
                    {
                        continue;
                    }

                    let mut at_pc_lanes = Vec::new();
                    let mut exec_lanes = Vec::new();
                    let mut active_mask: u32 = 0;
                    for lane in 0..(w_end - w_start) {
                        let tidx = w_start + lane;
                        let tc = cluster.ctas[c_idx].ctrl[tidx];
                        if !tc.done && tc.pc == min_pc {
                            at_pc_lanes.push(lane);
                            let pred_ok = match &inst.guard {
                                None => true,
                                Some(g) => {
                                    let pv = cluster.ctas[c_idx].regs[tidx]
                                        .preds
                                        .get(&g.pred_reg)
                                        .copied()
                                        .unwrap_or(false);
                                    if g.negated { !pv } else { pv }
                                }
                            };
                            if pred_ok {
                                exec_lanes.push(lane);
                                active_mask |= 1u32 << lane;
                            }
                        }
                    }

                    if try_execute_warp_inst(
                        inst,
                        &mut cluster,
                        c_idx,
                        w_start..w_end,
                        &exec_lanes,
                        active_mask,
                        &ctx.eval,
                    )? {
                        advance_lanes(&mut cluster.ctas[c_idx].ctrl, w_start, &at_pc_lanes);
                        total_instructions += at_pc_lanes.len();
                        any_progress = true;
                        continue;
                    }

                    for &lane in &at_pc_lanes {
                        let tidx = w_start + lane;
                        if !exec_lanes.contains(&lane) {
                            cluster.ctas[c_idx].ctrl[tidx].pc += 1;
                            total_instructions += 1;
                            any_progress = true;
                            continue;
                        }
                        let jumped =
                            execute_scalar_inst(inst, &mut cluster, c_idx, tidx, &mut gmem, &ctx)?;
                        if !jumped && !cluster.ctas[c_idx].ctrl[tidx].done {
                            cluster.ctas[c_idx].ctrl[tidx].pc += 1;
                        }
                        total_instructions += 1;
                        any_progress = true;
                    }
                }
            }

            if !any_progress {
                let stuck_line = cluster
                    .ctas
                    .iter()
                    .flat_map(|c| c.ctrl.iter())
                    .find(|t| !t.done)
                    .and_then(|t| insts.get(t.pc))
                    .map(|i| i.line)
                    .unwrap_or(0);
                return Err(SimError {
                    line: stuck_line,
                    kind: SimErrorKind::BarrierDivergence,
                    message: "deadlock: threads diverged at barrier or unsatisfied mbarrier wait"
                        .to_string(),
                });
            }
        }
    }

    Ok(SimOutput {
        buffers: gmem.into_map(),
        total_instructions,
    })
}

fn init_cluster_state(
    cluster_chunk: &[[u32; 3]],
    block: [u32; 3],
    smem_alloc_bytes: usize,
) -> ClusterState {
    let mut ctas = Vec::with_capacity(cluster_chunk.len());
    let mut smems = Vec::with_capacity(cluster_chunk.len());
    let mut tmas = Vec::with_capacity(cluster_chunk.len());
    for (rank, &ctaid) in cluster_chunk.iter().enumerate() {
        let mut ctrl = Vec::new();
        let mut regs = Vec::new();
        let mut cp_async = Vec::new();
        let mut flat = 0u32;
        for tz in 0..block[2] {
            for ty in 0..block[1] {
                for tx in 0..block[0] {
                    ctrl.push(ThreadCtrl::default());
                    regs.push(RegState::new([tx, ty, tz], flat));
                    cp_async.push(CpAsyncState::default());
                    flat += 1;
                }
            }
        }
        ctas.push(CtaState {
            ctaid,
            cluster_rank: rank as u32,
            ctrl,
            regs,
            cp_async,
        });
        smems.push(SmemState::new(smem_alloc_bytes));
        tmas.push(TmaCtaState::default());
    }
    ClusterState { ctas, smems, tmas }
}

fn try_advance_cluster_wait(
    ctas: &mut [CtaState],
    insts: &[&PtxInst],
    total_instructions: &mut usize,
) -> Result<bool, SimError> {
    let all_at_cluster_wait = ctas.iter().all(|c| {
        c.ctrl.iter().all(|t| {
            t.done
                || insts.get(t.pc).is_some_and(|ins| {
                    ins.opcode == "barrier"
                        && ins.has_modifier("cluster")
                        && ins.has_modifier("wait")
                })
        })
    });
    if !all_at_cluster_wait {
        return Ok(false);
    }
    if ctas.iter().any(|c| c.ctrl.iter().any(|t| t.done)) {
        let wait_line = ctas
            .iter()
            .flat_map(|c| c.ctrl.iter())
            .find(|t| !t.done)
            .and_then(|t| insts.get(t.pc))
            .map(|i| i.line)
            .unwrap_or(0);
        return Err(SimError {
            line: wait_line,
            kind: SimErrorKind::BarrierDivergence,
            message: "barrier.cluster.wait reached after subset of cluster threads already exited"
                .to_string(),
        });
    }
    for cta in ctas {
        for t in &mut cta.ctrl {
            t.pc += 1;
            *total_instructions += 1;
        }
    }
    Ok(true)
}

fn try_advance_cta_barrier(
    cta: &mut CtaState,
    insts: &[&PtxInst],
    total_instructions: &mut usize,
) -> Result<bool, SimError> {
    let active_pcs: BTreeSet<usize> = cta.ctrl.iter().filter(|t| !t.done).map(|t| t.pc).collect();
    if active_pcs.len() == 1
        && let Some(&pc) = active_pcs.iter().next()
        && let Some(ins) = insts.get(pc)
        && ((ins.opcode == "bar" && ins.has_modifier("sync") && !ins.has_modifier("warp"))
            || (ins.opcode == "barrier" && ins.has_modifier("sync")))
    {
        if ins.guard.is_some() {
            return Err(SimError {
                line: ins.line,
                kind: SimErrorKind::BarrierDivergence,
                message: "predicated bar.sync is forbidden".to_string(),
            });
        }
        if cta.ctrl.iter().any(|t| t.done) {
            return Err(SimError {
                line: ins.line,
                kind: SimErrorKind::BarrierDivergence,
                message: "bar.sync reached after subset of threads already exited".to_string(),
            });
        }
        for t in &mut cta.ctrl {
            t.pc += 1;
            *total_instructions += 1;
        }
        return Ok(true);
    }
    Ok(false)
}

fn advance_lanes(ctrl: &mut [ThreadCtrl], w_start: usize, lanes: &[usize]) {
    for &lane in lanes {
        ctrl[w_start + lane].pc += 1;
    }
}

fn try_execute_warp_inst(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    warp_range: std::ops::Range<usize>,
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
) -> Result<bool, SimError> {
    let warp_regs = &mut cluster.ctas[c_idx].regs[warp_range];
    match inst.opcode.as_str() {
        "bar" if inst.has_modifier("warp") && inst.has_modifier("sync") => {
            execute_bar_warp_sync(inst, warp_regs, exec_lanes, active_mask, ctx)?;
            Ok(true)
        }
        "elect" => {
            execute_elect(inst, warp_regs, exec_lanes, active_mask, ctx)?;
            Ok(true)
        }
        "shfl" => {
            execute_shfl(inst, warp_regs, exec_lanes, active_mask, ctx)?;
            Ok(true)
        }
        "ldmatrix" => {
            execute_ldmatrix(inst, warp_regs, active_mask, &cluster.smems[c_idx], ctx)?;
            Ok(true)
        }
        "mma" => {
            execute_mma(inst, warp_regs, active_mask, ctx)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn execute_scalar_inst(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    tidx: usize,
    gmem: &mut GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<bool, SimError> {
    match inst.opcode.as_str() {
        "ret" | "exit" => {
            cluster.ctas[c_idx].ctrl[tidx].done = true;
            return Ok(true);
        }
        "bra" => {
            let lbl = match req_op(inst, 0)? {
                Operand::Ident(l) | Operand::Reg(l) => l.as_str(),
                other => {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("invalid branch target `{other}`"),
                    });
                }
            };
            let &target_pc = ctx.labels.get(lbl).ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("unknown branch label `{lbl}`"),
            })?;
            cluster.ctas[c_idx].ctrl[tidx].pc = target_pc;
            return Ok(true);
        }
        "griddepcontrol" => {
            if inst.has_modifier("wait") {
                cluster.ctas[c_idx].ctrl[tidx].pdl_waited = true;
            }
        }
        "fence" => {
            if inst.has_modifier("proxy") && inst.has_modifier("async") {
                cluster.smems[c_idx].async_proxy_dirty = false;
            }
        }
        "discard" if inst.has_modifier("global") => {}
        "barrier" if inst.has_modifier("cluster") && inst.has_modifier("arrive") => {}
        "cvta" => {
            let dst = req_reg(inst, 0)?.to_string();
            let regs = &mut cluster.ctas[c_idx].regs[tidx];
            let val = ctx.eval.eval_u64(req_op(inst, 1)?, regs, inst.line)?;
            let out = eval_cvta(inst, val)?;
            regs.set_u64(&dst, out);
        }
        "mapa" => {
            let dst = req_reg(inst, 0)?.to_string();
            let cluster_len = cluster.ctas.len();
            let regs = &mut cluster.ctas[c_idx].regs[tidx];
            let src_raw = ctx.eval.eval_u64(req_op(inst, 1)?, regs, inst.line)?;
            let target_rank = ctx.eval.eval_u64(req_op(inst, 2)?, regs, inst.line)? as u32;
            let encoded = eval_mapa(src_raw, target_rank, cluster_len, inst.line)?;
            regs.set_u64(&dst, encoded);
        }
        "ld" => execute_load(inst, cluster, c_idx, tidx, gmem, ctx)?,
        "st" => execute_store(inst, cluster, c_idx, tidx, gmem, ctx)?,
        "atom" | "red" => {
            let is_red = inst.opcode == "red";
            let (addr_idx, val_idx) = if is_red {
                (0usize, 1usize)
            } else {
                (1usize, 2usize)
            };
            let regs = &cluster.ctas[c_idx].regs[tidx];
            let addr = ctx
                .eval
                .eval_mem_addr(req_op(inst, addr_idx)?, regs, inst.line)?;
            let arg_val = ctx.eval.eval_u64(req_op(inst, val_idx)?, regs, inst.line)?;
            let access = AtomicAccess {
                addr,
                arg_val,
                pdl_waited: cluster.ctas[c_idx].ctrl[tidx].pdl_waited,
                cta_idx: c_idx,
            };
            let old_u64 = execute_atomic_or_red(inst, access, &mut cluster.smems, gmem)?;
            if !is_red
                && let Operand::Reg(dst) = req_op(inst, 0)?
                && dst != "_"
            {
                cluster.ctas[c_idx].regs[tidx].set_u64(dst, old_u64);
            }
        }
        "cp" if inst.has_modifier("async") => {
            if inst.has_modifier("bulk") {
                let cta = &cluster.ctas[c_idx];
                let th = TmaThreadView {
                    regs: &cta.regs[tidx],
                    pdl_waited: cta.ctrl[tidx].pdl_waited,
                    cta_idx: c_idx,
                };
                execute_cp_async_bulk(
                    inst,
                    th,
                    &mut cluster.smems,
                    &mut cluster.tmas,
                    gmem,
                    &ctx.eval,
                )?;
            } else {
                let cta = &mut cluster.ctas[c_idx];
                let th = TmaThreadView {
                    regs: &cta.regs[tidx],
                    pdl_waited: cta.ctrl[tidx].pdl_waited,
                    cta_idx: c_idx,
                };
                execute_cp_async(
                    inst,
                    &mut cta.cp_async[tidx],
                    th,
                    &mut cluster.smems[c_idx],
                    gmem,
                    &ctx.eval,
                )?;
            }
        }
        "mbarrier" => {
            execute_mbarrier(
                inst,
                &mut cluster.ctas[c_idx].regs[tidx],
                &mut cluster.tmas[c_idx],
                &ctx.eval,
            )?;
        }
        _ => {
            if !try_execute_alu(inst, &mut cluster.ctas[c_idx].regs[tidx], &ctx.eval)? {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!(
                        "unsupported instruction `{}` in simulator",
                        inst.full_mnemonic()
                    ),
                });
            }
        }
    }
    Ok(false)
}

fn execute_load(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    tidx: usize,
    gmem: &GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    let pdl_waited = cluster.ctas[c_idx].ctrl[tidx].pdl_waited;
    let regs = &mut cluster.ctas[c_idx].regs[tidx];
    if inst.has_modifier("param") {
        let dst = req_reg(inst, 0)?.to_string();
        let Operand::Mem { base, offset } = req_op(inst, 1)? else {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::InvalidOperand,
                message: "ld.param requires `[param]` operand".to_string(),
            });
        };
        let val = ctx.param_vals.get(base).copied().unwrap_or(0);
        regs.set_u64(&dst, val.wrapping_add(*offset as u64));
        return Ok(());
    }
    if inst.has_modifier("local") {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported ld space `{}`", inst.full_mnemonic()),
        });
    }
    let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
    let vec_len = ptx_vec_len(inst) as usize;
    let total = elem_bytes * vec_len;
    let addr = ctx.eval.eval_mem_addr(req_op(inst, 1)?, regs, inst.line)?;
    let bytes = if inst.has_modifier("global") || inst.has_modifier("const") {
        gmem.read_bytes(addr, total, pdl_waited, inst.line)?
    } else if has_shared_modifier(inst) {
        let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
        let (target_cta, off) = decode_smem_addr(
            raw_addr,
            c_idx,
            cluster.smems.len(),
            inst.has_modifier("shared::cluster"),
            inst.line,
        )?;
        cluster.smems[target_cta]
            .read_slice(off, total, "shared load", inst.line)?
            .to_vec()
    } else if addr >= SMEM_GENERIC_BASE {
        // Generic address-space load: dispatch by address range (`SMEM_GENERIC_BASE` vs global).
        let off = (addr - SMEM_GENERIC_BASE) as usize;
        cluster.smems[c_idx]
            .read_slice(off, total, "generic shared load", inst.line)?
            .to_vec()
    } else {
        gmem.read_bytes(addr, total, pdl_waited, inst.line)?
    };
    write_loaded_operand(req_op(inst, 0)?, &bytes, elem_bytes, regs);
    Ok(())
}

fn execute_store(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    tidx: usize,
    gmem: &mut GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    if inst.has_modifier("local") {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported st space `{}`", inst.full_mnemonic()),
        });
    }
    let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
    let vec_len = ptx_vec_len(inst) as usize;
    let regs = &cluster.ctas[c_idx].regs[tidx];
    let bytes = read_store_operand(
        req_op(inst, 1)?,
        elem_bytes,
        vec_len,
        regs,
        &ctx.eval,
        inst.line,
    )?;
    let addr = ctx.eval.eval_mem_addr(req_op(inst, 0)?, regs, inst.line)?;
    if inst.has_modifier("global") {
        gmem.write_bytes(addr, &bytes, inst.line)?;
    } else if has_shared_modifier(inst) {
        let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
        let is_cluster = inst.has_modifier("shared::cluster");
        let (target_cta, off) =
            decode_smem_addr(raw_addr, c_idx, cluster.smems.len(), is_cluster, inst.line)?;
        cluster.smems[target_cta].write_slice(off, &bytes, "shared store", true, inst.line)?;
        if inst.has_modifier("async") && inst.operands.len() >= 3 {
            let mb_u64 = ctx.eval.eval_mem_addr(req_op(inst, 2)?, regs, inst.line)?;
            let mb_raw = eval_smem_addr_u32(mb_u64, inst.line)?;
            let (mb_cta, mb_off) =
                decode_smem_addr(mb_raw, c_idx, cluster.smems.len(), is_cluster, inst.line)?;
            cluster.tmas[mb_cta].credit_mbarrier(mb_off, bytes.len() as u32);
        }
    } else if addr >= SMEM_GENERIC_BASE {
        // Generic address-space store: dispatch by address range (`SMEM_GENERIC_BASE` vs global).
        let off = (addr - SMEM_GENERIC_BASE) as usize;
        cluster.smems[c_idx].write_slice(off, &bytes, "generic shared store", true, inst.line)?;
    } else {
        gmem.write_bytes(addr, &bytes, inst.line)?;
    }
    Ok(())
}
