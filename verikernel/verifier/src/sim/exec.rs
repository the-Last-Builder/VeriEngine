//! Deterministic bit-accurate `sm_120`/`sm_120a` CTA and Multi-CTA Cluster PTX simulator.
//!
//! Calibrated bit-for-bit against real Blackwell (`sm_120`) silicon (`tests/silicon_calibration.rs`)
//! and used for concrete counterexample witness replay.

use super::alu::{EvalCtx, RegState, read_store_operand, try_execute_alu, write_loaded_operand};
use super::memory::{
    AtomicAccess, AtomicOutcome, GlobalMemory, ResolvedTensorMap, SMEM_CLUSTER_GENERIC_BASE,
    SMEM_GENERIC_BASE, SmemState, TMAP_PARAM_RAW_BASE, decode_smem_addr, eval_cvta, eval_mapa,
    eval_smem_addr_u32, execute_atomic_or_red, has_shared_modifier, req_op, req_reg,
};
use super::tma::{
    CpAsyncState, TmaCtaState, TmaThreadView, execute_cp_async, execute_cp_async_bulk,
    execute_mbarrier,
};
use super::warp::{
    execute_bar_warp_sync, execute_elect, execute_ldmatrix, execute_mma, execute_shfl,
    execute_stmatrix, execute_wgmma,
};
use crate::ptx::ast::{
    Operand, PtxInst, PtxModule, PtxStmt, PtxTarget, ptx_elem_bytes, ptx_type_bytes, ptx_vec_len,
};
use crate::ptx::cfg::build_and_validate_cfg;
use crate::ptx::lower::{ResolvedParamTarget, resolve_entry_params};
use crate::ptx::normalize::normalize_entry;
use crate::spec::{LaunchBinding, OpSpec};
use std::collections::{BTreeMap, BTreeSet};

use super::memory::{
    SimConfig, SimError, SimErrorKind, SimOutput, SimTensorMap, build_sim_tensor_maps,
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

#[derive(Clone, Debug, Default)]
struct NamedBarState {
    arrived_warps: BTreeSet<usize>,
    waiting_warps: BTreeSet<usize>,
}

struct CtaState {
    ctaid: [u32; 3],
    cluster_rank: u32,
    ctrl: Vec<ThreadCtrl>,
    regs: Vec<RegState>,
    cp_async: Vec<CpAsyncState>,
    named_bars: [NamedBarState; 16],
}

struct ClusterState {
    ctas: Vec<CtaState>,
    smems: Vec<SmemState>,
    tmas: Vec<TmaCtaState>,
}

/// Concrete global-memory byte access recorded during traced simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimGlobalAccess {
    pub buf_name: String,
    pub byte_offset: u64,
    pub access_bytes: u32,
    pub is_write: bool,
    pub is_atomic: bool,
    pub cta: [u32; 3],
    pub tid: [u32; 3],
}

/// Concrete shared-memory byte access recorded during traced simulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimSharedAccess {
    pub symbol: String,
    pub byte_offset: u64,
    pub access_bytes: u32,
    pub is_write: bool,
    pub epoch: u32,
    pub cta: [u32; 3],
    pub tid: [u32; 3],
}

/// Read-only execution trace emitted by `simulate_grid_traced` and its spec/tensor-map variants.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SimTrace {
    pub global_accesses: Vec<SimGlobalAccess>,
    pub shared_accesses: Vec<SimSharedAccess>,
    pub loop_backedge_counts: BTreeMap<usize, u64>,
    pub uninitialized_shared_reads: Vec<SimSharedAccess>,
}

struct SmemInitTracker {
    visible_all: Vec<bool>,
    local_writer: Vec<Option<usize>>,
    cluster_sync_written: Vec<bool>,
}

impl SmemInitTracker {
    fn new(size: usize) -> Self {
        Self {
            visible_all: vec![false; size],
            local_writer: vec![None; size],
            cluster_sync_written: vec![false; size],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MbarKey {
    cta: usize,
    offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct PendingSmemSpan {
    target_cta: usize,
    start: usize,
    end: usize,
}

pub(super) struct TraceRecorder {
    trace: SimTrace,
    smem_regions: Vec<(usize, usize, String)>,
    cta_epochs: Vec<u32>,
    cta_smem_init: Vec<SmemInitTracker>,
    /// Async shared-memory write spans pending completion on a specific `(cta, offset)` mbarrier.
    mbar_pending: BTreeMap<MbarKey, Vec<PendingSmemSpan>>,
}

impl TraceRecorder {
    fn new(smem_regions: Vec<(usize, usize, String)>) -> Self {
        Self {
            trace: SimTrace::default(),
            smem_regions,
            cta_epochs: Vec::new(),
            cta_smem_init: Vec::new(),
            mbar_pending: BTreeMap::new(),
        }
    }

    fn reset_cluster(&mut self, n_ctas: usize, smem_alloc_bytes: usize) {
        self.cta_epochs = vec![0u32; n_ctas];
        self.cta_smem_init = (0..n_ctas)
            .map(|_| SmemInitTracker::new(smem_alloc_bytes))
            .collect();
        self.mbar_pending.clear();
    }

    fn resolve_smem_symbol(&self, off: usize) -> (String, u64) {
        for (start, end, name) in &self.smem_regions {
            if off >= *start && off < *end {
                return (name.clone(), (off - *start) as u64);
            }
        }
        ("<smem>".to_string(), off as u64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_global(
        &mut self,
        buf_name: &str,
        byte_offset: u64,
        access_bytes: u32,
        is_write: bool,
        is_atomic: bool,
        cta: [u32; 3],
        tid: [u32; 3],
    ) {
        self.trace.global_accesses.push(SimGlobalAccess {
            buf_name: buf_name.to_string(),
            byte_offset,
            access_bytes,
            is_write,
            is_atomic,
            cta,
            tid,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_shared_write(
        &mut self,
        target_cta: usize,
        off: usize,
        len: usize,
        writer_cta: usize,
        writer_tidx: usize,
        async_mbar: Option<(usize, usize)>,
        cta: [u32; 3],
        tid: [u32; 3],
    ) {
        let end = off.saturating_add(len);
        if let Some((mb_cta, mb_off)) = async_mbar {
            self.mbar_pending
                .entry(MbarKey {
                    cta: mb_cta,
                    offset: mb_off,
                })
                .or_default()
                .push(PendingSmemSpan {
                    target_cta,
                    start: off,
                    end,
                });
        } else if let Some(tracker) = self.cta_smem_init.get_mut(target_cta) {
            if target_cta != writer_cta {
                if let Some(slice) = tracker.cluster_sync_written.get_mut(off..end) {
                    slice.fill(true);
                }
            } else if let Some(slice) = tracker.local_writer.get_mut(off..end) {
                slice.fill(Some(writer_tidx));
            }
        }
        let (symbol, rel_off) = self.resolve_smem_symbol(off);
        let epoch = self.cta_epochs.get(target_cta).copied().unwrap_or(0);
        self.trace.shared_accesses.push(SimSharedAccess {
            symbol,
            byte_offset: rel_off,
            access_bytes: len as u32,
            is_write: true,
            epoch,
            cta,
            tid,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_shared_read(
        &mut self,
        target_cta: usize,
        off: usize,
        len: usize,
        reader_cta: usize,
        reader_tidx: usize,
        cta: [u32; 3],
        tid: [u32; 3],
    ) {
        let mut uninit = false;
        if let Some(tracker) = self.cta_smem_init.get(target_cta) {
            let end = off.saturating_add(len);
            for b in off..end {
                let vis = tracker.visible_all.get(b).copied().unwrap_or(false);
                let same_th = target_cta == reader_cta
                    && tracker.local_writer.get(b).copied().flatten() == Some(reader_tidx);
                if !vis && !same_th {
                    uninit = true;
                    break;
                }
            }
        }
        let (symbol, rel_off) = self.resolve_smem_symbol(off);
        let epoch = self.cta_epochs.get(target_cta).copied().unwrap_or(0);
        let acc = SimSharedAccess {
            symbol,
            byte_offset: rel_off,
            access_bytes: len as u32,
            is_write: false,
            epoch,
            cta,
            tid,
        };
        if uninit {
            self.trace.uninitialized_shared_reads.push(acc.clone());
        }
        self.trace.shared_accesses.push(acc);
    }

    fn on_cta_barrier(&mut self, c_idx: usize, is_cluster: bool) {
        if let Some(ep) = self.cta_epochs.get_mut(c_idx) {
            *ep = ep.saturating_add(1);
        }
        if let Some(tracker) = self.cta_smem_init.get_mut(c_idx) {
            for i in 0..tracker.visible_all.len() {
                if tracker.local_writer[i].is_some()
                    || (is_cluster && tracker.cluster_sync_written[i])
                {
                    tracker.visible_all[i] = true;
                    tracker.local_writer[i] = None;
                    if is_cluster {
                        tracker.cluster_sync_written[i] = false;
                    }
                }
            }
        }
    }

    fn on_mbarrier_ready(&mut self, mb_cta: usize, mb_off: usize) {
        if let Some(spans) = self.mbar_pending.remove(&MbarKey {
            cta: mb_cta,
            offset: mb_off,
        }) {
            for span in spans {
                if let Some(tracker) = self.cta_smem_init.get_mut(span.target_cta)
                    && let Some(slice) = tracker.visible_all.get_mut(span.start..span.end)
                {
                    slice.fill(true);
                }
            }
        }
    }

    fn record_backedge(&mut self, target_pc: usize) {
        *self
            .trace
            .loop_backedge_counts
            .entry(target_pc)
            .or_insert(0) += 1;
    }

    fn into_trace(self) -> SimTrace {
        self.trace
    }
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster.
pub fn simulate_grid(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
) -> Result<SimOutput, SimError> {
    simulate_grid_with_tensor_maps(module, entry_name, cfg, &BTreeMap::new())
}

/// Executes a parsed `PtxModule`'s target entry deterministically while recording a read-only
/// memory, shared-initialization, and loop-backedge execution trace.
pub fn simulate_grid_traced(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
) -> Result<(SimOutput, SimTrace), SimError> {
    simulate_grid_with_tensor_maps_traced(module, entry_name, cfg, &BTreeMap::new())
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
    simulate_grid_with_spec_inner(module, spec, launch, dims, cfg, false).map(|(out, _)| out)
}

/// Executes a parsed `PtxModule`'s target entry with full `OpSpec` + `LaunchBinding` ABI/TMA
/// resolution while recording a read-only execution trace (remapped back to `OpSpec` buffer names).
pub fn simulate_grid_with_spec_traced(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    cfg: &SimConfig,
) -> Result<(SimOutput, SimTrace), SimError> {
    let (out, trace) = simulate_grid_with_spec_inner(module, spec, launch, dims, cfg, true)?;
    Ok((out, trace.unwrap_or_default()))
}

fn simulate_grid_with_spec_inner(
    module: &PtxModule,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dims: &BTreeMap<String, usize>,
    cfg: &SimConfig,
    enable_trace: bool,
) -> Result<(SimOutput, Option<SimTrace>), SimError> {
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
        return simulate_grid_core(module, &launch.entry, cfg, &tensor_maps, enable_trace);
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
    let (mut out, mut trace) =
        simulate_grid_core(module, &launch.entry, &remapped, &tensor_maps, enable_trace)?;
    if let Some(tr) = &mut trace {
        for acc in &mut tr.global_accesses {
            if let Some(spec_name) = ptx_to_spec_buf.get(&acc.buf_name) {
                acc.buf_name = spec_name.clone();
            }
        }
    }
    for (ptx_name, spec_name) in ptx_to_spec_buf {
        if let Some(bytes) = out.buffers.remove(&ptx_name) {
            out.buffers.insert(spec_name, bytes);
        }
    }
    Ok((out, trace))
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster
/// with optional TMA `CUtensorMap` bindings keyed by PTX parameter name.
pub fn simulate_grid_with_tensor_maps(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
) -> Result<SimOutput, SimError> {
    simulate_grid_core(module, entry_name, cfg, tensor_maps, false).map(|(out, _)| out)
}

/// Executes a parsed `PtxModule`'s target entry with optional TMA `CUtensorMap` bindings while
/// recording a read-only execution trace.
pub fn simulate_grid_with_tensor_maps_traced(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
) -> Result<(SimOutput, SimTrace), SimError> {
    let (out, trace) = simulate_grid_core(module, entry_name, cfg, tensor_maps, true)?;
    Ok((out, trace.unwrap_or_default()))
}

fn simulate_grid_core(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
    enable_trace: bool,
) -> Result<(SimOutput, Option<SimTrace>), SimError> {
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
    let mut smem_regions: Vec<(usize, usize, String)> = Vec::new();
    let mut smem_cursor: u32 = 0;
    let mut extern_decl: Option<(String, u32)> = None;
    for sm in &entry.shared {
        if sm.is_extern {
            extern_decl = Some((sm.name.clone(), sm.align.max(128)));
            continue;
        }
        let align = sm.align.max(1);
        smem_cursor = (smem_cursor.saturating_add(align - 1)) & !(align - 1);
        let start = smem_cursor as usize;
        smem_syms.insert(sm.name.clone(), smem_cursor);
        let elem_sz = ptx_type_bytes(&sm.elem_type).unwrap_or(4);
        let bytes = sm.count.unwrap_or(0).saturating_mul(elem_sz);
        smem_cursor = smem_cursor.saturating_add(bytes);
        smem_regions.push((start, smem_cursor as usize, sm.name.clone()));
    }
    let dyn_align = extern_decl.as_ref().map_or(128, |(_, a)| *a);
    let dyn_smem_base = (smem_cursor.saturating_add(dyn_align - 1)) & !(dyn_align - 1);
    let smem_alloc_bytes = cfg.smem_bytes.max(dyn_smem_base as usize + 4096);
    if let Some((ext_name, _)) = extern_decl {
        smem_syms.insert(ext_name.clone(), dyn_smem_base);
        smem_regions.push((dyn_smem_base as usize, smem_alloc_bytes, ext_name));
    }

    let data_syms = gmem.data_syms.clone();
    let mut param_vals: BTreeMap<String, u64> = BTreeMap::new();
    for p in &entry.params {
        if let Some(&tidx) = tmap_syms.get(&p.name) {
            param_vals.insert(p.name.clone(), TMAP_PARAM_RAW_BASE + tidx as u64);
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

    let mut recorder = if enable_trace {
        Some(TraceRecorder::new(smem_regions))
    } else {
        None
    };
    let mut total_instructions = 0usize;
    for cluster_chunk in all_ctas.chunks(cluster_size as usize) {
        let nrank = cluster_chunk.len() as u32;
        let mut cluster = init_cluster_state(cluster_chunk, cfg.block, smem_alloc_bytes);
        if let Some(tr) = recorder.as_mut() {
            tr.reset_cluster(cluster_chunk.len(), smem_alloc_bytes);
        }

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
                if let Some(tr) = recorder.as_mut() {
                    for c_idx in 0..cluster.ctas.len() {
                        tr.on_cta_barrier(c_idx, true);
                    }
                }
                continue;
            }

            let mut any_progress = false;
            for c_idx in 0..cluster.ctas.len() {
                if try_advance_cta_barrier(
                    &mut cluster.ctas[c_idx],
                    &insts,
                    &mut total_instructions,
                )? {
                    if let Some(tr) = recorder.as_mut() {
                        tr.on_cta_barrier(c_idx, false);
                    }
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

                if try_advance_warpgroup_wgmma(
                    &mut cluster,
                    c_idx,
                    &insts,
                    &ctx.eval,
                    recorder.as_mut(),
                    &mut total_instructions,
                )? {
                    any_progress = true;
                }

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

                    let is_full_cta_bar = (inst.opcode == "bar"
                        && inst.has_modifier("sync")
                        && !inst.has_modifier("warp")
                        && inst.operands.len() == 1)
                        || (inst.opcode == "barrier"
                            && ((inst.has_modifier("sync") && inst.operands.len() == 1)
                                || inst.has_modifier("wait")));
                    if is_full_cta_bar || (inst.opcode == "wgmma" && inst.has_modifier("mma_async"))
                    {
                        continue;
                    }

                    // Named partial barrier (`bar.{sync,arrive} id, count` with 2 operands).
                    let is_named_bar = (inst.opcode == "bar" || inst.opcode == "barrier")
                        && (inst.has_modifier("sync") || inst.has_modifier("arrive"))
                        && !inst.has_modifier("warp")
                        && !inst.has_modifier("cluster")
                        && inst.operands.len() == 2;
                    if is_named_bar {
                        let warp_len = w_end - w_start;
                        let all_at_pc = (0..warp_len).all(|l| {
                            let tc = cluster.ctas[c_idx].ctrl[w_start + l];
                            !tc.done && tc.pc == min_pc
                        });
                        if !all_at_pc || inst.guard.is_some() {
                            return Err(SimError {
                                line: inst.line,
                                kind: SimErrorKind::BarrierDivergence,
                                message: "named barrier requires uniform unpredicated full-warp convergence".to_string(),
                            });
                        }
                        let th0 = &cluster.ctas[c_idx].regs[w_start];
                        let bar_id = ctx.eval.eval_u64(req_op(inst, 0)?, th0, inst.line)? as usize;
                        let count = ctx.eval.eval_u64(req_op(inst, 1)?, th0, inst.line)? as usize;
                        if bar_id >= 16
                            || count == 0
                            || !count.is_multiple_of(32)
                            || count > n_threads
                        {
                            return Err(SimError {
                                line: inst.line,
                                kind: SimErrorKind::BarrierDivergence,
                                message: format!("invalid named barrier id={bar_id} count={count}"),
                            });
                        }
                        let is_sync = inst.has_modifier("sync");
                        if is_sync
                            && cluster.ctas[c_idx].named_bars[bar_id]
                                .waiting_warps
                                .contains(&w)
                        {
                            continue;
                        }
                        cluster.ctas[c_idx].named_bars[bar_id]
                            .arrived_warps
                            .insert(w);
                        if is_sync {
                            cluster.ctas[c_idx].named_bars[bar_id]
                                .waiting_warps
                                .insert(w);
                        } else {
                            for l in 0..warp_len {
                                cluster.ctas[c_idx].ctrl[w_start + l].pc += 1;
                            }
                            total_instructions += warp_len;
                        }
                        any_progress = true;
                        let need_warps = count / 32;
                        if cluster.ctas[c_idx].named_bars[bar_id].arrived_warps.len() >= need_warps
                        {
                            let waiters: Vec<usize> = cluster.ctas[c_idx].named_bars[bar_id]
                                .waiting_warps
                                .iter()
                                .copied()
                                .collect();
                            cluster.ctas[c_idx].named_bars[bar_id].arrived_warps.clear();
                            cluster.ctas[c_idx].named_bars[bar_id].waiting_warps.clear();
                            for ww in waiters {
                                let ws = ww * 32;
                                let we = (ws + 32).min(n_threads);
                                for tidx in ws..we {
                                    cluster.ctas[c_idx].ctrl[tidx].pc += 1;
                                }
                                total_instructions += we - ws;
                            }
                            if let Some(tr) = recorder.as_mut() {
                                tr.on_cta_barrier(c_idx, false);
                            }
                        }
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
                        &module.target,
                        recorder.as_mut(),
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
                        let jumped = execute_scalar_inst(
                            inst,
                            &mut cluster,
                            c_idx,
                            tidx,
                            &mut gmem,
                            &ctx,
                            recorder.as_mut(),
                        )?;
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

    Ok((
        SimOutput {
            buffers: gmem.into_map(),
            total_instructions,
        },
        recorder.map(TraceRecorder::into_trace),
    ))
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
            named_bars: std::array::from_fn(|_| NamedBarState::default()),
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
        && ((ins.opcode == "bar"
            && ins.has_modifier("sync")
            && !ins.has_modifier("warp")
            && ins.operands.len() == 1)
            || (ins.opcode == "barrier" && ins.has_modifier("sync") && ins.operands.len() == 1))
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

fn try_advance_warpgroup_wgmma(
    cluster: &mut ClusterState,
    c_idx: usize,
    insts: &[&PtxInst],
    ctx: &EvalCtx<'_>,
    mut trace: Option<&mut TraceRecorder>,
    total_instructions: &mut usize,
) -> Result<bool, SimError> {
    let n_threads = cluster.ctas[c_idx].ctrl.len();
    let n_wgs = n_threads / 128;
    let mut progressed = false;
    for wg in 0..n_wgs {
        let wg_start = wg * 128;
        let wg_end = wg_start + 128;
        let first_pc = cluster.ctas[c_idx].ctrl[wg_start].pc;
        let all_converged = cluster.ctas[c_idx].ctrl[wg_start..wg_end]
            .iter()
            .all(|t| !t.done && t.pc == first_pc);
        if !all_converged {
            continue;
        }
        let Some(inst) = insts.get(first_pc).copied() else {
            continue;
        };
        if inst.opcode != "wgmma" || !inst.has_modifier("mma_async") {
            continue;
        }
        let all_pred = if let Some(g) = &inst.guard {
            cluster.ctas[c_idx].regs[wg_start..wg_end].iter().all(|r| {
                let pv = r.preds.get(&g.pred_reg).copied().unwrap_or(false);
                if g.negated { !pv } else { pv }
            })
        } else {
            true
        };
        if all_pred {
            execute_wgmma(
                inst,
                &mut cluster.ctas[c_idx].regs[wg_start..wg_end],
                &cluster.smems[c_idx],
                ctx,
                c_idx,
                wg_start,
                trace.as_deref_mut(),
            )?;
        } else if inst.guard.is_some() {
            let any_pred = if let Some(g) = &inst.guard {
                cluster.ctas[c_idx].regs[wg_start..wg_end].iter().any(|r| {
                    let pv = r.preds.get(&g.pred_reg).copied().unwrap_or(false);
                    if g.negated { !pv } else { pv }
                })
            } else {
                false
            };
            if any_pred {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::ItsMaskMismatch,
                    message: "divergent predicate on warpgroup wgmma.mma_async".to_string(),
                });
            }
        }
        for tc in &mut cluster.ctas[c_idx].ctrl[wg_start..wg_end] {
            tc.pc += 1;
        }
        *total_instructions += 128;
        progressed = true;
    }
    Ok(progressed)
}

fn advance_lanes(ctrl: &mut [ThreadCtrl], w_start: usize, lanes: &[usize]) {
    for &lane in lanes {
        ctrl[w_start + lane].pc += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn try_execute_warp_inst(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    warp_range: std::ops::Range<usize>,
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
    target: &PtxTarget,
    trace: Option<&mut TraceRecorder>,
) -> Result<bool, SimError> {
    let warp_start = warp_range.start;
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
            execute_ldmatrix(
                inst,
                warp_regs,
                active_mask,
                &cluster.smems[c_idx],
                ctx,
                c_idx,
                warp_start,
                trace,
            )?;
            Ok(true)
        }
        "stmatrix" => {
            execute_stmatrix(
                inst,
                warp_regs,
                active_mask,
                &mut cluster.smems[c_idx],
                ctx,
                c_idx,
                warp_start,
                trace,
            )?;
            Ok(true)
        }
        "mma" => {
            execute_mma(inst, warp_regs, active_mask, ctx, target)?;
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
    trace: Option<&mut TraceRecorder>,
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
            let cur_pc = cluster.ctas[c_idx].ctrl[tidx].pc;
            if target_pc <= cur_pc
                && let Some(tr) = trace
            {
                tr.record_backedge(target_pc);
            }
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
        "wgmma"
            if inst.has_modifier("fence")
                || inst.has_modifier("commit_group")
                || inst.has_modifier("wait_group") => {}
        "setmaxnreg"
            if (inst.has_modifier("inc") || inst.has_modifier("dec"))
                && inst.has_modifier("sync")
                && inst.has_modifier("aligned") =>
        {
            let regs =
                ctx.eval
                    .eval_u64(req_op(inst, 0)?, &cluster.ctas[c_idx].regs[tidx], inst.line)?;
            if !(24..=256).contains(&regs) || regs % 8 != 0 {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!("invalid setmaxnreg register count {regs}"),
                });
            }
        }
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
        "ld" => execute_load(inst, cluster, c_idx, tidx, gmem, ctx, trace)?,
        "st" => execute_store(inst, cluster, c_idx, tidx, gmem, ctx, trace)?,
        "atom" | "red" => {
            let is_red = inst.opcode == "red";
            let (addr_idx, val_idx) = if is_red {
                (0usize, 1usize)
            } else {
                (1usize, 2usize)
            };
            let cta_id = cluster.ctas[c_idx].ctaid;
            let regs = &cluster.ctas[c_idx].regs[tidx];
            let tid_id = regs.tid;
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
            let (old_u64, outcome) = execute_atomic_or_red(inst, access, &mut cluster.smems, gmem)?;
            if let Some(tr) = trace {
                match outcome {
                    AtomicOutcome::Shared {
                        cta: target_cta,
                        off,
                        width,
                    } => {
                        tr.record_shared_read(target_cta, off, width, c_idx, tidx, cta_id, tid_id);
                        tr.record_shared_write(
                            target_cta, off, width, c_idx, tidx, None, cta_id, tid_id,
                        );
                    }
                    AtomicOutcome::Global {
                        buf_idx,
                        off,
                        width,
                    } => {
                        if let Some(reg) = gmem.regions.get(buf_idx) {
                            tr.record_global(
                                &reg.name,
                                off as u64,
                                width as u32,
                                true,
                                true,
                                cta_id,
                                tid_id,
                            );
                        }
                    }
                }
            }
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
                    tidx,
                    cta_id: cta.ctaid,
                };
                execute_cp_async_bulk(
                    inst,
                    th,
                    &mut cluster.smems,
                    &mut cluster.tmas,
                    gmem,
                    &ctx.eval,
                    trace,
                )?;
            } else {
                let cta = &mut cluster.ctas[c_idx];
                let th = TmaThreadView {
                    regs: &cta.regs[tidx],
                    pdl_waited: cta.ctrl[tidx].pdl_waited,
                    cta_idx: c_idx,
                    tidx,
                    cta_id: cta.ctaid,
                };
                execute_cp_async(
                    inst,
                    &mut cta.cp_async[tidx],
                    th,
                    &mut cluster.smems[c_idx],
                    gmem,
                    &ctx.eval,
                    trace,
                )?;
            }
        }
        "mbarrier" => {
            let ready_mb = execute_mbarrier(
                inst,
                &mut cluster.ctas[c_idx].regs[tidx],
                &mut cluster.tmas[c_idx],
                &ctx.eval,
            )?;
            if let Some(mb_off) = ready_mb
                && let Some(tr) = trace
            {
                tr.on_mbarrier_ready(c_idx, mb_off);
            }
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
    trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    let cta_id = cluster.ctas[c_idx].ctaid;
    let pdl_waited = cluster.ctas[c_idx].ctrl[tidx].pdl_waited;
    let regs = &mut cluster.ctas[c_idx].regs[tidx];
    let tid_id = regs.tid;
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
        let (buf_idx, off) = gmem.resolve_addr(addr, inst.line)?;
        let loaded = gmem.read_bytes_region(buf_idx, off, total, pdl_waited, inst.line)?;
        if let Some(tr) = trace
            && let Some(reg) = gmem.regions.get(buf_idx)
        {
            tr.record_global(
                &reg.name,
                off as u64,
                total as u32,
                false,
                false,
                cta_id,
                tid_id,
            );
        }
        loaded
    } else if has_shared_modifier(inst) {
        let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
        let (target_cta, off) = decode_smem_addr(
            raw_addr,
            c_idx,
            cluster.smems.len(),
            inst.has_modifier("shared::cluster"),
            inst.line,
        )?;
        let loaded = cluster.smems[target_cta]
            .read_slice(off, total, "shared load", inst.line)?
            .to_vec();
        if let Some(tr) = trace {
            tr.record_shared_read(target_cta, off, total, c_idx, tidx, cta_id, tid_id);
        }
        loaded
    } else if addr >= SMEM_GENERIC_BASE {
        // Generic address-space load: dispatch CTA vs cluster-mapped shared memory.
        let (target_cta, off) = if addr >= SMEM_CLUSTER_GENERIC_BASE {
            let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
            decode_smem_addr(raw_addr, c_idx, cluster.smems.len(), true, inst.line)?
        } else {
            (c_idx, (addr - SMEM_GENERIC_BASE) as usize)
        };
        let loaded = cluster.smems[target_cta]
            .read_slice(off, total, "generic shared load", inst.line)?
            .to_vec();
        if let Some(tr) = trace {
            tr.record_shared_read(target_cta, off, total, c_idx, tidx, cta_id, tid_id);
        }
        loaded
    } else {
        let (buf_idx, off) = gmem.resolve_addr(addr, inst.line)?;
        let loaded = gmem.read_bytes_region(buf_idx, off, total, pdl_waited, inst.line)?;
        if let Some(tr) = trace
            && let Some(reg) = gmem.regions.get(buf_idx)
        {
            tr.record_global(
                &reg.name,
                off as u64,
                total as u32,
                false,
                false,
                cta_id,
                tid_id,
            );
        }
        loaded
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
    trace: Option<&mut TraceRecorder>,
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
    let cta_id = cluster.ctas[c_idx].ctaid;
    let regs = &cluster.ctas[c_idx].regs[tidx];
    let tid_id = regs.tid;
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
        let (buf_idx, off) = gmem.resolve_addr(addr, inst.line)?;
        gmem.write_bytes_region(buf_idx, off, &bytes, inst.line)?;
        if let Some(tr) = trace
            && let Some(reg) = gmem.regions.get(buf_idx)
        {
            tr.record_global(
                &reg.name,
                off as u64,
                bytes.len() as u32,
                true,
                false,
                cta_id,
                tid_id,
            );
        }
    } else if has_shared_modifier(inst) {
        let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
        let is_cluster = inst.has_modifier("shared::cluster");
        let (target_cta, off) =
            decode_smem_addr(raw_addr, c_idx, cluster.smems.len(), is_cluster, inst.line)?;
        cluster.smems[target_cta].write_slice(off, &bytes, "shared store", true, inst.line)?;
        let is_async = inst.has_modifier("async");
        let async_mbar = if is_async && inst.operands.len() >= 3 {
            let mb_u64 = ctx.eval.eval_mem_addr(req_op(inst, 2)?, regs, inst.line)?;
            let mb_raw = eval_smem_addr_u32(mb_u64, inst.line)?;
            let (mb_cta, mb_off) =
                decode_smem_addr(mb_raw, c_idx, cluster.smems.len(), is_cluster, inst.line)?;
            cluster.tmas[mb_cta].credit_mbarrier(mb_off, bytes.len() as u32);
            Some((mb_cta, mb_off))
        } else {
            None
        };
        if let Some(tr) = trace {
            tr.record_shared_write(
                target_cta,
                off,
                bytes.len(),
                c_idx,
                tidx,
                async_mbar,
                cta_id,
                tid_id,
            );
        }
    } else if addr >= SMEM_GENERIC_BASE {
        // Generic address-space store: dispatch CTA vs cluster-mapped shared memory.
        let (target_cta, off) = if addr >= SMEM_CLUSTER_GENERIC_BASE {
            let raw_addr = eval_smem_addr_u32(addr, inst.line)?;
            decode_smem_addr(raw_addr, c_idx, cluster.smems.len(), true, inst.line)?
        } else {
            (c_idx, (addr - SMEM_GENERIC_BASE) as usize)
        };
        cluster.smems[target_cta].write_slice(
            off,
            &bytes,
            "generic shared store",
            true,
            inst.line,
        )?;
        if let Some(tr) = trace {
            tr.record_shared_write(
                target_cta,
                off,
                bytes.len(),
                c_idx,
                tidx,
                None,
                cta_id,
                tid_id,
            );
        }
    } else {
        let (buf_idx, off) = gmem.resolve_addr(addr, inst.line)?;
        gmem.write_bytes_region(buf_idx, off, &bytes, inst.line)?;
        if let Some(tr) = trace
            && let Some(reg) = gmem.regions.get(buf_idx)
        {
            tr.record_global(
                &reg.name,
                off as u64,
                bytes.len() as u32,
                true,
                false,
                cta_id,
                tid_id,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::parse_ptx;

    #[test]
    fn mbarrier_ready_only_promotes_bytes_bound_to_that_mbarrier() {
        let ptx = "\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_mbar_vis(.param .u64 p_in, .param .u64 p_out)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<3>;
    .reg .f32 %f<3>;
    .shared .align 16 .b8 buf_a[16];
    .shared .align 16 .b8 buf_b[16];
    .shared .align 16 .b64 mb_a[1];
    .shared .align 16 .b64 mb_b[1];
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_AFTER_INIT;
    mbarrier.init.shared::cta.b64 [mb_a], 1;
    mbarrier.init.shared::cta.b64 [mb_b], 1;
    fence.mbarrier_init.release.cluster;
L_AFTER_INIT:
    bar.sync 0;
    @!%p0 bra L_WAIT;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [mb_a], 16;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf_a], [%rd0], 16, [mb_a];
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [mb_b], 16;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [buf_b], [%rd0], 16, [mb_b];
L_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [mb_a], 0;
    @!%p1 bra L_WAIT;
    // buf_a is ready via mb_a, but buf_b was only credited to unwaited mb_b!
    ld.shared.f32 %f0, [buf_a];
    ld.shared.f32 %f1, [buf_b];
    add.f32 %f2, %f0, %f1;
    @%p0 st.global.f32 [%rd1], %f2;
    ret;
}
";
        let module = parse_ptx(ptx).expect("parse ptx");
        let mut buffers = BTreeMap::new();
        buffers.insert("p_in".to_string(), vec![0u8; 16]);
        buffers.insert("p_out".to_string(), vec![0u8; 4]);
        let cfg = SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster_ctas: 1,
            smem_bytes: 0,
            pdl_enabled: false,
            pdl_dependent_params: BTreeSet::new(),
            buffers,
            scalars: BTreeMap::new(),
            max_steps_per_cta: 1000,
        };
        let (_out, trace) = simulate_grid_traced(&module, "k_mbar_vis", &cfg).expect("sim runs");
        assert!(
            !trace
                .uninitialized_shared_reads
                .iter()
                .any(|a| a.symbol == "buf_a"),
            "waited mbarrier mb_a must promote buf_a"
        );
        assert!(
            trace
                .uninitialized_shared_reads
                .iter()
                .any(|a| a.symbol == "buf_b"),
            "unwaited mbarrier mb_b must NOT be promoted when mb_a completes"
        );
    }
}
