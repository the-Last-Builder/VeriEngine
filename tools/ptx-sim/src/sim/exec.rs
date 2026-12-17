//! Deterministic Hopper and Blackwell CTA and multi-CTA cluster PTX simulator.

use super::alu::{EvalCtx, RegState, read_store_operand, try_execute_alu, write_loaded_operand};
use super::memory::{
    AtomicAccess, AtomicOutcome, ExternTransportContract, GlobalMemory, MultiGpuSimConfig,
    ResolvedTensorMap, SMEM_CLUSTER_GENERIC_BASE, SMEM_GENERIC_BASE, SmemState,
    TMAP_PARAM_RAW_BASE, decode_smem_addr, eval_cvta, eval_mapa, eval_smem_addr_u32,
    execute_atomic_or_red, has_shared_modifier, req_op, req_reg,
};
use super::tma::{
    CpAsyncState, TmaCtaState, TmaThreadView, execute_cp_async, execute_cp_async_bulk,
    execute_mbarrier,
};
use super::warp::{
    execute_bar_warp_sync, execute_elect, execute_ldmatrix, execute_mma, execute_shfl,
    execute_stmatrix, execute_wgmma,
};
use crate::hw_numerics::{bf16_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_f16_rn};
use crate::ptx::ast::{
    Operand, PtxInst, PtxModule, PtxStmt, PtxTarget, ptx_elem_bytes, ptx_type_bytes, ptx_vec_len,
};
use crate::ptx::normalize::normalize_entry;
use std::collections::{BTreeMap, BTreeSet};

use super::memory::{SimConfig, SimError, SimErrorKind, SimOutput, SimTensorMap};

/// Immutable per-CTA execution context pairing operand evaluation with parameter/label tables.
struct ExecCtx<'a> {
    eval: EvalCtx<'a>,
    param_vals: &'a BTreeMap<String, u64>,
    labels: &'a BTreeMap<String, usize>,
    ranks: Option<&'a MultiGpuSimConfig>,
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

/// Read-only execution trace emitted by `simulate_grid_traced` and its tensor-map variant.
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

/// Runs one SPMD entry with round-robin scheduling over all ranks and clusters.
/// Memory is coherent in this deterministic schedule. To retain epochs, mailboxes
/// or counters across launches, reuse the corresponding `SimOutput.buffers`.
/// `ranks.max_rounds` bounds scheduling instead of `cfg.max_steps_per_cta`.
pub fn simulate_multigpu(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
    ranks: &MultiGpuSimConfig,
) -> Result<SimOutput, SimError> {
    if ranks.world_size < 2 || ranks.quantum_steps == 0 {
        return Err(SimError {
            line: 1,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "expected at least two ranks and a positive scheduling quantum, got {} ranks and {} steps",
                ranks.world_size, ranks.quantum_steps
            ),
        });
    }
    simulate_grid_core(module, entry_name, cfg, tensor_maps, Some(ranks), false).map(|(out, _)| out)
}

/// Executes a parsed `PtxModule`'s target entry deterministically across the configured grid/cluster
/// with optional TMA `CUtensorMap` bindings keyed by PTX parameter name.
pub fn simulate_grid_with_tensor_maps(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
) -> Result<SimOutput, SimError> {
    simulate_grid_core(module, entry_name, cfg, tensor_maps, None, false).map(|(out, _)| out)
}

/// Executes a parsed `PtxModule`'s target entry with optional TMA `CUtensorMap` bindings while
/// recording a read-only execution trace.
pub fn simulate_grid_with_tensor_maps_traced(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
) -> Result<(SimOutput, SimTrace), SimError> {
    let (out, trace) = simulate_grid_core(module, entry_name, cfg, tensor_maps, None, true)?;
    Ok((out, trace.unwrap_or_default()))
}

fn simulate_grid_core(
    module: &PtxModule,
    entry_name: &str,
    cfg: &SimConfig,
    tensor_maps: &BTreeMap<String, SimTensorMap>,
    ranks: Option<&MultiGpuSimConfig>,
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

    let allowed_externs = ranks
        .map(|r| r.extern_transports.keys().cloned().collect())
        .unwrap_or_default();
    let normalized =
        normalize_entry(module, raw_entry, &allowed_externs).map_err(|e| SimError {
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

    let mut gmem = GlobalMemory::from_config(cfg, &normalized.data_decls)?;
    let mut insts: Vec<&PtxInst> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    for st in &entry.stmts {
        match st {
            PtxStmt::Label { name, line } => {
                if labels.insert(name.clone(), insts.len()).is_some() {
                    return Err(SimError {
                        line: *line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("duplicate branch label `{name}`"),
                    });
                }
            }
            PtxStmt::Inst(inst) => insts.push(inst),
            PtxStmt::Pragma { .. } | PtxStmt::Scope(_) => {}
        }
    }

    // Resolve `SimTensorMap` descriptors against mapped `GlobalMemory` buffers.
    let mut resolved_tmaps: Vec<ResolvedTensorMap> = Vec::new();
    let mut tmap_syms: BTreeMap<String, usize> = BTreeMap::new();
    for (param_name, tm) in tensor_maps {
        let rank = tm.dims.len();
        if !seen_params.contains(param_name.as_str())
            || !(1..=5).contains(&rank)
            || tm.elem_bytes == 0
            || tm.dims.contains(&0)
            || tm.box_dims.len() != rank
            || tm.box_dims.contains(&0)
            || (!tm.elem_strides.is_empty() && tm.elem_strides.len() != rank)
            || tm.elem_strides.contains(&0)
        {
            return Err(SimError {
                line: 1,
                kind: SimErrorKind::InvalidOperand,
                message: format!("invalid PTX parameter or geometry for tensor map `{param_name}`"),
            });
        }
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
            elem_bytes: tm.elem_bytes as usize,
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
            extern_decl = Some((sm.name.clone(), sm.align.max(16)));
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
    let dyn_align = extern_decl.as_ref().map_or(16, |(_, a)| *a);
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
        } else if let Some(&value) = cfg.scalars.get(&p.name) {
            param_vals.insert(p.name.clone(), value);
        } else if let Some(&addr) = gmem.name_to_base.get(&p.name)
            && !ranks.is_some_and(|r| r.params.contains_key(&p.name))
        {
            param_vals.insert(p.name.clone(), addr);
        }
    }
    if let Some(ranks) = ranks {
        for name in ranks.params.keys() {
            if !seen_params.contains(name.as_str()) || param_vals.contains_key(name) {
                return Err(SimError {
                    line: 1,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!("rank parameter `{name}` is absent or already bound"),
                });
            }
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
    let step_env = ClusterStepEnv {
        insts: &insts,
        grid: cfg.grid,
        block: cfg.block,
        smem_syms: &smem_syms,
        data_syms: &data_syms,
        tmap_syms: &tmap_syms,
        resolved_tmaps: &resolved_tmaps,
        labels: &labels,
        target: &module.target,
        ranks,
    };
    if let Some(ranks) = ranks {
        let out = run_ranks(
            ranks,
            gmem,
            &step_env,
            param_vals,
            all_ctas.chunks(cluster_size as usize),
            smem_alloc_bytes,
        )?;
        return Ok((out, None));
    }
    let mut total_instructions = 0usize;
    for cluster_chunk in all_ctas.chunks(cluster_size as usize) {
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

            let any_progress = step_cluster_once(
                &mut cluster,
                &param_vals,
                &mut gmem,
                &step_env,
                recorder.as_mut(),
                &mut total_instructions,
            )?;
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

/// Shared read-only execution tables for stepping one cluster across single-GPU and multi-GPU runs.
struct ClusterStepEnv<'a> {
    insts: &'a [&'a PtxInst],
    grid: [u32; 3],
    block: [u32; 3],
    smem_syms: &'a BTreeMap<String, u32>,
    data_syms: &'a BTreeMap<String, u64>,
    tmap_syms: &'a BTreeMap<String, usize>,
    resolved_tmaps: &'a [ResolvedTensorMap],
    labels: &'a BTreeMap<String, usize>,
    target: &'a PtxTarget,
    ranks: Option<&'a MultiGpuSimConfig>,
}

/// Executes a single deterministic lockstep tick of one CTA cluster, returning `true` iff any
/// thread/warp/barrier advanced.
fn step_cluster_once(
    cluster: &mut ClusterState,
    param_vals: &BTreeMap<String, u64>,
    gmem: &mut GlobalMemory,
    env: &ClusterStepEnv<'_>,
    mut recorder: Option<&mut TraceRecorder>,
    total_instructions: &mut usize,
) -> Result<bool, SimError> {
    let nrank = cluster.ctas.len() as u32;
    if try_advance_cluster_wait(&mut cluster.ctas, env.insts, total_instructions)? {
        if let Some(tr) = recorder.as_mut() {
            for c_idx in 0..cluster.ctas.len() {
                tr.on_cta_barrier(c_idx, true);
            }
        }
        return Ok(true);
    }

    let mut any_progress = false;
    for c_idx in 0..cluster.ctas.len() {
        if try_advance_cta_barrier(&mut cluster.ctas[c_idx], env.insts, total_instructions)? {
            if let Some(tr) = recorder.as_mut() {
                tr.on_cta_barrier(c_idx, false);
            }
            any_progress = true;
            continue;
        }

        let ctx = ExecCtx {
            eval: EvalCtx {
                ctaid: cluster.ctas[c_idx].ctaid,
                nctaid: env.grid,
                ntid: env.block,
                rank: cluster.ctas[c_idx].cluster_rank,
                nrank,
                smem_syms: env.smem_syms,
                data_syms: env.data_syms,
                tmap_syms: env.tmap_syms,
                tmaps: env.resolved_tmaps,
            },
            param_vals,
            labels: env.labels,
            ranks: env.ranks,
        };

        if try_advance_warpgroup_wgmma(
            cluster,
            c_idx,
            env.insts,
            &ctx.eval,
            recorder.as_deref_mut(),
            total_instructions,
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
            let Some(inst) = env.insts.get(min_pc).copied() else {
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
            if is_full_cta_bar || (inst.opcode == "wgmma" && inst.has_modifier("mma_async")) {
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
                        message:
                            "named barrier requires uniform unpredicated full-warp convergence"
                                .to_string(),
                    });
                }
                let th0 = &cluster.ctas[c_idx].regs[w_start];
                let bar_id = ctx.eval.eval_u64(req_op(inst, 0)?, th0, inst.line)? as usize;
                let count = ctx.eval.eval_u64(req_op(inst, 1)?, th0, inst.line)? as usize;
                if bar_id >= 16 || count == 0 || !count.is_multiple_of(32) || count > n_threads {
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
                    *total_instructions += warp_len;
                }
                any_progress = true;
                let need_warps = count / 32;
                if cluster.ctas[c_idx].named_bars[bar_id].arrived_warps.len() >= need_warps {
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
                        *total_instructions += we - ws;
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
                cluster,
                c_idx,
                w_start..w_end,
                &exec_lanes,
                active_mask,
                &ctx.eval,
                env.target,
                recorder.as_deref_mut(),
            )? {
                advance_lanes(&mut cluster.ctas[c_idx].ctrl, w_start, &at_pc_lanes);
                *total_instructions += at_pc_lanes.len();
                any_progress = true;
                continue;
            }

            for &lane in &at_pc_lanes {
                let tidx = w_start + lane;
                if !exec_lanes.contains(&lane) {
                    cluster.ctas[c_idx].ctrl[tidx].pc += 1;
                    *total_instructions += 1;
                    any_progress = true;
                    continue;
                }
                let jumped = execute_scalar_inst(
                    inst,
                    cluster,
                    c_idx,
                    tidx,
                    gmem,
                    &ctx,
                    recorder.as_deref_mut(),
                )?;
                if !jumped && !cluster.ctas[c_idx].ctrl[tidx].done {
                    cluster.ctas[c_idx].ctrl[tidx].pc += 1;
                }
                *total_instructions += 1;
                any_progress = true;
            }
        }
    }
    Ok(any_progress)
}

fn run_ranks(
    cfg: &MultiGpuSimConfig,
    mut gmem: GlobalMemory,
    step_env: &ClusterStepEnv<'_>,
    common_params: BTreeMap<String, u64>,
    clusters: std::slice::Chunks<'_, [u32; 3]>,
    smem_alloc_bytes: usize,
) -> Result<SimOutput, SimError> {
    let mut param_vals_per_rank = vec![common_params; cfg.world_size];
    for (name, param) in &cfg.params {
        let (base, stride) = gmem.rank_param(param, cfg.world_size)?;
        for (rank, vals) in param_vals_per_rank.iter_mut().enumerate() {
            vals.insert(name.clone(), base + rank as u64 * stride);
        }
    }
    let mut rank_clusters: Vec<(usize, ClusterState)> = Vec::new();
    for r in 0..cfg.world_size {
        for chunk in clusters.clone() {
            rank_clusters.push((
                r,
                init_cluster_state(chunk, step_env.block, smem_alloc_bytes),
            ));
        }
    }

    let mut rounds = 0usize;
    let mut total_instructions = 0usize;
    while rank_clusters
        .iter()
        .any(|(_, cl)| cl.ctas.iter().any(|c| c.ctrl.iter().any(|t| !t.done)))
    {
        rounds += 1;
        if rounds > cfg.max_rounds {
            return Err(SimError {
                line: 0,
                kind: SimErrorKind::StepLimitExceeded,
                message: format!(
                    "multi-GPU lockstep simulation exceeded {} rounds",
                    cfg.max_rounds
                ),
            });
        }
        for (rank_idx, cluster) in &mut rank_clusters {
            for _ in 0..cfg.quantum_steps {
                if !cluster.ctas.iter().any(|c| c.ctrl.iter().any(|t| !t.done)) {
                    break;
                }
                let progressed = step_cluster_once(
                    cluster,
                    &param_vals_per_rank[*rank_idx],
                    &mut gmem,
                    step_env,
                    None,
                    &mut total_instructions,
                )?;
                if !progressed {
                    let stuck_line = cluster
                        .ctas
                        .iter()
                        .flat_map(|c| c.ctrl.iter())
                        .find(|t| !t.done)
                        .and_then(|t| step_env.insts.get(t.pc))
                        .map(|i| i.line)
                        .unwrap_or(0);
                    return Err(SimError {
                        line: stuck_line,
                        kind: SimErrorKind::BarrierDivergence,
                        message: format!(
                            "rank {rank_idx} deadlocked at intra-CTA/cluster barrier or unsatisfied mbarrier wait"
                        ),
                    });
                }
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
        "multimem" => execute_multimem(inst, cluster, c_idx, tidx, gmem, ctx)?,
        "call" => execute_extern_call(inst, cluster, c_idx, tidx, gmem, ctx)?,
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
        let val = ctx.param_vals.get(base).copied().ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!("unbound PTX parameter `{base}`"),
        })?;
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

fn execute_multimem(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    tidx: usize,
    gmem: &mut GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    let pdl_waited = cluster.ctas[c_idx].ctrl[tidx].pdl_waited;
    let elem_bytes = ptx_elem_bytes(inst).unwrap_or(4) as usize;
    let vec_len = ptx_vec_len(inst) as usize;

    if inst.has_modifier("ld_reduce") {
        if !inst.has_modifier("add") {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::UnsupportedInstruction,
                message: format!(
                    "unsupported multimem.ld_reduce op `{}` in simulator",
                    inst.full_mnemonic()
                ),
            });
        }
        let addr =
            ctx.eval
                .eval_mem_addr(req_op(inst, 1)?, &cluster.ctas[c_idx].regs[tidx], inst.line)?;
        let (m, rel_off) = gmem.resolve_multicast(addr, inst.line)?;
        let total = elem_bytes.saturating_mul(vec_len);
        let end = rel_off.checked_add(total).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::GlobalOob,
            message: "multimem.ld_reduce offset overflow".to_string(),
        })?;
        if end > m.slice_bytes {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::GlobalOob,
                message: format!(
                    "multimem.ld_reduce OOB: [{rel_off}..{end}) exceeds per-rank slice {} bytes",
                    m.slice_bytes
                ),
            });
        }
        let mut rank_slices: Vec<Vec<u8>> = Vec::with_capacity(m.world_size);
        for r in 0..m.world_size {
            let off = r * m.slice_bytes + rel_off;
            rank_slices.push(gmem.read_bytes_region(
                m.region_idx,
                off,
                total,
                pdl_waited,
                inst.line,
            )?);
        }
        let acc_f32 = inst.has_modifier("acc::f32");
        let mut out_bytes = vec![0u8; total];
        for lane in 0..vec_len {
            let base = lane * elem_bytes;
            if inst.has_modifier("bf16x2") {
                if acc_f32 {
                    let mut lo = 0.0_f32;
                    let mut hi = 0.0_f32;
                    for rs in &rank_slices {
                        lo += bf16_to_f32(u16::from_le_bytes([rs[base], rs[base + 1]]));
                        hi += bf16_to_f32(u16::from_le_bytes([rs[base + 2], rs[base + 3]]));
                    }
                    out_bytes[base..base + 2].copy_from_slice(&f32_to_bf16_rn(lo).to_le_bytes());
                    out_bytes[base + 2..base + 4]
                        .copy_from_slice(&f32_to_bf16_rn(hi).to_le_bytes());
                } else {
                    let mut lo = 0u16;
                    let mut hi = 0u16;
                    for (ri, rs) in rank_slices.iter().enumerate() {
                        let vlo = u16::from_le_bytes([rs[base], rs[base + 1]]);
                        let vhi = u16::from_le_bytes([rs[base + 2], rs[base + 3]]);
                        if ri == 0 {
                            lo = vlo;
                            hi = vhi;
                        } else {
                            lo = f32_to_bf16_rn(bf16_to_f32(lo) + bf16_to_f32(vlo));
                            hi = f32_to_bf16_rn(bf16_to_f32(hi) + bf16_to_f32(vhi));
                        }
                    }
                    out_bytes[base..base + 2].copy_from_slice(&lo.to_le_bytes());
                    out_bytes[base + 2..base + 4].copy_from_slice(&hi.to_le_bytes());
                }
            } else if inst.has_modifier("f16x2") {
                if acc_f32 {
                    let mut lo = 0.0_f32;
                    let mut hi = 0.0_f32;
                    for rs in &rank_slices {
                        lo += f16_to_f32(u16::from_le_bytes([rs[base], rs[base + 1]]));
                        hi += f16_to_f32(u16::from_le_bytes([rs[base + 2], rs[base + 3]]));
                    }
                    out_bytes[base..base + 2].copy_from_slice(&f32_to_f16_rn(lo).to_le_bytes());
                    out_bytes[base + 2..base + 4].copy_from_slice(&f32_to_f16_rn(hi).to_le_bytes());
                } else {
                    let mut lo = 0u16;
                    let mut hi = 0u16;
                    for (ri, rs) in rank_slices.iter().enumerate() {
                        let vlo = u16::from_le_bytes([rs[base], rs[base + 1]]);
                        let vhi = u16::from_le_bytes([rs[base + 2], rs[base + 3]]);
                        if ri == 0 {
                            lo = vlo;
                            hi = vhi;
                        } else {
                            lo = f32_to_f16_rn(f16_to_f32(lo) + f16_to_f32(vlo));
                            hi = f32_to_f16_rn(f16_to_f32(hi) + f16_to_f32(vhi));
                        }
                    }
                    out_bytes[base..base + 2].copy_from_slice(&lo.to_le_bytes());
                    out_bytes[base + 2..base + 4].copy_from_slice(&hi.to_le_bytes());
                }
            } else if inst.has_modifier("bf16") {
                let mut acc = 0.0_f32;
                for rs in &rank_slices {
                    acc += bf16_to_f32(u16::from_le_bytes([rs[base], rs[base + 1]]));
                    if !acc_f32 {
                        acc = bf16_to_f32(f32_to_bf16_rn(acc));
                    }
                }
                out_bytes[base..base + 2].copy_from_slice(&f32_to_bf16_rn(acc).to_le_bytes());
            } else if inst.has_modifier("f16") {
                let mut acc = 0.0_f32;
                for rs in &rank_slices {
                    acc += f16_to_f32(u16::from_le_bytes([rs[base], rs[base + 1]]));
                    if !acc_f32 {
                        acc = f16_to_f32(f32_to_f16_rn(acc));
                    }
                }
                out_bytes[base..base + 2].copy_from_slice(&f32_to_f16_rn(acc).to_le_bytes());
            } else if inst.has_modifier("f32") {
                let mut acc = 0.0_f32;
                for rs in &rank_slices {
                    acc += f32::from_le_bytes([rs[base], rs[base + 1], rs[base + 2], rs[base + 3]]);
                }
                out_bytes[base..base + 4].copy_from_slice(&acc.to_le_bytes());
            } else if inst.has_modifier("u32") || inst.has_modifier("s32") {
                let mut acc = 0u32;
                for rs in &rank_slices {
                    acc = acc.wrapping_add(u32::from_le_bytes([
                        rs[base],
                        rs[base + 1],
                        rs[base + 2],
                        rs[base + 3],
                    ]));
                }
                out_bytes[base..base + 4].copy_from_slice(&acc.to_le_bytes());
            } else if inst.has_modifier("u64") {
                let mut acc = 0u64;
                for rs in &rank_slices {
                    acc = acc.wrapping_add(u64::from_le_bytes([
                        rs[base],
                        rs[base + 1],
                        rs[base + 2],
                        rs[base + 3],
                        rs[base + 4],
                        rs[base + 5],
                        rs[base + 6],
                        rs[base + 7],
                    ]));
                }
                out_bytes[base..base + 8].copy_from_slice(&acc.to_le_bytes());
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!(
                        "unsupported multimem.ld_reduce dtype `{}` in simulator",
                        inst.full_mnemonic()
                    ),
                });
            }
        }
        write_loaded_operand(
            req_op(inst, 0)?,
            &out_bytes,
            elem_bytes,
            &mut cluster.ctas[c_idx].regs[tidx],
        );
        return Ok(());
    }

    if inst.has_modifier("st") {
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
        let (m, rel_off) = gmem.resolve_multicast(addr, inst.line)?;
        let end = rel_off.checked_add(bytes.len()).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::GlobalOob,
            message: "multimem.st offset overflow".to_string(),
        })?;
        if end > m.slice_bytes {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::GlobalOob,
                message: format!(
                    "multimem.st OOB: [{rel_off}..{end}) exceeds per-rank slice {} bytes",
                    m.slice_bytes
                ),
            });
        }
        for r in 0..m.world_size {
            let off = r * m.slice_bytes + rel_off;
            gmem.write_bytes_region(m.region_idx, off, &bytes, inst.line)?;
        }
        return Ok(());
    }

    if inst.has_modifier("red") {
        if !inst.has_modifier("add") {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::UnsupportedInstruction,
                message: format!(
                    "unsupported multimem.red op `{}` in simulator",
                    inst.full_mnemonic()
                ),
            });
        }
        let regs = &cluster.ctas[c_idx].regs[tidx];
        let val_bytes = read_store_operand(
            req_op(inst, 1)?,
            elem_bytes,
            vec_len,
            regs,
            &ctx.eval,
            inst.line,
        )?;
        let addr = ctx.eval.eval_mem_addr(req_op(inst, 0)?, regs, inst.line)?;
        let (m, rel_off) = gmem.resolve_multicast(addr, inst.line)?;
        let total = val_bytes.len();
        let end = rel_off.checked_add(total).ok_or_else(|| SimError {
            line: inst.line,
            kind: SimErrorKind::GlobalOob,
            message: "multimem.red offset overflow".to_string(),
        })?;
        if end > m.slice_bytes {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::GlobalOob,
                message: format!(
                    "multimem.red OOB: [{rel_off}..{end}) exceeds per-rank slice {} bytes",
                    m.slice_bytes
                ),
            });
        }
        for r in 0..m.world_size {
            let off = r * m.slice_bytes + rel_off;
            let mut cur =
                gmem.read_bytes_region(m.region_idx, off, total, pdl_waited, inst.line)?;
            for lane in 0..vec_len {
                let base = lane * elem_bytes;
                if inst.has_modifier("u32") || inst.has_modifier("s32") {
                    let old_v = u32::from_le_bytes([
                        cur[base],
                        cur[base + 1],
                        cur[base + 2],
                        cur[base + 3],
                    ]);
                    let add_v = u32::from_le_bytes([
                        val_bytes[base],
                        val_bytes[base + 1],
                        val_bytes[base + 2],
                        val_bytes[base + 3],
                    ]);
                    cur[base..base + 4].copy_from_slice(&old_v.wrapping_add(add_v).to_le_bytes());
                } else if inst.has_modifier("u64") {
                    let old_v = u64::from_le_bytes([
                        cur[base],
                        cur[base + 1],
                        cur[base + 2],
                        cur[base + 3],
                        cur[base + 4],
                        cur[base + 5],
                        cur[base + 6],
                        cur[base + 7],
                    ]);
                    let add_v = u64::from_le_bytes([
                        val_bytes[base],
                        val_bytes[base + 1],
                        val_bytes[base + 2],
                        val_bytes[base + 3],
                        val_bytes[base + 4],
                        val_bytes[base + 5],
                        val_bytes[base + 6],
                        val_bytes[base + 7],
                    ]);
                    cur[base..base + 8].copy_from_slice(&old_v.wrapping_add(add_v).to_le_bytes());
                } else if inst.has_modifier("f32") {
                    let old_v = f32::from_le_bytes([
                        cur[base],
                        cur[base + 1],
                        cur[base + 2],
                        cur[base + 3],
                    ]);
                    let add_v = f32::from_le_bytes([
                        val_bytes[base],
                        val_bytes[base + 1],
                        val_bytes[base + 2],
                        val_bytes[base + 3],
                    ]);
                    cur[base..base + 4].copy_from_slice(&(old_v + add_v).to_le_bytes());
                } else if inst.has_modifier("bf16x2") {
                    let o_lo = bf16_to_f32(u16::from_le_bytes([cur[base], cur[base + 1]]));
                    let o_hi = bf16_to_f32(u16::from_le_bytes([cur[base + 2], cur[base + 3]]));
                    let a_lo =
                        bf16_to_f32(u16::from_le_bytes([val_bytes[base], val_bytes[base + 1]]));
                    let a_hi = bf16_to_f32(u16::from_le_bytes([
                        val_bytes[base + 2],
                        val_bytes[base + 3],
                    ]));
                    cur[base..base + 2].copy_from_slice(&f32_to_bf16_rn(o_lo + a_lo).to_le_bytes());
                    cur[base + 2..base + 4]
                        .copy_from_slice(&f32_to_bf16_rn(o_hi + a_hi).to_le_bytes());
                } else if inst.has_modifier("f16x2") {
                    let o_lo = f16_to_f32(u16::from_le_bytes([cur[base], cur[base + 1]]));
                    let o_hi = f16_to_f32(u16::from_le_bytes([cur[base + 2], cur[base + 3]]));
                    let a_lo =
                        f16_to_f32(u16::from_le_bytes([val_bytes[base], val_bytes[base + 1]]));
                    let a_hi = f16_to_f32(u16::from_le_bytes([
                        val_bytes[base + 2],
                        val_bytes[base + 3],
                    ]));
                    cur[base..base + 2].copy_from_slice(&f32_to_f16_rn(o_lo + a_lo).to_le_bytes());
                    cur[base + 2..base + 4]
                        .copy_from_slice(&f32_to_f16_rn(o_hi + a_hi).to_le_bytes());
                } else {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::UnsupportedInstruction,
                        message: format!(
                            "unsupported multimem.red dtype `{}` in simulator",
                            inst.full_mnemonic()
                        ),
                    });
                }
            }
            gmem.write_bytes_region(m.region_idx, off, &cur, inst.line)?;
        }
        return Ok(());
    }

    Err(SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message: format!(
            "unsupported multimem variant `{}` in simulator",
            inst.full_mnemonic()
        ),
    })
}

fn execute_extern_call(
    inst: &PtxInst,
    cluster: &mut ClusterState,
    c_idx: usize,
    tidx: usize,
    gmem: &mut GlobalMemory,
    ctx: &ExecCtx<'_>,
) -> Result<(), SimError> {
    let Some((callee_idx, callee_name)) = inst.operands.iter().enumerate().find_map(|(i, op)| {
        if let Operand::Ident(name) = op {
            Some((i, name.as_str()))
        } else {
            None
        }
    }) else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!("malformed external call `{}`", inst.full_mnemonic()),
        });
    };
    let Some((world_size, contract)) = ctx.ranks.and_then(|r| {
        r.extern_transports
            .get(callee_name)
            .map(|c| (r.world_size, c))
    }) else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("undeclared external transport call `{callee_name}` in simulator"),
        });
    };
    let args: &[Operand] = match inst.operands.get(callee_idx + 1) {
        Some(Operand::Tuple(items)) => items.as_slice(),
        Some(single) => std::slice::from_ref(single),
        None => &[],
    };
    match contract {
        ExternTransportContract::Quiet => Ok(()),
        ExternTransportContract::PutNbi {
            dst_buf,
            dst_rank_arg,
            dst_byte_off_arg,
            src_ptr_arg,
            bytes_arg,
        } => {
            let pdl_waited = cluster.ctas[c_idx].ctrl[tidx].pdl_waited;
            let regs = &cluster.ctas[c_idx].regs[tidx];
            let get_arg = |idx: usize, label: &str| -> Result<u64, SimError> {
                let op = args.get(idx).ok_or_else(|| SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!("extern call `{callee_name}` missing {label} arg {idx}"),
                })?;
                ctx.eval.eval_u64(op, regs, inst.line)
            };
            let dst_rank = get_arg(*dst_rank_arg, "dst_rank")? as usize;
            let dst_byte_off = get_arg(*dst_byte_off_arg, "dst_byte_off")? as usize;
            let src_ptr = get_arg(*src_ptr_arg, "src_ptr")?;
            let nbytes = get_arg(*bytes_arg, "bytes")? as usize;

            let (src_idx, src_off) = gmem.resolve_addr(src_ptr, inst.line)?;
            let payload =
                gmem.read_bytes_region(src_idx, src_off, nbytes, pdl_waited, inst.line)?;

            let (dst_idx, slice_bytes) = gmem.rank_slice(dst_buf, world_size)?;
            if dst_rank >= world_size {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "extern PutNbi `{callee_name}` dst_rank {dst_rank} >= world_size {world_size}"
                    ),
                });
            }
            let end = dst_byte_off.checked_add(nbytes).ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::GlobalOob,
                message: format!("extern PutNbi `{callee_name}` dst_byte_off overflow"),
            })?;
            if end > slice_bytes {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::GlobalOob,
                    message: format!(
                        "extern PutNbi `{callee_name}` OOB on `{dst_buf}`: [{dst_byte_off}..{end}) exceeds slice {slice_bytes} bytes"
                    ),
                });
            }
            let abs_off = dst_rank * slice_bytes + dst_byte_off;
            gmem.write_bytes_region(dst_idx, abs_off, &payload, inst.line)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx::parse_ptx;
    use crate::sim::RankParam;

    #[test]
    fn simulate_multigpu_reads_peers_reduces_and_reuses_wrapping_counters() {
        let module = parse_ptx(
            r#"
.version 8.7
.target sm_90a
.address_size 64
.visible .entry exchange(.param .u32 rank, .param .u64 peers, .param .u64 values,
                         .param .u64 output, .param .u64 flags) {
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    ld.param.u32 %r0, [rank];
    ld.param.u64 %rd0, [peers];
    ld.param.u64 %rd1, [values];
    ld.param.u64 %rd2, [output];
    ld.param.u64 %rd3, [flags];
    xor.b32 %r1, %r0, 1;
    mad.wide.u32 %rd4, %r1, 8, %rd0;
    ld.global.u64 %rd5, [%rd4];
    ld.global.u32 %r2, [%rd5];
    multimem.ld_reduce.relaxed.sys.global.add.u32 %r3, [%rd1];
    add.u32 %r4, %r2, %r3;
    st.global.u32 [%rd2], %r4;
    multimem.red.release.sys.global.add.u32 [%rd3], 1;
    ret;
}"#,
        )
        .expect("parse peer exchange");
        let words = |a: u32, b: u32| [a.to_le_bytes(), b.to_le_bytes()].concat();
        let mut cfg = SimConfig {
            block: [1, 1, 1],
            buffers: BTreeMap::from([
                ("input".into(), words(11, 19)),
                ("output".into(), words(0, 0)),
                ("counters".into(), words(u32::MAX - 1, 7)),
            ]),
            ..Default::default()
        };
        let mut ranks = MultiGpuSimConfig {
            quantum_steps: 1,
            params: BTreeMap::from([
                ("rank".into(), RankParam::Rank),
                ("peers".into(), RankParam::PeerTable("input".into())),
                ("values".into(), RankParam::Multicast("input".into())),
                ("output".into(), RankParam::LocalSlice("output".into())),
                ("flags".into(), RankParam::Multicast("counters".into())),
            ]),
            ..Default::default()
        };
        let run = |cfg: &SimConfig, ranks: &MultiGpuSimConfig| {
            simulate_multigpu(&module, "exchange", cfg, &BTreeMap::new(), ranks)
        };
        let out = run(&cfg, &ranks).expect("two ranks");
        assert_eq!(out.buffers["output"], words(49, 41));
        assert_eq!(out.buffers["counters"], words(0, 9));
        cfg.buffers = out.buffers;
        let out = run(&cfg, &ranks).expect("reuse counters");
        assert_eq!(out.buffers["counters"], words(2, 11));
        ranks.max_rounds = 1;
        assert_eq!(
            run(&cfg, &ranks).unwrap_err().kind,
            SimErrorKind::StepLimitExceeded
        );
        ranks.world_size = 3;
        assert_eq!(
            run(&cfg, &ranks).unwrap_err().kind,
            SimErrorKind::InvalidOperand
        );
    }

    #[test]
    fn simulate_multigpu_external_put_respects_destination_slice() {
        let module = parse_ptx(
            r#"
.version 8.7
.target sm_90a
.address_size 64
.extern .func put(.param .u32 rank, .param .u32 offset, .param .u64 src, .param .u32 bytes);
.visible .entry send(.param .u32 rank, .param .u64 src, .param .u32 offset) {
    .reg .b32 %r<2>;
    .reg .b64 %rd;
    ld.param.u32 %r0, [rank];
    ld.param.u32 %r1, [offset];
    ld.param.u64 %rd, [src];
    xor.b32 %r0, %r0, 1;
    call.uni put, (%r0, %r1, %rd, 2);
    ret;
}"#,
        )
        .expect("parse external call");
        let mut cfg = SimConfig {
            block: [1, 1, 1],
            buffers: BTreeMap::from([
                ("input".into(), vec![1, 2, 3, 4]),
                ("output".into(), vec![0; 4]),
            ]),
            scalars: BTreeMap::from([("offset".into(), 0)]),
            ..Default::default()
        };
        let ranks = MultiGpuSimConfig {
            params: BTreeMap::from([
                ("rank".into(), RankParam::Rank),
                ("src".into(), RankParam::LocalSlice("input".into())),
            ]),
            extern_transports: BTreeMap::from([(
                "put".into(),
                ExternTransportContract::PutNbi {
                    dst_buf: "output".into(),
                    dst_rank_arg: 0,
                    dst_byte_off_arg: 1,
                    src_ptr_arg: 2,
                    bytes_arg: 3,
                },
            )]),
            ..Default::default()
        };
        let run =
            |cfg: &SimConfig| simulate_multigpu(&module, "send", cfg, &BTreeMap::new(), &ranks);
        assert_eq!(run(&cfg).expect("peer put").buffers["output"], [3, 4, 1, 2]);
        cfg.scalars.insert("offset".into(), 1);
        assert_eq!(run(&cfg).unwrap_err().kind, SimErrorKind::GlobalOob);
    }

    #[test]
    fn simulate_grid_with_tensor_maps_traces_scaled_store() {
        let module = parse_ptx(
            r#".version 8.7
.target sm_120a
.address_size 64
.visible .entry k(
    .param .u64 x,
    .param .align 64 .b8 tmap_y[128],
    .param .u32 n_rows
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<4>;
    .shared .align 128 .b8 tile[128];
    ld.param.u64 %rd0, [x];
    ld.param.u32 %r0, [n_rows];
    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd1, %r1, 128;
    mad.wide.u32 %rd2, %r2, 4, %rd1;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    mov.u32 %r3, tile;
    mul.lo.u32 %r4, %r2, 4;
    add.u32 %r5, %r3, %r4;
    st.shared.f32 [%r5], %f1;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    cvta.param.u64 %rd4, tmap_y;
    elect.sync _|%p1, 0xffffffff;
    @!%p1 bra L_AFTER_S2G;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {0, %r1}], [%r3];
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;
L_AFTER_S2G:
    bar.sync 0;
L_DONE:
    ret;
}
"#,
        )
        .expect("parse TMA store");
        let cfg = SimConfig {
            grid: [2, 1, 1],
            buffers: BTreeMap::from([
                (
                    "x".into(),
                    (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect(),
                ),
                ("y".into(), vec![0; 256]),
            ]),
            scalars: BTreeMap::from([("n_rows".into(), 2)]),
            ..Default::default()
        };
        let mut maps = BTreeMap::from([(
            "tmap_y".into(),
            SimTensorMap {
                buf_name: "y".into(),
                elem_bytes: 4,
                dims: vec![32, 2],
                box_dims: vec![32, 1],
                elem_strides: vec![],
                swizzle: verikernel_spec_model::SwizzleKind::Linear,
                oob_zero_fill: true,
            },
        )]);
        let (result, trace) = simulate_grid_with_tensor_maps_traced(&module, "k", &cfg, &maps)
            .expect("simulate TMA store");
        let expected: Vec<u8> = (0..64)
            .flat_map(|i| (2.0 * i as f32).to_le_bytes())
            .collect();
        assert_eq!(result.buffers["y"], expected);
        assert_eq!(
            trace
                .global_accesses
                .iter()
                .filter(|a| a.is_write && a.buf_name == "y")
                .count(),
            64
        );
        maps.get_mut("tmap_y").expect("output map").box_dims.pop();
        let err = simulate_grid_with_tensor_maps(&module, "k", &cfg, &maps)
            .expect_err("inconsistent tensor map rank");
        assert_eq!(err.kind, SimErrorKind::InvalidOperand);
        assert!(err.message.contains("tmap_y"));
    }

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
